# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""Daytona sandbox implementation.

`Daytona <https://www.daytona.io/docs/>`_ runs code in cloud sandboxes. This
variant drives one through its INTERPRETER, ``sandbox.interpreter``, and not
through ``sandbox.process``: the interpreter holds a namespace per context, so
``x = 1`` in one call and ``print(x)`` in the next behave the way they do in
every other variant of this package, while a process starts afresh each time.

A run answers once, when it is over, with what it printed, what it displayed,
the value of its last expression and the error it raised. Output is therefore
followed on the side for a caller that asked to see it as it comes (see
:meth:`DaytonaSandbox._run_live`), and a run too short to follow costs no
request more.

Nothing here can be left behind billing. Daytona v2 has two timers, one on
idleness and one on the life of the sandbox, and every sandbox is created with
both (see :meth:`DaytonaSandbox._lifecycle_policy`).
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import math
import posixpath
import queue
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from ...base import Sandbox, marks_execution
from ...contents import (
    FILESYSTEM_PRIMITIVES,
    ContentAttachmentSpec,
    ContentCapabilities,
    ContentManifest,
    CreationTimeMounts,
    PreparedAttachment,
    environment_features,
    local_bridge_capability,
    prepare_local_bridge,
    stop_bridge_mount,
)
from ...exceptions import (
    SandboxConfigurationError,
    SandboxConnectionError,
    SandboxExecutionError,
    SandboxNotFoundError,
    SandboxNotStartedError,
    VariableNotFoundError,
)
from ...jupyter_ingress import preparation_command, resolved_options, websocket_url
from ...models import (
    CodeError,
    Context,
    ExecutionResult,
    JupyterServerEndpoint,
    JupyterServerOptions,
    Logs,
    OutputHandler,
    OutputMessage,
    ResourceConfig,
    Result,
    SandboxConfig,
    SandboxEnvironment,
    SandboxInfo,
    SandboxStatus,
    gpu_memory,
)
from .client import STOP_TIMEOUT, connect, import_daytona, outside_loop, refuse_removed_arguments

logger = logging.getLogger(__name__)

#: What every sandbox this package creates is labelled with, so the ones it
#: made can be told from the rest of a project's.
CREATED_BY_LABEL = "code-sandboxes"

#: How long a start waits for the sandbox to run, in seconds.
START_TIMEOUT = 120

#: How long the image of a start may take to be made, when it has to be.
IMAGE_TIMEOUT = 30 * 60

#: How long an image made for a start is kept unused, in seconds. Each start
#: from it begins the count again.
IMAGE_RETENTION = 7 * 24 * 3600

#: The idle timeout of a sandbox that asked for none, in seconds.
DEFAULT_IDLE_TIMEOUT = 15 * 60

#: The shortest idle timeout Daytona keeps, and the longest life it gives.
MIN_IDLE_TIMEOUT = 60
MAX_LIFETIME = 24 * 3600

#: The longest a signed preview link lasts, in seconds.
MAX_PREVIEW_LINK = 7 * 24 * 3600

#: How long a run goes before its output is followed. Most are over by then,
#: and a run that is over has answered with all of it.
LIVE_AFTER = 0.25

#: How long a run nobody waits for any more is given to end on its interrupt,
#: in seconds. Daytona itself gives code that is out of time as long.
INTERRUPT_TIMEOUT = 15.0

#: The image a GPU sandbox starts from when none is named: Daytona has a
#: default image for a plain sandbox and none for a GPU one.
DEFAULT_PYTHON = "3.13"

#: Sets variables for the ONE cell that runs next, and puts back what was there
#: when that cell is over, whatever it raised. The interpreter takes an
#: environment when a context is created and none for a run.
_ENVS_FOR_NEXT_CELL = """
def _code_sandboxes_envs(values):
    import os
    from IPython import get_ipython

    events = get_ipython().events
    before = {{name: os.environ.get(name) for name in values}}
    cells = []

    def restore(*_):
        cells.append(None)
        if len(cells) < 2:
            return
        events.unregister("post_run_cell", restore)
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    events.register("post_run_cell", restore)
    os.environ.update(values)


_code_sandboxes_envs({values!r})
del _code_sandboxes_envs
"""


class _Lines:
    """Whole lines out of a stream that arrives in chunks.

    Output is sent as it is written, which cuts wherever the write did, mid-line
    as readily as at its end. An `OutputMessage` is a line, so the remainder of
    a chunk is held until the rest of it turns up.
    """

    def __init__(self) -> None:
        self._pending = ""

    def feed(self, chunk: str) -> list[str]:
        self._pending += chunk
        *complete, self._pending = self._pending.split("\n")
        return complete

    def flush(self) -> list[str]:
        """Whatever never got its newline, once the execution is over."""
        rest, self._pending = self._pending, ""
        return [rest] if rest else []


class _Output:
    """One stream of an execution: lines kept, and handed on as they complete."""

    def __init__(self, handler: OutputHandler[OutputMessage] | None, *, error: bool) -> None:
        self.messages: list[OutputMessage] = []
        self._handler = handler
        self._error = error
        self._lines = _Lines()
        self._taken = 0

    def feed(self, chunk: str) -> None:
        self._taken += len(chunk)
        self._keep(self._lines.feed(chunk))

    def finish(self, text: str) -> None:
        """Take the rest of `text`, the whole stream, and close the last line."""
        self.feed(text[self._taken :])
        self._keep(self._lines.flush())

    def _keep(self, lines: list[str]) -> None:
        for line in lines:
            message = OutputMessage(line=line, timestamp=time.time(), error=self._error)
            self.messages.append(message)
            if self._handler:
                self._handler(message)


def gpu_types(flavors: str, v2: Any) -> list[str]:
    """The Daytona GPUs named, in the order they are preferred.

    One name asks for one GPU; several, comma-separated, ask for the first of
    them that Daytona can find: `"H100,RTX-PRO-6000"` takes an H100 when there
    is one and an RTX PRO 6000 when there is not, rather than failing. That is
    Daytona's own fallback.

    The flavours differ from one provider to the next, so a name that means
    nothing here is said so at once, rather than after a request.
    """
    offered = [candidate.value for candidate in v2.GpuType]
    wanted: list[str] = []
    for flavor in flavors.split(","):
        name = flavor.strip().lower().replace("_", "-")
        if not name:
            continue
        if name not in offered:
            raise SandboxConfigurationError(
                f"Daytona has no GPU called {flavor.strip()!r}. It offers: "
                + ", ".join(each.upper() for each in offered)
                + "."
            )
        if name not in wanted:
            wanted.append(name)
    return wanted


class DaytonaSandbox(Sandbox):
    """Sandbox backed by a Daytona cloud sandbox.

    Args:
        config: Optional sandbox configuration.
        api_key: Daytona API key. Read from ``DAYTONA_API_KEY`` when omitted.
        jwt_token: The other way of authenticating, with ``project_id``. Read
            from ``DAYTONA_JWT_TOKEN`` when omitted and there is no API key.
        project_id: Project the JWT acts in. ``DAYTONA_PROJECT_ID`` when
            omitted. An API key belongs to a project of its own.
        region: Region the sandbox runs in. The project's own when omitted.
        image: What to start from: the name or the id of an image the project
            has, or a ``daytona.v2.ImageBuilder``, whose image is made on the
            way. Daytona's default image when omitted.
        python_version: Start from the official Python image of this version
            instead, such as ``"3.12"``.
        gpu_count: How many GPUs to attach when one is asked for.
        spot: Whether to run on PREEMPTIBLE capacity: cheaper, and reclaimed
            without warning at any moment (see :meth:`preempted_at`). Not for
            a GPU, which Daytona has on demand only.
        delete_on_stop: Whether :meth:`stop` DELETES the sandbox, which is the
            default and what a ``with`` block should do, or merely stops it,
            leaving its disk in the project, to be started again. A GPU
            sandbox has no stopped state, and is always deleted.
    """

    def __init__(
        self,
        config: SandboxConfig | None = None,
        api_key: str | None = None,
        jwt_token: str | None = None,
        project_id: str | None = None,
        region: str | None = None,
        image: Any | None = None,
        python_version: str | None = None,
        gpu_count: int = 1,
        spot: bool = False,
        delete_on_stop: bool = True,
        features: list[str] | None = None,
        **kwargs,
    ):
        refuse_removed_arguments(kwargs)
        super().__init__(config)
        self._api_key = api_key
        self._jwt_token = jwt_token
        self._project_id = project_id
        self._region = region
        self._image = image
        self._python_version = python_version
        self._gpu_count = gpu_count
        self._spot = spot
        self._delete_on_stop = delete_on_stop
        #: What the environment this sandbox runs in is known to allow, when
        #: the caller passed it with the rest of the environment's metadata;
        #: otherwise looked up by name in `list_environments()`.
        self._features = list(features) if features is not None else None
        self._daytona: Any | None = None
        self._sandbox: Any | None = None
        #: The Daytona interpreter context standing for each of ours, made on
        #: first use: creating one is a round trip, and most callers use the
        #: default namespace and never need a second.
        self._contexts: dict[str, Any] = {}
        self._execution_count = 0
        #: The Daytona processes an interrupt was sent to, by id: a run is
        #: interrupted when its own process is one of them, and not because an
        #: interrupt was asked for.
        self._interrupted: set[str] = set()
        #: Where a relative path starts from, asked for once.
        self._home: str | None = None
        self._jupyter_endpoint: JupyterServerEndpoint | None = None
        #: Volumes to mount, which Daytona takes only when the sandbox is
        #: created: `volumes=[VolumeMount(...)]`, nothing afterwards.
        self._volume_mounts = CreationTimeMounts()
        self._extra_kwargs = kwargs

    # -- Contents attachments ---------------------------------------------

    def content_capabilities(self) -> ContentCapabilities:
        return ContentCapabilities(
            provider="daytona",
            mount=True,
            bucket_mount=False,
            materialize=True,
            client=True,
            local_bridge_mount=local_bridge_capability(self._environment_features()),
            filesystem_primitives=list(FILESYSTEM_PRIMITIVES),
        )

    def configure_contents(self, manifest: ContentManifest) -> None:
        super().configure_contents(manifest)
        self._volume_mounts.request_all(manifest)

    def _prepare_mount(self, spec: ContentAttachmentSpec, *, reconcile: bool) -> PreparedAttachment:
        del reconcile
        return self._volume_mounts.prepare(self, spec, provider="daytona")

    def _forget_mount(self, spec: ContentAttachmentSpec) -> None:
        self._volume_mounts.forget(spec)

    def _environment_features(self) -> list[str]:
        """The features of the environment this sandbox was created with."""
        return environment_features(
            type(self).list_environments(), self.config.environment, self._features
        )

    def _prepare_local_bridge(
        self, spec: ContentAttachmentSpec, *, reconcile: bool
    ) -> PreparedAttachment:
        """Bridge a person's folder in, where the ENVIRONMENT can run the filesystem.

        Per environment, never per provider: only an environment advertising
        `fuse` starts the bridge mount inside the sandbox, and it is ready
        only once the mount says it is connected. Everywhere else the answer
        is a refusal that offers Synchronize — a copy, called a copy.
        """
        return prepare_local_bridge(
            self,
            spec,
            provider="daytona",
            environment=self.config.environment,
            features=self._environment_features(),
            reconcile=reconcile,
        )

    def _release_local_bridge(self, spec: ContentAttachmentSpec) -> None:
        stop_bridge_mount(self, spec)

    def prepare_jupyter_server(
        self, options: JupyterServerOptions | None = None
    ) -> JupyterServerEndpoint:
        """Prepare Jupyter and expose it through Daytona's preview ingress."""
        if not self._started or self._sandbox is None:
            raise SandboxNotStartedError()
        if self._jupyter_endpoint is not None:
            return self._jupyter_endpoint

        value = resolved_options(options)
        budget = max(1, math.ceil(value.install_timeout))
        response = self._reach(
            self._sandbox.process.run, preparation_command(value), execution_timeout=budget
        )
        if response.reason != "exited" or response.exit_code != 0:
            raise SandboxConfigurationError(
                "Could not install and start Jupyter Server in the Daytona sandbox "
                f"({response.reason}, exit code {response.exit_code}): "
                + (response.stderr or response.stdout or "no output")
            )
        # A SIGNED link, which carries its own token and is good for as long as
        # asked: the endpoint is handed to clients that keep it for the life of
        # the sandbox, and the token of a plain preview link expires before.
        link = self._reach(
            self._sandbox.ports.signed_preview_link,
            value.port,
            expires_in_seconds=min(self._lifetime(), MAX_PREVIEW_LINK),
        )
        url = link.url.rstrip("/")
        v2 = import_daytona().v2
        self._jupyter_endpoint = JupyterServerEndpoint(
            port=value.port,
            http_url=url,
            websocket_url=websocket_url(url),
            headers={v2.PREVIEW_WARNING_SKIP_HEADER: v2.PREVIEW_WARNING_SKIP_HEADER_VALUE},
            query={"token": value.token or ""},
        )
        return self._jupyter_endpoint

    @classmethod
    def list_environments(cls) -> list[SandboxEnvironment]:
        """The environments this provider ships.

        Daytona takes a machine specification per sandbox rather than a
        catalogue of named ones, so what is offered here are the shapes worth
        naming, a plain sandbox and one with a GPU, and choosing an environment
        stays what it is everywhere else: choosing between named things.

        The shape is asked for by argument, not by name: `gpu=`.

        `features` is what each environment is known to allow beyond running
        code. None of these declares `fuse`, so a local folder cannot be
        bridged in as a filesystem on any of them.

        `daytona-gpu` is disabled on the platform: still startable by name,
        and not offered in the pickers.
        """
        return [
            SandboxEnvironment(
                name="daytona-default",
                title="Daytona",
                language="python",
                owner="daytona",
                visibility="cloud",
                burning_rate=0.0,
                metadata={"variant": "daytona", "gpu": None, "features": []},
            ),
            SandboxEnvironment(
                name="daytona-gpu",
                title="Daytona GPU",
                language="python",
                owner="daytona",
                visibility="cloud",
                burning_rate=0.0,
                gpu="H100",
                gpu_count=1,
                gpu_memory=gpu_memory("H100"),
                metadata={"variant": "daytona", "gpu": "H100", "features": []},
                disabled=True,
            ),
        ]

    def start(self) -> None:
        if self._started:
            return

        # What can be refused without asking Daytona is refused first, before
        # there is a client, and long before there is a sandbox to take down.
        v2 = import_daytona().v2
        arguments = self._create_arguments(v2)
        gpus = gpu_types(self.config.gpu, v2) if self.config.gpu else []
        builder = self._builder(v2, gpu=bool(gpus))

        self._daytona = connect(
            api_key=self._api_key, jwt_token=self._jwt_token, project_id=self._project_id
        )
        try:
            self._sandbox = outside_loop(self._create, arguments, gpus, builder)
            self._require_started()
            self._default_context = self.create_context("default")
            self._info = self._describe(self._sandbox, gpus)
        except BaseException:
            # A sandbox that did not come up is not one to keep, whatever was
            # asked for the end of one that did: it would hold its place, and
            # its price, until a timer ended it.
            self._discard(keep=False)
            raise
        self._volume_mounts.created()
        self._started = True

    def _describe(self, sandbox: Any, gpus: list[str]) -> SandboxInfo:
        """The record of the sandbox that was just created."""
        image = sandbox.image
        return SandboxInfo(
            id=sandbox.id,
            variant="daytona",
            status=SandboxStatus.RUNNING,
            created_at=time.time(),
            name=self.config.name,
            metadata={
                "daytona_sandbox_id": sandbox.id,
                "image": (image.name or image.id) if image is not None else None,
                "region": sandbox.region or self._region,
                "spot": self._spot,
            },
            # What the create answered, or what was asked for where it said
            # nothing: reading the rest back would be a request every start
            # makes and few callers look at.
            resources=ResourceConfig(
                cpu=sandbox.cpu or self.config.cpu_limit,
                memory=sandbox.memory_mib or self._memory_mib(),
                gpu=sandbox.gpu_type or (gpus[0] if gpus else None),
                gpu_count=sandbox.gpu_count or self._gpu_count,
            ),
            config=self.config,
        )

    def _create(self, arguments: dict[str, Any], gpus: list[str], builder: Any | None) -> Any:
        """The one request a start makes, or the image and then that request."""
        client = self._daytona.v2
        if gpus:
            arguments = {
                **{key: value for key, value in arguments.items() if key != "persistent"},
                # One name goes as one name and several as the ordered list
                # Daytona falls back along.
                "gpu_type": gpus[0] if len(gpus) == 1 else gpus,
                "gpu_count": max(1, self._gpu_count),
            }
            image = self._image
            if builder is not None:
                # A GPU sandbox starts from an image the project has, so one
                # described rather than named is made first.
                made = client.images.build(
                    builder,
                    idle_expiry_seconds=IMAGE_RETENTION,
                    **({"builder_sandbox": {"region": self._region}} if self._region else {}),
                )
                made = client.images.get(made.id, wait="ready", timeout=IMAGE_TIMEOUT)
                if made.status != "ready":
                    raise SandboxConfigurationError(
                        f"The image of the Daytona sandbox could not be made: {made.error}"
                    )
                image = made.id
            return client.create_gpu(image, create_timeout_seconds=START_TIMEOUT, **arguments)
        if self._spot:
            arguments["spot"] = True
        if builder is not None:
            return client.create_from_build(
                builder,
                idle_expiry_seconds=IMAGE_RETENTION,
                build_timeout=IMAGE_TIMEOUT,
                **arguments,
            )
        return client.create(self._image, create_timeout_seconds=START_TIMEOUT, **arguments)

    def _require_started(self) -> None:
        """Daytona answers a create whose wait ran out with a sandbox not running yet."""
        state = self._sandbox.state
        if state != "started":
            raise SandboxConnectionError(
                self._sandbox.id,
                f"The Daytona sandbox {self._sandbox.id} did not start within "
                f"{START_TIMEOUT} seconds (it is {state}): "
                + str(self._sandbox.error or "Daytona gave no reason"),
            )

    def _create_arguments(self, v2: Any) -> dict[str, Any]:
        """What to ask Daytona for, whatever the sandbox starts from."""
        if self._spot and self.config.gpu:
            raise SandboxConfigurationError(
                "Daytona has no preemptible GPU: spot=True is for a sandbox without one. "
                "Leave it out to run on an on-demand GPU."
            )
        arguments: dict[str, Any] = {
            "labels": self._labels(),
            "lifecycle_policy": self._lifecycle_policy(),
            "persistent": self._persistent,
            "wait_seconds": START_TIMEOUT,
            # Ours alone, so that a start is never answered with the sandbox
            # of an earlier one.
            "idempotency_key": str(uuid.uuid4()),
        }
        if self._region:
            arguments["region"] = self._region
        if self.config.env_vars:
            arguments["env"] = dict(self.config.env_vars)
        network_policy = self._network_policy()
        if network_policy:
            arguments["network_policy"] = network_policy
        resources = self._resources(v2)
        if resources is not None:
            arguments["resources"] = resources
        if self._volume_mounts.requested:
            # One mount per path, in the order they were asked for: the
            # record is keyed by path, so asking twice cannot mount twice.
            arguments["volumes"] = [
                v2.VolumeMount(volume_id=volume_id, mount_path=mount_path)
                for mount_path, volume_id in self._volume_mounts.requested.items()
            ]
        return arguments

    def _builder(self, v2: Any, *, gpu: bool) -> Any | None:
        """The image to make on the way, or `None` when one is named already."""
        image = self._image
        if image is not None and self._python_version:
            raise SandboxConfigurationError(
                "image= and python_version= are two different things to start from; pass one."
            )
        if isinstance(image, v2.ImageBuilder):
            return image
        if image is not None and not isinstance(image, str):
            raise SandboxConfigurationError(
                "image= is the name or the id of a Daytona image, or a "
                f"daytona.v2.ImageBuilder, and this is a {type(image).__name__}."
            )
        if image is None and (self._python_version or gpu):
            # Imported as it is, with no step of ours over it: an import is
            # quicker than a build, and it runs in any region.
            version = self._python_version or DEFAULT_PYTHON
            return v2.ImageBuilder.from_registry(f"python:{version}-slim-bookworm")
        return None

    @property
    def _persistent(self) -> bool:
        """Whether the disk outlives a stop, which is what being stopped needs."""
        return not self._delete_on_stop and not self.config.gpu

    def _lifetime(self) -> int:
        """How long the sandbox may live, in seconds."""
        seconds = self.config.max_lifetime
        if not seconds or seconds < 0 or seconds > MAX_LIFETIME:
            raise SandboxConfigurationError(
                f"max_lifetime={seconds!r}: Daytona ends every sandbox, after "
                f"{MAX_LIFETIME} seconds at the latest. Ask for that many or fewer."
            )
        return max(1, math.ceil(seconds))

    def _lifecycle_policy(self) -> dict[str, Any]:
        """The two timers that end this sandbox when nobody else does.

        The life of a sandbox always ends in its deletion, and that timer runs
        in any state, so one that was merely stopped is deleted too. Idleness
        deletes it as well, except where it was asked to be kept: then it is
        stopped, which is what :meth:`stop` does to it.
        """
        idle = self.config.idle_timeout or DEFAULT_IDLE_TIMEOUT
        return {
            "timeout_seconds": self._lifetime(),
            "on_timeout": "delete",
            "idle_expiry_seconds": max(MIN_IDLE_TIMEOUT, math.ceil(idle)),
            "on_idle_timeout": "stop" if self._persistent else "delete",
        }

    def _labels(self) -> dict[str, str]:
        """The metadata the sandbox carries in Daytona.

        The NAME of the sandbox goes here, which is where Daytona reads one
        from. It is not passed as ``name=``: that makes a create answer with
        the sandbox already called so, and a caller is free to repeat a name.
        """
        labels = {"created-by": CREATED_BY_LABEL}
        if self.config.name:
            labels["name"] = self.config.name
        labels.update(self._tags)
        return labels

    def _network_policy(self) -> dict[str, Any] | None:
        """What the network policy of the configuration means to Daytona."""
        policy = self.config.network_policy
        if policy == "none":
            return {"block_all": True}
        if policy == "allowlist":
            if not self.config.allowed_hosts:
                raise SandboxConfigurationError(
                    "network_policy='allowlist' needs allowed_hosts: a sandbox "
                    "allowed nothing is a sandbox with no network at all, which "
                    "is network_policy='none'."
                )
            return {"allow_domains": list(self.config.allowed_hosts)}
        return None

    def _memory_mib(self) -> int | None:
        if not self.config.memory_limit:
            return None
        return max(1, math.ceil(self.config.memory_limit / 1024**2))

    def _resources(self, v2: Any) -> Any | None:
        """The machine asked for, or nothing when the defaults will do.

        Both what is reserved and what may be reached: the configuration names
        a LIMIT, and a request alone would let the sandbox grow past it.
        """
        # Half a core is the step Daytona counts in.
        cpu = math.ceil(self.config.cpu_limit * 2) / 2 if self.config.cpu_limit else None
        memory = self._memory_mib()
        if cpu is None and memory is None:
            return None
        return v2.Resources(cpu=cpu, cpu_max=cpu, memory_mib=memory, memory_max_mib=memory)

    def stop(self) -> None:
        if self._sandbox is None:
            return
        self._discard(keep=self._persistent)
        self._jupyter_endpoint = None
        self._contexts.clear()
        self._interrupted.clear()
        self._home = None
        self._volume_mounts.stopped()
        self._started = False
        if self._info:
            self._info.status = SandboxStatus.STOPPED

    def _discard(self, *, keep: bool) -> None:
        """End the remote sandbox, if there is one, and let go of the client.

        To `keep` it is to stop it, its disk left in the project; otherwise it
        is deleted.
        """
        sandbox, self._sandbox = self._sandbox, None
        client, self._daytona = self._daytona, None
        if sandbox is not None:
            end = sandbox.stop if keep else sandbox.delete
            try:
                outside_loop(end, timeout=STOP_TIMEOUT)
            except Exception as error:
                # The request is accepted before the wait, so running out of
                # time is not a failure to stop; anything else may be, and the
                # timers of the sandbox then end it.
                v2 = import_daytona().v2
                if isinstance(error, (v2.RequestTimeoutError, v2.NotFoundError)):
                    logger.debug("Daytona is ending, or has ended, the sandbox %s", sandbox.id)
                else:
                    logger.warning(
                        "Could not end the Daytona sandbox %s, which its timeouts will: %s",
                        sandbox.id,
                        error,
                    )
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()

    def preempted_at(self) -> str | None:
        """When this spot sandbox was reclaimed, or `None` while it still runs.

        Daytona takes preemptible capacity back without warning — no signal,
        no webhook — so the only way to know is to ask, which this does
        freshly rather than from the record the sandbox was made with.

        Always `None` for a sandbox that is not on spot capacity: there is
        nothing that would reclaim it.
        """
        if self._sandbox is None:
            return None
        with contextlib.suppress(Exception):
            # A sandbox that has just gone away cannot always be asked; the
            # answer then is whatever was last known, which is honest.
            outside_loop(self._sandbox.refresh_data)
        evicted = self._sandbox.spot_evicted_at
        return str(evicted) if evicted else None

    def _failure_reason(self, error: Exception) -> str:
        """Why the execution did not happen, named as closely as it can be.

        A reclaimed spot sandbox fails the way a dropped connection does, and
        a caller reading "the connection closed" has no way to tell that it was
        outbid rather than broken. Asking costs a round trip, so it is only
        asked of a sandbox that could have been reclaimed at all.
        """
        if self._spot:
            evicted = self.preempted_at()
            if evicted:
                return (
                    f"The spot sandbox was reclaimed at {evicted}: preemptible "
                    "capacity is taken back when on-demand capacity needs it. "
                    "Run this again on a new sandbox, or ask for on-demand "
                    "capacity with spot=False."
                )
        return f"Failed to execute code on Daytona: {error}"

    def _reach(self, call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Ask something of the sandbox, and say so when there is none any more."""
        try:
            return outside_loop(call, *args, **kwargs)
        except Exception as error:
            self._raise_if_gone(error)
            raise

    def _raise_if_gone(self, error: Exception) -> None:
        """Raise `SandboxNotFoundError` when Daytona has ended this sandbox.

        Its timers end a sandbox whoever still holds it, and no retry helps
        then: a new one has to be started. What a call on it is answered could
        also be said of a context or a file, so the sandbox itself is asked
        for, and only after an answer that may mean it.
        """
        v2 = import_daytona().v2
        sandbox = self._sandbox
        if sandbox is None or not isinstance(
            error, (v2.NotFoundError, v2.GoneError, v2.SandboxNotRunningError)
        ):
            return
        if isinstance(error, (v2.SessionNotFoundError, v2.SessionEndedError, v2.FileNotFoundError)):
            return
        try:
            outside_loop(sandbox.refresh_data)
            ended = sandbox.state in ("destroying", "destroyed")
        except v2.NotFoundError:
            ended = True
        except Exception:
            logger.debug("Could not ask for the sandbox %s", sandbox.id, exc_info=True)
            return
        if not ended:
            return
        evicted = (
            f" It was spot capacity, reclaimed at {at}." if (at := sandbox.spot_evicted_at) else ""
        )
        raise SandboxNotFoundError(
            sandbox.id,
            f"Daytona has ended the sandbox {sandbox.id}: it was deleted, or reached its idle "
            f"timeout or the end of its life.{evicted} Start a new one.",
        ) from error

    def _interpreter_context(self, context: Context | None) -> Any | None:
        """The Daytona context one of ours stands for, made on first use.

        ``None``, and the default context, which is the same namespace, is the
        shared one of the sandbox. Anything else is a context Daytona keeps
        apart, so :meth:`create_context` really does isolate.
        """
        if context is None or context.id == "default":
            return None
        existing = self._contexts.get(context.id)
        if existing is None:
            existing = self._sandbox.interpreter.create_context(language="python", cwd=context.cwd)
            self._contexts[context.id] = existing
        return existing

    def _run(
        self, code: str, context: Context | None, envs: dict[str, str] | None, seconds: float
    ) -> Any:
        """Run `code` in the interpreter, and wait for its answer."""
        remote = self._interpreter_context(context)
        where: dict[str, Any] = {"language": "python"} if remote is None else {"context": remote}
        if envs:
            prepared = self._sandbox.interpreter.run(
                _ENVS_FOR_NEXT_CELL.format(values=dict(envs)), timeout=seconds, **where
            )
            if prepared.error is not None or prepared.process.reason != "exited":
                raise SandboxExecutionError(
                    "DaytonaError",
                    "the environment variables of the run could not be set: "
                    + str(prepared.error or prepared.process.reason),
                )
        return self._sandbox.interpreter.run(code, timeout=seconds, **where)

    def _process_of(self, code: str) -> Any | None:
        """The process of the execution of `code`; `None` while it runs nowhere."""
        processes = self._sandbox.process
        running = [
            process
            for process in processes.list(state="running", kind="code").items
            if process.code == code
        ]
        if not running:
            return None
        return processes.connect(max(running, key=lambda process: process.created_at).id)

    def _run_live(  # noqa: C901
        self, run: Callable[[], Any], code: str, take: Callable[[Any], None]
    ) -> Any:
        """Wait for a run, handing its output to `take` while it lasts.

        The run answers at its end, so it waits on a thread of its own while
        another follows its output, and what either has to say comes through
        one queue. The callbacks are made from here, in the caller's thread.
        What was not followed in time is in the answer, which is why nothing
        waits for the follower, and why one that fails costs nothing but the
        early look.

        A callback that raises, or a Ctrl-C here, ends the run as well: nobody
        is left to take its answer, and it would go on beside the next one.
        """
        said: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        over = threading.Event()
        followed: list[Any] = []

        def execute() -> None:
            try:
                said.put(("reply", run()))
            except BaseException as error:
                said.put(("error", error))
            finally:
                over.set()

        def follow() -> None:
            # The run may still be on its way to the interpreter, which a first
            # one waits for: looked for again, less and less often.
            process, pause = None, LIVE_AFTER
            try:
                while process is None:
                    if over.wait(pause):
                        return
                    process, pause = self._process_of(code), pause * 2
                followed.append(process)
                for event in process.stream_logs():
                    if over.is_set():
                        return
                    if event.type == "log":
                        said.put(("frame", event.frame))
            except Exception:
                logger.debug("The output of a Daytona run was not followed", exc_info=True)

        for work in (execute, follow):
            threading.Thread(
                target=contextvars.copy_context().run,
                args=(work,),
                name=f"daytona-{work.__name__}",
                daemon=True,
            ).start()
        try:
            while (answer := said.get())[0] == "frame":
                take(answer[1])
        except BaseException:
            self._end_run(code, followed, over)
            raise
        kind, value = answer
        if kind == "error":
            raise value
        return value

    def _end_run(self, code: str, followed: list[Any], over: threading.Event) -> None:
        """Interrupt the run of `code`, and wait for it to be `over`.

        That run alone, and once: its variables are kept, and so is whatever
        runs in another context. It may still be on its way to the
        interpreter, and is then interrupted when it gets there.
        """
        deadline = time.monotonic() + INTERRUPT_TIMEOUT
        sent, pause = False, 0.0
        while not over.wait(pause):
            if time.monotonic() >= deadline:
                logger.warning(
                    "A Daytona run did not end within %g seconds of its interrupt, and may "
                    "still be running in the sandbox %s",
                    INTERRUPT_TIMEOUT,
                    self.sandbox_id,
                )
                return
            pause = LIVE_AFTER
            if sent:
                continue
            try:
                process = followed[0] if followed else outside_loop(self._process_of, code)
                if process is not None:
                    outside_loop(process.kill, signal="INT")
                    sent = True
            except Exception:
                logger.debug("Could not interrupt a Daytona run yet", exc_info=True)

    @marks_execution
    def run_code(  # noqa: C901
        self,
        code: str,
        language: str = "python",
        context: Context | None = None,
        on_stdout: OutputHandler[OutputMessage] | None = None,
        on_stderr: OutputHandler[OutputMessage] | None = None,
        on_result: OutputHandler[Result] | None = None,
        on_error: OutputHandler[CodeError] | None = None,
        envs: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult:
        if not self._started or self._sandbox is None:
            raise SandboxNotStartedError()
        if language != "python":
            raise ValueError(f"DaytonaSandbox only supports Python, got: {language}")

        started_at = time.time()
        self._execution_count += 1
        stdout = _Output(on_stdout, error=False)
        stderr = _Output(on_stderr, error=True)
        # Daytona reads 0 as "no limit", and so does this package.
        seconds = max(0.0, timeout if timeout is not None else self.config.timeout)

        def run() -> Any:
            return self._run(code, context, envs, seconds)

        def take(frame: Any) -> None:
            (stderr if frame.channel == "stderr" else stdout).feed(frame.data)

        def answer(**values: Any) -> ExecutionResult:
            return ExecutionResult(
                logs=Logs(stdout=stdout.messages, stderr=stderr.messages),
                context_id=context.id if context else "default",
                started_at=started_at,
                completed_at=time.time(),
                **values,
            )

        try:
            if on_stdout or on_stderr:
                reply = self._run_live(run, code, take)
            else:
                reply = outside_loop(run)
            stdout.finish(reply.logs.stdout)
            stderr.finish(reply.logs.stderr)
        except Exception as error:
            self._raise_if_gone(error)
            self._forget_ended_context(context, error)
            return answer(execution_ok=False, execution_error=self._failure_reason(error))

        interrupted = reply.process.process_id in self._interrupted
        self._interrupted.discard(reply.process.process_id)
        failure = self._unfinished(reply, seconds, time.time() - started_at, interrupted)
        if failure is not None:
            return answer(execution_ok=False, execution_error=failure, interrupted=interrupted)

        results = [
            Result(data=dict(output.data), is_main_result=output.is_main_result)
            for output in reply.results
        ]
        if on_result:
            for result in results:
                on_result(result)

        code_error: CodeError | None = None
        if reply.error is not None:
            code_error = CodeError(
                name=reply.error.name or "Error",
                value=reply.error.value or "",
                traceback="\n".join(reply.error.traceback),
            )
            if on_error:
                on_error(code_error)

        return answer(
            results=results,
            execution_ok=True,
            code_error=code_error,
            execution_count=self._execution_count,
            interrupted=interrupted,
        )

    @staticmethod
    def _unfinished(reply: Any, seconds: float, elapsed: float, interrupted: bool) -> str | None:
        """Why a run that answered did not run to its end, or `None` when it did.

        Code that RAISED did run, and its error is the answer. Running out of
        time reads the same when the code ends on the interrupt Daytona sends
        it, a `KeyboardInterrupt`, so the clock tells the two apart. Code we
        `interrupted` before it reached the interpreter ends on the signal
        itself, which is what was asked for.
        """
        ended = reply.process
        cut_short = reply.error is not None and reply.error.name == "KeyboardInterrupt"
        if ended.reason == "timed_out" or (cut_short and 0 < seconds <= elapsed):
            return f"Execution timed out after {seconds:g} seconds"
        if ended.reason == "exited" or reply.error is not None:
            return None
        if interrupted and ended.reason == "signaled" and ended.signal == "INT":
            return None
        detail = f" by {ended.signal}" if ended.signal else ""
        return (
            f"The Daytona interpreter did not finish the execution: it was {ended.reason}{detail}"
        )

    def _forget_ended_context(self, context: Context | None, error: Exception) -> None:
        """Drop a context Daytona has ended, so that the next run makes another.

        The run that met it still fails: its variables are gone, and only the
        caller knows what they were.
        """
        v2 = import_daytona().v2
        if context is not None and isinstance(
            error, (v2.SessionEndedError, v2.SessionNotFoundError)
        ):
            self._contexts.pop(context.id, None)

    def _do_interrupt(self) -> bool:
        """Interrupt what the interpreter is running, which keeps its variables."""
        sandbox = self._sandbox
        if sandbox is None:
            return False
        delivered = False
        try:
            running = outside_loop(sandbox.process.list, state="running", kind="code").items
        except Exception:
            logger.warning("Could not interrupt the Daytona sandbox", exc_info=True)
            return False
        for process in running:
            # Said before it is sent: the run may be over, and read this,
            # before Daytona has answered the signal.
            self._interrupted.add(process.id)
            try:
                outside_loop(sandbox.process.connect(process.id).kill, signal="INT")
                delivered = True
            except Exception:
                self._interrupted.discard(process.id)
                logger.warning("Could not interrupt a Daytona run", exc_info=True)
        return delivered

    def _get_internal_variable(self, name: str, context: Context | None = None) -> Any:
        """The value of a variable, carried back as JSON.

        A Daytona sandbox is a machine of its own: what comes back is what can
        be encoded, and anything that cannot arrives as its repr rather than
        raising, a partial answer being more use than none for the reading
        this serves, which is `commands.run` and the filesystem.
        """
        if not self._started or self._sandbox is None:
            raise SandboxNotStartedError()
        # One expression, through `__import__`: nothing is bound in the
        # namespace the caller goes on working in.
        execution = self.run_code(
            '__import__("builtins").print('
            f'__import__("json").dumps({name}, default=__import__("builtins").repr))',
            context=context,
        )
        if not execution.execution_ok:
            raise SandboxExecutionError(
                "DaytonaError", execution.execution_error or "Sandbox execution failed"
            )
        if execution.code_error is not None or not execution.logs.stdout:
            raise VariableNotFoundError(name)
        return json.loads(execution.logs.stdout[-1].line)

    def _set_internal_variable(self, name: str, value: Any, context: Context | None = None) -> None:
        if not self._started or self._sandbox is None:
            raise SandboxNotStartedError()
        try:
            payload = json.dumps(value)
        except TypeError as error:
            raise SandboxConfigurationError(
                f"A Daytona sandbox runs elsewhere, so {name!r} has to cross as "
                "JSON and this value cannot be encoded. Build it inside the "
                "sandbox with run_code instead."
            ) from error
        execution = self.run_code(
            f'{name} = __import__("json").loads({payload!r})', context=context
        )
        if not execution.execution_ok:
            raise SandboxExecutionError(
                "DaytonaError", execution.execution_error or "Sandbox execution failed"
            )
        if execution.code_error is not None:
            raise SandboxExecutionError(execution.code_error.name, execution.code_error.value)

    def _absolute(self, path: str) -> str:
        """`path` from the working directory of the sandbox, asked for once.

        Daytona's filesystem takes absolute paths only. An absolute one, which
        is what most callers give, asks nothing.
        """
        if posixpath.isabs(path):
            return path
        if self._home is None:
            answer = self._reach(self._sandbox.process.run, "pwd")
            if answer.exit_code != 0:
                raise SandboxExecutionError(
                    "DaytonaError",
                    f"The working directory of the sandbox could not be read: {answer.stderr}",
                )
            self._home = answer.stdout.strip()
        return posixpath.normpath(posixpath.join(self._home, path))

    def _write_file(self, path: str, content: bytes) -> None:
        """Straight to the filesystem of the sandbox, not through the code.

        The base class writes a file by running a snippet that base64-decodes
        it, which is the only way when all a variant has is an interpreter.
        Daytona has a filesystem API, so a large file does not have to become
        a large program.
        """
        if not self._started or self._sandbox is None:
            raise SandboxNotStartedError()
        self._reach(self._sandbox.fs.write_bytes, self._absolute(path), content)

    def _read_file(self, path: str) -> bytes:
        if not self._started or self._sandbox is None:
            raise SandboxNotStartedError()
        try:
            # 0 lifts the SDK's own ceiling on an answer: a file is as large as it is.
            return self._reach(
                self._sandbox.fs.read_bytes, self._absolute(path), max_response_bytes=0
            )
        except import_daytona().v2.FileNotFoundError as error:
            raise FileNotFoundError(f"Could not read file: {path}") from error
