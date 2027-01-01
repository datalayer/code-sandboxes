# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""The Daytona variant's Environment builder.

Daytona's artifact is an **image** of the owner's project, named for people
and launched by its id.

- **An image holds files, not a machine.** CPU, memory and a GPU are asked for
  when a sandbox is created, so one artifact serves every size class of its
  version, and whoever launches it says which machine it runs on.
- **An image built from a Dockerfile boots in the region it was built in**, so
  `compatibility.regions` is load-bearing: the build runs in the region
  declared, and a launch names the same one.

A moving tag (`latest`, `lts`, `stable`) is refused as the base's channel: an
artifact is meant to be the same one tomorrow.

**The base is pulled with a credential registered for the build.** A Daytona
project holds one credential per registry host, which never returns its
password once written. The base-reader session's login token is set for the
base's host before the build and deleted after it, whether the build
succeeded or not, so no standing credential is left in an account Datalayer
does not control. Two builds at once share the host: the credential goes with
the last of them. One the owner wrote for that host is never touched: a build
that would have to replace it is refused, and one written during a build is
left in place. What a build writes is known by its description, so that the
credential of a build that died is replaced by the next.

**Steps run as root and the image ends as the contract's user.** Daytona
honours the base's `USER 1000:100`, `HOME` and `WORKDIR`, so `USER root`
brackets the steps that need it and no account is made up.

**Neither the doctor nor the wheelhouse is copied in.** The Datalayer base
bakes both, so the lock is the only file a build adds.

**The entrypoint is set explicitly.** The base has none of its own, and
`tini -- sleep infinity` is a long-running PID 1 that reaps its children and
forwards `SIGTERM`, as the contract asks.

**The doctor is not run at build time.** A build step runs inside the
builder's own process tree, whose PID 1 is not the one the finished image
starts, so the contract's `init` row cannot be answered there. The smoke test
answers it, from a launched sandbox.

@module code_sandboxes.environments.adapters.daytona
"""

from __future__ import annotations

import contextlib
import functools
import json
import shlex
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

from ...exceptions import SandboxConfigurationError
from ...sandboxes.daytona.client import connect, import_daytona, outside_loop
from ..accounts import provider_account
from ..builders import (
    ArtifactMetadata,
    ArtifactReference,
    BuildRequest,
    CapabilityFinding,
    ValidationResult,
)
from ..contract import SANDBOX_CONTRACT_V1, pin_dockerfile_base
from ..errors import (
    ARTIFACT_MISSING,
    BUILD_FAILED,
    CAPABILITY_UNSUPPORTED,
    PROVIDER_ERROR,
    EnvironmentsError,
)
from ..files import files_step
from ..resolve import WHEELHOUSE_IMAGE_PATH, apt_pins_in
from ..resolve_conda import (
    conda_lock_pip_requirements,
    is_conda_lock,
    micromamba_bootstrap_command,
    micromamba_install_command,
)
from ..spec import Environment, EnvironmentSpec
from .managed import ManagedBuilder

__all__ = ["DAYTONA_GPUS", "Builder", "daytona_gpu"]

#: Tags refused for the base of an image: each moves.
MOVING_TAGS = ("latest", "lts", "stable")

#: How long a smoke test's sandbox may live.
_SMOKE_TEST_SECONDS = 3600

_LOCK_PATH = "/opt/datalayer/lock.txt"
_CONTENT_DIR = "/home/datalayer"

#: A long-running PID 1, for the contract's "Entrypoint" and "Signals" rows:
#: the Datalayer base bakes none of its own.
_CONTRACT_ENTRYPOINT = ("tini", "--", "sleep", "infinity")

#: The GPUs Daytona offers that run an image built here, as its SDK's `GpuType`
#: names them. Spelled out rather than read from the SDK, because `validate`
#: runs where the SDK may not be installed; a test holds the two together. The
#: GB10 is the one left out: it runs images imported as they are, and not one a
#: build made.
DAYTONA_GPUS: tuple[str, ...] = ("H100", "RTX-PRO-6000", "T4")

#: How many builds of this process pull through the credential of a registry
#: host, per account and host: the last one out deletes it.
_PULLS: Counter[tuple[str, str]] = Counter()
_PULLS_LOCK = threading.Lock()

_Answer = TypeVar("_Answer")

#: What a pull credential of a build is described as, which tells it from one
#: the owner wrote.
_PULL_DESCRIPTION = "datalayer-environment-build"

#: What Daytona calls Docker Hub, whichever of its names it is given.
_DOCKER_HUB = "index.docker.io"
_DOCKER_HUB_ALIASES = ("docker.io", "registry-1.docker.io")


def daytona_gpu(accelerator_type: str) -> str | None:
    """Daytona's name for an accelerator type, or `None` when Daytona has no such GPU.

    `h100`, `H100` and `rtx_pro_6000` name what Daytona calls `H100` and
    `RTX-PRO-6000`; an `A100-80GB` is Modal's vocabulary, not Daytona's.
    """
    name = accelerator_type.strip().upper().replace("_", "-")
    return name if name in DAYTONA_GPUS else None


def _registry_host(host: str) -> str:
    """A registry host, as Daytona lists it."""
    name = host.strip().lower()
    return _DOCKER_HUB if name in _DOCKER_HUB_ALIASES else name


def _pull_credential(client: Any, host: str) -> Any | None:
    """What a project holds for a registry host, without its password; `None` for nothing.

    Listed, because Daytona does not serve the reading of one.
    """
    wanted = _registry_host(host)
    return next(
        (entry for entry in client.registries.iter() if _registry_host(entry.host) == wanted),
        None,
    )


def _image_name(request: BuildRequest) -> str:
    """The name a build gives its image, unique to the build (its uid is in it)."""
    return f"dl-{request.environment.metadata.name}-v{request.version}-{request.build_uid}"


def _pip_lock_command(*, authored: bool) -> str:
    """Install the pip lock: `sync` to it, or `install` it over an authored Dockerfile.

    `sync` would remove what the Dockerfile installed and the lock does not
    name (`DOCKERFILE_COVERAGE`).
    """
    verb, target = ("install", "-r ") if authored else ("sync", "")
    return (
        f"uv pip {verb} --system --require-hashes "
        f"--find-links {WHEELHOUSE_IMAGE_PATH} {target}{_LOCK_PATH}"
    )


def _one_line(command: str) -> str:
    """`command` as one line of a Dockerfile, which is all a build step may be.

    A script of several lines goes in exec form, whose JSON carries the line
    breaks; any other command is passed through as it is.
    """
    if any(char < " " for char in command.strip()):
        return json.dumps(["/bin/sh", "-c", command])
    return command


def _daytona_sdk() -> Any:
    try:
        return import_daytona()
    except SandboxConfigurationError as error:
        raise EnvironmentsError(
            PROVIDER_ERROR,
            "No `daytona` 2.x SDK to build an image with: install `code-sandboxes[daytona]`",
            detail={"missing": "daytona"},
        ) from error


def _uses_client(operation: Callable[..., _Answer]) -> Callable[..., _Answer]:
    """Keep the builder's client open for this operation, whoever closes it meanwhile."""

    @functools.wraps(operation)
    def held(self: Builder, *args: Any, **kwargs: Any) -> _Answer:
        with self._client_lock:
            self._client_users += 1
        try:
            return operation(self, *args, **kwargs)
        finally:
            with self._client_lock:
                self._client_users -= 1
            if self._closed:
                self._close_unused_client()

    return held


class Builder(ManagedBuilder):
    """Daytona: the capability half, and the build."""

    variant = "daytona"
    item = "E2-04"
    title = "Daytona"
    #: A `packages` list, or a dependency file: a conda `environment.yml`
    #: installed with `micromamba`, and a `requirements.txt` or a
    #: `pyproject.toml` with its lock, both of which resolve to the
    #: very pip lock a `packages` list does — `build` tells a conda lock from
    #: a pip one and nothing finer, so nothing here is format-specific.
    build_sources = ("packages", "dependencyFile", "dockerfile")
    #: None beyond the contract's own: the Dockerfile's text is handed on as it
    #: is and built by a real Docker builder, so the grammar is Docker's.
    forbidden_instructions = ()
    dependency_formats = ("requirements", "pyproject", "conda")
    #: Daytona runs GPUs, on its own hardware and the owner's account, asked for
    #: when the image is launched.
    gpu = True
    #: A build takes a registry login for the private base and no secret of a
    #: step's own, so `buildSecrets` is refused.
    supports_build_secrets = False
    #: The regions the owner's project may build in. Not read from the project:
    #: refusing a region nobody has listed would refuse every region.
    regions = ()
    #: Waiting for a builder included.
    max_build_seconds = 30 * 60

    def __init__(
        self,
        *,
        log: Callable[[str], None] | None = None,
        credential: Any = None,
        daytona_sdk: Any = None,
        connect_with: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(log=log, credential=credential)
        self._daytona_sdk = daytona_sdk or _daytona_sdk
        self._connect = connect_with or connect
        self._client_instance: Any = None
        self._client_lock = threading.Lock()
        #: The operations under way, which share the client.
        self._client_users = 0
        self._closed = False
        #: The builds `cancel` was asked to stop: one whose image is only
        #: finished after the cancel deletes it itself.
        self._cancelled: set[str] = set()

    def _provider_secrets(self) -> dict[str, str]:
        """The owner's Daytona secrets the build credential carries.

        `BuildCredential.provider_secrets`, the same way the E2B builder
        reads it — an owner's own `DAYTONA_API_KEY`, never logged, held for
        this build alone.
        """
        secrets = getattr(self._credential, "provider_secrets", None)
        return dict(secrets) if secrets else {}

    def _credentials(self) -> dict[str, str]:
        """The owner's credentials, as the client and the sandbox take them.

        An owner authenticates with `DAYTONA_API_KEY` or with the
        `DAYTONA_JWT_TOKEN`/`DAYTONA_PROJECT_ID` pair. With neither on the
        build credential the environment answers, which is right for a worker
        of one owner and for a test.
        """
        secrets = self._provider_secrets()
        if secrets.get("DAYTONA_API_KEY"):
            return {"api_key": secrets["DAYTONA_API_KEY"]}
        if secrets.get("DAYTONA_JWT_TOKEN"):
            if not secrets.get("DAYTONA_PROJECT_ID"):
                # Never completed from the worker's own environment, which
                # names a project of somebody else's.
                raise EnvironmentsError(
                    PROVIDER_ERROR,
                    "A Daytona JWT acts in a project: DAYTONA_PROJECT_ID is missing from "
                    "the owner's Daytona secrets",
                    detail={"variant": self.variant, "missing": "DAYTONA_PROJECT_ID"},
                )
            return {
                "jwt_token": secrets["DAYTONA_JWT_TOKEN"],
                "project_id": secrets["DAYTONA_PROJECT_ID"],
            }
        return {}

    def _client(self) -> Any:
        """The owner's own Daytona client, built once and reused."""
        with self._client_lock:
            if self._client_instance is None:
                try:
                    self._client_instance = self._connect(**self._credentials())
                except SandboxConfigurationError as error:
                    raise EnvironmentsError(
                        PROVIDER_ERROR, str(error), detail={"variant": self.variant}
                    ) from error
            return self._client_instance.v2

    def close(self) -> None:
        """Close the Daytona client this builder opened, if it opened one.

        From any thread, and at any time: an operation still under way, such
        as a cancelled build that is taking its credential back, keeps the
        client until it is over. One begun later opens a client of its own and
        closes it behind itself.
        """
        self._closed = True
        self._close_unused_client()

    def _close_unused_client(self) -> None:
        with self._client_lock:
            if self._client_users:
                return
            client, self._client_instance = self._client_instance, None
        if client is not None:
            try:
                outside_loop(client.close)
            except Exception as error:
                self._log(f"The Daytona client could not be closed: {error}")

    def _own_findings(
        self, environment: Environment, lock_text: str | None
    ) -> list[CapabilityFinding]:
        findings: list[CapabilityFinding] = []
        tag = environment.spec.base.channel.strip().lower()
        if tag in MOVING_TAGS:
            findings.append(
                CapabilityFinding(
                    code="DL_ENV_CAPABILITY_UNSUPPORTED",
                    message=(
                        f"`{tag}` cannot be the base of a Daytona image, "
                        "because it moves: name a dated channel"
                    ),
                    field="spec.base.channel",
                )
            )
        # A built image boots in the region it was built in, so two regions are
        # two artifacts. Said here so a spec asking for several knows it is
        # asking for several builds, not one.
        if len(environment.spec.compatibility.regions) > 1:
            findings.append(
                CapabilityFinding(
                    code="DL_ENV_CAPABILITY_UNSUPPORTED",
                    message=(
                        "A Daytona image boots in the region it was built in, so "
                        f"{len(environment.spec.compatibility.regions)} regions are "
                        f"{len(environment.spec.compatibility.regions)} artifacts of this version, "
                        "each built and stored separately"
                    ),
                    field="spec.compatibility.regions",
                )
            )
        findings.extend(self._accelerator_findings(environment.spec))
        # `spec.buildSecrets` needs no check of its own: `supports_build_secrets`
        # makes `ManagedBuilder` refuse it before this is reached.
        return findings

    # -- Building -------------------------------------------------------------

    @_uses_client
    def build(self, request: BuildRequest) -> ArtifactReference:
        """Build an image from the resolved lock, and keep its id.

        The base is pulled with a credential registered for the build (see
        the module docstring).
        """
        spec = request.environment.spec
        sdk = self._daytona_sdk()
        client = self._client()
        name = _image_name(request)
        # The region is Daytona's, which the owner names in
        # `compatibility.regions`. `request.region` is Datalayer's and means
        # nothing to Daytona. With none named the project's own default decides.
        # `validate` refuses more than one, so the first is the only one.
        declared = list(spec.compatibility.regions)
        where = {"builder_sandbox": {"region": declared[0]}} if declared else {}

        logged: list[str] = []

        def on_logs(text: str) -> None:
            for line in text.splitlines():
                logged.append(line)
                self._log(line)

        def failed(reason: Any) -> EnvironmentsError:
            return EnvironmentsError(
                BUILD_FAILED,
                f"The Daytona build failed: {reason}",
                detail={"variant": self.variant, "name": name, "log": logged[-20:]},
            )

        held = self._register_base_pull(client)
        try:
            with tempfile.TemporaryDirectory(prefix="dl-daytona-build-") as scratch:
                lock_file = Path(scratch) / "lock.txt"
                lock_file.write_text(request.lock_text, encoding="utf-8")
                try:
                    submitted = outside_loop(
                        client.images.build,
                        self._image(sdk.v2, request, lock_file),
                        name=name,
                        **where,
                    )
                except Exception as error:
                    raise failed(error) from error
            try:
                image = self._finished(client, submitted.id, on_logs)
            except Exception as error:
                # Daytona keeps an image whose build failed, or was given up
                # on, under the build's own name. Nothing records it, so it goes.
                self._discard(client, submitted.id)
                raise failed(error) from error
            if image.status != "ready":
                self._discard(client, image.id)
                raise failed(image.error or f"the image is {image.status}")
        finally:
            # No standing credential is left in an account Datalayer does
            # not control, whether the build above succeeded or not.
            self._unregister_base_pull(client, held)

        if request.build_uid in self._cancelled:
            # Finished after the build was cancelled: nothing will record it,
            # so it goes now rather than wait in the account for nobody.
            self._log(f"The build was cancelled: deleting the image {image.id} it made")
            with contextlib.suppress(EnvironmentsError):
                self._delete_by_id(client, image.id)
            raise EnvironmentsError(
                BUILD_FAILED,
                "The build was cancelled, and the image it made was deleted",
                detail={"variant": self.variant, "name": name},
            )
        return ArtifactReference(
            variant=self.variant,
            immutable_reference=image.id,
            provider_artifact_id=image.id,
            region=request.region,
            size_class=request.size_class,
            # The name kept for people and dashboards; never launched from:
            # an image id cannot move, and a name can be given again once its
            # image is deleted.
            mutable_alias=image.name or name,
            provider_account=provider_account(self.variant, self._provider_secrets()) or None,
            contract_version=spec.contract or SANDBOX_CONTRACT_V1.version,
        )

    def _finished(self, client: Any, image_id: str, on_logs: Callable[[str], None]) -> Any:
        """The image once its build is over, with its log followed meanwhile."""
        deadline = time.monotonic() + self.max_build_seconds
        try:
            outside_loop(
                client.images.follow_build_logs,
                image_id,
                on_logs=on_logs,
                timeout=self.max_build_seconds,
            )
        except Exception as error:
            # The log is for reading; the image itself says how the build went.
            self._log(f"The Daytona build log stopped: {error}")
        return outside_loop(
            client.images.get,
            image_id,
            wait="ready",
            timeout=max(1.0, deadline - time.monotonic()),
        )

    def _image(self, v2: Any, request: BuildRequest, lock_file: Path) -> Any:
        """The image, described: the base, the lock installed on it, the spec's own steps."""
        spec = request.environment.spec
        authored = spec.build.dockerfile if spec.build.source == "dockerfile" else None
        if authored is None:
            image = v2.ImageBuilder.from_registry(request.resolved_base)
        else:
            # The author's own Dockerfile, its base pinned to the digest the
            # resolver chose, which is also what the build's credential lets
            # Daytona pull. The contract's steps are chained after it.
            image = v2.ImageBuilder.from_dockerfile(
                pin_dockerfile_base(authored.content, request.resolved_base)
            )
        # `env` before anything installs: a package that compiles against a
        # library found through a variable behaves differently without it.
        if spec.env:
            image = image.env(dict(spec.env))
        # Packages install as root: a user install lands under the content
        # directory's own home, which the runtime mounts over.
        image = image.user("root")
        apt = apt_pins_in(request.lock_text)
        if apt:
            pinned = " ".join(f"{pkg}={apt[pkg]}" for pkg in sorted(apt))
            image = image.run_commands(
                "apt-get update -qq && apt-get install -y --no-install-recommends "
                f"{pinned} && rm -rf /var/lib/apt/lists/*"
            )
        image = image.add_local_file(str(lock_file), _LOCK_PATH)
        if is_conda_lock(request.lock_text):
            # `micromamba install --file` reads the `@EXPLICIT` lock without
            # solving again, and the pip layer over it (the user's pip
            # requirements and the protected pins) comes from the lock's own
            # `# datalayer-pip:` header. The base bakes uv and not micromamba.
            image = image.run_commands(
                micromamba_bootstrap_command(), micromamba_install_command(_LOCK_PATH)
            )
            pip_requirements = conda_lock_pip_requirements(request.lock_text)
            if pip_requirements:
                requirements = " ".join(shlex.quote(req) for req in pip_requirements)
                image = image.run_commands(
                    "pip install --no-cache-dir "
                    f"--find-links {WHEELHOUSE_IMAGE_PATH} {requirements}"
                )
        else:
            image = image.run_commands(_pip_lock_command(authored=authored is not None))
        image = image.user("1000:100").workdir(_CONTENT_DIR)
        for command in files_step(request.environment, variant=self.variant):
            image = image.run_commands(_one_line(command))
        for command in spec.commands.post_install:
            image = image.run_commands(_one_line(command))
        return image.workdir(_CONTENT_DIR).entrypoint(*_CONTRACT_ENTRYPOINT)

    @staticmethod
    def _accelerator_findings(spec: EnvironmentSpec) -> list[CapabilityFinding]:
        """A GPU Daytona does not offer, refused before any build."""
        accelerator = spec.resources.accelerator
        if accelerator == "none" or daytona_gpu(accelerator.type):
            return []
        return [
            CapabilityFinding(
                code="DL_ENV_CAPABILITY_UNSUPPORTED",
                message=(
                    f"Daytona has no GPU called `{accelerator.type}`; it offers "
                    + ", ".join(DAYTONA_GPUS)
                ),
                field="spec.resources.accelerator.type",
            )
        ]

    def _register_base_pull(self, client: Any) -> tuple[str, str] | None:
        """Give the project the credential this build pulls its base with.

        Answers with the account and the host it was given for, or `None` when
        the build credential carries no registry login: the base is then
        whatever the project can already reach.

        A credential the owner wrote for that host stops the build: replacing
        it would lose it, since its password cannot be read back.
        """
        host = str(getattr(self._credential, "registry", "") or "")
        username = str(getattr(self._credential, "username", "") or "")
        password = str(getattr(self._credential, "password", "") or "")
        if not (host and username and password):
            return None
        held = (provider_account(self.variant, self._provider_secrets()) or "", host)
        # Written and deleted under the lock, so that a build beginning as
        # another ends does not have its credential deleted by it.
        with _PULLS_LOCK:
            try:
                existing = outside_loop(_pull_credential, client, host)
            except Exception as error:
                raise self._provider_error("list its registry credentials", error) from error
            if existing is not None and existing.description != _PULL_DESCRIPTION:
                raise EnvironmentsError(
                    BUILD_FAILED,
                    f"Your Daytona project already has a credential for {host}, and keeps one "
                    "per registry. This build needs its own there and will not replace yours, "
                    "whose password could not be restored. Remove it from the project, or "
                    "build in another Daytona project.",
                    detail={"variant": self.variant, "registry": host},
                )
            try:
                outside_loop(
                    client.registries.set,
                    host,
                    username=username,
                    kind="basic",
                    password=password,
                    description=_PULL_DESCRIPTION,
                )
            except Exception as error:
                raise EnvironmentsError(
                    PROVIDER_ERROR,
                    f"Daytona could not be given a pull credential for the base: {error}",
                    detail={"variant": self.variant},
                ) from error
            _PULLS[held] += 1
        return held

    def _unregister_base_pull(self, client: Any, held: tuple[str, str] | None) -> None:
        """Take the credential back, unless another build still pulls with it."""
        if held is None:
            return
        host = held[1]

        with _PULLS_LOCK:
            _PULLS[held] -= 1
            if _PULLS[held] > 0:
                return
            del _PULLS[held]
            try:
                existing = outside_loop(_pull_credential, client, host)
                # One described otherwise was written over ours by the owner,
                # and is theirs.
                if existing is not None and existing.description == _PULL_DESCRIPTION:
                    outside_loop(client.registries.delete, host)
            except Exception as error:
                # Best-effort: the build's own result matters more than this
                # cleanup, and a credential left behind is the owner's to
                # remove by hand. Logged, never raised over a build result.
                self._log(f"Could not delete the Daytona credential for {host}: {error}")

    # -- Reading the registry ---------------------------------------------------

    @_uses_client
    def inspect(self, artifact: ArtifactReference) -> ArtifactMetadata:
        sdk = self._daytona_sdk()
        client = self._client()
        try:
            image = outside_loop(client.images.get, artifact.provider_artifact_id)
        except sdk.v2.NotFoundError as error:
            raise EnvironmentsError(
                ARTIFACT_MISSING,
                f"`{artifact.immutable_reference}` is not a Daytona image",
                detail={"variant": self.variant, "reference": artifact.immutable_reference},
            ) from error
        except Exception as error:
            raise self._provider_error("read the image", error) from error
        return ArtifactMetadata(
            reference=artifact,
            size_bytes=image.bytes,
            created_at=image.created_at.isoformat(),
            provider_state=image.status,
            labels={"name": image.name or ""},
        )

    @_uses_client
    def exists(self, artifact: ArtifactReference) -> bool:
        sdk = self._daytona_sdk()
        client = self._client()
        try:
            outside_loop(client.images.get, artifact.provider_artifact_id)
        except sdk.v2.NotFoundError:
            return False
        except Exception as error:
            raise self._provider_error("ask whether the image exists", error) from error
        return True

    @_uses_client
    def delete(self, artifact: ArtifactReference) -> None:
        """Remove the image, by id; one already gone is removed.

        Deleting what is gone is a success because the collector deletes
        first and marks second: a sweep that died between the two deletes
        again tomorrow, and must not be refused for having worked.

        **By id, never by name.** Daytona takes either, and a name can be given
        again once its image is deleted: deleting by name could remove a later
        build's image that inherited it.
        """
        self._delete_by_id(
            self._client(), artifact.provider_artifact_id or artifact.immutable_reference
        )

    def _delete_by_id(self, client: Any, image: str) -> None:
        try:
            outside_loop(client.images.delete, image)
        except self._daytona_sdk().v2.NotFoundError:
            self._log(f"The Daytona image {image} was already gone")
            return
        except Exception as error:
            raise self._provider_error("delete the image", error) from error
        self._log(f"Deleted the Daytona image {image}")

    @_uses_client
    def cancel(self, request: BuildRequest) -> None:
        """Stop a build: delete the image it is making, now or once it is made.

        The build step calls this when the build is cancelled, and then lets
        the build's own thread finish unheard, so an image Daytona goes on
        building is recorded by nobody. It is found by the name this build
        gave it, which is unique to the build (the build uid is in it), and
        deleted by its id. One not made yet is deleted by `build` itself, the
        moment Daytona hands it back.
        """
        self._cancelled.add(request.build_uid)
        client = self._client()
        try:
            image = outside_loop(client.images.get, _image_name(request))
        except Exception:
            return
        self._discard(client, image.id)

    def _discard(self, client: Any, image_id: str) -> None:
        """Delete an image this build made and nothing records.

        Never a second reason to fail: what could not be deleted is said in
        the log.
        """
        self._log(f"Deleting the image {image_id} this build made, which nothing records")
        try:
            self._delete_by_id(client, image_id)
        except EnvironmentsError as error:
            self._log(f"The image {image_id} could not be deleted: {error.message}")

    def smoke_test(
        self,
        artifact: ArtifactReference,
        *,
        environment: Any = None,
        lock_text: str | None = None,
        secret_values: Sequence[str] = (),
    ) -> ValidationResult:
        """Launch the image and run the contract's core tier in it.

        **Launched by id, never by name**: a name can be given again, so only
        the id says which artifact actually ran.

        **Restarted by stopping and starting the sandbox**, not the kernel:
        the question check 8 asks is about what survives a real restart.

        The sandbox is deleted whether the tier passed or not: one left
        running would bill the owner for a check.
        """
        if environment is None:
            raise EnvironmentsError(
                CAPABILITY_UNSUPPORTED,
                "A Daytona smoke test needs the version's spec: the core tier "
                "asks for the Python version it declared and the packages its "
                "lock pinned, and an artifact carries neither",
                detail={"variant": self.variant},
            )
        from ..conformance import expected_packages, run_accelerator_check, run_core_tier

        image = artifact.provider_artifact_id or artifact.immutable_reference
        sandbox = self._smoke_test_sandbox(image, environment.spec)
        self._log(f"Launching {image} to smoke-test it")
        try:
            sandbox.start()
            result = run_core_tier(
                sandbox,
                python_version=environment.spec.language.version,
                expected_packages=expected_packages(environment, lock_text or ""),
                secret_values=tuple(secret_values),
                restart=lambda: self._restart(sandbox),
            )
            accelerator = environment.spec.resources.accelerator
            if accelerator != "none":
                # A GPU version is only the version its spec describes when
                # its GPUs are visible and its CUDA is the spec's (check
                # 11): the core tier alone passes on a machine with none.
                result.checks.append(
                    run_accelerator_check(sandbox, cuda=accelerator.cuda, count=accelerator.count)
                )
            return result
        except EnvironmentsError:
            raise
        except Exception as error:
            raise self._provider_error("smoke-test the image", error) from error
        finally:
            try:
                sandbox.stop()
            except Exception as error:
                self._log(f"The smoke-test sandbox could not be stopped: {error}")

    def _smoke_test_sandbox(self, image: str, spec: EnvironmentSpec) -> Any:
        """A sandbox of this build's own image, on the machine its spec asks for.

        Its CPUs and its memory are its hints', or else its size class's: what
        passes on Daytona's default machine may not fit on the one it runs on.

        Deleted when it stops, and ended by Daytona itself within
        `_SMOKE_TEST_SECONDS` should this process not live to do it.
        """
        from ...models import SandboxConfig
        from ...sandboxes.daytona import DaytonaSandbox

        accelerator = spec.resources.accelerator
        cpu, memory_gi = spec.resources.machine()
        wants_gpu = accelerator != "none"
        regions = list(spec.compatibility.regions)
        return DaytonaSandbox(
            config=SandboxConfig(
                max_lifetime=_SMOKE_TEST_SECONDS,
                cpu_limit=cpu,
                memory_limit=round(memory_gi * 1024**3) if memory_gi else None,
                gpu=daytona_gpu(accelerator.type) if wants_gpu else None,
            ),
            gpu_count=accelerator.count if wants_gpu else 1,
            image=image,
            region=regions[0] if regions else None,
            delete_on_stop=True,
            **self._credentials(),
        )

    @staticmethod
    def _restart(sandbox: Any) -> None:
        """Check 8's restart, as Daytona can do it: the whole sandbox, not its kernel."""
        sandbox.stop()
        sandbox.start()

    def _provider_error(self, what: str, error: BaseException) -> EnvironmentsError:
        return EnvironmentsError(
            PROVIDER_ERROR,
            f"Daytona could not {what}: {error}",
            detail={"variant": self.variant},
        )
