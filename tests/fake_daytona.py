# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""A Daytona v2 project, in memory, that refuses what the real SDK would.

Every call is bound to the signature of the method it stands in for, read from
the installed SDK, and every answer is an instance of the SDK's own type. So a
call the SDK would not take raises `TypeError` here too, and code that reads a
field the SDK does not have raises `AttributeError`.

The interpreter really runs the code, in an IPython shell per context, which is
what Daytona's does: what a cell displays, what it raises and what it leaves
in its namespace are IPython's answers and not ours.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import io
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import daytona
from daytona import v2
from daytona.v2._sync import daytona as sync_client
from daytona.v2._sync import filesystem, interpreter, ports, process, sandbox, services
from daytona.v2.types import (
    Image,
    ImageRef,
    InterpreterError,
    InterpreterLogs,
    InterpreterOutput,
    InterpreterProcess,
    InterpreterResult,
    ListResult,
    LogFrame,
    ProcessInfo,
    ProcessResult,
    SignedPreviewLink,
    StreamLogFrameEvent,
)
from IPython.core.displayhook import DisplayHook
from IPython.core.displaypub import CapturingDisplayPublisher
from IPython.core.interactiveshell import InteractiveShell
from traitlets.config import Config

NOW = datetime(2027, 1, 1, tzinfo=timezone.utc)


def build(kind: type, /, **values: Any) -> Any:
    """An instance of one of the SDK's types, whatever it requires and we do not say."""
    given = dict(values)
    for name, parameter in inspect.signature(kind).parameters.items():
        if name not in given and parameter.default is inspect.Parameter.empty:
            given[name] = None
    return kind(**given)


@dataclass
class Call:
    """One call, as it was made."""

    name: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


#: What the fakes offer the tests, and the SDK does not.
OURS = frozenset({"calls", "created", "made", "namespace", "runs"})


def like(real: type):
    """Hold each method of a fake to the signature of the SDK's own."""

    def hold(fake: type) -> type:
        for name, method in list(vars(fake).items()):
            if name.startswith("_") or name in OURS or not inspect.isfunction(method):
                continue
            signature = inspect.signature(getattr(real, name))

            def held(
                self, *args, _name=name, _method=method, _signature=signature, **kwargs
            ) -> Any:
                _signature.bind(self, *args, **kwargs)
                self._calls.append(Call(_name, args, kwargs))
                return _method(self, *args, **kwargs)

            setattr(fake, name, functools.wraps(method)(held))
        fake._real = real
        return fake

    return hold


class _ResultHook(DisplayHook):
    """Keeps the value of a cell instead of printing `Out[1]:`."""

    def __call__(self, result=None):
        if result is not None:
            data, _ = self.shell.display_formatter.format(result)
            self.shell.cell_outputs.append((data, True))


class _Shell(InteractiveShell):
    """An IPython shell that answers with what a kernel would send."""

    def __init__(self) -> None:
        self.cell_outputs: list[tuple[dict, bool]] = []
        self.raised: InterpreterError | None = None
        config = Config()
        config.HistoryManager.enabled = False
        super().__init__(
            config=config,
            displayhook_class=_ResultHook,
            display_pub_class=CapturingDisplayPublisher,
            colors="nocolor",
        )

    def init_virtualenv(self):
        """Nothing: it warns where IPython is not the virtualenv's own."""

    def _showtraceback(self, etype, evalue, stb):
        self.raised = InterpreterError(name=etype.__name__, value=str(evalue), traceback=tuple(stb))


@like(interpreter.InterpreterService)
class FakeInterpreter:
    def __init__(self, owner: FakeSandbox) -> None:
        self._calls: list[Call] = []
        self._owner = owner
        self.shells: dict[str | None, _Shell] = {}
        self.made = 0
        #: What the next run answers with instead of running, when it is set:
        #: an exception to raise, or a result to return.
        self.next: Any = None

    @property
    def runs(self) -> list[Call]:
        return [call for call in self._calls if call.name == "run"]

    def namespace(self, context: str | None = None) -> dict:
        return self.shells[context].user_ns

    def create_context(self, *, language, context_id=None, cwd=None, env=None):
        self.made += 1
        context = object.__new__(interpreter.InterpreterContext)
        context._impl = type("_Impl", (), {"context_id": f"ctx-{self.made}", "language": language})
        return context

    def run(
        self,
        code,
        /,
        *,
        language=None,
        context=None,
        isolated=False,
        timeout=None,
        cwd=None,
        env=None,
    ):
        if self.next is not None:
            answer, self.next = self.next, None
            if isinstance(answer, BaseException):
                raise answer
            return answer
        key = context._impl.context_id if context is not None else None
        shell = self.shells.get(key) or self.shells.setdefault(key, _Shell())
        shell.cell_outputs.clear()
        shell.display_pub.outputs.clear()
        shell.raised = None
        running = self._owner.process._begin(code)
        out, err = io.StringIO(), io.StringIO()
        InteractiveShell._instance = shell
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                shell.run_cell(code, store_history=True)
        finally:
            InteractiveShell._instance = None
            self._owner.process._end(running)
        shown = [(each["data"], False) for each in shell.display_pub.outputs]
        return InterpreterResult(
            process=InterpreterProcess(reason="exited", exit_code=0, process_id=running),
            results=tuple(
                InterpreterOutput(data=data, is_main_result=main, text=data.get("text/plain"))
                for data, main in [*shown, *shell.cell_outputs]
            ),
            logs=InterpreterLogs(stdout=out.getvalue(), stderr=err.getvalue()),
            error=shell.raised,
        )


@like(process.ProcessHandle)
class FakeProcessHandle:
    def __init__(self, service: FakeProcesses, process_id: str) -> None:
        self._calls = service._calls
        self._service = service
        self._id = process_id

    def kill(self, *, signal="TERM", escalate_after=None, escalate_to=None):
        self._service.killed.append((self._id, signal))
        self._service.signalled.set()

    def stream_logs(self, *, cursor=None, limit=None, encoding="text"):
        for channel, data in self._service.frames:
            yield StreamLogFrameEvent(
                frame=LogFrame(cursor="c", channel=channel, data=data, timestamp_ms=0), cursor="c"
            )


@like(process.ProcessService)
class FakeProcesses:
    def __init__(self) -> None:
        self._calls: list[Call] = []
        self.running: dict[str, ProcessInfo] = {}
        self.killed: list[tuple[str, str]] = []
        self.signalled = threading.Event()
        #: What a run that is being followed has written so far.
        self.frames: list[tuple[str, str]] = []
        self.answers: dict[str, ProcessResult] = {
            "pwd": ProcessResult(
                reason="exited", exit_code=0, process_id="p", stdout="/home/daytona\n"
            )
        }
        self._made = 0
        self._lock = threading.Lock()

    def _begin(self, code: str) -> str:
        with self._lock:
            self._made += 1
            name = f"proc-{self._made}"
            self.running[name] = build(
                ProcessInfo, id=name, kind="code", state="running", code=code, created_at=NOW
            )
        return name

    def _end(self, name: str) -> None:
        with self._lock:
            del self.running[name]

    def list(
        self, *, state=None, kind=None, session_id=None, name=None, pid=None, tag=None
    ) -> ListResult[ProcessInfo]:
        with self._lock:
            return ListResult(items=tuple(self.running.values()))

    def connect(self, handle, /):
        return FakeProcessHandle(self, handle)

    def run(self, command=None, **options):
        return self.answers.get(command) or ProcessResult(
            reason="exited", exit_code=0, process_id="p"
        )


@like(filesystem.FileSystemService)
class FakeFiles:
    def __init__(self) -> None:
        self._calls: list[Call] = []
        self.files: dict[str, bytes] = {}

    def write_bytes(self, path, content, /, *, atomic=False):
        assert path.startswith("/"), "Daytona takes absolute paths only"
        self.files[path] = bytes(content)

    def read_bytes(self, path, /, *, max_response_bytes=None):
        assert path.startswith("/"), "Daytona takes absolute paths only"
        if path not in self.files:
            raise v2.FileNotFoundError(f"no such file: {path}", status_code=404)
        return self.files[path]


@like(ports.PortsService)
class FakePorts:
    def __init__(self) -> None:
        self._calls: list[Call] = []

    def signed_preview_link(self, port, /, *, expires_in_seconds=None):
        return SignedPreviewLink(
            url=f"https://{port}-signed.daytona.example/", token="signed", expires_at=NOW
        )


@like(sandbox.Sandbox)
class FakeSandbox:
    def __init__(self, client: FakeClient, sandbox_id: str, **record: Any) -> None:
        self._calls: list[Call] = []
        self._client = client
        self.id = sandbox_id
        self.state = "started"
        self.labels: dict[str, str] = {}
        self.image: ImageRef | None = ImageRef(id="img_default", name="daytona-default")
        self.region: str | None = "us"
        self.error: str | None = None
        # Daytona fills these in on a later read.
        self.cpu = self.memory_mib = self.gpu_type = self.gpu_count = None
        self.spot_evicted_at: datetime | None = None
        for name, value in record.items():
            setattr(self, name, value)
        self.interpreter = FakeInterpreter(self)
        self.process = FakeProcesses()
        self.fs = FakeFiles()
        self.ports = FakePorts()
        #: What ending the sandbox raises, when it is to fail.
        self.ending: Exception | None = None

    @property
    def calls(self) -> list[str]:
        return [call.name for call in self._calls]

    def refresh_data(self):
        if self.id not in self._client.sandboxes:
            raise v2.NotFoundError(f"no such sandbox: {self.id}", status_code=404)

    def delete(self, *, timeout=60):
        self.state = "destroyed"
        self._client.sandboxes.pop(self.id, None)
        if self.ending:
            raise self.ending

    def stop(self, *, timeout=60):
        self.state = "stopped"
        if self.ending:
            raise self.ending

    def set_labels(self, labels, /):
        self.labels = dict(labels)
        return self.labels


@like(services.ImagesService)
class FakeImages:
    def __init__(self) -> None:
        self._calls: list[Call] = []
        self.images: dict[str, Image] = {}
        #: How the next build ends, and what its log says.
        self.outcome: dict[str, Any] = {"status": "ready"}
        self.log = ["#1 building\n"]
        #: The Dockerfile of each build, and the files it copies in.
        self.dockerfiles: list[str] = []
        self.contexts: list[list[bytes]] = []
        self.errors: dict[str, Exception] = {}

    def _named(self, name_or_id: str) -> Image:
        for image in self.images.values():
            if name_or_id in (image.id, image.name):
                return image
        raise v2.NotFoundError(f"no such image: {name_or_id}", status_code=404)

    def _raise(self, name: str) -> None:
        if name in self.errors:
            raise self.errors[name]

    def made(self) -> list[Call]:
        return [call for call in self._calls if call.name == "build"]

    def build(self, builder, /, *, name=None, **options):
        self._raise("build")
        self.dockerfiles.append(builder.to_dockerfile())
        # Read now, as the SDK does: they are gone once the build is submitted.
        self.contexts.append([source.path.read_bytes() for source in builder._local_sources])
        image = build(
            Image,
            id=f"img_{len(self.images) + 1}",
            name=name,
            status="building",
            created_at=NOW,
            updated_at=NOW,
            bytes=42,
        )
        self.images[image.id] = image
        return image

    def follow_build_logs(self, image_id, /, *, on_logs, on_event=None, cursor=None, timeout=None):
        self._raise("follow_build_logs")
        for text in self.log:
            on_logs(text)

    def get(self, image_id, /, *, wait=None, timeout=None):
        self._raise("get")
        image = self._named(image_id)
        if wait == "ready" and image.status == "building":
            image = build(
                Image,
                **{
                    **{name: getattr(image, name) for name in ("id", "name", "bytes")},
                    "created_at": NOW,
                    "updated_at": NOW,
                    **self.outcome,
                },
            )
            self.images[image.id] = image
        return image

    def delete(self, image_id, /):
        self._raise("delete")
        del self.images[self._named(image_id).id]


@like(services.RegistriesService)
class FakeRegistries:
    def __init__(self) -> None:
        self._calls: list[Call] = []
        self.entries: dict[str, Any] = {}
        self.errors: dict[str, Exception] = {}

    def set(self, host, /, *, username, kind, password=None, description=None):
        if "set" in self.errors:
            raise self.errors["set"]
        self.entries[host] = build(
            v2.Registry, host=host, kind=kind, username=username, description=description
        )
        return self.entries[host]

    def iter(self, *, cursor=None, limit=None):
        return iter(list(self.entries.values()))

    def delete(self, host, /):
        if "delete" in self.errors:
            raise self.errors["delete"]
        del self.entries[host]


@like(sync_client.Daytona)
class FakeClient:
    """`daytona.Daytona(...).v2`."""

    def __init__(self) -> None:
        self._calls: list[Call] = []
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.images = FakeImages()
        self.registries = FakeRegistries()
        #: What the next sandbox is like, when it is not one that just started.
        self.next: dict[str, Any] = {}
        self._made = 0

    @property
    def calls(self) -> list[str]:
        return [call.name for call in self._calls]

    @property
    def created(self) -> Call:
        """The last create, whichever of the three it was."""
        return [call for call in self._calls if call.name.startswith("create")][-1]

    def _sandbox(self, labels=None) -> FakeSandbox:
        self._made += 1
        made = FakeSandbox(self, f"sbx_{self._made}", labels=dict(labels or {}), **self.next)
        self.sandboxes[made.id] = made
        return made

    def create(self, image=None, /, **options):
        return self._sandbox(options.get("labels"))

    def create_gpu(self, image, /, **options):
        return self._sandbox(options.get("labels"))

    def create_from_build(self, builder, /, **options):
        builder.to_dockerfile()
        return self._sandbox(options.get("labels"))

    def _find(self, sandbox_id) -> FakeSandbox:
        if sandbox_id not in self.sandboxes:
            raise v2.NotFoundError(f"no such sandbox: {sandbox_id}", status_code=404)
        return self.sandboxes[sandbox_id]

    def get(self, sandbox_id, /):
        return self._find(sandbox_id)

    def delete(self, sandbox, /, *, timeout=60):
        self._find(sandbox).delete()

    def iter(self, *, cursor=None, limit=None):
        return iter(list(self.sandboxes.values()))


@dataclass
class FakeDaytona:
    """`daytona.Daytona`, built with the SDK's real configuration and nothing else."""

    v2: FakeClient = field(default_factory=FakeClient)
    configs: list[daytona.DaytonaConfig | None] = field(default_factory=list)
    closed: int = 0

    def __call__(self, config: daytona.DaytonaConfig | None = None) -> FakeDaytona:
        assert config is None or isinstance(config, daytona.DaytonaConfig)
        self.configs.append(config)
        return self

    def close(self) -> None:
        self.closed += 1


def fake_daytona(monkeypatch) -> FakeDaytona:
    """Put a fake project behind `daytona.Daytona`, with a key to open it."""
    fake = FakeDaytona()
    monkeypatch.setattr(daytona, "Daytona", fake)
    for name in ("API_URL", "TARGET", "JWT_TOKEN", "PROJECT_ID", "V2_API_URL"):
        monkeypatch.delenv(f"DAYTONA_{name}", raising=False)
    monkeypatch.setenv("DAYTONA_API_KEY", "dtn_test")
    return fake


def wait_until(condition, seconds: float = 5.0) -> None:
    """Wait for something another thread is about to do."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.01)
