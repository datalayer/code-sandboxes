# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""A start that fails takes back what it had already started.

`start()` has a container or a server running well before the kernel answers,
and `stop()` does nothing for a sandbox that did not start. So what a failed
start leaves behind, nobody can stop.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

from code_sandboxes.exceptions import SandboxConfigurationError, SandboxTimeoutError
from code_sandboxes.models import SandboxConfig
from code_sandboxes.sandboxes.docker import DockerSandbox
from code_sandboxes.sandboxes.jupyter_server import JupyterServerSandbox


def _use_kernel_client(monkeypatch, *, error: BaseException | None = None) -> list[dict]:
    """Install a fake kernel client, and return the arguments of its `stop` calls."""
    stops: list[dict] = []

    class _FakeKernelClient:
        id = "kernel-1"

        def __init__(self, **kwargs):
            pass

        def start(self, path=None):
            pass

        def wait_for_ready(self, timeout=None):
            if error is not None:
                raise error

        def stop(self, **kwargs):
            stops.append(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "jupyter_kernel_client",
        types.SimpleNamespace(JupyterKernelClient=_FakeKernelClient),
    )
    return stops


def _no_answer(timeout=None):
    raise SandboxConfigurationError("Timed out waiting for Jupyter Server")


class _FakeDocker:
    """A Docker client that records which containers run, and their work directory."""

    def __init__(self):
        self.running: list[str] = []
        self.workdirs: list[Path] = []
        self.containers = types.SimpleNamespace(run=self._run)

    def _run(self, image, *, volumes, **kwargs):
        container_id = f"container-{len(self.workdirs) + 1}"
        self.running.append(container_id)
        self.workdirs.append(Path(next(iter(volumes))))
        return types.SimpleNamespace(
            id=container_id,
            reload=lambda: None,
            stop=lambda: self.running.remove(container_id),
            attrs={"NetworkSettings": {"Ports": {"8888/tcp": [{"HostPort": "18888"}]}}},
        )


def test_docker_stops_the_container_whose_server_never_answers(monkeypatch):
    _use_kernel_client(monkeypatch)
    docker = _FakeDocker()
    sandbox = DockerSandbox(docker_client=docker)
    monkeypatch.setattr(sandbox, "_wait_for_server", _no_answer)

    with pytest.raises(SandboxConfigurationError, match="Timed out"):
        sandbox.start()

    assert sandbox.is_started is False
    assert docker.running == []
    assert not docker.workdirs[0].exists()


def test_docker_can_start_again_after_a_failed_start(monkeypatch):
    _use_kernel_client(monkeypatch)
    docker = _FakeDocker()
    sandbox = DockerSandbox(docker_client=docker)
    with monkeypatch.context() as first:
        first.setattr(sandbox, "_wait_for_server", _no_answer)
        with pytest.raises(SandboxConfigurationError):
            sandbox.start()

    monkeypatch.setattr(sandbox, "_wait_for_server", lambda timeout=None: None)
    sandbox.start()
    assert sandbox.is_started is True
    assert docker.running == ["container-2"]
    sandbox.stop()
    assert docker.running == []


def test_jupyter_server_lets_go_of_the_kernel_that_is_never_ready(monkeypatch):
    stops = _use_kernel_client(monkeypatch, error=TimeoutError("iopub silent"))
    sandbox = JupyterServerSandbox(
        config=SandboxConfig(timeout=5.0), server_url="http://localhost:8888", reuse_kernel=False
    )
    monkeypatch.setattr(sandbox, "_wait_for_server", lambda timeout=None: None)

    with pytest.raises(SandboxTimeoutError):
        sandbox.start()

    # No `shutdown_kernel`: the client shuts down the kernel it started, and
    # leaves one it was only connected to.
    assert stops == [{}]


def test_jupyter_server_ends_the_server_it_started(monkeypatch):
    _use_kernel_client(monkeypatch)
    sandbox = JupyterServerSandbox()
    started: list[subprocess.Popen] = []

    def start_process(workdir, port):
        sandbox._server_process = subprocess.Popen(  # noqa: S603 — a fixed command, no shell
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        started.append(sandbox._server_process)

    monkeypatch.setattr(sandbox, "_start_local_server_subprocess", start_process)
    monkeypatch.setattr(sandbox, "_wait_for_server", _no_answer)

    try:
        with pytest.raises(SandboxConfigurationError, match="Timed out"):
            sandbox.start()
        assert started[0].poll() is not None
    finally:
        started[0].kill()

    assert sandbox._workdir_tmp is None
