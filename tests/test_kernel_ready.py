# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""Unit tests for kernel IOPub readiness synchronization on start."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from code_sandboxes.exceptions import SandboxConnectionError, SandboxTimeoutError
from code_sandboxes.kernel_ready import DEFAULT_STARTUP_TIMEOUT, wait_for_kernel_ready
from code_sandboxes.models import SandboxConfig
from code_sandboxes.sandboxes.docker import DockerSandbox
from code_sandboxes.sandboxes.google_colab import GoogleColabSandbox
from code_sandboxes.sandboxes.jupyter_server import JupyterServerSandbox
from code_sandboxes.sandboxes.kaggle import KaggleSandbox


def _make_recording_client_class(
    calls: list[str],
    recorded_timeouts: list[float | None],
    *,
    error: BaseException | None = None,
):
    """Build a fake kernel client class that records start/wait_for_ready order."""

    class _FakeKernelClient:
        def __init__(self, *args, kernel_id: str | None = None, server_url: str = "", **kwargs):
            self.id = kernel_id or "fake-kernel"
            self.server_url = server_url or kwargs.get("server_url", "")

        def start(self, path=None):
            calls.append("start")

        def wait_for_ready(self, timeout=None):
            calls.append("wait_for_ready")
            recorded_timeouts.append(timeout)
            if error is not None:
                raise error

        def stop(self, shutdown_kernel: bool = True):
            return None

    return _FakeKernelClient


def test_wait_for_kernel_ready_passes_given_timeout():
    recorded: list[int | None] = []

    class _Client:
        def wait_for_ready(self, timeout=None):
            recorded.append(timeout)

    wait_for_kernel_ready(_Client(), timeout=12.5)
    assert recorded == [13]
    assert type(recorded[0]) is int


def test_wait_for_kernel_ready_uses_default_when_none():
    recorded: list[int | None] = []

    class _Client:
        def wait_for_ready(self, timeout=None):
            recorded.append(timeout)

    wait_for_kernel_ready(_Client(), timeout=None)
    assert recorded == [int(DEFAULT_STARTUP_TIMEOUT)]
    assert type(recorded[0]) is int


def test_wait_for_kernel_ready_maps_timeout_error_keeping_cause():
    original = TimeoutError("no iopub message")

    class _Client:
        def wait_for_ready(self, timeout=None):
            raise original

    with pytest.raises(SandboxTimeoutError) as raised:
        wait_for_kernel_ready(_Client(), timeout=7.0)

    assert raised.value.timeout == 7.0
    assert raised.value.__cause__ is original


def test_wait_for_kernel_ready_maps_runtime_error_keeping_cause():
    original = RuntimeError("kernel died")

    class _Client:
        server_url = "http://localhost:8888"

        def wait_for_ready(self, timeout=None):
            raise original

    with pytest.raises(SandboxConnectionError) as raised:
        wait_for_kernel_ready(_Client(), timeout=5.0)

    assert raised.value.url == "http://localhost:8888"
    assert raised.value.__cause__ is original


def test_wait_for_kernel_ready_ignores_clients_without_callable_method():
    class _NoWaitClient:
        pass

    class _NonCallableWaitClient:
        wait_for_ready = "not-callable"

    wait_for_kernel_ready(_NoWaitClient(), timeout=1.0)
    wait_for_kernel_ready(_NonCallableWaitClient(), timeout=1.0)
    wait_for_kernel_ready(None, timeout=1.0)


def test_jupyter_server_start_waits_for_ready_after_start(monkeypatch):
    calls: list[str] = []
    timeouts: list[float | None] = []
    fake_cls = _make_recording_client_class(calls, timeouts)

    monkeypatch.setitem(
        sys.modules,
        "jupyter_kernel_client",
        types.SimpleNamespace(JupyterKernelClient=fake_cls),
    )

    sandbox = JupyterServerSandbox(
        config=SandboxConfig(timeout=15.0),
        server_url="http://localhost:8888",
        kernel_id="kernel-1",
        reuse_kernel=False,
    )
    monkeypatch.setattr(sandbox, "_wait_for_server", lambda timeout=None: None)

    sandbox.start()
    try:
        assert calls == ["start", "wait_for_ready"]
        assert timeouts == [15.0]
        assert sandbox.is_started is True
        assert sandbox.info is not None
    finally:
        sandbox.stop()


def test_jupyter_server_start_timeout_leaves_sandbox_not_started(monkeypatch):
    calls: list[str] = []
    timeouts: list[float | None] = []
    original = TimeoutError("iopub silent")
    fake_cls = _make_recording_client_class(calls, timeouts, error=original)

    monkeypatch.setitem(
        sys.modules,
        "jupyter_kernel_client",
        types.SimpleNamespace(JupyterKernelClient=fake_cls),
    )

    sandbox = JupyterServerSandbox(
        config=SandboxConfig(timeout=9.0),
        server_url="http://localhost:8888",
        kernel_id="kernel-1",
        reuse_kernel=False,
    )
    monkeypatch.setattr(sandbox, "_wait_for_server", lambda timeout=None: None)

    with pytest.raises(SandboxTimeoutError) as raised:
        sandbox.start()

    assert calls == ["start", "wait_for_ready"]
    assert raised.value.__cause__ is original
    assert sandbox.is_started is False
    assert sandbox.info is None


def _fake_docker_client():
    """Build a minimal in-memory Docker client stub for DockerSandbox.start()."""
    fake_container = types.SimpleNamespace(
        id="container-1",
        reload=lambda: None,
        stop=lambda: None,
        attrs={"NetworkSettings": {"Ports": {"8888/tcp": [{"HostPort": "18888"}]}}},
    )
    return types.SimpleNamespace(
        containers=types.SimpleNamespace(run=lambda *args, **kwargs: fake_container)
    )


def test_docker_start_waits_for_ready_after_start(monkeypatch, tmp_path: Path):
    calls: list[str] = []
    timeouts: list[float | None] = []
    fake_cls = _make_recording_client_class(calls, timeouts)

    monkeypatch.setitem(
        sys.modules,
        "jupyter_kernel_client",
        types.SimpleNamespace(JupyterKernelClient=fake_cls),
    )

    sandbox = DockerSandbox(
        config=SandboxConfig(timeout=18.0),
        docker_client=_fake_docker_client(),
        workdir=str(tmp_path),
    )
    monkeypatch.setattr(sandbox, "_wait_for_server", lambda timeout=None: None)

    sandbox.start()
    try:
        assert calls == ["start", "wait_for_ready"]
        assert timeouts == [18.0]
        assert sandbox.is_started is True
    finally:
        sandbox.stop()


def test_docker_start_failure_leaves_sandbox_not_started(monkeypatch, tmp_path: Path):
    calls: list[str] = []
    timeouts: list[float | None] = []
    original = RuntimeError("heartbeat failed")
    fake_cls = _make_recording_client_class(calls, timeouts, error=original)

    monkeypatch.setitem(
        sys.modules,
        "jupyter_kernel_client",
        types.SimpleNamespace(JupyterKernelClient=fake_cls),
    )

    sandbox = DockerSandbox(
        config=SandboxConfig(timeout=18.0),
        docker_client=_fake_docker_client(),
        workdir=str(tmp_path),
    )
    monkeypatch.setattr(sandbox, "_wait_for_server", lambda timeout=None: None)

    with pytest.raises(SandboxConnectionError) as raised:
        sandbox.start()

    assert calls == ["start", "wait_for_ready"]
    assert raised.value.__cause__ is original
    assert sandbox.is_started is False
    assert sandbox.info is None


def test_google_colab_start_waits_for_ready_after_start(monkeypatch):
    calls: list[str] = []
    timeouts: list[float | None] = []
    fake_cls = _make_recording_client_class(calls, timeouts)

    monkeypatch.setattr(
        "code_sandboxes.sandboxes.google_colab.google_colab.GoogleColabKernelClient",
        fake_cls,
    )

    sandbox = GoogleColabSandbox(
        config=SandboxConfig(timeout=21.0),
        server_url="https://colab.example",
        kernel_id="kernel-1",
        proxy_token="proxy-tok",
    )

    sandbox.start()
    try:
        assert calls == ["start", "wait_for_ready"]
        assert timeouts == [21.0]
        assert sandbox.is_started is True
    finally:
        sandbox.stop()


def test_kaggle_start_waits_for_ready_after_start(monkeypatch):
    calls: list[str] = []
    timeouts: list[float | None] = []
    fake_cls = _make_recording_client_class(calls, timeouts)

    monkeypatch.setattr(
        "code_sandboxes.sandboxes.kaggle.kaggle.KaggleKernelClient",
        fake_cls,
    )

    sandbox = KaggleSandbox(
        config=SandboxConfig(timeout=24.0),
        server_url="https://kaggle.example/proxy",
        kernel_id="kernel-1",
        token="kaggle-tok",
    )

    sandbox.start()
    try:
        assert calls == ["start", "wait_for_ready"]
        assert timeouts == [24.0]
        assert sandbox.is_started is True
    finally:
        sandbox.stop()


@pytest.mark.parametrize(
    ("given", "expected"),
    [(0.1, 1), (2.5, 3), (30.0, 30)],
)
def test_wait_for_kernel_ready_passes_ceiled_int_timeout(given: float, expected: int):
    recorded: list[object] = []

    class _Client:
        def wait_for_ready(self, timeout=None):
            recorded.append(timeout)

    wait_for_kernel_ready(_Client(), timeout=given)
    assert recorded == [expected]
    assert type(recorded[0]) is int


def test_wait_for_kernel_ready_handles_integer_format_in_upstream_error():
    class _UpstreamFormatClient:
        def wait_for_ready(self, timeout=None):
            raise TimeoutError(f"Kernel didn't respond in {timeout:d} seconds")

    with pytest.raises(SandboxTimeoutError) as raised:
        wait_for_kernel_ready(_UpstreamFormatClient(), timeout=2.5)

    assert raised.value.timeout == 2.5
    assert "2.5s" in str(raised.value)
    assert "3 seconds" in str(raised.value.__cause__)
