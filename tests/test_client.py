# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""Tests for CodeSandboxClient."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from code_sandboxes.client import CodeSandboxClient, execution_result_to_reply
from code_sandboxes.models import (
    CodeError,
    ExecutionResult,
    Logs,
    OutputMessage,
    Result,
    SandboxEnvironment,
)


class _FakeSandbox:
    def __init__(self):
        self._started = False
        self._variables = {}
        self._tool_caller = None
        self.config = SimpleNamespace(variant="kaggle")
        self.info = SimpleNamespace(metadata={"kernel_id": "execution-id"})
        self.sandbox_id = "sandbox-id"

    @property
    def is_started(self):
        return self._started

    def start(self):
        self._started = True

    async def start_async(self):
        self.start()

    def stop(self):
        self._started = False

    def run_code(self, code: str, language: str = "python", timeout=None, envs=None):
        _ = (code, language, timeout, envs)
        return ExecutionResult(
            execution_ok=True,
            execution_count=2,
            logs=Logs(stdout=[OutputMessage(line="hello")]),
            results=[Result(data={"text/plain": "42"}, is_main_result=True)],
        )

    def get_variable(self, name):
        return self._variables[name]

    def set_variable(self, name, value):
        self._variables[name] = value

    def set_variables(self, variables):
        self._variables.update(variables)

    def interrupt(self):
        return True

    def register_tool_caller(self, caller):
        self._tool_caller = caller

    @classmethod
    def list_environments(cls):
        return [SandboxEnvironment(name="fake", title="Fake", language="python")]

    def run_code_streaming(self, code: str, language: str = "python", timeout=None, envs=None):
        _ = (code, language, timeout, envs)
        yield OutputMessage(line="hello", timestamp=0.0, error=False)
        yield Result(data={"text/plain": "42"}, is_main_result=True, extra={})
        yield CodeError(name="ValueError", value="boom", traceback="")

    async def run_code_streaming_async(
        self, code: str, language: str = "python", timeout=None, envs=None
    ):
        _ = (code, language, timeout, envs)
        for item in self.run_code_streaming(code, language=language, timeout=timeout, envs=envs):
            await asyncio.sleep(0)
            yield item


def test_execute_code_streaming_proxies_sandbox_events():
    client = CodeSandboxClient(_FakeSandbox())

    events = list(client.execute_code_streaming("print('hi')"))

    assert isinstance(events[0], OutputMessage)
    assert events[0].line == "hello"
    assert isinstance(events[1], Result)
    assert events[1].text == "42"
    assert isinstance(events[2], CodeError)
    assert events[2].name == "ValueError"


@pytest.mark.asyncio
async def test_execute_code_streaming_async_proxies_sandbox_events():
    client = CodeSandboxClient(_FakeSandbox())

    events = []
    async for item in client.execute_code_streaming_async("print('hi')"):
        events.append(item)

    assert len(events) == 3
    assert isinstance(events[0], OutputMessage)
    assert isinstance(events[1], Result)
    assert isinstance(events[2], CodeError)


def test_execute_returns_variant_neutral_reply_and_metadata():
    client = CodeSandboxClient(_FakeSandbox())

    reply = client.execute("print('hello')")

    assert client.id == "execution-id"
    assert client.info is not None
    assert client.config.variant == "kaggle"
    assert client.kernel_info == {"language_info": {"name": "python"}}
    assert reply == {
        "execution_count": 2,
        "outputs": [
            {"output_type": "stream", "name": "stdout", "text": "hello\n"},
            {
                "output_type": "execute_result",
                "data": {"text/plain": "42"},
                "metadata": {},
            },
        ],
        "status": "ok",
    }


def test_variables_interrupt_and_restart_delegate_to_sandbox():
    sandbox = _FakeSandbox()
    client = CodeSandboxClient(sandbox)

    client.set_variable("one", 1)
    client.set_variables({"two": 2})

    def tool_caller():
        return None

    client.register_tool_caller(tool_caller)
    assert client.get_variable("one") == 1
    assert client.get_variable("two") == 2
    assert sandbox._tool_caller is tool_caller
    assert client.interrupt() is True

    client.restart()
    assert client.is_alive() is True


class TestRestartingWhatIsActuallyHoldingTheState:
    """A restart has to clear the interpreter, not just this client's socket.

    Appendix B check 7 is "nothing is assumed to persist across restarts". A
    sandbox this process owns is cleared by its own lifecycle; one attached
    to somebody else's Jupyter server is not, because the kernel outlives
    the websocket. Found live on r1, 2026-09-16: `state survived the
    restart`.
    """

    def test_a_sandbox_that_can_restart_its_kernel_is_asked_to(self):
        class _AttachedSandbox(_FakeSandbox):
            def __init__(self):
                super().__init__()
                self.kernel_restarts = 0

            def restart_kernel(self):
                self.kernel_restarts += 1
                return True

        sandbox = _AttachedSandbox()
        sandbox.start()
        CodeSandboxClient(sandbox).restart()

        assert sandbox.kernel_restarts == 1
        # And the lifecycle was left alone: stopping it would have dropped a
        # connection the restarted kernel is still reachable on.
        assert sandbox.is_started is True

    def test_a_kernel_restart_that_fails_falls_back_to_the_lifecycle(self):
        class _RefusingSandbox(_FakeSandbox):
            def __init__(self):
                super().__init__()
                self.stops = 0

            def restart_kernel(self):
                return False

            def stop(self):
                self.stops += 1
                super().stop()

        sandbox = _RefusingSandbox()
        sandbox.start()
        CodeSandboxClient(sandbox).restart()

        assert sandbox.stops == 1, "a refused kernel restart still restarts the sandbox"
        assert sandbox.is_started is True

    def test_a_sandbox_with_no_kernel_of_its_own_restarts_as_it_always_did(self):
        sandbox = _FakeSandbox()
        sandbox.start()
        CodeSandboxClient(sandbox).restart()
        assert sandbox.is_started is True


def test_a_sandbox_that_knows_it_is_gone_is_believed():
    """`is_alive` reports what the sandbox can find out, not the local start
    flag, so a backend that died under us is not reported as ready."""

    class _DeadSandbox(_FakeSandbox):
        def is_alive(self):
            return False

    sandbox = _DeadSandbox()
    client = CodeSandboxClient(sandbox)
    client.start()

    assert client.is_started is True
    assert client.is_alive() is False


def test_a_sandbox_with_no_liveness_hook_falls_back_to_started():
    """Minimal duck-typed sandboxes keep the old answer rather than raising."""

    sandbox = SimpleNamespace(run_code=lambda *args, **kwargs: None)
    client = CodeSandboxClient(sandbox)

    assert client.is_alive() is True


def test_execution_error_converts_to_error_output():
    execution = ExecutionResult(
        execution_ok=True,
        execution_count=3,
        code_error=CodeError(name="ValueError", value="boom", traceback="line 1\nline 2"),
    )

    reply = execution_result_to_reply(execution)

    assert reply["status"] == "error"
    assert reply["outputs"] == [
        {
            "output_type": "error",
            "ename": "ValueError",
            "evalue": "boom",
            "traceback": ["line 1", "line 2"],
        }
    ]


def test_a_reply_keeps_the_lines_as_the_kernel_wrote_them():
    """`print(".", end="")` three times is one line of three dots, with no end."""
    dots = [OutputMessage(line=".", terminated=False) for _ in range(3)]
    execution = ExecutionResult(
        logs=Logs(
            stdout=[OutputMessage(line="a"), OutputMessage(line=""), *dots],
            stderr=[*dots, OutputMessage(line="done", error=True)],
        )
    )

    outputs = execution_result_to_reply(execution)["outputs"]

    assert [output["text"] for output in outputs] == ["a\n\n...", "...done\n"]


class _FakeKernelClient:
    """Minimal kernel client that records how it was stopped."""

    def __init__(self):
        self.stopped_with = None

    def stop(self, shutdown_kernel=True):
        self.stopped_with = shutdown_kernel


class _FakeKernelBackedSandbox(_FakeSandbox):
    """Sandbox exposing a borrowed kernel client, like colab/kaggle variants."""

    def __init__(self):
        super().__init__()
        self.kernel_client = _FakeKernelClient()

    def mark_stopped(self):
        self._started = False


def test_stop_without_shutdown_disconnects_backend_and_clears_started():
    sandbox = _FakeKernelBackedSandbox()
    client = CodeSandboxClient(sandbox)
    client.start()
    assert client.is_started is True

    client.stop(shutdown_kernel=False)

    # The borrowed kernel is disconnected, not shut down...
    assert sandbox.kernel_client.stopped_with is False
    # ...and the sandbox no longer claims to be started, so a later start()
    # reconnects instead of reusing the closed backend.
    assert client.is_started is False
    client.start()
    assert client.is_started is True


class TestTheOutcomeKeepsWhatItIsGiven:
    """`results` is enough to print; `outputs` is what it takes to draw.

    The outcome calls itself a faithful superset of the raw result. It was not:
    every representation but `text/plain` was dropped on the way through, so a
    figure reached its callers as the string `<Figure size 640x480>` and a
    renderer downstream had nothing to render.
    """

    @staticmethod
    def _result(**data):
        from code_sandboxes.models import ExecutionResult, Logs, Result

        return ExecutionResult(
            results=[Result(data=data, is_main_result=True)],
            logs=Logs(),
            execution_ok=True,
        )

    def test_an_image_survives_as_an_image(self):
        from code_sandboxes import CodeExecutionOutcome

        outcome = CodeExecutionOutcome.from_execution_result(
            self._result(**{"image/png": "iVBORw0KGgo=", "text/plain": "<Figure>"})
        )

        assert outcome.outputs[0]["data"]["image/png"] == "iVBORw0KGgo="
        # And the text stays where it always was, for callers that only print.
        assert outcome.results == ["<Figure>"]

    def test_every_representation_of_one_value_is_kept(self):
        from code_sandboxes import CodeExecutionOutcome

        outcome = CodeExecutionOutcome.from_execution_result(
            self._result(**{"text/html": "<table/>", "text/plain": "   a  b"})
        )

        assert set(outcome.outputs[0]["data"]) == {"text/html", "text/plain"}

    def test_the_shape_is_jupyter_s_own(self):
        from code_sandboxes import CodeExecutionOutcome

        outcome = CodeExecutionOutcome.from_execution_result(self._result(**{"text/plain": "42"}))

        # So a consumer that already reads notebook outputs needs no second
        # reader for these.
        output = outcome.outputs[0]
        assert output["output_type"] == "execute_result"
        assert set(output) == {"output_type", "data", "metadata"}

    def test_a_result_with_no_data_adds_no_output(self):
        from code_sandboxes import CodeExecutionOutcome
        from code_sandboxes.models import ExecutionResult, Logs, Result

        outcome = CodeExecutionOutcome.from_execution_result(
            ExecutionResult(results=[Result(data={})], logs=Logs(), execution_ok=True)
        )

        assert outcome.outputs == []
