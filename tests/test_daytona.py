# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

# ruff: noqa: E402

"""The Daytona sandbox, against an interpreter that really runs the code.

`fake_daytona` holds every call to the signature of the installed SDK and
answers with the SDK's own types, so what is tested here is what the SDK would
have been asked.
"""

from __future__ import annotations

import asyncio
import os
import threading

import pytest

pytest.importorskip("daytona.v2")

import daytona
from daytona import v2
from daytona.v2.types import InterpreterProcess, InterpreterResult, ProcessResult

from code_sandboxes.base import Sandbox
from code_sandboxes.exceptions import (
    SandboxConfigurationError,
    SandboxConnectionError,
    SandboxExecutionError,
    SandboxNotFoundError,
    VariableNotFoundError,
)
from code_sandboxes.manage import SandboxManagementError, get_manager, manageable_variants
from code_sandboxes.models import (
    JupyterServerOptions,
    SandboxConfig,
    SandboxStatus,
    SandboxVariant,
)
from code_sandboxes.providers import get_provider
from code_sandboxes.sandboxes.daytona import daytona as implementation
from code_sandboxes.sandboxes.daytona.daytona import DaytonaSandbox, _Lines, gpu_types

from . import fake_daytona as fakes


@pytest.fixture
def project(monkeypatch):
    return fakes.fake_daytona(monkeypatch)


@pytest.fixture
def start(project):
    """Start a sandbox in the fake project, and stop it with the test."""
    started = []

    def _start(config: SandboxConfig | None = None, **kwargs) -> DaytonaSandbox:
        sandbox = DaytonaSandbox(config=config or SandboxConfig(timeout=10.0), **kwargs)
        started.append(sandbox)
        sandbox.start()
        return sandbox

    yield _start
    for sandbox in started:
        sandbox.stop()


# --- The fake is the SDK's shape ------------------------------------------


@pytest.mark.parametrize(
    "fake",
    [
        fakes.FakeClient,
        fakes.FakeSandbox,
        fakes.FakeInterpreter,
        fakes.FakeProcesses,
        fakes.FakeProcessHandle,
        fakes.FakeFiles,
        fakes.FakePorts,
        fakes.FakeImages,
        fakes.FakeRegistries,
    ],
)
def test_the_fake_offers_nothing_the_sdk_does_not(fake):
    for name in vars(fake):
        if not name.startswith("_") and name not in fakes.OURS:
            assert hasattr(fake._real, name), f"{fake._real.__name__} has no {name}"


@pytest.mark.parametrize(
    "name",
    [
        "state",
        "labels",
        "image",
        "region",
        "error",
        "cpu",
        "memory_mib",
        "gpu_type",
        "gpu_count",
        "spot_evicted_at",
        "interpreter",
        "process",
        "fs",
        "ports",
    ],
)
def test_what_is_read_from_a_sandbox_is_there(name):
    assert hasattr(fakes.FakeSandbox._real, name)


def test_the_fake_refuses_a_call_the_sdk_would_not_take(project):
    with pytest.raises(TypeError):
        project.v2.create(image="python")
    with pytest.raises(TypeError):
        project.v2.create_gpu("img_1", spot=True)


# --- What the caller gets back ------------------------------------------


def test_state_survives_between_calls(start):
    """One namespace per sandbox: that is why the interpreter is used at all."""
    sandbox = start()

    sandbox.run_code("x = 40")
    result = sandbox.run_code("x + 2")

    assert result.success
    assert result.text == "42"


def test_trailing_expression_answers_like_a_repl(start):
    sandbox = start()

    assert sandbox.run_code("1 + 1").text == "2"
    # A statement has no value, and none is invented for it.
    assert sandbox.run_code("y = 3").text is None
    # Neither has a call that returns None.
    assert sandbox.run_code("print('hi')").text is None


def test_what_a_cell_displays_is_a_result_too(start):
    result = start().run_code(
        "from IPython.display import HTML, display\ndisplay(HTML('<b>x</b>'))\n'last'"
    )

    shown, last = result.results
    assert shown.data["text/html"] == "<b>x</b>"
    assert not shown.is_main_result
    assert last.is_main_result
    assert last.data["text/plain"] == "'last'"


def test_the_code_goes_out_as_it_was_written(start):
    sandbox = start()
    sandbox.run_code("x = 1\nx")

    assert sandbox._sandbox.interpreter.runs[-1].args == ("x = 1\nx",)


def test_output_comes_back_as_lines(start):
    result = start().run_code("import sys\nprint('one')\nprint('two')\nsys.stdout.write('three');")

    assert [message.line for message in result.logs.stdout] == ["one", "two", "three"]


def test_stderr_is_kept_apart(start):
    result = start().run_code("import sys; sys.stderr.write('warned\\n');")

    assert result.stderr == "warned"
    assert result.stdout == ""


def test_raising_code_comes_back_as_a_code_error(start):
    """The sandbox worked; the code did not. Those are different failures."""
    raised = []
    result = start().run_code("x = 1\n\nraise ValueError('boom')", on_error=raised.append)

    assert result.execution_ok
    assert result.code_error.name == "ValueError"
    assert result.code_error.value == "boom"
    assert "line 3" in result.code_error.traceback or "----> 3" in result.code_error.traceback
    assert raised == [result.code_error]
    assert not result.success


def test_the_interpreter_refusing_is_an_execution_failure(start):
    sandbox = start()
    sandbox._sandbox.interpreter.next = RuntimeError("connection closed")

    result = sandbox.run_code("1 + 1")

    assert not result.execution_ok
    assert "connection closed" in result.execution_error


def test_running_out_of_time_says_so(start):
    sandbox = start()
    sandbox._sandbox.interpreter.next = InterpreterResult(
        process=InterpreterProcess(reason="timed_out")
    )

    result = sandbox.run_code("while True: pass", timeout=0.5)

    assert not result.execution_ok
    assert result.execution_error == "Execution timed out after 0.5 seconds"
    assert sandbox._sandbox.interpreter.runs[-1].kwargs["timeout"] == 0.5


def test_code_that_ends_on_the_interrupt_of_a_timeout_ran_out_of_time(start):
    """Daytona interrupts code whose time is up, and most of it ends there."""
    sandbox = start()
    code = "import time; time.sleep(0.05); raise KeyboardInterrupt"

    assert "timed out after 0.01" in sandbox.run_code(code, timeout=0.01).execution_error
    assert sandbox.run_code(code, timeout=10).code_error.name == "KeyboardInterrupt"


def test_a_lost_kernel_is_not_a_success(start):
    sandbox = start()
    sandbox._sandbox.interpreter.next = InterpreterResult(
        process=InterpreterProcess(reason="signaled", signal="KILL")
    )

    result = sandbox.run_code("x = bytearray(10**12)")

    assert not result.execution_ok
    assert "signaled by KILL" in result.execution_error


def test_a_non_python_language_is_refused(start):
    with pytest.raises(ValueError, match="only supports Python"):
        start().run_code("SELECT 1", language="sql")


# --- Output as it comes ---------------------------------------------------


def test_output_is_handed_on_while_the_code_runs(start, monkeypatch):
    """The line arrives before the run is over, in the caller's own thread."""
    monkeypatch.setattr(implementation, "LIVE_AFTER", 0.01)
    sandbox = start()
    sandbox._sandbox.process.frames = [("stdout", "ea"), ("stdout", "rly\nla")]
    seen = threading.Event()
    lines, threads = [], set()

    def on_stdout(message):
        lines.append(message.line)
        threads.add(threading.get_ident())
        seen.set()

    sandbox.run_code("import builtins")
    sandbox._sandbox.interpreter.shells[None].user_ns["seen"] = seen
    result = sandbox.run_code(
        "assert seen.wait(5)\nprint('early')\nprint('late')", on_stdout=on_stdout
    )

    assert result.success, result.code_error
    assert lines == ["early", "late"]
    assert [message.line for message in result.logs.stdout] == ["early", "late"]
    assert threads == {threading.get_ident()}


def test_a_short_run_is_not_followed(start):
    sandbox = start()
    lines = []

    sandbox.run_code("print('hi')", on_stdout=lambda message: lines.append(message.line))

    assert lines == ["hi"]
    assert sandbox._sandbox.process._calls == []


def test_a_follower_that_fails_loses_nothing(start, monkeypatch):
    monkeypatch.setattr(implementation, "LIVE_AFTER", 0.01)
    sandbox = start()

    def refuse(**_):
        raise RuntimeError("no listing")

    sandbox._sandbox.process.list = refuse
    lines = []
    result = sandbox.run_code(
        "import time; time.sleep(0.1); print('hi')",
        on_stdout=lambda message: lines.append(message.line),
    )

    assert result.success
    assert lines == ["hi"]


def test_a_callback_that_raises_is_an_execution_failure(start):
    def refuse(_):
        raise RuntimeError("the reader went away")

    result = start().run_code("print('hi')", on_stdout=refuse)

    assert not result.execution_ok
    assert "the reader went away" in result.execution_error


def _runs_until_interrupted(sandbox):
    """Code that only an interrupt ends, in the fake as in Daytona; and its signals."""
    processes = sandbox._sandbox.process
    processes.frames = [("stdout", "early\n")]
    sandbox.run_code("kept = 1")
    sandbox._sandbox.interpreter.shells[None].user_ns["sent"] = processes.signalled
    return "if sent.wait(5): raise KeyboardInterrupt", processes


@pytest.mark.parametrize("raised", [RuntimeError, KeyboardInterrupt])
def test_a_callback_that_raises_ends_the_run(start, monkeypatch, raised):
    """Nobody takes its answer any more, so it is over before the caller goes on."""
    monkeypatch.setattr(implementation, "LIVE_AFTER", 0.01)
    sandbox = start()
    code, processes = _runs_until_interrupted(sandbox)

    def refuse(_):
        raise raised("the reader went away")

    if raised is RuntimeError:
        result = sandbox.run_code(code, on_stdout=refuse)
        assert not result.execution_ok
        assert "the reader went away" in result.execution_error
    else:
        with pytest.raises(KeyboardInterrupt, match="the reader went away"):
            sandbox.run_code(code, on_stdout=refuse)

    assert [signal for _, signal in processes.killed] == ["INT"]
    assert processes.running == {}
    assert sandbox.get_variable("kept") == 1


def test_a_run_that_ignores_its_interrupt_is_not_waited_for_without_end(start, monkeypatch, caplog):
    monkeypatch.setattr(implementation, "LIVE_AFTER", 0.01)
    monkeypatch.setattr(implementation, "INTERRUPT_TIMEOUT", 0.05)
    sandbox = start()
    processes = sandbox._sandbox.process
    processes.frames = [("stdout", "early\n")]
    released = threading.Event()
    sandbox.run_code("1")
    sandbox._sandbox.interpreter.shells[None].user_ns["released"] = released

    def refuse(_):
        raise RuntimeError("the reader went away")

    result = sandbox.run_code("released.wait(5)", on_stdout=refuse)
    still_running = bool(processes.running)
    released.set()
    fakes.wait_until(lambda: not processes.running)

    assert still_running
    assert "the reader went away" in result.execution_error
    assert "may still be running" in caplog.text


def test_lines_holds_a_partial_line_until_the_rest_arrives():
    lines = _Lines()

    assert lines.feed("ab") == []
    assert lines.feed("c\nde") == ["abc"]
    assert lines.feed("f\ng\n") == ["def", "g"]
    assert lines.flush() == []
    lines.feed("tail")
    assert lines.flush() == ["tail"]
    assert lines.flush() == []


# --- Where the code runs ---------------------------------------------------


def test_the_default_context_is_daytonas_own(start):
    sandbox = start()

    sandbox.run_code("1", context=sandbox._default_context)

    assert "context" not in sandbox._sandbox.interpreter.runs[-1].kwargs
    assert sandbox._sandbox.interpreter.made == 0


def test_a_created_context_really_is_isolated(start):
    sandbox = start()
    other = sandbox.create_context()

    sandbox.run_code("x = 1")
    result = sandbox.run_code("x", context=other)

    assert result.code_error.name == "NameError"
    # And made once, however often it is used.
    sandbox.run_code("2", context=other)
    assert sandbox._sandbox.interpreter.made == 1


def test_a_context_daytona_ended_is_made_again_for_the_next_run(start):
    sandbox = start()
    other = sandbox.create_context()
    sandbox.run_code("x = 1", context=other)
    sandbox._sandbox.interpreter.next = v2.SessionEndedError("the kernel exited")

    assert not sandbox.run_code("x", context=other).execution_ok
    assert sandbox.run_code("2", context=other).text == "2"
    assert sandbox._sandbox.interpreter.made == 2


@pytest.fixture
def own_environ(monkeypatch):
    """The stand-in runs cells in this process: its environment, kept to one test."""
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("TOKEN", raising=False)
    monkeypatch.delenv("KEPT", raising=False)


def test_environment_variables_last_for_one_run(start, own_environ):
    sandbox = start()
    sandbox.run_code("import os; os.environ['KEPT'] = 'before'")

    read = "os.environ.get('TOKEN'), os.environ.get('KEPT')"
    assert sandbox.run_code(read, envs={"TOKEN": "t", "KEPT": "now"}).text == "('t', 'now')"
    assert sandbox.run_code(read).text == "(None, 'before')"
    names = sandbox._sandbox.interpreter.namespace()
    assert [name for name in names if name.startswith("_code_sandboxes")] == []


def test_environment_variables_are_put_back_after_a_failure(start, own_environ):
    sandbox = start()

    sandbox.run_code("raise ValueError", envs={"TOKEN": "t"})

    assert sandbox.run_code("import os; os.environ.get('TOKEN')").text is None


# --- Interrupting ---------------------------------------------------------


def test_an_interrupt_signals_the_code_that_is_running(start):
    sandbox = start()
    processes = sandbox._sandbox.process
    released = threading.Event()
    sandbox.run_code("1")
    sandbox._sandbox.interpreter.shells[None].user_ns["released"] = released
    answers = []
    worker = threading.Thread(target=lambda: answers.append(sandbox.run_code("released.wait(5)")))
    worker.start()
    fakes.wait_until(lambda: processes.running)

    assert sandbox.interrupt() is True
    released.set()
    worker.join()

    assert [signal for _, signal in processes.killed] == ["INT"]
    assert answers[0].interrupted


def _interrupted_during(sandbox, reply, **options):
    """Run something `reply` is the answer to, with an interrupt on its way meanwhile."""
    interpreter = sandbox._sandbox.interpreter
    delivered = []

    def run(code, /, **_):
        process = sandbox._sandbox.process._begin(code)
        delivered.append(sandbox.interrupt())
        sandbox._sandbox.process._end(process)
        return reply(process)

    interpreter.run = run
    return sandbox.run_code("work()", **options), delivered


def test_a_run_that_times_out_after_its_interrupt_timed_out(start):
    """It caught the interrupt, and went on until its time was up."""
    result, delivered = _interrupted_during(
        start(),
        lambda process: InterpreterResult(
            process=InterpreterProcess(reason="timed_out", process_id=process)
        ),
        timeout=3,
    )

    assert delivered == [True]
    assert not result.execution_ok
    assert result.execution_error == "Execution timed out after 3 seconds"
    assert result.interrupted


@pytest.mark.parametrize(("signal", "ok"), [("INT", True), ("KILL", False)])
def test_an_interrupted_run_that_lost_its_kernel_failed(start, signal, ok):
    """One still queued ends on the interrupt itself; any other signal is a loss."""
    result, _ = _interrupted_during(
        start(),
        lambda process: InterpreterResult(
            process=InterpreterProcess(reason="signaled", signal=signal, process_id=process)
        ),
    )

    assert result.execution_ok is ok
    assert result.interrupted
    assert not result.success


def test_an_interrupt_that_was_not_delivered_interrupted_nothing(start, monkeypatch):
    def refuse(*_, **__):
        raise RuntimeError("no route")

    monkeypatch.setattr(fakes.FakeProcessHandle, "kill", refuse)
    result, delivered = _interrupted_during(
        start(),
        lambda process: InterpreterResult(
            process=InterpreterProcess(reason="exited", process_id=process)
        ),
    )

    assert delivered == [False]
    assert result.success
    assert not result.interrupted


def test_an_interrupt_with_nothing_running_delivers_nothing(start):
    sandbox = start()

    assert sandbox.interrupt() is False
    assert sandbox._do_interrupt() is False
    assert sandbox._sandbox.process.killed == []


# --- Variables and files -------------------------------------------------


def test_variables_cross_as_json(start):
    sandbox = start()

    sandbox.set_variable("payload", {"a": [1, 2], "b": "three\nlines"})

    assert sandbox.get_variable("payload") == {"a": [1, 2], "b": "three\nlines"}
    assert sandbox.run_code("payload['a']").text == "[1, 2]"


def test_a_variable_that_cannot_be_encoded_arrives_as_its_repr(start):
    sandbox = start()
    sandbox.run_code("value = {1, 2}")

    assert sandbox.get_variable("value") == "{1, 2}"


def test_a_variable_that_is_not_there_is_not_found(start):
    with pytest.raises(VariableNotFoundError):
        start().get_variable("nowhere")


def test_a_value_that_cannot_be_encoded_is_refused_with_a_reason(start):
    with pytest.raises(SandboxConfigurationError, match="cannot be encoded"):
        start().set_variable("fn", lambda: None)


def test_bytes_go_through_the_filesystem_api_not_through_the_code(start):
    """A large file should not have to become a large program."""
    sandbox = start()

    sandbox.files.write_bytes("/work/hello.bin", b"content", make_dirs=False)

    assert sandbox._sandbox.fs.files["/work/hello.bin"] == b"content"
    assert sandbox.files.read_bytes("/work/hello.bin") == b"content"
    # Nothing was executed to move those bytes, or to find where they go.
    assert sandbox._sandbox.interpreter.runs == []
    assert sandbox._sandbox.process._calls == []


def test_a_relative_path_starts_from_the_working_directory(start):
    sandbox = start()

    sandbox._write_file("notes.txt", b"one")
    sandbox._write_file("./more.txt", b"two")

    assert set(sandbox._sandbox.fs.files) == {"/home/daytona/notes.txt", "/home/daytona/more.txt"}
    # Asked for once.
    assert [call.name for call in sandbox._sandbox.process._calls] == ["run"]


def test_a_file_that_is_not_there_is_not_found(start):
    with pytest.raises(FileNotFoundError):
        start()._read_file("/nowhere")


# --- Starting -------------------------------------------------------------


def test_a_start_is_one_request(start, project):
    sandbox = start()

    assert project.v2.calls == ["create"]
    assert sandbox._sandbox.calls == []
    assert sandbox.info.status == SandboxStatus.RUNNING
    assert sandbox.info.metadata["image"] == "daytona-default"


def test_a_sandbox_never_outlives_its_timers(start, project):
    """Daytona ends it, and deletes it, whatever becomes of this process."""
    start()

    asked = project.v2.created.kwargs
    assert asked["persistent"] is False
    assert asked["lifecycle_policy"] == {
        "timeout_seconds": 86400,
        "on_timeout": "delete",
        "idle_expiry_seconds": 900,
        "on_idle_timeout": "delete",
    }


def test_a_sandbox_that_is_kept_stops_when_idle_and_is_deleted_in_the_end(start, project):
    start(SandboxConfig(idle_timeout=5, max_lifetime=3600), delete_on_stop=False)

    asked = project.v2.created.kwargs
    assert asked["persistent"] is True
    assert asked["lifecycle_policy"] == {
        "timeout_seconds": 3600,
        "on_timeout": "delete",
        # The shortest Daytona keeps.
        "idle_expiry_seconds": 60,
        "on_idle_timeout": "stop",
    }


@pytest.mark.parametrize("lifetime", [0, -1, 86401])
def test_a_life_daytona_cannot_give_is_refused(project, lifetime):
    with pytest.raises(SandboxConfigurationError, match="max_lifetime"):
        DaytonaSandbox(config=SandboxConfig(max_lifetime=lifetime)).start()
    assert project.v2.calls == []


def test_the_configuration_travels(start, project):
    sandbox = start(
        SandboxConfig(
            name="tan-law-5384",
            env_vars={"A": "b"},
            cpu_limit=1.2,
            memory_limit=4 * 1024**3,
            network_policy="allowlist",
            allowed_hosts=["pypi.org"],
        ),
        region="eu",
        image="img_mine",
        spot=True,
    )

    created = project.v2.created
    assert created.args == ("img_mine",)
    asked = created.kwargs
    assert asked["env"] == {"A": "b"}
    assert asked["region"] == "eu"
    assert asked["spot"] is True
    assert asked["network_policy"] == {"allow_domains": ["pypi.org"]}
    assert asked["labels"] == {"created-by": "code-sandboxes", "name": "tan-law-5384"}
    # A limit, so what is asked for and what may be reached are the same.
    assert asked["resources"] == v2.Resources(
        cpu=1.5, cpu_max=1.5, memory_mib=4096, memory_max_mib=4096
    )
    assert sandbox.info.resources.memory == 4096


def test_a_name_may_be_repeated(start, project):
    """Daytona answers a repeated `name=` with the sandbox that has it."""
    first, second = (start(SandboxConfig(name="same")) for _ in range(2))

    assert first.sandbox_id != second.sandbox_id
    calls = [call.kwargs for call in project.v2._calls]
    assert all("name" not in asked for asked in calls)
    assert calls[0]["idempotency_key"] != calls[1]["idempotency_key"]


def test_no_network_is_no_network(start, project):
    start(SandboxConfig(network_policy="none"))

    assert project.v2.created.kwargs["network_policy"] == {"block_all": True}


def test_an_allowlist_of_nothing_is_refused(project):
    with pytest.raises(SandboxConfigurationError, match="allowed_hosts"):
        DaytonaSandbox(config=SandboxConfig(network_policy="allowlist")).start()
    assert project.v2.calls == []


@pytest.mark.parametrize("delete_on_stop", [True, False])
def test_a_sandbox_that_did_not_start_is_deleted(project, delete_on_stop):
    project.v2.next = {"state": "starting"}
    sandbox = DaytonaSandbox(delete_on_stop=delete_on_stop)

    with pytest.raises(SandboxConnectionError, match="did not start"):
        sandbox.start()

    assert project.v2.sandboxes == {}
    assert project.closed == 1
    assert not sandbox.is_started


def test_a_start_that_fails_after_the_sandbox_is_there_deletes_it(project, monkeypatch):
    def refuse(*_):
        raise RuntimeError("no context")

    monkeypatch.setattr(DaytonaSandbox, "create_context", refuse)
    with pytest.raises(RuntimeError, match="no context"):
        DaytonaSandbox(delete_on_stop=False).start()

    assert project.v2.sandboxes == {}
    assert project.closed == 1


def test_a_python_version_is_an_image_imported_on_the_way(start, project):
    start(python_version="3.12")

    created = project.v2.created
    assert created.name == "create_from_build"
    assert created.args[0].to_dockerfile() == "FROM python:3.12-slim-bookworm\n"


def test_an_image_builder_is_built_on_the_way(start, project):
    builder = v2.ImageBuilder.debian_slim("3.13").pip_install("numpy")

    start(image=builder)

    assert project.v2.created.name == "create_from_build"
    assert project.v2.created.args == (builder,)


def test_two_things_to_start_from_are_refused():
    with pytest.raises(SandboxConfigurationError, match="two different things"):
        DaytonaSandbox(image="img_1", python_version="3.12").start()


def test_something_that_is_no_image_is_refused():
    with pytest.raises(SandboxConfigurationError, match="ImageBuilder"):
        DaytonaSandbox(image=object()).start()


# --- From where an event loop runs ----------------------------------------


async def test_a_notebook_can_use_it(start):
    """The SDK's own client refuses a thread that runs a loop, as every cell does."""
    assert asyncio.get_running_loop()
    sandbox = start()
    lines = []

    assert sandbox.run_code("1 + 1").text == "2"
    sandbox.run_code("print('hi')", on_stdout=lambda message: lines.append(message.line))
    assert lines == ["hi"]


async def test_the_sdk_itself_refuses_that_thread():
    """What `outside_loop` is for, and the day it can go."""
    client = daytona.Daytona(daytona.DaytonaConfig(api_key="dtn_test"))
    with pytest.raises(daytona.DaytonaError, match="running event loop"):
        client.v2.get("sbx_1")
    client.close()


# --- GPUs and preemptible capacity ----------------------------------------


def test_a_gpu_daytona_does_not_have_is_refused_by_name():
    with pytest.raises(SandboxConfigurationError, match="no GPU called 'A100'"):
        gpu_types("A100", v2)
    # One bad name in a list is still a refusal: falling back silently to the
    # rest would hand out a GPU nobody asked for.
    with pytest.raises(SandboxConfigurationError, match="no GPU called 'A100'"):
        gpu_types("H100,A100", v2)


def test_several_gpus_are_an_ordered_list_of_preferences():
    assert gpu_types("H100, rtx_pro_6000 ,T4", v2) == ["h100", "rtx-pro-6000", "t4"]
    # A name repeated is still one preference, in the place it was first named.
    assert gpu_types("H100,h100", v2) == ["h100"]


def test_a_gpu_sandbox_starts_from_an_image_and_is_deleted_when_idle(start, project):
    sandbox = start(
        SandboxConfig(gpu="H100,T4"), image="img_cuda", gpu_count=2, delete_on_stop=False
    )

    created = project.v2.created
    assert (created.name, created.args) == ("create_gpu", ("img_cuda",))
    assert created.kwargs["gpu_type"] == ["h100", "t4"]
    assert created.kwargs["gpu_count"] == 2
    # It has no stopped state, so what ends it deletes it.
    assert created.kwargs["lifecycle_policy"]["on_idle_timeout"] == "delete"
    remote = sandbox._sandbox
    sandbox.stop()
    assert remote.calls == ["delete"]


def test_a_gpu_sandbox_with_no_image_gets_a_python_one(start, project):
    start(SandboxConfig(gpu="h100"), region="eu")

    (made,) = project.v2.images.made()
    assert made.args[0].to_dockerfile() == "FROM python:3.13-slim-bookworm\n"
    assert made.kwargs["builder_sandbox"] == {"region": "eu"}
    assert project.v2.created.args == ("img_1",)
    assert project.v2.created.kwargs["gpu_type"] == "h100"


def test_a_gpu_image_that_fails_says_why(project):
    project.v2.images.outcome = {"status": "failed", "error": "no such tag"}

    with pytest.raises(SandboxConfigurationError, match="no such tag"):
        DaytonaSandbox(config=SandboxConfig(gpu="h100")).start()
    assert project.v2.calls == []


def test_a_preemptible_gpu_is_refused(project):
    with pytest.raises(SandboxConfigurationError, match="no preemptible GPU"):
        DaytonaSandbox(config=SandboxConfig(gpu="H100"), spot=True).start()
    assert project.v2.calls == []


def test_being_reclaimed_is_reported_as_being_reclaimed(start):
    """A dropped connection and an eviction read alike without asking."""
    sandbox = start(spot=True)
    sandbox._sandbox.spot_evicted_at = fakes.NOW
    sandbox._sandbox.interpreter.next = RuntimeError("connection closed")

    assert f"reclaimed at {fakes.NOW}" in sandbox.run_code("1 + 1").execution_error


def test_a_failure_that_is_not_an_eviction_is_still_reported_as_itself(start):
    sandbox = start(spot=True)
    sandbox._sandbox.interpreter.next = RuntimeError("connection closed")

    result = sandbox.run_code("1 + 1")

    assert "connection closed" in result.execution_error
    assert "reclaimed" not in result.execution_error


def test_a_sandbox_on_demand_is_never_asked_whether_it_was_reclaimed(start):
    """The question costs a round trip and has one answer for on-demand."""
    sandbox = start()
    sandbox._sandbox.interpreter.next = RuntimeError("connection closed")

    sandbox.run_code("1 + 1")

    assert sandbox._sandbox.calls == []


def test_the_eviction_is_read_freshly_rather_than_from_the_old_record(start):
    sandbox = start(spot=True)

    assert sandbox.preempted_at() is None
    sandbox._sandbox.spot_evicted_at = fakes.NOW
    assert sandbox.preempted_at() == str(fakes.NOW)
    assert sandbox._sandbox.calls == ["refresh_data", "refresh_data"]


# --- Stopping -------------------------------------------------------------


def test_stopping_deletes_the_sandbox_by_default(start, project):
    sandbox = start()
    remote = sandbox._sandbox

    sandbox.stop()
    sandbox.stop()

    assert remote.calls == ["delete"]
    assert project.closed == 1
    assert not sandbox.is_started
    assert sandbox.info.status == SandboxStatus.STOPPED


def test_a_sandbox_can_be_left_standing_for_later(start):
    sandbox = start(delete_on_stop=False)
    remote = sandbox._sandbox

    sandbox.stop()

    assert remote.calls == ["stop"]


def test_a_stop_that_fails_is_said_and_one_that_is_slow_is_not(start, caplog):
    slow, refused = start(), start()
    slow._sandbox.ending = v2.RequestTimeoutError("still destroying")
    refused._sandbox.ending = v2.ForbiddenError("delete:sandboxes is missing")

    slow.stop()
    assert not caplog.records
    refused.stop()
    assert "delete:sandboxes is missing" in caplog.text


def test_stop_is_a_true_no_op_before_anything_was_ever_created():
    DaytonaSandbox(config=SandboxConfig(timeout=10.0)).stop()


def _ended(sandbox):
    """What Daytona does at the end of a sandbox's life, and what it answers then."""
    remote = sandbox._sandbox
    remote._client.sandboxes.pop(remote.id)
    return v2.NotFoundError("sandbox not found", status_code=404, code="NOT_FOUND")


@pytest.mark.parametrize(
    "ask",
    [
        lambda sandbox: sandbox.run_code("1"),
        lambda sandbox: sandbox.run_code("1", on_stdout=print),
        lambda sandbox: sandbox.commands.run("ls"),
        lambda sandbox: sandbox.get_variable("x"),
    ],
    ids=["run", "live-run", "command", "variable"],
)
def test_a_sandbox_daytona_ended_is_gone_and_not_a_failed_run(start, ask, caplog):
    sandbox = start()
    sandbox._sandbox.interpreter.next = _ended(sandbox)

    with pytest.raises(SandboxNotFoundError, match="has ended the sandbox sbx_1") as raised:
        ask(sandbox)

    assert raised.value.sandbox_id == "sbx_1"
    # Nor is there anything to warn about when it is let go of.
    sandbox._sandbox.ending = v2.NotFoundError("sandbox not found", status_code=404)
    sandbox.stop()
    assert not caplog.records


def test_a_file_of_a_sandbox_daytona_ended_is_not_a_missing_file(start, monkeypatch):
    sandbox = start()
    gone = _ended(sandbox)

    def refuse(*_, **__):
        raise gone

    monkeypatch.setattr(sandbox._sandbox.fs, "read_bytes", refuse)
    monkeypatch.setattr(sandbox._sandbox.fs, "write_bytes", refuse)
    with pytest.raises(SandboxNotFoundError):
        sandbox._read_file("/a")
    with pytest.raises(SandboxNotFoundError):
        sandbox._write_file("/a", b"")


def test_an_answer_that_is_not_about_the_sandbox_is_a_failed_run(start):
    """The sandbox is asked for before it is called gone, and is there."""
    sandbox = start()
    sandbox._sandbox.interpreter.next = v2.NotFoundError("no such thing", status_code=404)

    result = sandbox.run_code("1")

    assert not result.execution_ok
    assert "no such thing" in result.execution_error
    assert sandbox.run_code("1").success


# --- Jupyter --------------------------------------------------------------


def test_the_jupyter_link_lasts_as_long_as_the_sandbox(start):
    sandbox = start(SandboxConfig(max_lifetime=7200))

    endpoint = sandbox.prepare_jupyter_server(JupyterServerOptions(token="jupyter-secret"))

    assert sandbox.prepare_jupyter_server() is endpoint
    assert endpoint.http_url == "https://8888-signed.daytona.example"
    assert endpoint.websocket_url == "wss://8888-signed.daytona.example"
    assert endpoint.query == {"token": "jupyter-secret"}
    (link,) = sandbox._sandbox.ports._calls
    assert link.kwargs == {"expires_in_seconds": 7200}


def test_a_jupyter_that_does_not_start_says_why(start):
    sandbox = start()
    sandbox._sandbox.process.run = lambda *_, **__: ProcessResult(
        reason="exited", exit_code=1, process_id="p", stderr="No module named pip"
    )

    with pytest.raises(SandboxConfigurationError, match="No module named pip"):
        sandbox.prepare_jupyter_server()


def test_a_working_directory_that_cannot_be_read_is_an_error(start):
    sandbox = start()
    sandbox._sandbox.process.answers["pwd"] = ProcessResult(
        reason="exited", exit_code=2, process_id="p"
    )
    with pytest.raises(SandboxExecutionError, match="working directory"):
        sandbox._write_file("notes.txt", b"")


# --- Credentials and removed settings -------------------------------------


def test_a_key_that_is_given_is_the_key_that_is_used(start, project):
    start(api_key="dtn_mine")
    start()

    given, ambient = project.configs
    assert given.api_key == "dtn_mine"
    # What is left out is what the SDK reads from the environment.
    assert ambient is None


def test_a_jwt_needs_its_project(start, project, monkeypatch):
    with pytest.raises(SandboxConfigurationError, match="DAYTONA_PROJECT_ID"):
        start(jwt_token="jwt")

    start(jwt_token="jwt", project_id="prj_1")
    monkeypatch.delenv("DAYTONA_API_KEY")
    monkeypatch.setenv("DAYTONA_JWT_TOKEN", "ambient")
    monkeypatch.setenv("DAYTONA_PROJECT_ID", "prj_2")
    start()

    assert [(each.jwt_token, each.project_id) for each in project.configs] == [
        ("jwt", "prj_1"),
        ("ambient", "prj_2"),
    ]


def test_no_credentials_at_all_is_said_before_any_request(project, monkeypatch):
    monkeypatch.delenv("DAYTONA_API_KEY")

    with pytest.raises(SandboxConfigurationError, match="DAYTONA_API_KEY"):
        DaytonaSandbox().start()
    assert project.configs == []


@pytest.mark.parametrize(
    ("removed", "instead"),
    [
        ("api_url", "DAYTONA_V2_API_URL"),
        ("target", "region="),
        ("organization_id", "project_id="),
        ("snapshot", "image="),
    ],
)
def test_a_removed_argument_is_refused_with_what_replaces_it(removed, instead):
    with pytest.raises(SandboxConfigurationError, match=instead):
        DaytonaSandbox(**{removed: "x"})
    with pytest.raises(SandboxManagementError, match=instead):
        get_manager("daytona", **{removed: "x"})


@pytest.mark.parametrize("name", ["DAYTONA_API_URL", "DAYTONA_TARGET"])
def test_a_removed_variable_is_refused(project, monkeypatch, name):
    monkeypatch.setenv(name, "x")

    with pytest.raises(SandboxConfigurationError, match=name):
        DaytonaSandbox().start()


# --- Registration --------------------------------------------------------


def test_the_variant_is_registered_everywhere_a_variant_is_named():
    assert SandboxVariant.DAYTONA.value == "daytona"
    assert isinstance(Sandbox.create(variant="daytona"), DaytonaSandbox)
    assert [env.name for env in Sandbox.list_environments(variant="daytona")] == [
        "daytona-default",
        "daytona-gpu",
    ]
    assert get_provider("daytona") is not None
    assert "daytona" in manageable_variants()
    assert get_manager("daytona").variant == "daytona"


def test_the_provider_says_what_it_needs():
    provider = get_provider("daytona")

    assert provider.extra == "daytona"
    assert not provider.is_available({})
    assert provider.is_available({"DAYTONA_API_KEY": "dtn_key"})
    assert provider.is_available({"DAYTONA_JWT_TOKEN": "jwt", "DAYTONA_PROJECT_ID": "prj"})
    assert not provider.is_available({"DAYTONA_JWT_TOKEN": "jwt"})


# --- Managing -------------------------------------------------------------


def test_the_manager_lists_reads_labels_and_deletes(start, project):
    manager = get_manager("daytona")
    sandbox = start(SandboxConfig(name="one"))
    project.v2._calls.clear()

    (listed,) = manager.list()
    assert (listed.id, listed.name, listed.status) == (
        sandbox.sandbox_id,
        "one",
        SandboxStatus.RUNNING,
    )
    updated = manager.update(listed.id, tags={"team": "ai"})
    assert updated.metadata["labels"] == {
        "created-by": "code-sandboxes",
        "name": "one",
        "team": "ai",
    }
    assert manager.delete(listed.id) is True
    assert manager.get(listed.id) is None
    assert manager.delete(listed.id) is False
    with pytest.raises(SandboxManagementError, match="No daytona sandbox"):
        manager.update(listed.id, tags={"team": "ai"})
    # One request each, and no reading first to delete.
    assert project.v2.calls == ["iter", "get", "delete", "get", "delete", "get"]


def test_the_record_of_a_deleted_sandbox_is_not_a_sandbox(start):
    """Daytona goes on answering for one it has destroyed."""
    sandbox = start()
    sandbox._sandbox.state = "destroyed"

    assert get_manager("daytona").get(sandbox.sandbox_id) is None


def test_a_refused_key_is_not_a_missing_sandbox(project, monkeypatch):
    def refuse(_):
        raise v2.ForbiddenError("read:sandboxes is missing")

    monkeypatch.setattr(project.v2, "get", refuse)
    with pytest.raises(v2.ForbiddenError):
        get_manager("daytona").get("sbx_1")


def test_a_sandbox_the_manager_creates_outlives_the_call(project):
    info = get_manager("daytona", region="eu").create(name="kept")

    (remote,) = project.v2.sandboxes.values()
    assert remote.id == info.id
    assert remote.calls == []
    assert project.v2.created.kwargs["persistent"] is True
    assert project.v2.created.kwargs["region"] == "eu"
    assert project.closed == 1


def test_every_state_of_a_sandbox_has_a_word_here():
    from typing import get_args

    from daytona.v2.types import SandboxState

    from code_sandboxes.manage import _DAYTONA_STATES

    assert set(get_args(SandboxState)) - {"unknown"} == set(_DAYTONA_STATES)
