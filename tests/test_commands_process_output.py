# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""What a process started with `exec()` writes can be read, and never stops it."""

import sys
import threading

import pytest

from code_sandboxes.sandboxes.eval.eval import EvalSandbox


@pytest.fixture
def commands():
    with EvalSandbox() as sandbox:
        yield sandbox.commands


def test_the_output_is_read(commands):
    process = commands.exec(
        sys.executable, "-c", "import sys; print('a'); print('b'); print('c', file=sys.stderr)"
    )

    assert list(process.stdout) == ["a", "b"]
    assert process.read_stdout() == "a\nb"
    assert process.read_stderr() == "c"
    assert process.wait() == 0


def test_a_line_arrives_while_the_process_runs(commands):
    process = commands.exec(
        sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(30)"
    )
    try:
        assert next(process.stdout) == "ready"
        assert process.poll() is None
    finally:
        process.kill()


def test_wait_returns_when_the_output_is_larger_than_a_pipe(commands):
    process = commands.exec(sys.executable, "-c", "print('x' * 1_000_000)")
    # Killed if it hangs, so that the test fails and does not hang with it.
    killer = threading.Timer(5, process.kill)
    killer.start()
    try:
        assert process.wait() == 0
    finally:
        killer.cancel()
    assert len(process.read_stdout()) == 1_000_000


def test_output_that_is_not_text_does_not_end_the_reading(commands):
    process = commands.exec(
        sys.executable,
        "-c",
        "import sys; sys.stdout.buffer.write(bytes([0xFF, 0x81, 10])); print('after')",
    )

    assert process.read_stdout().endswith("after")


def test_a_process_that_did_not_start_has_no_output(commands):
    process = commands.exec("no-such-command-here")

    assert process.read_stdout() == ""
