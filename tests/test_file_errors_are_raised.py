# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""A file operation that fails raises, and never answers with another file."""

import pytest

from code_sandboxes.exceptions import SandboxExecutionError
from code_sandboxes.models import ExecutionResult
from code_sandboxes.sandboxes.eval import EvalSandbox


@pytest.fixture
def sandbox():
    with EvalSandbox() as sandbox:
        yield sandbox


def test_a_missing_file_is_not_read_as_the_one_before_it(sandbox, tmp_path):
    (tmp_path / "a").write_bytes(b"AAA")
    missing, local = str(tmp_path / "missing"), tmp_path / "local"
    assert sandbox.files.read_bytes(str(tmp_path / "a")) == b"AAA"

    with pytest.raises(FileNotFoundError, match="missing"):
        sandbox.files.read_bytes(missing)
    with pytest.raises(FileNotFoundError, match="missing"):
        sandbox.download_file(missing, str(local))
    assert not local.exists()


@pytest.mark.parametrize(
    "operation",
    [
        lambda files, root: files.write(f"{root}/no/x", "text", make_dirs=False),
        lambda files, root: files.write(f"{root}/file/x", "text"),
        lambda files, root: files.write_bytes(f"{root}/no/x", b"bytes", make_dirs=False),
        lambda files, root: files.write_bytes(f"{root}/file/x", b"bytes"),
        lambda files, root: files.upload(f"{root}/file", f"{root}/no/x"),
        lambda files, root: files.mkdir(f"{root}/no/x", parents=False),
        lambda files, root: files.mkdir(f"{root}/file"),
        lambda files, root: files.rm(f"{root}/missing"),
        lambda files, root: files.copy(f"{root}/missing", f"{root}/x"),
        lambda files, root: files.move(f"{root}/missing", f"{root}/x"),
    ],
)
def test_an_operation_that_fails_raises(sandbox, tmp_path, operation):
    (tmp_path / "file").write_text("file")

    with pytest.raises(OSError, match="Could not"):
        operation(sandbox.files, tmp_path.as_posix())


def test_a_sandbox_that_cannot_run_the_code_raises(sandbox, monkeypatch):
    monkeypatch.setattr(
        sandbox,
        "run_code",
        lambda *args, **kwargs: ExecutionResult(execution_ok=False, execution_error="gone"),
    )

    with pytest.raises(SandboxExecutionError, match="gone"):
        sandbox.files.write("x", "text")


def test_removing_a_directory_recursively_still_accepts_a_missing_one(sandbox, tmp_path):
    sandbox.files.rm(str(tmp_path / "missing"), recursive=True)
