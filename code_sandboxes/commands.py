# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""Command execution for sandboxes."""

import json
import time
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .base import Sandbox


#: Frames the JSON a `run()` prints from inside the sandbox, so the result can
#: be picked out of stdout that the command itself may also have written to.
_ENVELOPE_START = "<<code-sandboxes:command-result>>"
_ENVELOPE_END = "<</code-sandboxes:command-result>>"

#: How long to wait before asking a running process for more output.
_OUTPUT_POLL_SECONDS = 0.1


@dataclass
class CommandResult:
    """Result of a command execution.

    Attributes:
        exit_code: The command's exit code.
        stdout: Standard output content.
        stderr: Standard error content.
        duration: Execution duration in seconds.
    """

    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    duration: float = 0.0

    @property
    def success(self) -> bool:
        """Whether the command succeeded (exit code 0)."""
        return self.exit_code == 0

    def __repr__(self) -> str:
        return (
            f"CommandResult(exit_code={self.exit_code}, stdout_len={len(self.stdout)}, "
            f"stderr_len={len(self.stderr)})"
        )


@dataclass
class ProcessHandle:
    """Handle for a running process.

    Similar to Modal's ContainerProcess interface.

    Attributes:
        pid: Process ID (if available).
        command: The command being executed.
    """

    sandbox: "Sandbox"
    command: str
    pid: Optional[int] = None
    _process_var: str = ""
    _completed: bool = False
    _exit_code: Optional[int] = None
    _stdout_buffer: list[str] = field(default_factory=list)
    _stderr_buffer: list[str] = field(default_factory=list)
    _output_ended: bool = False

    def __post_init__(self):
        self._process_var = f"__proc_{id(self)}__"

    @property
    def stdout(self) -> Iterator[str]:
        """Stream stdout lines.

        Yields:
            Lines from stdout as they become available.
        """
        yield from self._stream(self._stdout_buffer)

    @property
    def stderr(self) -> Iterator[str]:
        """Stream stderr lines.

        Yields:
            Lines from stderr as they become available.
        """
        yield from self._stream(self._stderr_buffer)

    def _stream(self, buffer: list[str]) -> Iterator[str]:
        """Yield the lines of a buffer, and those still to come, until the output ends."""
        sent = 0
        while True:
            self._fetch_output()
            while sent < len(buffer):
                yield buffer[sent]
                sent += 1
            if self._output_ended:
                return
            time.sleep(_OUTPUT_POLL_SECONDS)

    def _fetch_output(self) -> None:
        """Bring over the lines the process has written since the last fetch."""
        if self._output_ended:
            return
        # `ended` is read before the lines, so that none comes after it.
        execution = self.sandbox.run_code(f"""
__proc_output__ = {{'ended': not any(t.is_alive() for t in {self._process_var}.readers)}}
__proc_output__['stdout'] = {self._process_var}.stdout_lines[{len(self._stdout_buffer)}:]
__proc_output__['stderr'] = {self._process_var}.stderr_lines[{len(self._stderr_buffer)}:]
""")
        if not execution.execution_ok or execution.code_error:
            # The process did not start, or its session is gone: nothing more comes.
            self._output_ended = True
            return
        output = self.sandbox.get_variable("__proc_output__")
        self._stdout_buffer.extend(output["stdout"])
        self._stderr_buffer.extend(output["stderr"])
        self._output_ended = output["ended"]

    def read_stdout(self) -> str:
        """Read all stdout content, waiting until the process has closed it.

        Returns:
            All stdout content as a string.
        """
        return "\n".join(self.stdout)

    def read_stderr(self) -> str:
        """Read all stderr content, waiting until the process has closed it.

        Returns:
            All stderr content as a string.
        """
        return "\n".join(self.stderr)

    def wait(self, timeout: Optional[float] = None) -> int:
        """Wait for the process to complete.

        Args:
            timeout: Maximum time to wait in seconds.

        Returns:
            The exit code.
        """
        if self._completed:
            return self._exit_code or 0

        self.sandbox.run_code(f"""
{self._process_var}.wait()
__exit_code__ = {self._process_var}.returncode
""")
        self._exit_code = self.sandbox.get_variable("__exit_code__")
        self._completed = True
        return self._exit_code

    def poll(self) -> Optional[int]:
        """Check if the process has completed.

        Returns:
            Exit code if completed, None otherwise.
        """
        if self._completed:
            return self._exit_code

        self.sandbox.run_code(f"""
__poll_result__ = {self._process_var}.poll()
""")
        result = self.sandbox.get_variable("__poll_result__")
        if result is not None:
            self._exit_code = result
            self._completed = True
        return result

    def terminate(self) -> None:
        """Terminate the process."""
        self.sandbox.run_code(f"""
try:
    {self._process_var}.terminate()
except:
    pass
""")
        self._completed = True

    def kill(self) -> None:
        """Kill the process forcefully."""
        self.sandbox.run_code(f"""
try:
    {self._process_var}.kill()
except:
    pass
""")
        self._completed = True

    @property
    def returncode(self) -> Optional[int]:
        """Get the return code if process has completed."""
        if self._completed:
            return self._exit_code
        return self.poll()


class SandboxCommands:
    """Command execution for a sandbox.

    Provides terminal command execution.

    Example:
        with Sandbox.create() as sandbox:
            # Run a simple command
            result = sandbox.commands.run("ls -la")
            print(result.stdout)

            # Run with streaming
            process = sandbox.commands.exec("python", "-c", "print('hello')")
            for line in process.stdout:
                print(line)
    """

    def __init__(self, sandbox: "Sandbox"):
        """Initialize command operations for a sandbox.

        Args:
            sandbox: The sandbox instance.
        """
        self._sandbox = sandbox

    def run(
        self,
        command: str,
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
        shell: bool = True,
    ) -> CommandResult:
        """Run a command and wait for completion.

        Args:
            command: The command to run.
            cwd: Working directory.
            env: Environment variables.
            timeout: Timeout in seconds.
            shell: Whether to run through shell.

        Returns:
            CommandResult with exit code, stdout, stderr.
        """
        start_time = time.time()

        # Build the subprocess code
        env_str = f", env={{**os.environ, **{env!r}}}" if env else ""
        cwd_str = f", cwd={cwd!r}" if cwd else ""
        timeout_str = f", timeout={timeout}" if timeout else ""

        code = f"""
import subprocess
import os

try:
    __cmd_result__ = subprocess.run(
        {command!r},
        shell={shell},
        capture_output=True,
        text=True{cwd_str}{env_str}{timeout_str}
    )
    __cmd_output__ = {{
        'exit_code': __cmd_result__.returncode,
        'stdout': __cmd_result__.stdout,
        'stderr': __cmd_result__.stderr,
    }}
except subprocess.TimeoutExpired:
    __cmd_output__ = {{
        'exit_code': -1,
        'stdout': '',
        'stderr': 'Command timed out',
    }}
except Exception as e:
    __cmd_output__ = {{
        'exit_code': -1,
        'stdout': '',
        'stderr': str(e),
    }}
import json as __cmd_json__
print({_ENVELOPE_START!r} + __cmd_json__.dumps(__cmd_output__) + {_ENVELOPE_END!r})
"""

        execution = self._sandbox.run_code(code, timeout=timeout)

        if not execution.execution_ok:
            return CommandResult(
                exit_code=-1,
                stdout="",
                stderr=execution.execution_error or "Sandbox execution failed",
                duration=time.time() - start_time,
            )

        # The result travels back on **stdout**, framed, rather than through a
        # variable read. Every provider returns the output of the code it ran;
        # not every provider can read a variable out of its kernel afterwards
        # — Modal cannot, and answered every `run_command` with `exit_code=-1`
        # and a message about session variables. The live matrix, run for the
        # first time, failed on it for every command it sent there.
        printed = "".join(message.line for message in execution.logs.stdout)
        start = printed.rfind(_ENVELOPE_START)
        end = printed.rfind(_ENVELOPE_END)
        if start < 0 or end < start:
            return CommandResult(
                exit_code=-1,
                stdout=printed,
                stderr="the command ran but its result envelope was not found in the output",
                duration=time.time() - start_time,
            )
        try:
            result = json.loads(printed[start + len(_ENVELOPE_START) : end])
            return CommandResult(
                exit_code=int(result["exit_code"]),
                stdout=str(result["stdout"]),
                stderr=str(result["stderr"]),
                duration=time.time() - start_time,
            )
        except Exception as e:
            return CommandResult(
                exit_code=-1,
                stdout="",
                stderr=str(e),
                duration=time.time() - start_time,
            )

    def exec(
        self,
        *args: str,
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> ProcessHandle:
        """Execute a command with streaming output.

        Unlike `run()`, this returns immediately with a ProcessHandle
        that can be used to stream output and wait for completion.

        Args:
            *args: Command and arguments.
            cwd: Working directory.
            env: Environment variables.
            timeout: Timeout in seconds.

        Returns:
            ProcessHandle for the running process.
        """
        command = " ".join(args)
        process = ProcessHandle(sandbox=self._sandbox, command=command)

        # Start the subprocess
        env_str = f", env={{**os.environ, **{env!r}}}" if env else ""
        cwd_str = f", cwd={cwd!r}" if cwd else ""

        # Both pipes are read from the start, in threads: a process whose pipe is
        # full stops until somebody reads it, and would never end.
        code = f"""
import subprocess
import os
import threading

{process._process_var} = subprocess.Popen(
    {list(args)!r},
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    errors='replace'{cwd_str}{env_str}
)

def __read_lines__(stream, lines):
    for line in stream:
        lines.append(line.rstrip('\\n'))

{process._process_var}.stdout_lines = []
{process._process_var}.stderr_lines = []
{process._process_var}.readers = [
    threading.Thread(target=__read_lines__, args=pipe, daemon=True)
    for pipe in (
        ({process._process_var}.stdout, {process._process_var}.stdout_lines),
        ({process._process_var}.stderr, {process._process_var}.stderr_lines),
    )
]
for __reader__ in {process._process_var}.readers:
    __reader__.start()
__proc_pid__ = {process._process_var}.pid
"""

        self._sandbox.run_code(code)
        with suppress(Exception):
            process.pid = self._sandbox.get_variable("__proc_pid__")

        return process

    def spawn(
        self,
        command: str,
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
    ) -> ProcessHandle:
        """Spawn a background process.

        The process runs in the background and doesn't block.

        Args:
            command: The command to run.
            cwd: Working directory.
            env: Environment variables.

        Returns:
            ProcessHandle for the background process.
        """
        return self.exec(*command.split(), cwd=cwd, env=env)

    def run_script(
        self,
        script: str,
        interpreter: str = "/bin/bash",
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> CommandResult:
        """Run a script with the specified interpreter.

        Args:
            script: The script content.
            interpreter: Script interpreter path.
            cwd: Working directory.
            env: Environment variables.
            timeout: Timeout in seconds.

        Returns:
            CommandResult with exit code, stdout, stderr.
        """
        start_time = time.time()

        env_str = f", env={{**os.environ, **{env!r}}}" if env else ""
        cwd_str = f", cwd={cwd!r}" if cwd else ""
        timeout_str = f", timeout={timeout}" if timeout else ""

        code = f"""
import subprocess
import os

try:
    __script_result__ = subprocess.run(
        [{interpreter!r}, '-c', {script!r}],
        capture_output=True,
        text=True{cwd_str}{env_str}{timeout_str}
    )
    __script_output__ = {{
        'exit_code': __script_result__.returncode,
        'stdout': __script_result__.stdout,
        'stderr': __script_result__.stderr,
    }}
except subprocess.TimeoutExpired:
    __script_output__ = {{
        'exit_code': -1,
        'stdout': '',
        'stderr': 'Script execution timed out',
    }}
except Exception as e:
    __script_output__ = {{
        'exit_code': -1,
        'stdout': '',
        'stderr': str(e),
    }}
"""

        execution = self._sandbox.run_code(code, timeout=timeout)

        if not execution.execution_ok:
            return CommandResult(
                exit_code=-1,
                stdout="",
                stderr=execution.execution_error or "Sandbox execution failed",
                duration=time.time() - start_time,
            )

        try:
            result = self._sandbox.get_variable("__script_output__")
            return CommandResult(
                exit_code=result["exit_code"],
                stdout=result["stdout"],
                stderr=result["stderr"],
                duration=time.time() - start_time,
            )
        except Exception as e:
            return CommandResult(
                exit_code=-1,
                stdout="",
                stderr=str(e),
                duration=time.time() - start_time,
            )

    def install_system_packages(
        self,
        packages: list[str],
        package_manager: str = "apt-get",
        timeout: float = 300,
    ) -> CommandResult:
        """Install system packages.

        Args:
            packages: List of package names.
            package_manager: Package manager to use (apt-get, yum, etc.).
            timeout: Timeout in seconds.

        Returns:
            CommandResult from the installation.
        """
        if package_manager == "apt-get":
            cmd = f"apt-get update && apt-get install -y {' '.join(packages)}"
        elif package_manager == "yum":
            cmd = f"yum install -y {' '.join(packages)}"
        elif package_manager == "apk":
            cmd = f"apk add {' '.join(packages)}"
        else:
            cmd = f"{package_manager} install {' '.join(packages)}"

        return self.run(cmd, timeout=timeout)
