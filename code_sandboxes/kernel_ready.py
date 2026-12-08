# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""Kernel readiness synchronization for Jupyter kernel clients."""

from __future__ import annotations

import math
from typing import Any

from .exceptions import SandboxConnectionError, SandboxTimeoutError

#: Default timeout (seconds) when waiting for a Jupyter server or kernel to become ready.
DEFAULT_STARTUP_TIMEOUT = 30.0


def wait_for_kernel_ready(
    client: Any,
    timeout: float | None = None,
    *,
    server_url: str | None = None,
) -> None:
    """Wait until the kernel client's IOPub channel is confirmed connected.

    Jupyter's IOPub channel is a ZeroMQ PUB/SUB socket (exposed over WebSocket by
    Jupyter Server): messages published before the client's subscription is live
    are silently dropped. ``JupyterKernelClient.start()`` only opens the
    transport channels and returns before the IOPub subscription is ready, so
    an immediate ``execute()`` on a fresh kernel can lose initial ``stream`` or
    ``display_data`` outputs.

    ``client.wait_for_ready(timeout=...)`` waits for heartbeat, sends
    ``kernel_info_request`` until both a reply and an IOPub message arrive, and
    flushes IOPub.

    If ``client`` does not provide a callable ``wait_for_ready`` (for example,
    test doubles or foreign clients), this helper does nothing.

    Args:
        client: A kernel client instance (typically ``JupyterKernelClient``).
        timeout: Maximum seconds to wait for readiness. Uses
            :data:`DEFAULT_STARTUP_TIMEOUT` when ``None``.
        server_url: Optional server URL used when constructing
            :class:`~code_sandboxes.exceptions.SandboxConnectionError`.

    Raises:
        SandboxTimeoutError: If waiting for kernel readiness times out.
        SandboxConnectionError: If the kernel dies or fails to answer heartbeats.
    """
    ready = getattr(client, "wait_for_ready", None)
    if not callable(ready):
        return

    effective_timeout = DEFAULT_STARTUP_TIMEOUT if timeout is None else timeout
    # jupyter-kernel-client <= 1.1.1 formats timeout with ":d" in error messages,
    # which raises ValueError on floats; pass a rounded-up int while keeping the
    # float effective_timeout in our own error messages.
    client_timeout = math.ceil(effective_timeout)
    try:
        ready(timeout=client_timeout)
    except TimeoutError as exc:
        raise SandboxTimeoutError(
            effective_timeout,
            f"Timed out waiting for kernel IOPub channel after {effective_timeout}s: {exc}",
        ) from exc
    except RuntimeError as exc:
        url = server_url or getattr(client, "server_url", None) or ""
        raise SandboxConnectionError(
            url,
            f"Kernel failed to become ready{f' at {url}' if url else ''}: {exc}",
        ) from exc
