# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""The client says the provider's own id of its sandbox: what ends or reattaches it later."""

from __future__ import annotations

from types import SimpleNamespace

from code_sandboxes.client import CodeSandboxClient


def _client(sandbox_id):
    sandbox = SimpleNamespace(
        sandbox_id=sandbox_id,
        config=SimpleNamespace(variant="e2b"),
        info=SimpleNamespace(metadata={"kernel_id": "kernel-1"}),
    )
    return CodeSandboxClient.__new__(CodeSandboxClient), sandbox


def test_the_provider_s_id_is_the_sandbox_s_never_its_kernel_s():
    client, sandbox = _client("e2b-sandbox-77")
    client._sandbox = sandbox
    assert client.provider_sandbox_id == "e2b-sandbox-77"
    # `id` stays the execution backend's (its kernel), as before.
    assert client.id == "kernel-1"


def test_none_before_the_provider_answered():
    client, sandbox = _client(None)
    client._sandbox = sandbox
    assert client.provider_sandbox_id is None
