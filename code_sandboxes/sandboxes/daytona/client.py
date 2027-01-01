# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""The Daytona client every part of this package goes through.

The sandbox, its manager, the contents builds and the environment builder all
talk to the v2 API of Daytona, with the same credentials and the same
refusals, so both are said once, here.

Two ways of authenticating, and no third: an API key (``DAYTONA_API_KEY``), or
a JWT with the PROJECT it acts in (``DAYTONA_JWT_TOKEN`` and
``DAYTONA_PROJECT_ID``). The address of the API is the SDK's own, which
``DAYTONA_V2_API_URL`` overrides.
"""

from __future__ import annotations

import asyncio
import contextvars
import os
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from ...exceptions import SandboxConfigurationError

T = TypeVar("T")

#: How long a stop or a delete waits for Daytona to say it is done, in seconds.
#: The request itself is accepted before the wait begins.
STOP_TIMEOUT = 20.0

#: Arguments Daytona v2 has no use for, and what each became. Refused rather
#: than ignored: a sandbox in another region than the one asked for, or from
#: another image, looks like one that started.
REMOVED_ARGUMENTS: Mapping[str, str] = {
    "api_url": (
        "the SDK knows the address of the v2 API; set DAYTONA_V2_API_URL only to override it"
    ),
    "target": "pass region=",
    "organization_id": "a JWT acts in a project: pass project_id=, or set DAYTONA_PROJECT_ID",
    "snapshot": (
        "what a sandbox starts from is an image in Daytona v2: pass image= with its name or its id"
    ),
}

#: The same, for what used to be read from the environment.
REMOVED_VARIABLES: Mapping[str, str] = {
    "DAYTONA_API_URL": (
        "unset it; the SDK knows the address of the v2 API, and DAYTONA_V2_API_URL overrides it"
    ),
    "DAYTONA_TARGET": "unset it, and pass region= for a region other than the project's own",
}


def refuse_removed_arguments(arguments: Mapping[str, Any]) -> None:
    """Refuse the first argument Daytona v2 no longer takes, saying what replaces it."""
    for name, instead in REMOVED_ARGUMENTS.items():
        if arguments.get(name) is not None:
            raise SandboxConfigurationError(f"{name}= is not a Daytona v2 setting: {instead}.")


def import_daytona() -> Any:
    """The Daytona SDK, which has to be a 2.x."""
    try:
        import daytona
        from daytona import v2  # noqa: F401
    except ImportError as exc:
        raise SandboxConfigurationError(
            "daytona 2.x is required for a Daytona sandbox. Install it with: "
            "pip install code-sandboxes[daytona]"
        ) from exc
    return daytona


def connect(
    *,
    api_key: str | None = None,
    jwt_token: str | None = None,
    project_id: str | None = None,
) -> Any:
    """A Daytona client, from what is given and from the environment for the rest.

    No request is made here: a key that is refused is refused by the first call
    that uses it. What can be told without asking is told at once.
    """
    for name, instead in REMOVED_VARIABLES.items():
        if os.environ.get(name):
            raise SandboxConfigurationError(f"{name} is not a Daytona v2 setting: {instead}.")
    daytona = import_daytona()
    if api_key:
        return daytona.Daytona(daytona.DaytonaConfig(api_key=api_key))
    token = jwt_token
    if not token and not os.environ.get("DAYTONA_API_KEY"):
        token = os.environ.get("DAYTONA_JWT_TOKEN")
    if token:
        project = project_id or os.environ.get("DAYTONA_PROJECT_ID")
        if not project:
            raise SandboxConfigurationError(
                "A Daytona JWT acts in a project: pass project_id=, or set DAYTONA_PROJECT_ID."
            )
        return daytona.Daytona(daytona.DaytonaConfig(jwt_token=token, project_id=project))
    if not os.environ.get("DAYTONA_API_KEY"):
        raise SandboxConfigurationError(
            "No Daytona credentials: set DAYTONA_API_KEY, or pass api_key=."
        )
    return daytona.Daytona()


def outside_loop(call: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Make a blocking SDK call, from a thread that may be running an event loop.

    The synchronous client refuses to be called where a loop is running, which
    is every cell of a notebook and every async handler. Those callers asked
    for a blocking call and get one, made on a thread beside theirs.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return call(*args, **kwargs)
    context = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="daytona") as pool:
        return pool.submit(context.run, call, *args, **kwargs).result()
