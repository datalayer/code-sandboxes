# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""The canonical Environment specification, ``environments.datalayer.io/v1alpha1``.

A user writes one of these; it is resolved once into a lock and compiled into
a build request for every variant. Users never write four provider
definitions. The models below are the specification — the JSON Schema is
exported from them, and the TypeScript types are generated from that — and
:func:`spec_findings` holds every rule a model's types cannot express.

The spec carries no runtime secret. Build secrets are referenced by id and
injected into the build step that needs them; anything in ``env`` that looks
like a credential is refused, with ``buildSecrets`` named as the place for it.

``spec_digest`` is the sha256 of the RFC 8785 serialization of ``spec`` with
its defaults written out, so two specs that mean the same thing hash the
same. It is one half of the build cache key; the lock digest and the resolved
base digest are the others.
"""

from __future__ import annotations

import base64
import json
import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_serializer
from pydantic.alias_generators import to_camel

from .bases import APPROVED_BASES, ApprovedBase
from .canonical import canonical_digest
from .contract import SANDBOX_CONTRACT_V1, SUPPORTED_CONTRACTS
from .errors import (
    CAPABILITY_UNSUPPORTED,
    POLICY_DENIED,
    PUBLICATION_BLOCKED,
    SPEC_INVALID,
    EnvironmentsError,
    ErrorCode,
)
from .image_import import (
    DEFAULT_ALLOWED_REGISTRIES,
    image_registry_allowed,
    parse_image_reference,
)
from .lifecycle import VersionState
from .policy import UNRESTRICTED_POLICY, EnvironmentsPolicy

__all__ = [
    "API_VERSION",
    "BUILD_SOURCES",
    "GPU_SIZE_CLASSES",
    "KIND",
    "PUBLIC_PACKAGE_INDEX_HOSTS",
    "SIZE_CLASSES",
    "SIZE_CLASS_MACHINES",
    "SUPPORTED_BUILD_SOURCES",
    "VARIANTS",
    "Accelerator",
    "ArtifactStatus",
    "Base",
    "BuildSecret",
    "BuildSpec",
    "Commands",
    "Compatibility",
    "DependencyFileSpec",
    "Environment",
    "EnvironmentSpec",
    "FileEntry",
    "ImageSourceSpec",
    "Language",
    "LockStatus",
    "Metadata",
    "Packages",
    "Platform",
    "PythonPackages",
    "ResourceHints",
    "Resources",
    "SpecFinding",
    "SystemPackages",
    "VariantSet",
    "VersionStatus",
    "assert_publishable",
    "command_names_secret",
    "index_is_public",
    "parse_environment",
    "parse_requirements_txt",
    "publication_findings",
    "spec_digest",
    "spec_findings",
    "validate_environment",
]

API_VERSION = "environments.datalayer.io/v1alpha1"
KIND = "Environment"

#: The Code Sandbox variants an Environment builds for, as ``SandboxVariant`` spells them.
VARIANTS: tuple[str, ...] = ("datalayer", "e2b", "daytona", "modal")

#: The size classes a version runs on (PLAN_ENV.md, D-4); the rate table
#: that prices them lives with the services.
SIZE_CLASSES: tuple[str, ...] = ("small", "medium", "large", "gpu-small", "gpu-large")
GPU_SIZE_CLASSES: tuple[str, ...] = ("gpu-small", "gpu-large")

#: The CPUs and the memory, in GiB, a CPU size class gives; the services launch
#: a runtime of the class with the same. A GPU class has none of its own: what
#: comes with a GPU is its provider's to say.
SIZE_CLASS_MACHINES: Mapping[str, tuple[float, float]] = {
    "small": (1, 2),
    "medium": (4, 8),
    "large": (8, 16),
}

BUILD_SOURCES: tuple[str, ...] = (
    "packages",
    "dependencyFile",
    "dockerfile",
    "image",
    "foreignDockerfile",
)
#: What builds today.
SUPPORTED_BUILD_SOURCES: tuple[str, ...] = BUILD_SOURCES
#: The sources that start from an image Datalayer did not approve, so the
#: pipeline layers the contract on top of it at build.
FOREIGN_SOURCES: tuple[str, ...] = ("image", "foreignDockerfile")
#: The sources whose base is not `spec.base`.
FOREIGN_OR_AUTHORED_SOURCES: tuple[str, ...] = (*FOREIGN_SOURCES, "dockerfile")
SUPPORTED_PACKAGE_MANAGERS: tuple[str, ...] = ("uv", "pip")
#: `requirements.txt` and `pyproject.toml`/`uv.lock` are archived on the
#: version they resolved (E3-01); this bounds what a spec may carry inline,
#: matching a single file's own cap (`MAX_FILE_BYTES`, below).
MAX_DEPENDENCY_FILE_BYTES = 1024 * 1024

RESERVED_NAME_PREFIXES: tuple[str, ...] = ("datalayer-", "dl-", "kube-", "system-")
MAX_NAME_LENGTH = 63
MAX_FILES = 32
MAX_FILE_BYTES = 1024 * 1024
MAX_FILES_TOTAL_BYTES = 8 * 1024 * 1024
MAX_POST_INSTALL_COMMANDS = 32
FILE_CONTENT_SCHEMES: tuple[str, ...] = ("blob", "https", "s3")

_NAME = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_APT_PACKAGE = re.compile(r"^[a-z0-9][a-z0-9+.-]+(=[A-Za-z0-9.+~:-]+)?$")
_REGION = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_CREDENTIAL_NAME = re.compile(
    r"(^|_)(token|secret|password|passwd|pwd|apikey|api_key|accesskey|access_key|"
    r"privatekey|private_key|credential|credentials)($|_)",
    re.IGNORECASE,
)
_CREDENTIAL_VALUE = re.compile(
    r"AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,}"
    r"|sk-[A-Za-z0-9_-]{20,}|xox[abpr]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+|dlsec_[0-9A-Za-z]+"
)
_URL_CREDENTIALS = re.compile(r"^[a-z][a-z0-9+.-]*://[^/@\s]+:[^/@\s]*@", re.IGNORECASE)
#: A control character in an `env` value: the Dockerfile `ENV` line it
#: becomes is one line, and an embedded newline ends it and starts another
#: instruction of the value's own choosing (found on PR #27's Copilot review).
_CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f]")


class _Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class Metadata(_Model):
    #: Unique per owner: a DNS-1123 label, without a reserved prefix.
    name: str
    title: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)


class Language(_Model):
    name: Literal["python"] = "python"
    #: ``major.minor``; must be what the base provides, never silently replaced.
    version: str = Field(pattern=r"^3\.\d+$")


class Base(_Model):
    ref: str
    channel: str


class Platform(_Model):
    architecture: Literal["linux/amd64"] = "linux/amd64"


#: The package indexes D-12 counts as public: a version may be published only
#: when every index it resolves from is one of these, since a private index is
#: reached with a credential the public does not hold. Matched on host, so the
#: trailing `/simple` or its absence never decides it. `pypi.org` is the index;
#: `files.pythonhosted.org` is where its wheels are served from.
PUBLIC_PACKAGE_INDEX_HOSTS = frozenset({"pypi.org", "files.pythonhosted.org"})


def _package_index_host(url: str) -> str:
    """The host an index URL names, lower-cased and without its port, or `""`."""
    from urllib.parse import urlsplit

    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def index_is_public(url: str) -> bool:
    """Whether an index URL is one D-12 lets a published version resolve from."""
    return _package_index_host(url) in PUBLIC_PACKAGE_INDEX_HOSTS


#: The conda channels D-12 counts as public: a published conda version
#: (E3-02's ``dependencyFile``) may resolve only from these, since a private
#: channel is reached with a token no public reader holds — the same boundary
#: :data:`PUBLIC_PACKAGE_INDEX_HOSTS` draws for pip indexes. The bare names
#: anaconda.org serves openly, and the hosts a channel URL may name; any other
#: name or host is private and blocks publication.
PUBLIC_CONDA_CHANNELS = frozenset(
    {
        "conda-forge",
        "bioconda",
        "defaults",
        "nodefaults",
        "main",
        "r",
        "anaconda",
        "pkgs/main",
        "pkgs/r",
        "msys2",
    }
)
PUBLIC_CONDA_CHANNEL_HOSTS = frozenset({"conda.anaconda.org", "repo.anaconda.com", "anaconda.org"})


def channel_is_public(channel: str) -> bool:
    """Whether a conda channel is one D-12 lets a published version resolve from.

    A channel is a URL, whose host must be a public conda host, or a bare name,
    which is public only when it is one of the well-known open channels — an
    unlisted name (say a private org's) is treated as private, since a bare name
    on anaconda.org may still need a token the public does not have.
    """
    text = channel.strip()
    if not text:
        return True
    if "://" in text:
        return _package_index_host(text) in PUBLIC_CONDA_CHANNEL_HOSTS
    return text.lower() in PUBLIC_CONDA_CHANNELS


class PythonPackages(_Model):
    manager: Literal["uv", "pip", "conda"] = "uv"
    dependencies: list[str] = Field(default_factory=list)
    #: Merged under Datalayer's protected constraints, which win.
    constraints: list[str] = Field(default_factory=list)
    indexes: list[str] = Field(default_factory=lambda: ["https://pypi.org/simple"])


class SystemPackages(_Model):
    apt: list[str] = Field(default_factory=list)


class Packages(_Model):
    python: PythonPackages = Field(default_factory=PythonPackages)
    system: SystemPackages = Field(default_factory=SystemPackages)


class FileEntry(_Model):
    path: str
    content_ref: str
    size_bytes: int | None = Field(default=None, ge=0)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class ContentsBuildEntry(_Model):
    """One immutable file the Environment bakes from an external source.

    Unlike ``files`` — which a user uploads, referenced by ``contentRef`` — a
    ``contentsBuild`` entry names an external ``source`` URL fetched at build
    time and verified against ``sha256`` (required: the build verifies every
    byte it bakes). Both are baked the same way, into every provider artifact.
    """

    source: str
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int | None = Field(default=None, ge=0)


class Commands(_Model):
    post_install: list[str] = Field(default_factory=list)


class BuildSecret(_Model):
    id: str = Field(pattern=r"^dlsec_[0-9A-Za-z]+$")
    mount_as: Literal["env", "file"] = "env"
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")


def command_names_secret(command: str, secret: BuildSecret) -> bool:
    """Whether one ``postInstall`` command names ``secret``, so its step gets the mount (E3-05).

    A command names a secret when the secret's name is in it as a whole word:
    ``$PIP_TOKEN``, ``${PIP_TOKEN}``, ``--key-env PIP_TOKEN`` or
    ``/run/secrets/netrc``. A secret is mounted on exactly the steps that name
    it (§4.1), so a command that reads none holds none.
    """
    word = rf"(?<![A-Za-z0-9_.-]){re.escape(secret.name)}(?![A-Za-z0-9_.-])"
    return re.search(word, command) is not None


class Accelerator(_Model):
    type: str
    count: int = Field(default=1, ge=1)
    cuda: str | None = None


class ResourceHints(_Model):
    cpu: float | None = Field(default=None, gt=0)
    memory_gi: float | None = Field(default=None, gt=0)
    disk_gi: float | None = Field(default=None, gt=0)


class Resources(_Model):
    size_class: str = "small"
    accelerator: Literal["none"] | Accelerator = "none"
    hints: ResourceHints = Field(default_factory=ResourceHints)

    def machine(self) -> tuple[float | None, float | None]:
        """The CPUs and the memory in GiB asked for: a hint where there is one,
        and otherwise what the size class gives. `None` leaves it to the provider."""
        cpu, memory_gi = SIZE_CLASS_MACHINES.get(self.size_class, (None, None))
        return self.hints.cpu or cpu, self.hints.memory_gi or memory_gi


class VariantSet(_Model):
    required: list[str] = Field(default_factory=lambda: ["datalayer"])
    optional: list[str] = Field(default_factory=list)


class Compatibility(_Model):
    variants: VariantSet = Field(default_factory=VariantSet)
    regions: list[str] = Field(default_factory=list)


class DependencyFileSpec(_Model):
    """A `requirements.txt`, a `pyproject.toml` with its `uv.lock`, or a conda
    `environment.yml` (E3-01, E3-02).

    ``requirements`` resolves the way ``packages`` does — the protected
    constraints merged in, the same solve. ``pyproject`` does not resolve at
    all: its own ``uv.lock`` is verified against the current
    ``pyproject.toml`` and exported, never re-solved, because a lock the
    author already made is the whole point of bringing one. ``conda`` resolves
    the ``environment.yml`` in its own ``micromamba`` solve into an explicit
    lock, with the protected constraints merged over its ``pip:`` layer.
    """

    source_format: Literal["requirements", "pyproject", "conda"] = "requirements"
    #: The `requirements.txt`, `pyproject.toml` or conda `environment.yml` text.
    content: str = ""
    #: The `uv.lock` text. Required, and only meaningful, for `pyproject`.
    lock_content: str = ""


class ContextFile(_Model):
    """One file of an inline build context."""

    path: str
    content_base64: str
    executable: bool = False


class DockerfileSpec(_Model):
    """The Dockerfile a `dockerfile`-sourced version builds from (E3-03).

    Inline, the way ``DependencyFileSpec`` carries a ``requirements.txt``: a
    file the author brings lives in the spec, so ``check_dockerfile`` and
    every variant's capability report can read it **before** anything is
    queued — which is the whole point of refusing an instruction a variant
    does not implement at ``validate`` rather than halfway through a build.

    The build *context* — the extra files a ``COPY`` needs — is the separate
    upload E3-03 describes, bounded and checked by ``validate_build_context``.
    A Dockerfile with no context is the common case and needs no upload at
    all.
    """

    #: The Dockerfile text.
    content: str = ""
    #: The files its `COPY`s read, for a `foreignDockerfile`: inline, so the
    #: spec's digest covers them, and bounded for it.
    context: list[ContextFile] | None = None

    @model_serializer(mode="wrap")
    def _no_empty_context(self, handler: Any) -> dict[str, Any]:
        """Leave `context` out when there is none: a spec's digest does not move."""
        dumped = handler(self)
        if self.context is None:
            dumped.pop("context", None)
        return dumped


class ImageSourceSpec(_Model):
    """An existing OCI image, imported as the build's base (E3-04).

    ``docker.io/library/python:3.12-slim-bookworm``, or pinned by digest —
    resolution pins whichever is given to a digest (D-9), the same way an
    approved base is. Only a registry in ``image_import``'s allowlist is
    accepted while this is public-registries only; ``spec.base`` is not
    validated against the approved bases for this source, since the image
    replaces it.

    ``credentialSecretId`` names a private registry's credential the same
    way ``BuildSecret.id`` names a build secret — a spec may reference one,
    which is what lets a registry outside the public allowlist through
    ``spec_findings`` at all. Nothing yet resolves it into a real credential
    to pull with: that is E3-05's mechanism (build secrets), not built for
    anything today, so a spec that references one still fails at the
    registry, honestly, rather than pretend private registries work.
    """

    reference: str = ""
    credential_secret_id: str | None = Field(default=None, pattern=r"^dlsec_[0-9A-Za-z]+$")


class BuildSpec(_Model):
    #: `foreignDockerfile` is a Dockerfile `FROM` an image Datalayer did not
    #: approve, in the registries an `image` source may import from; like an
    #: `image`, it gets the contract layered on top at build.
    source: Literal["packages", "dependencyFile", "dockerfile", "image", "foreignDockerfile"] = (
        "packages"
    )
    dependency_file: DependencyFileSpec | None = None
    dockerfile: DockerfileSpec | None = None
    image: ImageSourceSpec | None = None


class EnvironmentSpec(_Model):
    contract: str = SANDBOX_CONTRACT_V1.version
    language: Language
    base: Base
    platform: Platform = Field(default_factory=Platform)
    packages: Packages = Field(default_factory=Packages)
    files: list[FileEntry] = Field(default_factory=list)
    contents_build: list[ContentsBuildEntry] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    commands: Commands = Field(default_factory=Commands)
    build_secrets: list[BuildSecret] = Field(default_factory=list)
    resources: Resources = Field(default_factory=Resources)
    compatibility: Compatibility = Field(default_factory=Compatibility)
    build: BuildSpec = Field(default_factory=BuildSpec)


class Environment(_Model):
    api_version: Literal["environments.datalayer.io/v1alpha1"] = API_VERSION
    kind: Literal["Environment"] = KIND
    metadata: Metadata
    spec: EnvironmentSpec


# --- The status a version carries: system-owned, never user-authored -------------


class LockStatus(_Model):
    ref: str
    digest: str
    resolved_at: str
    python_version: str
    package_count: int = Field(ge=0)


class ArtifactStatus(_Model):
    ref: str
    state: str


class VersionStatus(_Model):
    version: int = Field(ge=1)
    spec_digest: str
    lock: LockStatus | None = None
    resolved_bases: dict[str, str] = Field(default_factory=dict)
    artifacts: dict[str, ArtifactStatus] = Field(default_factory=dict)
    burning_rate: float | None = None
    state: VersionState = VersionState.DRAFT


# --- Rules the types cannot hold ------------------------------------------------


@dataclass(frozen=True)
class SpecFinding:
    """One problem with a spec: where, what, and under which code."""

    field: str
    message: str
    code: ErrorCode = SPEC_INVALID

    def to_dict(self) -> dict[str, str]:
        return {"field": self.field, "message": self.message, "code": self.code.code}


def _requirement_problem(text: str) -> str | None:
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:  # pragma: no cover - packaging ships with pip and jupyter
        return None
    try:
        Requirement(text)
    except InvalidRequirement as error:
        return str(error)
    return None


def _requirement_name(text: str) -> str:
    """The package name a dependency line asks for, or `""` when it cannot be read.

    `_requirement_problem` already refused a line this cannot parse; a
    package-policy check that ran on the same line anyway would raise the
    same problem a second time under a different finding, so this answers
    empty rather than raising and lets the caller skip it.
    """
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:  # pragma: no cover - packaging ships with pip and jupyter
        return ""
    try:
        return Requirement(text).name
    except InvalidRequirement:
        return ""


def _index_findings(field: str, url: str) -> list[SpecFinding]:
    if _URL_CREDENTIALS.match(url):
        return [
            SpecFinding(
                field,
                "carries a credential in its URL; reference the credential in `buildSecrets`",
            )
        ]
    if not url.startswith("https://"):
        return [SpecFinding(field, f"`{url}` is not an https URL")]
    return []


def _same_cuda(asked: str, carried: str) -> bool:
    """Whether a spec's CUDA names the base's: `12` and `12.8` both name 12.8."""
    asked_parts = asked.strip().split(".")
    return carried.strip().split(".")[: len(asked_parts)] == asked_parts


def parse_requirements_txt(text: str) -> list[str]:
    """The requirement lines of a `requirements.txt`, comments and blanks dropped.

    A pip option line (`-r`, `--index-url`, and the like) is not a
    requirement: `requirements.txt` sources take their indexes from
    `spec.packages.python.indexes`, the same field a `packages` source uses,
    so there is one place an index is named, not two that could disagree.
    """
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            continue
        # A `#` is only a comment when whitespace sets it off from what came
        # before — pip's own rule. A direct reference's own `#egg=…` or
        # `#sha256=…` fragment has no whitespace in front of it and is part
        # of the requirement, not a comment to drop.
        line = re.split(r"\s#", line, maxsplit=1)[0].strip()
        if not line or line.startswith("-"):
            continue
        lines.append(line)
    return lines


def _context_findings(context: list[ContextFile]) -> list[SpecFinding]:
    """An inline context: the upload's own rules, and its bound."""
    from .contract import (
        MAX_INLINE_CONTEXT_BYTES,
        RESERVED_CONTEXT_PATHS,
        BuildContextEntry,
        validate_build_context,
    )

    field = "spec.build.dockerfile.context"
    findings: list[SpecFinding] = []
    entries: list[BuildContextEntry] = []
    for item in context:
        try:
            size = len(base64.b64decode(item.content_base64, validate=True))
        except ValueError:
            findings.append(SpecFinding(field, f"`{item.path}` is not base64"))
            continue
        entries.append(BuildContextEntry(path=item.path, size_bytes=size))
        if item.path in RESERVED_CONTEXT_PATHS:
            findings.append(SpecFinding(field, f"`{item.path}` is reserved by the build"))
    findings += [
        SpecFinding(field, f"`{found.path}` {found.message}")
        for found in validate_build_context(entries)
    ]
    if sum(entry.size_bytes for entry in entries) > MAX_INLINE_CONTEXT_BYTES:
        findings.append(
            SpecFinding(field, f"is over the {MAX_INLINE_CONTEXT_BYTES}-byte inline limit")
        )
    return findings


def _foreign_dockerfile_findings(
    dockerfile: DockerfileSpec | None, *, registries: tuple[str, ...]
) -> list[SpecFinding]:
    """A Dockerfile on a foreign base: what the contract refuses, its one base
    held to the list an `image` source is, and no build context."""
    field = "spec.build.dockerfile"
    if dockerfile is None:
        return [SpecFinding(field, "is required when `spec.build.source` is `foreignDockerfile`")]
    if not dockerfile.content.strip():
        return [SpecFinding(f"{field}.content", "is empty; it is the Dockerfile text")]
    from .contract import foreign_dockerfile_findings

    context = dockerfile.context or []
    problems = _context_findings(context)
    return problems + [
        SpecFinding(
            f"{field}.content",
            f"line {finding.line}: {finding.message}",
            finding.code or SPEC_INVALID,
        )
        for finding in foreign_dockerfile_findings(
            dockerfile.content,
            registries=registries,
            context=[item.path for item in context],
        )
    ]


def _dockerfile_findings(dockerfile: DockerfileSpec | None) -> list[SpecFinding]:
    """What a `dockerfile`-sourced version must carry, and what the contract refuses.

    The contract's own refusals are reported here, at `validate`, rather than
    at build time: a `FROM` that is not an approved base, a privileged build,
    the host network, a Docker socket mount, a host bind mount, and every
    instruction §6 does not allow. Each is named with its line, because a
    Dockerfile is somebody's file and "it was refused" is not a reason.
    """
    field = "spec.build.dockerfile"
    if dockerfile is None:
        return [SpecFinding(field, "is required when `spec.build.source` is `dockerfile`")]
    if not dockerfile.content.strip():
        return [SpecFinding(f"{field}.content", "is empty; it is the Dockerfile text")]
    if dockerfile.context is not None:
        return [SpecFinding(f"{field}.context", "is taken by a `foreignDockerfile` source")]
    from .contract import dockerfile_findings_for_build, validate_dockerfile

    # The contract's refusals, then what building it needs on top (E3-03):
    # one approved base named by its channel, and no build context yet. The
    # second set is not the contract's — a variant could honour both — so it
    # is its own list, and a line the contract already refused is not named
    # twice.
    findings = validate_dockerfile(dockerfile.content)
    refused = {finding.line for finding in findings}
    findings += [
        finding
        for finding in dockerfile_findings_for_build(dockerfile.content)
        if finding.line not in refused
    ]
    return [
        SpecFinding(f"{field}.content", f"line {finding.line}: {finding.message}")
        for finding in sorted(findings, key=lambda finding: finding.line)
    ]


def _dependency_file_findings(dependency_file: DependencyFileSpec | None) -> list[SpecFinding]:
    field = "spec.build.dependencyFile"
    if dependency_file is None:
        return [SpecFinding(field, "is required when `spec.build.source` is `dependencyFile`")]
    # `source_format`'s own type is the full set this phase supports, unlike
    # `build.source`: nothing here is valid-but-not-yet-buildable, so there is
    # no gap between what pydantic accepts and what a finding would refuse.
    findings: list[SpecFinding] = []
    if not dependency_file.content.strip():
        name = (
            "pyproject.toml"
            if dependency_file.source_format == "pyproject"
            else "environment.yml"
            if dependency_file.source_format == "conda"
            else "requirements.txt"
        )
        findings.append(SpecFinding(f"{field}.content", f"is empty; it is the {name} text"))
    elif dependency_file.source_format == "requirements":
        for index, requirement in enumerate(parse_requirements_txt(dependency_file.content)):
            problem = _requirement_problem(requirement)
            if problem:
                findings.append(
                    SpecFinding(f"{field}.content[{index}]", f"`{requirement}`: {problem}")
                )
    elif dependency_file.source_format == "conda":
        findings.extend(_conda_environment_findings(dependency_file.content))
    if len(dependency_file.content.encode("utf-8")) > MAX_DEPENDENCY_FILE_BYTES:
        findings.append(
            SpecFinding(f"{field}.content", f"is over {MAX_DEPENDENCY_FILE_BYTES} bytes")
        )
    if dependency_file.source_format == "pyproject":
        if not dependency_file.lock_content.strip():
            findings.append(
                SpecFinding(
                    f"{field}.lockContent", "is empty; a pyproject source brings its own uv.lock"
                )
            )
        elif len(dependency_file.lock_content.encode("utf-8")) > MAX_DEPENDENCY_FILE_BYTES:
            findings.append(
                SpecFinding(f"{field}.lockContent", f"is over {MAX_DEPENDENCY_FILE_BYTES} bytes")
            )
    elif dependency_file.lock_content.strip():
        findings.append(
            SpecFinding(
                f"{field}.lockContent",
                "is only read for a `pyproject` source; a `requirements` or `conda` source "
                "resolves fresh",
            )
        )
    return findings


def _conda_environment_findings(content: str) -> list[SpecFinding]:
    """An `environment.yml`'s own shape, before it reaches the conda solver (E3-02).

    The same validate-before-resolve rule every source follows: a malformed
    `environment.yml` is the version's to fix, and refusing it here — with the
    field the resolver would have named — is cheaper than a solve that fails on
    it after taking a worker.
    """
    from .resolve_conda import parse_conda_environment

    field = "spec.build.dependencyFile.content"
    try:
        parse_conda_environment(content)
    except EnvironmentsError as error:
        return [SpecFinding(error.detail.get("field", field), error.message, error.code)]
    return []


def _image_findings(
    image: ImageSourceSpec | None, *, registries: tuple[str, ...] = DEFAULT_ALLOWED_REGISTRIES
) -> list[SpecFinding]:
    """`registries` is the platform bootstrap, widened with an organization's
    own private ones when its policy names any (E3-06) — never narrowed to
    just the organization's list, since the public bootstrap stays reachable
    whatever an organization's own policy adds, the same reading
    `refuse_unless_allowed`'s own docstring already gives this list."""
    field = "spec.build.image"
    if image is None:
        return [SpecFinding(field, "is required when `spec.build.source` is `image`")]
    if not image.reference.strip():
        return [SpecFinding(f"{field}.reference", "is empty; it names the image to import")]
    try:
        parsed = parse_image_reference(image.reference)
    except EnvironmentsError as error:
        return [SpecFinding(f"{field}.reference", error.message)]
    if not image_registry_allowed(parsed, registries) and not image.credential_secret_id:
        return [
            SpecFinding(
                f"{field}.reference",
                f"`{parsed.registry}` is not an allowed registry; allowed: "
                + ", ".join(registries)
                + ", or reference a credential for a private one",
                POLICY_DENIED,
            )
        ]
    return []


def _organization_findings(
    environment: Environment, policy: EnvironmentsPolicy
) -> list[SpecFinding]:
    """What an organization's own policy denies, beyond the platform's own
    rules above (E3-06). A no-op field by field for a dimension the
    organization has not narrowed — :data:`UNRESTRICTED_POLICY` produces no
    findings here at all, which is every spec's reading until an
    organization writes one.

    Bases and packages are checked against the organization's own list
    alone: an organization can only ever *forbid* an approved base (the
    platform decides which bases exist at all) and there is no platform
    allowlist of packages to widen. Indexes and licences are the same, and
    licences are checked at attestation instead, once the SBOM names which
    package actually carries one (`policy.refuse_unlicensed`) — a spec names
    no licences of its own to check here. Registries are the one dimension
    `_image_findings` widens rather than narrows; see its own docstring.
    """
    findings: list[SpecFinding] = []
    spec = environment.spec
    if (
        spec.build.source not in FOREIGN_OR_AUTHORED_SOURCES
        and policy.allowed_bases is not None
        and not policy.allows("bases", spec.base.ref)
    ):
        findings.append(
            SpecFinding(
                "spec.base.ref",
                f"`{spec.base.ref}` is not an allowed base under this organization's "
                "policy (the approved bases it allows: "
                + (", ".join(policy.allowed_bases) or "(none)")
                + ")",
                POLICY_DENIED,
            )
        )
    if policy.allowed_indexes is not None:
        for index, url in enumerate(spec.packages.python.indexes):
            if not policy.allows("indexes", url):
                findings.append(
                    SpecFinding(
                        f"spec.packages.python.indexes[{index}]",
                        f"`{url}` is not an allowed index under this organization's policy "
                        "(the indexes it allows: "
                        + (", ".join(policy.allowed_indexes) or "(none)")
                        + ")",
                        POLICY_DENIED,
                    )
                )
    if policy.allowed_packages is not None:
        for group_index, requirement in enumerate(spec.packages.python.dependencies):
            name = _requirement_name(requirement)
            if name and not policy.allows("packages", name):
                findings.append(
                    SpecFinding(
                        f"spec.packages.python.dependencies[{group_index}]",
                        f"`{name}` is not an allowed package under this organization's "
                        "policy (the packages it allows: "
                        + (", ".join(policy.allowed_packages) or "(none)")
                        + ")",
                        POLICY_DENIED,
                    )
                )
    return findings


def spec_findings(
    environment: Environment,
    *,
    bases: Mapping[str, ApprovedBase] = APPROVED_BASES,
    policy: EnvironmentsPolicy = UNRESTRICTED_POLICY,
) -> list[SpecFinding]:
    """Every rule of the specification the environment breaks."""
    findings: list[SpecFinding] = []
    spec = environment.spec
    name = environment.metadata.name

    if len(name) > MAX_NAME_LENGTH or not _NAME.match(name):
        findings.append(
            SpecFinding(
                "metadata.name",
                f"`{name}` is not a DNS-1123 label: lowercase letters, digits and `-`, "
                f"at most {MAX_NAME_LENGTH} characters",
            )
        )
    for prefix in RESERVED_NAME_PREFIXES:
        if name.startswith(prefix):
            findings.append(SpecFinding("metadata.name", f"the `{prefix}` prefix is reserved"))

    if spec.contract not in SUPPORTED_CONTRACTS:
        findings.append(
            SpecFinding(
                "spec.contract",
                f"`{spec.contract}` is not a supported contract; supported: "
                + ", ".join(SUPPORTED_CONTRACTS),
                CAPABILITY_UNSUPPORTED,
            )
        )

    # An `image` source brings its own base (E3-04), and a `dockerfile`
    # source's base is the `FROM` its uploaded Dockerfile names (E3-03,
    # validated against the approved bases by `check_dockerfile`, not here):
    # `spec.base` names nothing Datalayer approved for either, so checking it
    # against the table would refuse every one for the reason they exist.
    if spec.build.source not in FOREIGN_OR_AUTHORED_SOURCES:
        base = bases.get(spec.base.ref)
        if base is None:
            findings.append(
                SpecFinding(
                    "spec.base.ref",
                    f"`{spec.base.ref}` is not an approved base; approved: " + ", ".join(bases),
                )
            )
        elif spec.language.version not in base.python_versions:
            findings.append(
                SpecFinding(
                    "spec.language.version",
                    f"Python {spec.language.version} is not what `{base.ref}` provides "
                    f"({', '.join(base.python_versions)}); "
                    "it is validated against the base, not replaced",
                )
            )

    if spec.build.source not in SUPPORTED_BUILD_SOURCES:
        findings.append(
            SpecFinding(
                "spec.build.source",
                f"`{spec.build.source}` is not buildable yet; supported: "
                + ", ".join(SUPPORTED_BUILD_SOURCES),
                CAPABILITY_UNSUPPORTED,
            )
        )
    if spec.build.source == "dependencyFile":
        findings.extend(_dependency_file_findings(spec.build.dependency_file))
    elif spec.build.source == "dockerfile":
        findings.extend(_dockerfile_findings(spec.build.dockerfile))
    elif spec.build.source in FOREIGN_SOURCES:
        registries = (
            DEFAULT_ALLOWED_REGISTRIES + policy.allowed_registries
            if policy.allowed_registries
            else DEFAULT_ALLOWED_REGISTRIES
        )
        if spec.build.source == "image":
            findings.extend(_image_findings(spec.build.image, registries=registries))
        else:
            findings.extend(
                _foreign_dockerfile_findings(spec.build.dockerfile, registries=registries)
            )

    python = spec.packages.python
    if python.manager not in SUPPORTED_PACKAGE_MANAGERS:
        findings.append(
            SpecFinding(
                "spec.packages.python.manager",
                f"`{python.manager}` is not supported yet; supported: "
                + ", ".join(SUPPORTED_PACKAGE_MANAGERS),
                CAPABILITY_UNSUPPORTED,
            )
        )
    for group in ("dependencies", "constraints"):
        for index, requirement in enumerate(getattr(python, group)):
            problem = _requirement_problem(requirement)
            if problem:
                findings.append(
                    SpecFinding(
                        f"spec.packages.python.{group}[{index}]", f"`{requirement}`: {problem}"
                    )
                )
    for index, url in enumerate(python.indexes):
        findings.extend(_index_findings(f"spec.packages.python.indexes[{index}]", url))
    for index, package in enumerate(spec.packages.system.apt):
        if not _APT_PACKAGE.match(package):
            findings.append(
                SpecFinding(
                    f"spec.packages.system.apt[{index}]",
                    f"`{package}` is not an apt package name, optionally `=version`",
                )
            )

    if len(spec.files) > MAX_FILES:
        findings.append(SpecFinding("spec.files", f"at most {MAX_FILES} files are baked in"))
    total = 0
    seen_paths: set[str] = set()
    reserved = SANDBOX_CONTRACT_V1.reserved_path
    for index, entry in enumerate(spec.files):
        field = f"spec.files[{index}]"
        normalized = posixpath.normpath(entry.path)
        if (
            not posixpath.isabs(entry.path)
            or normalized != entry.path.rstrip("/")
            or ".." in entry.path.split("/")
        ):
            findings.append(
                SpecFinding(f"{field}.path", f"`{entry.path}` is not an absolute, normalized path")
            )
        # Defense in depth: the build quotes every path it puts in a shell command,
        # so this is not what stops command injection, but a baked file path has no
        # business holding a control character or a shell metacharacter, and
        # rejecting them keeps a hostile path from ever reaching the builders.
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch in "\"'`$;&|<>()\\" for ch in entry.path):
            findings.append(
                SpecFinding(
                    f"{field}.path",
                    f"`{entry.path}` contains a control or shell metacharacter",
                )
            )
        if normalized == reserved or normalized.startswith(reserved + "/"):
            findings.append(SpecFinding(f"{field}.path", f"`{reserved}` is reserved for Datalayer"))
        if normalized in seen_paths:
            findings.append(SpecFinding(f"{field}.path", f"`{entry.path}` is listed twice"))
        seen_paths.add(normalized)
        scheme = entry.content_ref.split("://", 1)[0] if "://" in entry.content_ref else ""
        if scheme not in FILE_CONTENT_SCHEMES:
            findings.append(
                SpecFinding(
                    f"{field}.contentRef",
                    "must be a "
                    + ", ".join(f"`{s}://`" for s in FILE_CONTENT_SCHEMES)
                    + " reference",
                )
            )
        if entry.size_bytes is not None:
            total += entry.size_bytes
            if entry.size_bytes > MAX_FILE_BYTES:
                findings.append(
                    SpecFinding(
                        f"{field}.sizeBytes", f"a baked file is at most {MAX_FILE_BYTES} bytes"
                    )
                )
    if total > MAX_FILES_TOTAL_BYTES:
        findings.append(
            SpecFinding("spec.files", f"baked files total at most {MAX_FILES_TOTAL_BYTES} bytes")
        )

    for key, value in spec.env.items():
        field = f"spec.env.{key}"
        if not _ENV_NAME.match(key):
            findings.append(SpecFinding(field, f"`{key}` is not an environment variable name"))
        if _CONTROL_CHARACTER.search(value):
            findings.append(
                SpecFinding(field, "carries a control character, which a Dockerfile line cannot")
            )
        if (
            _CREDENTIAL_NAME.search(key)
            or _CREDENTIAL_VALUE.search(value)
            or _URL_CREDENTIALS.match(value)
        ):
            findings.append(
                SpecFinding(
                    field,
                    "looks like a credential; `env` is not secret, "
                    "so reference it in `buildSecrets`",
                )
            )

    if len(spec.commands.post_install) > MAX_POST_INSTALL_COMMANDS:
        findings.append(
            SpecFinding(
                "spec.commands.postInstall", f"at most {MAX_POST_INSTALL_COMMANDS} commands"
            )
        )
    for index, command in enumerate(spec.commands.post_install):
        if not command.strip():
            findings.append(SpecFinding(f"spec.commands.postInstall[{index}]", "is empty"))
        elif _CONTROL_CHARACTER.search(command):
            # Each command becomes one `RUN` line (`files.py`'s baked commands
            # too): an embedded newline ends it and starts another
            # instruction — as root, with network, outside what `postInstall`
            # itself is allowed (found on PR #27's Copilot review).
            findings.append(
                SpecFinding(
                    f"spec.commands.postInstall[{index}]",
                    "carries a control character, which a Dockerfile line cannot",
                )
            )

    for attribute, label in (("id", "id"), ("name", "name")):
        values = [getattr(secret, attribute) for secret in spec.build_secrets]
        if len(values) != len(set(values)):
            findings.append(SpecFinding("spec.buildSecrets", f"a secret {label} is listed twice"))
    for index, secret in enumerate(spec.build_secrets):
        # A secret no command names would be mounted nowhere: the build would
        # run with it empty and fail far from the cause.
        if not any(command_names_secret(command, secret) for command in spec.commands.post_install):
            findings.append(
                SpecFinding(
                    f"spec.buildSecrets[{index}]",
                    f"`{secret.name}` is named by no `postInstall` command, and a secret "
                    "is mounted only on the commands that name it",
                )
            )

    resources = spec.resources
    if resources.size_class not in SIZE_CLASSES:
        findings.append(
            SpecFinding(
                "spec.resources.sizeClass",
                f"`{resources.size_class}` is not a size class; the classes are "
                + ", ".join(SIZE_CLASSES),
            )
        )
    gpu_class = resources.size_class in GPU_SIZE_CLASSES
    wants_gpu = resources.accelerator != "none"
    if gpu_class and not wants_gpu:
        findings.append(
            SpecFinding(
                "spec.resources.accelerator", f"`{resources.size_class}` needs an accelerator"
            )
        )
    if wants_gpu and not gpu_class:
        findings.append(
            SpecFinding(
                "spec.resources.sizeClass",
                "an accelerator needs a GPU size class: " + ", ".join(GPU_SIZE_CLASSES),
            )
        )
    if gpu_class and base is not None and not base.accelerator:
        findings.append(
            SpecFinding(
                "spec.base.ref", f"`{base.ref}` has no CUDA; a GPU size class needs a CUDA base"
            )
        )
    # The CUDA a spec asks for is the base's toolkit, which a channel pins
    # (E2-17): a version that asks for another would build and then fail
    # check 11 in every sandbox it starts.
    cuda = resources.accelerator.cuda if wants_gpu else None
    if cuda and base is not None and base.cuda and not _same_cuda(cuda, base.cuda):
        findings.append(
            SpecFinding(
                "spec.resources.accelerator.cuda",
                f"`{base.ref}` carries CUDA {base.cuda}, not {cuda}; ask for {base.cuda} "
                "or leave `cuda` out",
            )
        )

    variants = spec.compatibility.variants
    if not variants.required:
        findings.append(
            SpecFinding("spec.compatibility.variants.required", "at least one variant is required")
        )
    for group in ("required", "optional"):
        members = getattr(variants, group)
        for variant in members:
            if variant not in VARIANTS:
                findings.append(
                    SpecFinding(
                        f"spec.compatibility.variants.{group}",
                        f"`{variant}` is not a variant; the variants are " + ", ".join(VARIANTS),
                    )
                )
        if len(members) != len(set(members)):
            findings.append(
                SpecFinding(f"spec.compatibility.variants.{group}", "a variant is listed twice")
            )
    both = sorted(set(variants.required) & set(variants.optional))
    if both:
        findings.append(
            SpecFinding(
                "spec.compatibility.variants",
                "a variant is either required or optional, not both: " + ", ".join(both),
            )
        )
    for index, region in enumerate(spec.compatibility.regions):
        if not _REGION.match(region):
            findings.append(
                SpecFinding(
                    f"spec.compatibility.regions[{index}]", f"`{region}` is not a region name"
                )
            )
    findings.extend(_organization_findings(environment, policy))
    return findings


def _loc(location: tuple[Any, ...]) -> str:
    field = ""
    for part in location:
        if isinstance(part, int):
            field += f"[{part}]"
        else:
            field += ("." if field else "") + str(part)
    return field


def parse_environment(document: Mapping[str, Any] | str | Environment) -> Environment:
    """An Environment from a mapping, or from YAML or JSON text.

    A document the models refuse is ``DL_ENV_SPEC_INVALID``, every problem
    listed with the field it is in, as the document spells the field.
    """
    if isinstance(document, Environment):
        return document
    data: Any = document
    if isinstance(document, str):
        try:
            import yaml
        except ImportError:
            data = json.loads(document)
        else:
            data = yaml.safe_load(document)
    try:
        return Environment.model_validate(data)
    except ValidationError as error:
        findings = [
            SpecFinding(_loc(item["loc"]) or "(document)", item["msg"]).to_dict()
            for item in error.errors()
        ]
        first = findings[0]
        raise EnvironmentsError(
            SPEC_INVALID, f"{first['field']}: {first['message']}", detail={"findings": findings}
        ) from None


def validate_environment(
    document: Mapping[str, Any] | str | Environment,
    *,
    bases: Mapping[str, ApprovedBase] = APPROVED_BASES,
    policy: EnvironmentsPolicy = UNRESTRICTED_POLICY,
) -> Environment:
    """The Environment, or the error its findings amount to.

    A spec with any invalid field is ``DL_ENV_SPEC_INVALID`` — a fixable
    field always outranks the rest, whatever else the spec also asks for.
    Failing that, the first finding's own code is what is raised: valid but
    unbuildable yet is ``DL_ENV_CAPABILITY_UNSUPPORTED``, an image off the
    allowlist is ``DL_ENV_POLICY_DENIED`` (E3-04), an index or a base or a
    package an organization's own policy denies is the same code (E3-06),
    and so on for whatever a future rule adds. Either way every finding is
    listed.

    `policy` is the caller's own organization's environments policy, or
    :data:`UNRESTRICTED_POLICY` for a personal owner, or an organization
    that has not written this section — the reading every other MCP policy
    rule gives an unset one.
    """
    environment = parse_environment(document)
    findings = spec_findings(environment, bases=bases, policy=policy)
    if findings:
        invalid = [finding for finding in findings if finding.code is SPEC_INVALID]
        first = invalid[0] if invalid else findings[0]
        raise EnvironmentsError(
            first.code,
            f"{first.field}: {first.message}",
            detail={"findings": [finding.to_dict() for finding in findings]},
        )
    return environment


def spec_digest(environment: Environment | EnvironmentSpec) -> str:
    """``sha256:<hex>`` of the canonical spec, defaults included; metadata excluded."""
    spec = environment.spec if isinstance(environment, Environment) else environment
    return canonical_digest(spec.model_dump(by_alias=True, mode="json"))


def publication_findings(environment: Environment) -> list[SpecFinding]:
    """What keeps this version from ever being published to the public Library (D-12).

    D-12: *"A promoted version becomes public only by being published, and
    only when every input is public — public indexes, no ``files``, no
    ``buildSecrets``, an approved base."* This function holds the input half
    of that boundary that the spec alone decides against a credential the
    public does not hold: a build secret is IAM-held and so never public, and
    a private package index is reached with a credential no public reader has.
    The parts of D-12 that depend on a version's *status* rather than its
    spec — a passing scan, a signed artifact, and that the datalayer variant's
    base is an approved one — are the publish route's own to check against the
    artifact it publishes (E2-15), since ``publication_findings`` is handed
    the spec and nothing built from it.

    Deliberately never applied to `promote()` (the private, per-owner
    lifecycle step that makes a version an environment's active one): a
    private environment with a build secret is fine, since only its owner
    ever builds or launches it (D-12's own words). Only the act of making a
    version world-visible is refused.
    """
    findings: list[SpecFinding] = []
    if environment.spec.build_secrets:
        ids = ", ".join(secret.id for secret in environment.spec.build_secrets)
        findings.append(
            SpecFinding(
                "spec.buildSecrets",
                f"a version with a build secret ({ids}) can never be published to the "
                "public Library (D-12); remove it, or keep the version private",
                PUBLICATION_BLOCKED,
            )
        )
    private = [url for url in environment.spec.packages.python.indexes if not index_is_public(url)]
    if private:
        findings.append(
            SpecFinding(
                "spec.packages.python.indexes",
                f"a version that resolves from a private index ({', '.join(private)}) "
                "can never be published to the public Library (D-12); publish only from "
                f"public indexes ({', '.join(sorted(PUBLIC_PACKAGE_INDEX_HOSTS))})",
                PUBLICATION_BLOCKED,
            )
        )
    private_channels = [
        channel for channel in _conda_channels(environment) if not channel_is_public(channel)
    ]
    if private_channels:
        findings.append(
            SpecFinding(
                "spec.build.dependencyFile.content.channels",
                "a version that resolves from a private conda channel "
                f"({', '.join(private_channels)}) can never be published to the public "
                "Library (D-12); publish only from public channels "
                f"({', '.join(sorted(PUBLIC_CONDA_CHANNELS))})",
                PUBLICATION_BLOCKED,
            )
        )
    return findings


def _conda_channels(environment: Environment) -> tuple[str, ...]:
    """The channels a conda ``dependencyFile`` names, or none for any other source.

    A conda ``environment.yml``'s ``channels`` are package inputs the same as a
    pip source's indexes, so publication weighs them the same (D-12). A file
    that will not parse has no channels to weigh here — validation refuses it
    before it is ever published — so a parse failure is an empty tuple, not a
    raise.
    """
    build = environment.spec.build
    dependency_file = build.dependency_file
    if build.source != "dependencyFile" or dependency_file is None:
        return ()
    if dependency_file.source_format != "conda":
        return ()
    from .resolve_conda import parse_conda_environment

    try:
        return parse_conda_environment(dependency_file.content).channels
    except EnvironmentsError:
        return ()


def assert_publishable(environment: Environment) -> None:
    """Raise ``DL_ENV_PUBLICATION_BLOCKED`` unless this version may be published (D-12).

    Every finding `publication_findings` has, listed in the detail; the first
    one's own message is what the error carries.
    """
    findings = publication_findings(environment)
    if findings:
        first = findings[0]
        raise EnvironmentsError(
            first.code,
            f"{first.field}: {first.message}",
            detail={"findings": [finding.to_dict() for finding in findings]},
        )
