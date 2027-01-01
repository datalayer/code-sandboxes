# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""The Daytona builder: an image from the lock, and its id kept.

Nothing here reaches Daytona: the project is `fake_daytona`'s, which holds
every call to the SDK's own signatures, and the image is described with the
SDK's real `ImageBuilder`, so what is read below is the Dockerfile Daytona
would have been sent.
"""

# ruff: noqa: E402

from __future__ import annotations

import threading
from typing import Any, ClassVar

import pytest

pytest.importorskip("daytona.v2")

from daytona import v2

from code_sandboxes.environments.adapters import daytona as adapter
from code_sandboxes.environments.adapters.daytona import DAYTONA_GPUS, Builder, daytona_gpu
from code_sandboxes.environments.builders import ArtifactReference, BuildRequest
from code_sandboxes.environments.errors import (
    ARTIFACT_MISSING,
    BUILD_FAILED,
    CAPABILITY_UNSUPPORTED,
    PROVIDER_ERROR,
    EnvironmentsError,
)
from code_sandboxes.environments.spec import parse_environment

from . import fake_daytona as fakes

OWNER = "01k0wner000000000000000000"
BASE = "environments/base/python-cpu@sha256:" + "bb" * 32
LOCK = (
    "# Resolved by Datalayer (PLAN_ENV.md D-9). Do not edit: a change makes a new version.\n"
    "# python: 3.13\n"
    "# datalayer-protected: ipykernel==7.4.0\n"
    "geopandas==1.1.1 \\\n    --hash=sha256:" + "cd" * 32 + "\n"
)
APT_LOCK = LOCK + "# datalayer-apt: gdal-bin=3.8.4+dfsg-3build2\n"
LOCK_DIGEST = "sha256:" + "dd" * 32

#: A conda explicit lock (E3-02) and its `dependencyFile` source.
CONDA_LOCK = (
    "# Resolved by Datalayer (PLAN_ENV.md D-9). Do not edit: a change makes a new version.\n"
    "# python: 3.13\n"
    "# platform: linux-64\n"
    "# datalayer-pip: ipykernel==7.4.0\n"
    "@EXPLICIT\n"
    "https://conda.anaconda.org/conda-forge/linux-64/gdal-3.8.4-py313.conda#" + "ab" * 32 + "\n"
)
CONDA_SPEC = {
    "build": {
        "source": "dependencyFile",
        "dependencyFile": {
            "sourceFormat": "conda",
            "content": "name: geo\nchannels: [conda-forge]\ndependencies: [python=3.13, gdal]\n",
        },
    },
}


class Credential:
    """The build's owner secrets, as the workflow mints them (D-8, D-17, E2-01)."""

    provider_secrets: ClassVar[dict[str, str]] = {"DAYTONA_API_KEY": "owners-daytona-key"}
    registry: ClassVar[str] = "773842031886.dkr.ecr.us-east-1.amazonaws.com"
    username: ClassVar[str] = "AWS"
    password: ClassVar[str] = "ecr-token"


class JwtCredential:
    """An owner authenticated by JWT instead of an API key (D-8) — the other
    form `accounts.py`'s own `CREDENTIAL_VARIABLES` lists for Daytona."""

    provider_secrets: ClassVar[dict[str, str]] = {
        "DAYTONA_JWT_TOKEN": "owners-jwt-token",
        "DAYTONA_PROJECT_ID": "prj-42",
    }


class NoRegistryCredential:
    """A credential with the owner's own key, but no base-reader login (D-18)."""

    provider_secrets: ClassVar[dict[str, str]] = {"DAYTONA_API_KEY": "owners-daytona-key"}


def a_request(**changes: Any) -> BuildRequest:
    spec = {
        "apiVersion": "environments.datalayer.io/v1alpha1",
        "kind": "Environment",
        "metadata": {"name": "geospatial-analysis", "title": "Geospatial analysis"},
        "spec": {
            "language": {"name": "python", "version": "3.13"},
            "base": {"ref": "datalayer/python-cpu", "channel": "2026.09"},
            "packages": {"python": {"manager": "uv", "dependencies": ["geopandas==1.1.1"]}},
            "env": {"GDAL_DATA": "/usr/share/gdal"},
            "commands": {"postInstall": ["python -c 'import geopandas'"]},
            "resources": {"sizeClass": "medium"},
            "compatibility": {"variants": {"required": ["daytona"]}},
            **changes.pop("spec", {}),
        },
    }
    fields = {
        "environment_uid": "01k0env0000000000000000000",
        "version": 3,
        "build_uid": "bld-1",
        "owner_uid": OWNER,
        "variant": "daytona",
        "environment": parse_environment(spec),
        "lock_text": LOCK,
        "lock_digest": LOCK_DIGEST,
        "resolved_base": BASE,
        "region": "us",
        "size_class": "medium",
    }
    fields.update(changes)
    return BuildRequest(**fields)


NAME = "dl-geospatial-analysis-v3-bld-1"


@pytest.fixture
def project(monkeypatch) -> fakes.FakeDaytona:
    return fakes.fake_daytona(monkeypatch)


def a_builder(**changes: Any) -> Builder:
    return Builder(**{"credential": Credential(), **changes})


def an_artifact(**changes: Any) -> ArtifactReference:
    fields = {
        "variant": "daytona",
        "immutable_reference": "img_1",
        "provider_artifact_id": "img_1",
        "region": "us",
        "size_class": "medium",
        "mutable_alias": NAME,
        "contract_version": "sandbox-contract/v1",
    }
    fields.update(changes)
    return ArtifactReference(**fields)


def dockerfile(project: fakes.FakeDaytona, **changes: Any) -> list[str]:
    """The lines of the Dockerfile a build of this request sends."""
    a_builder().build(a_request(**changes))
    return project.v2.images.dockerfiles[-1].splitlines()


def at(lines: list[str], text: str) -> int:
    """Where the one line holding `text` is."""
    (found,) = [number for number, line in enumerate(lines) if text in line]
    return found


class TestBuildingAnImage:
    def test_the_whole_of_it(self, project) -> None:
        """What every build of a `packages` source sends, step by step."""
        assert dockerfile(project) == [
            f"FROM {BASE}",
            'ENV GDAL_DATA="/usr/share/gdal"',
            "USER root",
            'COPY [".daytona-context/1/lock.txt", "/opt/datalayer/lock.txt"]',
            "RUN uv pip sync --system --require-hashes "
            "--find-links /opt/datalayer/wheelhouse /opt/datalayer/lock.txt",
            "USER 1000:100",
            "WORKDIR /home/datalayer",
            "RUN python -c 'import geopandas'",
            "WORKDIR /home/datalayer",
            'ENTRYPOINT ["tini", "--", "sleep", "infinity"]',
        ]

    def test_the_lock_copied_in_is_the_requests_own(self, project) -> None:
        a_builder().build(a_request())
        assert project.v2.images.contexts == [[LOCK.encode()]]

    def test_apt_packages_from_the_lock_are_installed_as_root(self, project) -> None:
        lines = dockerfile(project, lock_text=APT_LOCK)
        install = at(lines, "apt-get install")
        assert "gdal-bin=3.8.4+dfsg-3build2" in lines[install]
        assert at(lines, "USER root") < install < at(lines, "USER 1000:100")

    def test_a_conda_lock_installs_with_micromamba_and_then_the_pip_pins(self, project) -> None:
        lines = dockerfile(project, lock_text=CONDA_LOCK, spec=CONDA_SPEC)
        install = at(lines, "micromamba install")
        assert at(lines, "micro.mamba.pm") < install < at(lines, "ipykernel==7.4.0")
        assert not any("uv pip sync" in line for line in lines)
        # The interpreter a sandbox runs, not a new `base` under the home.
        assert "--root-prefix /opt/conda --prefix /opt/conda" in lines[install]

    def test_a_script_of_several_lines_is_one_step(self, project) -> None:
        """A Dockerfile step is one line, and the SDK refuses any other."""
        lines = dockerfile(project, spec={"commands": {"postInstall": ["set -e\necho 'a \"b\"'"]}})
        assert """RUN ["/bin/sh", "-c", "set -e\\necho 'a \\"b\\"'"]""" in lines

    def test_the_region_sent_is_daytonas_own_not_this_platforms(self, project) -> None:
        """`request.region` is Datalayer's; the owner names Daytona's."""
        a_builder().build(a_request(region="run1", spec={"compatibility": {"regions": ["eu"]}}))
        a_builder().build(a_request(region="run1", build_uid="bld-2"))
        named, default = project.v2.images.made()
        assert named.kwargs == {"name": NAME, "builder_sandbox": {"region": "eu"}}
        assert "builder_sandbox" not in default.kwargs

    def test_build_logs_reach_the_log(self, project) -> None:
        project.v2.images.log = ["#1 one\n#2 two\n", "#3 three"]
        logged: list[str] = []
        a_builder(log=logged.append).build(a_request())
        assert logged == ["#1 one", "#2 two", "#3 three"]

    def test_a_log_that_stops_does_not_fail_the_build(self, project) -> None:
        project.v2.images.errors = {"follow_build_logs": RuntimeError("cut")}
        logged: list[str] = []
        assert a_builder(log=logged.append).build(a_request()).provider_artifact_id == "img_1"
        assert logged == ["The Daytona build log stopped: cut"]

    def test_the_artifact_is_the_image_id(self, project) -> None:
        artifact = a_builder().build(a_request())
        assert artifact.variant == "daytona"
        assert artifact.immutable_reference == artifact.provider_artifact_id == "img_1"
        assert artifact.mutable_alias == NAME
        assert artifact.region == "us"
        assert artifact.size_class == "medium"
        assert artifact.contract_version
        assert artifact.provider_account.startswith("daytona:")

    def test_provider_account_is_none_with_no_credential(self, project) -> None:
        assert a_builder(credential=None).build(a_request()).provider_account is None

    def test_a_build_that_fails_says_why_and_leaves_nothing(self, project) -> None:
        """Daytona keeps a failed image, under the build's own name."""
        project.v2.images.outcome = {"status": "failed", "error": "no space left"}
        with pytest.raises(EnvironmentsError) as raised:
            a_builder().build(a_request())
        assert raised.value.code.code == BUILD_FAILED.code
        assert "no space left" in str(raised.value)
        assert raised.value.detail["log"] == ["#1 building"]
        assert project.v2.images.images == {}

    def test_a_build_that_outlasts_its_time_leaves_nothing(self, project) -> None:
        project.v2.images.errors = {"get": v2.RequestTimeoutError("still building")}
        with pytest.raises(EnvironmentsError, match="still building"):
            a_builder().build(a_request())
        assert project.v2.images.images == {}

    def test_a_build_daytona_refuses_is_a_failed_build(self, project) -> None:
        project.v2.images.errors = {"build": v2.ForbiddenError("write:images is missing")}
        with pytest.raises(EnvironmentsError, match="write:images") as raised:
            a_builder().build(a_request())
        assert raised.value.code.code == BUILD_FAILED.code


class TestTheCredentialOfTheBase:
    HOST = Credential.registry

    def test_it_is_there_for_the_build_and_gone_after(self, project) -> None:
        a_builder().build(a_request())
        registries = project.v2.registries
        (written,) = [call for call in registries._calls if call.name == "set"]
        assert written.args == (self.HOST,)
        assert (written.kwargs["username"], written.kwargs["password"]) == ("AWS", "ecr-token")
        assert registries.entries == {}

    def test_it_is_gone_even_when_the_build_fails(self, project) -> None:
        project.v2.images.outcome = {"status": "failed", "error": "no"}
        with pytest.raises(EnvironmentsError):
            a_builder().build(a_request())
        assert project.v2.registries.entries == {}

    def test_it_stays_while_another_build_pulls_with_it(self, project, monkeypatch) -> None:
        """A project holds one per host, so the last build out takes it back."""
        images = project.v2.images
        reached, release = threading.Event(), threading.Event()
        follow = images.follow_build_logs

        def held(image_id, /, **options):
            if images.images[image_id].name.endswith("bld-slow"):
                reached.set()
                assert release.wait(5)
            return follow(image_id, **options)

        monkeypatch.setattr(images, "follow_build_logs", held)
        slow = threading.Thread(target=lambda: a_builder().build(a_request(build_uid="bld-slow")))
        slow.start()
        assert reached.wait(5)
        a_builder().build(a_request(build_uid="bld-quick"))
        assert list(project.v2.registries.entries) == [self.HOST]
        release.set()
        slow.join()
        assert project.v2.registries.entries == {}
        assert not adapter._PULLS

    def test_one_the_owner_wrote_meanwhile_is_left(self, project, monkeypatch) -> None:
        registries = project.v2.registries
        follow = project.v2.images.follow_build_logs

        def owner_writes(image_id, /, **options):
            registries.set(self.HOST, username="owner", kind="basic", password="x")
            return follow(image_id, **options)

        monkeypatch.setattr(project.v2.images, "follow_build_logs", owner_writes)
        a_builder().build(a_request())
        assert registries.entries[self.HOST].username == "owner"

    @pytest.mark.parametrize("description", [None, "the team's own"])
    def test_one_the_owner_already_has_is_never_replaced(self, project, description) -> None:
        registries = project.v2.registries
        registries.set(
            self.HOST, username="owner", kind="basic", password="x", description=description
        )
        with pytest.raises(EnvironmentsError) as raised:
            a_builder().build(a_request())
        assert raised.value.code.code == BUILD_FAILED.code
        assert f"already has a credential for {self.HOST}" in raised.value.message
        assert registries.entries[self.HOST].username == "owner"
        assert project.v2.images.made() == []
        assert not adapter._PULLS

    def test_docker_hub_is_one_registry_whatever_it_is_called(self, project) -> None:
        class Hub(Credential):
            registry = "docker.io"

        project.v2.registries.set("index.docker.io", username="o", kind="basic", password="x")
        with pytest.raises(EnvironmentsError, match="already has a credential"):
            a_builder(credential=Hub()).build(a_request())

    def test_one_a_dead_build_left_does_not_stop_the_next(self, project) -> None:
        registries = project.v2.registries
        registries.set(
            self.HOST,
            username="AWS",
            kind="basic",
            password="expired",
            description=adapter._PULL_DESCRIPTION,
        )
        assert a_builder().build(a_request()).immutable_reference
        assert registries.entries == {}

    def test_none_is_written_with_no_pull_credential(self, project) -> None:
        a_builder(credential=NoRegistryCredential()).build(a_request())
        assert project.v2.registries._calls == []

    def test_a_refusal_to_take_it_is_a_provider_error(self, project) -> None:
        project.v2.registries.errors = {"set": RuntimeError("forbidden")}
        with pytest.raises(EnvironmentsError) as raised:
            a_builder().build(a_request())
        assert raised.value.code.code == PROVIDER_ERROR.code
        assert not adapter._PULLS

    def test_a_refusal_to_delete_it_does_not_hide_a_successful_build(self, project) -> None:
        project.v2.registries.errors = {"delete": RuntimeError("forbidden")}
        logged: list[str] = []
        assert a_builder(log=logged.append).build(a_request()).immutable_reference
        assert any("Could not delete the Daytona credential" in line for line in logged)


class TestAGpu:
    def gpu_request(self, **resources: Any) -> BuildRequest:
        return a_request(
            spec={
                "base": {"ref": "datalayer/python-cuda", "channel": "2026.09"},
                "resources": {
                    "sizeClass": "gpu-large",
                    "accelerator": {"type": "h100", "count": 2, "cuda": "12.8"},
                    **resources,
                },
            },
            size_class="gpu-large",
        )

    def test_a_gpu_daytona_does_not_offer_is_refused_before_any_build(self) -> None:
        request = self.gpu_request(accelerator={"type": "A100-80GB"})
        report = a_builder().validate(request.environment)
        assert report.supported is False
        [finding] = [item for item in report.findings if "A100-80GB" in item.message]
        assert finding.field == "spec.resources.accelerator.type"
        assert all(name in finding.message for name in DAYTONA_GPUS)

    def test_a_name_is_read_the_way_people_write_it(self) -> None:
        names = ("h100", "RTX_PRO_6000", " t4 ", "H200")
        assert [daytona_gpu(name) for name in names] == ["H100", "RTX-PRO-6000", "T4", None]

    def test_the_names_are_the_sdks(self) -> None:
        """Spelled out because `validate` runs where the SDK may not be; held to it here."""
        offered = {gpu.value.upper() for gpu in v2.GpuType}
        # A GB10 runs imported images only, and not one a build made.
        assert set(DAYTONA_GPUS) == offered - {"GB10"}


class TestWhatDaytonaCannotBuild:
    def test_a_build_secret_is_refused_before_anything_is_queued(self) -> None:
        request = a_request(spec={"buildSecrets": [{"id": "dlsec_1", "name": "PYPI_TOKEN"}]})
        report = a_builder().validate(request.environment)
        assert report.supported is False
        assert "spec.buildSecrets" in [finding.field for finding in report.findings]


class TestReadingTheImage:
    def test_inspect_reads_it_by_id(self, project) -> None:
        builder = a_builder()
        metadata = builder.inspect(builder.build(a_request()))
        assert metadata.provider_state == "ready"
        assert metadata.labels["name"] == NAME
        assert metadata.created_at == fakes.NOW.isoformat()
        assert metadata.size_bytes == 42

    def test_one_that_is_gone(self, project) -> None:
        with pytest.raises(EnvironmentsError) as raised:
            a_builder().inspect(an_artifact())
        assert raised.value.code.code == ARTIFACT_MISSING.code
        assert a_builder().exists(an_artifact()) is False

    def test_any_other_failure_is_a_provider_error(self, project) -> None:
        project.v2.images.errors = {"get": v2.ForbiddenError("read:images is missing")}
        for read in (a_builder().inspect, a_builder().exists):
            with pytest.raises(EnvironmentsError, match="read:images") as raised:
                read(an_artifact())
            assert raised.value.code.code == PROVIDER_ERROR.code


class TestWhoseProjectItIs:
    def test_the_owners_key_is_used_and_the_client_built_once(self, project) -> None:
        builder = a_builder()
        builder.exists(builder.build(a_request()))
        (config,) = project.configs
        assert config.api_key == "owners-daytona-key"

    def test_a_jwt_authenticated_owner(self, project) -> None:
        a_builder(credential=JwtCredential()).exists(an_artifact())
        (config,) = project.configs
        assert (config.jwt_token, config.project_id) == ("owners-jwt-token", "prj-42")

    def test_a_jwt_is_never_completed_with_the_workers_project(self, project, monkeypatch) -> None:
        monkeypatch.setenv("DAYTONA_PROJECT_ID", "prj-of-the-worker")

        class NoProject:
            provider_secrets: ClassVar[dict[str, str]] = {"DAYTONA_JWT_TOKEN": "jwt"}

        with pytest.raises(EnvironmentsError, match="DAYTONA_PROJECT_ID is missing"):
            a_builder(credential=NoProject()).exists(an_artifact())
        assert project.configs == []


class TestCancellingABuild:
    """The build step lets a cancelled build's thread finish unheard, so an
    image Daytona goes on building would be recorded by nobody."""

    def test_an_image_being_made_is_deleted(self, project) -> None:
        project.v2.images.build(v2.ImageBuilder.from_registry(BASE), name=NAME)
        a_builder().cancel(a_request())
        assert project.v2.images.images == {}

    def test_one_made_after_the_cancel_is_deleted_by_the_build(self, project) -> None:
        builder = a_builder()
        builder.cancel(a_request())
        with pytest.raises(EnvironmentsError, match="cancelled") as raised:
            builder.build(a_request())
        assert raised.value.code.code == BUILD_FAILED.code
        assert project.v2.images.images == {}

    def test_another_build_of_the_same_builder_is_not_touched(self, project) -> None:
        builder = a_builder()
        builder.cancel(a_request(build_uid="bld-other"))
        assert builder.build(a_request()).provider_artifact_id


class TestClosingABuilder:
    def test_it_closes_the_client_it_opened_once(self, project) -> None:
        with a_builder() as builder:
            builder.build(a_request())
            builder.exists(an_artifact())
            assert project.closed == 0
        builder.close()
        assert project.closed == 1

    def test_one_that_opened_nothing_closes_nothing(self, project) -> None:
        a_builder().close()
        assert (project.configs, project.closed) == ([], 0)

    def test_a_build_under_way_keeps_the_client_to_its_end(self, project, monkeypatch) -> None:
        """A cancelled build is left to finish, and has its credential to take back."""
        builder = a_builder()
        follow = project.v2.images.follow_build_logs
        closed: list[int] = []

        def closes_meanwhile(image_id, /, **options):
            builder.close()
            closed.append(project.closed)
            return follow(image_id, **options)

        monkeypatch.setattr(project.v2.images, "follow_build_logs", closes_meanwhile)
        builder.build(a_request())
        assert closed == [0]
        assert project.v2.registries.entries == {}
        assert (len(project.configs), project.closed) == (1, 1)

    def test_an_operation_after_it_leaves_no_client_open(self, project) -> None:
        builder = a_builder()
        builder.close()
        builder.exists(an_artifact())
        assert (len(project.configs), project.closed) == (1, 1)


class TestDeletingAnImage:
    def test_it_is_deleted_by_id_and_twice_is_a_success(self, project) -> None:
        """A name can be given again, and a sweep that died half way deletes twice."""
        builder = a_builder()
        artifact = builder.build(a_request())
        builder.delete(artifact)
        builder.delete(artifact)
        assert builder.exists(artifact) is False
        deletes = [call.args for call in project.v2.images._calls if call.name == "delete"]
        assert deletes == [("img_1",), ("img_1",)]

    def test_any_other_failure_is_a_provider_error_and_not_a_success(self, project) -> None:
        project.v2.images.errors = {"delete": v2.ConflictError("the image is in use")}
        with pytest.raises(EnvironmentsError, match="in use") as raised:
            a_builder().delete(an_artifact())
        assert raised.value.code.code == PROVIDER_ERROR.code


class TestSmokeTestingAnImage:
    @pytest.fixture
    def tier(self, monkeypatch) -> dict[str, Any]:
        """The core tier, answering at once and keeping what it was asked."""
        from code_sandboxes.environments.builders import CheckResult, ValidationResult

        asked: dict[str, Any] = {}

        def core(sandbox, **options):
            asked["sandbox"], asked["core"] = sandbox, options
            return ValidationResult(contract_version="sandbox-contract/v1")

        def accelerator(sandbox, **options):
            asked["accelerator"] = options
            return CheckResult(id="conformance:11", name="gpu", passed=False, gating=True)

        conformance = "code_sandboxes.environments.conformance"
        monkeypatch.setattr(f"{conformance}.run_core_tier", core)
        monkeypatch.setattr(f"{conformance}.run_accelerator_check", accelerator)
        return asked

    def test_it_launches_by_id_where_the_image_boots(self, project, tier) -> None:
        request = a_request(
            spec={
                "compatibility": {"regions": ["eu"]},
                "resources": {"sizeClass": "medium", "hints": {"cpu": 2, "memoryGi": 4}},
            }
        )
        answer = a_builder().smoke_test(an_artifact(), environment=request.environment)
        assert answer.checks == []
        assert tier["core"]["python_version"] == "3.13"
        created = project.v2.created
        assert created.args == ("img_1",)
        assert created.kwargs["region"] == "eu"
        assert created.kwargs["resources"].cpu == 2
        assert created.kwargs["resources"].memory_mib == 4096
        # Left running, it would bill the owner for a check.
        assert created.kwargs["lifecycle_policy"]["timeout_seconds"] == 3600
        assert project.v2.sandboxes == {}
        assert project.configs[-1].api_key == "owners-daytona-key"

    @pytest.mark.parametrize(
        ("resources", "cpu", "memory_mib"),
        [
            ({}, 1, 2048),
            ({"sizeClass": "medium"}, 4, 8192),
            ({"sizeClass": "large"}, 8, 16384),
            ({"sizeClass": "large", "hints": {"memoryGi": 12}}, 8, 12288),
        ],
    )
    def test_it_runs_on_the_machine_of_its_size_class(
        self, project, tier, resources, cpu, memory_mib
    ) -> None:
        request = a_request(spec={"resources": resources})
        a_builder().smoke_test(an_artifact(), environment=request.environment)
        machine = project.v2.created.kwargs["resources"]
        assert (machine.cpu, machine.cpu_max) == (cpu, cpu)
        assert (machine.memory_mib, machine.memory_max_mib) == (memory_mib, memory_mib)

    def test_its_restart_is_a_new_sandbox_of_the_same_image(self, project, tier) -> None:
        a_builder().smoke_test(an_artifact(), environment=a_request().environment)
        tier["core"]["restart"]()
        assert project.v2.calls.count("create") == 2
        tier["sandbox"].stop()

    def test_a_gpu_version_runs_on_its_gpu_and_passes_its_own_check(self, project, tier) -> None:
        """The core tier alone passes on a machine with no GPU."""
        answer = a_builder().smoke_test(
            an_artifact(), environment=TestAGpu().gpu_request().environment
        )
        created = project.v2.created
        assert (created.name, created.args) == ("create_gpu", ("img_1",))
        assert (created.kwargs["gpu_type"], created.kwargs["gpu_count"]) == ("h100", 2)
        assert tier["accelerator"] == {"cuda": "12.8", "count": 2}
        assert [check.id for check in answer.checks] == ["conformance:11"]
        assert answer.passed is False

    def test_the_sandbox_is_deleted_even_when_the_tier_raises(self, project, monkeypatch) -> None:
        def raises(*_, **__):
            raise RuntimeError("the tier blew up")

        monkeypatch.setattr("code_sandboxes.environments.conformance.run_core_tier", raises)
        with pytest.raises(EnvironmentsError, match="blew up"):
            a_builder().smoke_test(an_artifact(), environment=a_request().environment)
        assert project.v2.sandboxes == {}

    def test_without_a_spec_it_says_what_it_needs(self) -> None:
        """The core tier asks for the Python version and the pinned packages,
        and an artifact carries neither."""
        with pytest.raises(EnvironmentsError) as raised:
            a_builder().smoke_test(an_artifact())
        assert raised.value.code is CAPABILITY_UNSUPPORTED
        assert "needs the version's spec" in str(raised.value)
