"""Integration tests for the programbench runner.

These tests exercise the real ``tar -czf`` + ``docker cp`` flow inside a live
container. They require a working ``docker``/``podman`` (skipped otherwise).

The ``main()`` orchestration tests additionally require the real ``programbench``
package to be installed so we verify API compatibility with what programbench
actually ships — they're skipped via ``pytest.importorskip`` when not available.
"""

import json
import subprocess
import tarfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from jinja2 import StrictUndefined, Template
from pydantic import BaseModel

from minisweagent import package_dir
from minisweagent.agents import get_agent_class
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.exceptions import Submitted
from minisweagent.run.benchmarks.programbench import (
    ProgramBenchAgent,
    copy_submission,
    copy_workspace,
    get_programbench_agent_class,
    image_for_environment,
    main,
    restore_workspace,
    validate_generation_artifacts,
    validate_submission_archive,
    validate_workspace_archive,
)

# Lightweight image used for the real-docker tests. Already cached on machines
# that run mini-swe-agent's docker test suite (see tests/environments/test_docker.py).
_TEST_IMAGE = "python:3.11"


@pytest.fixture
def docker_env(container_executable):
    """Spin up a fresh container and yield its DockerEnvironment, tearing it down after."""
    env = DockerEnvironment(image=_TEST_IMAGE, executable=container_executable)
    try:
        yield env
    finally:
        env.cleanup()


@pytest.fixture
def real_programbench_first_instance():
    """Return the real first programbench instance (cmatrix at the time of writing).

    Tests using this fixture exercise the real ``load_all_instances`` /
    ``filter_instances`` surface AND the real programbench docker image, so they
    actually verify end-to-end compatibility — at the cost of pulling that image.
    """
    pytest.importorskip("programbench")
    from programbench.utils.load_data import load_all_instances

    instances = load_all_instances(include_tests=False)
    assert instances, "real programbench should ship at least one instance"
    return instances[0]


# ---------------------------------------------------------------------------
# copy_submission integration
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_copy_submission_real_container(tmp_path, docker_env):
    """End-to-end: create files in /workspace, copy them out, verify tar.gz contents."""
    docker_env.execute(
        {"command": "mkdir -p /workspace && echo hello > /workspace/file.txt && echo world > /workspace/other.txt"}
    )

    dest = tmp_path / "submission.tar.gz"
    copy_submission(docker_env, dest)

    assert dest.exists()
    assert dest.stat().st_size > 0
    with tarfile.open(dest, "r:gz") as tf:
        names = set(tf.getnames())
        contents = {
            n: tf.extractfile(n).read().decode()
            for n in names
            if tf.getmember(n).isfile()  # type: ignore[union-attr]
        }
    assert "./file.txt" in names
    assert "./other.txt" in names
    assert contents["./file.txt"].strip() == "hello"
    assert contents["./other.txt"].strip() == "world"


def test_copy_submission_from_singularity_sandbox(tmp_path):
    sandbox = tmp_path / "sandbox"
    workspace = sandbox / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "file.txt").write_text("hello\n")
    (workspace / "link").symlink_to("file.txt")
    (workspace / "executable").write_text("must not be submitted")
    env = MagicMock(spec=["sandbox_dir"])
    env.sandbox_dir = sandbox

    dest = tmp_path / "submission.tar.gz"
    copy_submission(env, dest)

    with tarfile.open(dest, "r:gz") as tf:
        assert tf.extractfile("./file.txt").read() == b"hello\n"  # type: ignore[union-attr]
        assert tf.getmember("./link").issym()
        assert tf.getmember("./link").linkname == "file.txt"
        assert "./executable" not in tf.getnames()


def test_copy_workspace_from_singularity_sandbox_includes_root_executable(tmp_path):
    sandbox = tmp_path / "sandbox"
    workspace = sandbox / "workspace"
    workspace.mkdir(parents=True)
    (workspace / ".state").write_text("hidden")
    (workspace / "executable").write_text("candidate")
    (workspace / "executable").chmod(0o755)
    (workspace / "link").symlink_to("executable")

    dest = tmp_path / "workspace.tar.gz"
    copy_workspace(SimpleNamespace(sandbox_dir=sandbox), dest)

    with tarfile.open(dest, "r:gz") as archive:
        assert archive.extractfile("./.state").read() == b"hidden"  # type: ignore[union-attr]
        assert archive.extractfile("./executable").read() == b"candidate"  # type: ignore[union-attr]
        assert archive.getmember("./executable").mode == 0o755
        assert archive.getmember("./link").issym()
        assert archive.getmember("./link").linkname == "executable"


def test_copy_submission_failure_preserves_existing_archive(tmp_path):
    sandbox = tmp_path / "sandbox"
    (sandbox / "workspace").mkdir(parents=True)
    env = MagicMock(spec=["sandbox_dir"])
    env.sandbox_dir = sandbox
    dest = tmp_path / "submission.tar.gz"
    dest.write_bytes(b"existing")

    error = subprocess.CalledProcessError(2, ["tar"], stderr="archive failed")
    with (
        patch("minisweagent.run.benchmarks.programbench.subprocess.run", side_effect=error),
        pytest.raises(subprocess.CalledProcessError),
    ):
        copy_submission(env, dest)

    assert dest.read_bytes() == b"existing"
    assert not list(tmp_path.glob(".submission.tar.gz.*.tmp"))


def test_copy_submission_rejects_unknown_env(tmp_path):
    """No live container needed for this guardrail check."""
    env = MagicMock(spec=["execute"])
    with pytest.raises(RuntimeError, match="container_id or Singularity sandbox_dir"):
        copy_submission(env, tmp_path / "submission.tar.gz")


def test_restore_workspace_to_singularity_replaces_clean_workspace(tmp_path):
    sandbox = tmp_path / "sandbox"
    workspace = sandbox / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "executable").write_text("pristine reference")
    (workspace / "stale.txt").write_text("clean-image file")
    saved = tmp_path / "saved"
    (saved / "target" / "release").mkdir(parents=True)
    (saved / "compile.sh").write_text("#!/bin/sh\n")
    (saved / "executable").write_text("candidate")
    (saved / "executable").chmod(0o755)
    (saved / "target" / "release" / "executable").write_text("candidate build output")
    (saved / "link").symlink_to("executable")
    archive_path = tmp_path / "workspace.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for path in saved.iterdir():
            archive.add(path, arcname=f"./{path.name}", recursive=True)

    restore_workspace(SimpleNamespace(sandbox_dir=sandbox), archive_path)

    assert (workspace / "executable").read_text() == "candidate"
    assert (workspace / "executable").stat().st_mode & 0o777 == 0o755
    assert not (workspace / "stale.txt").exists()
    assert (workspace / "compile.sh").read_text() == "#!/bin/sh\n"
    assert (workspace / "target" / "release" / "executable").read_text() == "candidate build output"
    assert (workspace / "link").is_symlink()
    assert (workspace / "link").readlink().as_posix() == "executable"


def test_submission_rejects_but_workspace_allows_root_executable(tmp_path):
    candidate = tmp_path / "executable"
    candidate.write_text("candidate")
    archive_path = tmp_path / "archive.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(candidate, arcname="./executable")

    with pytest.raises(ValueError, match="root executable"):
        validate_submission_archive(archive_path)
    validate_workspace_archive(archive_path)


def test_validate_workspace_archive_rejects_parent_traversal(tmp_path):
    source = tmp_path / "file"
    source.write_text("unsafe")
    archive_path = tmp_path / "workspace.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(source, arcname="../file")

    with pytest.raises(ValueError, match="Unsafe workspace archive path"):
        validate_workspace_archive(archive_path)


@pytest.mark.slow
def test_restore_workspace_to_real_container(tmp_path, docker_env):
    docker_env.execute(
        {
            "command": (
                "mkdir -p /workspace && printf pristine > /workspace/executable && "
                "printf stale > /workspace/stale.txt"
            )
        }
    )
    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / "compile.sh").write_text("#!/bin/sh\n")
    (saved / "executable").write_text("candidate")
    archive_path = tmp_path / "workspace.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(saved / "compile.sh", arcname="./compile.sh")
        archive.add(saved / "executable", arcname="./executable")

    restore_workspace(docker_env, archive_path)

    assert docker_env.execute({"command": "cat /workspace/executable"})["output"] == "candidate"
    assert docker_env.execute({"command": "test ! -e /workspace/stale.txt && cat /workspace/compile.sh"})[
        "output"
    ] == "#!/bin/sh\n"


def test_image_for_environment_uses_runtime_specific_reference():
    instance = {"image_name": "programbench/example"}
    assert image_for_environment(instance, {"environment_class": "docker"}) == (
        "programbench/example:task_cleanroom_v6"
    )
    assert image_for_environment(instance, {"environment_class": "singularity"}) == (
        "docker://programbench/example:task_cleanroom_v6"
    )


def test_validate_generation_artifacts(tmp_path):
    trajectory = tmp_path / "instance.traj.json"
    submission = tmp_path / "submission.tar.gz"
    workspace = tmp_path / "workspace.tar.gz"
    trajectory.write_text(json.dumps({"info": {"exit_status": "Submitted"}}))
    source = tmp_path / "source"
    source.mkdir()
    (source / "compile.sh").write_text("#!/bin/sh\n")
    (source / "executable").write_text("candidate")
    with tarfile.open(submission, "w:gz") as archive:
        archive.add(source / "compile.sh", arcname="./compile.sh")
    with tarfile.open(workspace, "w:gz") as archive:
        archive.add(source / "compile.sh", arcname="./compile.sh")
        archive.add(source / "executable", arcname="./executable")

    validate_generation_artifacts(trajectory, submission, workspace)

    trajectory.write_text(
        json.dumps({"info": {"exit_status": "UndefinedError", "exception_str": "'system' is undefined"}})
    )
    with pytest.raises(RuntimeError, match="Generation harness failed"):
        validate_generation_artifacts(trajectory, submission, workspace)


# ---------------------------------------------------------------------------
# Network isolation: containers must not have internet access
# ---------------------------------------------------------------------------


def test_default_config_disables_network():
    """The shipped ``programbench.yaml`` must contain ``--network none`` in run_args."""
    cfg = yaml.safe_load((package_dir / "config" / "benchmarks" / "programbench.yaml").read_text())
    run_args = cfg["environment"]["run_args"]
    assert "--network" in run_args
    assert run_args[run_args.index("--network") + 1] == "none"


def test_programbench_agent_class_preserves_runner_behavior():
    assert get_programbench_agent_class(DefaultAgent) is ProgramBenchAgent
    assert issubclass(ProgramBenchAgent, DefaultAgent)


def test_programbench_glm52_config_uses_default_agent_prompt():
    base = get_config_from_spec(package_dir / "config" / "benchmarks" / "programbench.yaml")
    glm = get_config_from_spec(package_dir / "config" / "benchmarks" / "programbench_glm52.yaml")
    prompt = Template(base["agent"]["instance_template"], undefined=StrictUndefined).render(
        system="Linux",
        release="release",
        version="version",
        machine="x86_64",
    )

    assert glm["agent"]["agent_class"] == "default"
    assert get_agent_class(glm["agent"]["agent_class"]) is DefaultAgent
    assert glm["model"]["model_class"] == "litellm_text_completion"
    assert glm["model"]["cost_tracking"] == "ignore_errors"
    assert glm["model"]["reasoning_parser"] == "glm47_moe"
    assert glm["model"]["tool_call_parser"] == "glm47_moe"
    assert not {"tokenizer_name", "prompt_template", "chat_template"} & glm["model"].keys()
    assert "format_error_template" not in glm["model"]
    assert glm["model"]["model_kwargs"] == {
        "api_base": "http://fs-mbz-gpu-404:8000/v1",
        "drop_params": True,
        "max_tokens": 131072,
        "temperature": 1.0,
        "top_p": 0.95,
    }
    assert '[Makes bash tool call with {"command": "ls -la"} as arguments]' in prompt
    assert "```bash\nanything\n```" in prompt
    assert "mswea_bash_command" not in prompt


@pytest.mark.parametrize(
    ("script_name", "array"),
    [
        ("programbench_glm52.sbatch", "0-199%100"),
        (
            "programbench_advisor_glm52.sbatch",
            "0,20,33,50,74,81,89,109,136,138,160,161,164,166,188,189,195",
        ),
    ],
)
def test_glm52_launchers_use_comet_gateway_and_local_credential(script_name, array):
    script = (package_dir.parent.parent / "scripts" / script_name).read_text()

    assert f"#SBATCH --array={array}" in script
    assert "#SBATCH --partition=main" in script
    assert 'GATEWAY_FILE="/mnt/weka/shrd/public/teams/k2m/comet/gateway.json"' in script
    assert 'pixi run --as-is python - "${GATEWAY_FILE}"' in script
    assert 'gateway.get("base_url", "").rstrip("/")' in script
    assert 'print(f"{base_url}/v1")' in script
    assert "export HOSTED_VLLM_API_BASE" in script
    assert "fs-mbz-gpu-934:8081" not in script
    assert 'dotenv_values(sys.argv[1]).get("COMET_API_KEY")' in script
    assert "f\"{os.environ['HOSTED_VLLM_API_BASE']}/models\"" in script
    assert 'model.get("id") == "glm-5.2-512k-2n"' in script
    assert "GLM gateway must expose exactly one glm-5.2-512k-2n model ID" in script
    assert '-c "model.model_kwargs.api_base=${HOSTED_VLLM_API_BASE}"' in script
    assert "-c model.tokenizer_name=zai-org/glm-5.2-fp8" in script
    assert '--model "${GLM_MODEL}"' in script
    assert "ck_" not in script


def test_programbench_kimi_k3_config_uses_native_tokenizer_protocol():
    kimi = get_config_from_spec(package_dir / "config" / "benchmarks" / "programbench_kimi_k3.yaml")

    assert kimi["agent"]["agent_class"] == "default"
    assert kimi["model"]["model_class"] == "litellm_text_completion"
    assert kimi["model"]["tokenizer_name"] == "moonshotai/Kimi-K3"
    assert kimi["model"]["tokenizer_kwargs"] == {
        "revision": "9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
        "trust_remote_code": True,
    }
    assert kimi["model"]["reasoning_parser"] == "kimi_k3"
    assert kimi["model"]["tool_call_parser"] == "kimi_k3"
    assert not {"api_base", "api_key"} & kimi["model"]["model_kwargs"].keys()


@pytest.mark.parametrize(
    ("script_name", "array"),
    [
        ("programbench_kimi_k3.sbatch", "0-199%100"),
        (
            "programbench_advisor_kimi_k3.sbatch",
            "0,20,33,50,74,81,89,109,136,138,160,161,164,166,188,189,195",
        ),
    ],
)
def test_kimi_k3_launchers_use_comet_gateway_and_local_credential(script_name, array):
    script = (package_dir.parent.parent / "scripts" / script_name).read_text()

    assert f"#SBATCH --array={array}" in script
    assert "#SBATCH --partition=main" in script
    assert 'GATEWAY_FILE="/mnt/weka/shrd/public/teams/k2m/comet/gateway.json"' in script
    assert 'pixi run --as-is python - "${GATEWAY_FILE}"' in script
    assert 'gateway.get("base_url", "").rstrip("/")' in script
    assert 'print(f"{base_url}/v1")' in script
    assert "export HOSTED_VLLM_API_BASE" in script
    assert "fs-mbz-gpu-934:8081" not in script
    assert 'dotenv_values(sys.argv[1]).get("COMET_API_KEY")' in script
    assert "f\"{os.environ['HOSTED_VLLM_API_BASE']}/models\"" in script
    assert 'model.get("id") == "kimi-k3"' in script
    assert "Kimi gateway must expose exactly one kimi-k3 model ID" in script
    assert 'export HF_MODULES_CACHE="${JOB_TMP_ROOT}/huggingface-modules"' in script
    assert "-c src/minisweagent/config/benchmarks/programbench_kimi_k3.yaml" in script
    assert '--model "${KIMI_MODEL}"' in script
    assert "ck_" not in script


@pytest.mark.slow
def test_container_with_network_none_has_no_internet(container_executable):
    """A container started with ``--network none`` (our default) cannot reach the internet."""
    env = DockerEnvironment(
        image=_TEST_IMAGE,
        executable=container_executable,
        run_args=["--rm", "--network", "none"],
    )
    try:
        result = env.execute(
            {
                "command": (
                    "python3 -c 'import socket; socket.create_connection((\"1.1.1.1\", 80), timeout=2)' "
                    "&& echo INTERNET_OK || echo INTERNET_BLOCKED"
                )
            }
        )
        assert "INTERNET_BLOCKED" in result["output"]
        assert "INTERNET_OK" not in result["output"]
    finally:
        env.cleanup()


# ---------------------------------------------------------------------------
# programbench API compatibility (requires programbench installed)
# ---------------------------------------------------------------------------


def test_real_programbench_api_contract():
    """The runner relies on a specific shape from ``load_all_instances`` / ``filter_instances``."""
    pytest.importorskip("programbench")
    from programbench.utils.instance_filters import filter_instances
    from programbench.utils.load_data import load_all_instances

    instances = load_all_instances(include_tests=False)
    assert isinstance(instances, list) and instances
    for inst in instances:
        assert "instance_id" in inst, f"missing instance_id: {inst}"
        assert "image_name" in inst, f"missing image_name: {inst}"

    # The runner passes filter_spec / slice_spec / shuffle by keyword
    filtered = filter_instances(instances, filter_spec="^abishekvashok", slice_spec="0:1", shuffle=False)
    assert isinstance(filtered, list)


# ---------------------------------------------------------------------------
# Full main() integration against real programbench + real docker
# ---------------------------------------------------------------------------


class _SubmittingModelConfig(BaseModel):
    model_name: str = "submitting_model"


class _SubmittingModel:
    """Test model whose ``query`` raises ``Submitted`` so the agent exits cleanly on step 1."""

    def __init__(self):
        self.cost = 0.0
        self.n_calls = 0
        self.config = _SubmittingModelConfig()

    def query(self, *args, **kwargs):
        self.n_calls += 1
        raise Submitted(
            {"role": "exit", "content": "Submitted", "extra": {"exit_status": "Submitted", "submission": "done"}}
        )

    def format_message(self, **kwargs) -> dict:
        return dict(**kwargs)

    def format_observation_messages(self, message, outputs, template_vars=None) -> list[dict]:
        return [self.format_message(role="user", content=str(o)) for o in outputs]

    def get_template_vars(self, **kwargs) -> dict:
        return self.config.model_dump() | {"n_model_calls": self.n_calls, "model_cost": self.cost}

    def serialize(self) -> dict:
        return {"info": {"model_stats": {"instance_cost": self.cost, "api_calls": self.n_calls}}}


@pytest.mark.slow
def test_programbench_end_to_end_real_docker(real_programbench_first_instance, tmp_path, container_executable):
    """Real programbench API + real programbench docker image. Only the model is mocked."""
    instance = real_programbench_first_instance
    # The default config asks for resources (--user agent / 20 CPUs / 60g RAM) that
    # CI runners may not have. Override run_args with the bare minimum (keeping
    # ``--network none`` since the agent is supposed to run offline).
    run_args_override = 'environment.run_args=["--rm", "--network", "none"]'
    with patch("minisweagent.run.benchmarks.programbench.get_model", side_effect=lambda **kw: _SubmittingModel()):
        main(
            slice_spec="",
            filter_spec=f"^{instance['instance_id']}$",
            shuffle=False,
            output=str(tmp_path),
            workers=1,
            model=None,
            model_class=None,
            agent_class=None,
            redo_existing=False,
            config_spec=[
                str(package_dir / "config" / "benchmarks" / "programbench.yaml"),
                run_args_override,
            ],
            environment_class=None,
        )

    iid = instance["instance_id"]
    submission = tmp_path / iid / "submission.tar.gz"
    workspace = tmp_path / iid / "workspace.tar.gz"
    traj = tmp_path / iid / f"{iid}.traj.json"

    assert submission.exists() and submission.stat().st_size > 0
    with tarfile.open(submission, "r:gz") as tf:
        assert tf.getnames(), "submission tarball should not be empty"
        assert "./executable" not in tf.getnames()
    assert workspace.exists() and workspace.stat().st_size > 0
    with tarfile.open(workspace, "r:gz") as tf:
        assert "./executable" in tf.getnames()

    assert traj.exists()
    data = json.loads(traj.read_text())
    assert data["instance_id"] == iid
    assert data["info"]["exit_status"] == "Submitted"


@pytest.mark.slow
def test_programbench_skip_existing_real_docker(real_programbench_first_instance, tmp_path, container_executable):
    """A complete generation bundle should make ``main()`` skip the instance."""
    instance = real_programbench_first_instance
    iid = instance["instance_id"]
    instance_dir = tmp_path / iid
    instance_dir.mkdir(parents=True)
    (instance_dir / f"{iid}.traj.json").write_text(json.dumps({"info": {"exit_status": "Submitted"}}))
    source = tmp_path / "source"
    source.mkdir()
    (source / "compile.sh").write_text("#!/bin/sh\n")
    (source / "executable").write_text("candidate")
    with tarfile.open(instance_dir / "submission.tar.gz", "w:gz") as archive:
        archive.add(source / "compile.sh", arcname="./compile.sh")
    with tarfile.open(instance_dir / "workspace.tar.gz", "w:gz") as archive:
        archive.add(source / "compile.sh", arcname="./compile.sh")
        archive.add(source / "executable", arcname="./executable")
    artifacts = {path.name: path.read_bytes() for path in instance_dir.iterdir()}

    with (
        patch("minisweagent.run.benchmarks.programbench.get_model") as mock_get_model,
        patch("minisweagent.run.benchmarks.programbench.get_environment") as mock_get_env,
    ):
        main(
            slice_spec="",
            filter_spec=f"^{iid}$",
            shuffle=False,
            output=str(tmp_path),
            workers=1,
            model=None,
            model_class=None,
            agent_class=None,
            redo_existing=False,
            config_spec=[str(package_dir / "config" / "benchmarks" / "programbench.yaml")],
            environment_class=None,
        )

    mock_get_model.assert_not_called()
    mock_get_env.assert_not_called()
    assert {path.name: path.read_bytes() for path in instance_dir.iterdir()} == artifacts
