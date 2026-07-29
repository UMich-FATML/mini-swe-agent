"""Run mini-SWE-agent on FrontierBench with Harbor and Apptainer."""

import asyncio
import concurrent.futures
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import tomllib
import typer
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.singularity.singularity import SingularityEnvironment
from harbor.job import Job
from harbor.models.agent.context import AgentContext
from harbor.models.job.config import DatasetConfig, JobConfig
from harbor.models.task.config import EnvironmentConfig as HarborTaskEnvironmentConfig
from harbor.models.trial.config import AgentConfig as HarborAgentConfig
from harbor.models.trial.config import EnvironmentConfig as HarborEnvironmentConfig

from minisweagent import __version__
from minisweagent.agents import get_agent_class
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.exceptions import Submitted
from minisweagent.models import get_model
from minisweagent.utils.log import logger
from minisweagent.utils.serialize import UNSET, recursive_merge

_HELP_TEXT = """Run mini-SWE-agent on FrontierBench through Harbor.

Requires a FrontierBench checkout and externally prepared Apptainer images.
Harbor writes its native result, lock, config, verifier, and trial artifacts.
"""

DEFAULT_CONFIG_FILE = builtin_config_dir / "benchmarks" / "frontierbench.yaml"
DEFAULT_DATASET_PATH = Path.home() / "shrd" / "frontier-bench"
DEFAULT_MANIFEST_NAME = "manifest.json"
TRAJECTORY_FILENAME = "mini-swe-agent.traj.json"
WORKSPACE_FILENAME = "workspace.tar.gz"
_COMPOSE_FILENAMES = {"compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"}

app = typer.Typer(rich_markup_mode="rich", add_completion=False)


@dataclass(frozen=True)
class ManifestImage:
    path: str
    environment_tree: str


@dataclass(frozen=True)
class ImageManifest:
    source_commit: str
    images: dict[str, ManifestImage]
    digest: str


@dataclass(frozen=True)
class TaskSelection:
    task_names: list[str]
    unsupported: dict[str, str]


@dataclass(frozen=True)
class BridgeConfig:
    cwd: str = "/app"
    timeout: int = 180
    env: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, config: dict) -> "BridgeConfig":
        return cls(
            cwd=config.get("cwd", "/app"),
            timeout=config.get("timeout", 180),
            env=dict(config.get("env", {})),
        )


@dataclass
class HarborEnvironmentBridge:
    """Expose Harbor's async environment through mini-SWE-agent's sync protocol."""

    environment: BaseEnvironment
    loop: asyncio.AbstractEventLoop
    config: BridgeConfig
    _cancelled: threading.Event = field(default_factory=threading.Event, init=False)
    _futures: set[concurrent.futures.Future] = field(default_factory=set, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        with self._lock:
            if self._cancelled.is_set():
                raise RuntimeError("FrontierBench agent execution was cancelled")
            future = asyncio.run_coroutine_threadsafe(
                self.environment.exec(
                    action.get("command", ""),
                    cwd=cwd or self.config.cwd,
                    env=self.config.env,
                    timeout_sec=timeout or self.config.timeout,
                ),
                self.loop,
            )
            self._futures.add(future)
        try:
            result = future.result()
            output = self._format_result(result)
        except Exception as exc:
            if self._cancelled.is_set():
                raise RuntimeError("FrontierBench agent execution was cancelled") from exc
            output = {
                "output": getattr(exc, "output", "") or "",
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {exc}",
                "extra": {"exception_type": type(exc).__name__, "exception": str(exc)},
            }
        finally:
            with self._lock:
                self._futures.discard(future)
        self._check_finished(output)
        return output

    @staticmethod
    def _format_result(result: ExecResult) -> dict[str, Any]:
        stdout, stderr = result.stdout or "", result.stderr or ""
        return {
            "output": stdout + ("" if not stdout or stdout.endswith("\n") or not stderr else "\n") + stderr,
            "returncode": result.return_code,
            "exception_info": "",
        }

    @staticmethod
    def _check_finished(output: dict) -> None:
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    def cancel(self) -> None:
        with self._lock:
            self._cancelled.set()
            for future in self._futures:
                future.cancel()

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(asdict(self.config), platform.uname()._asdict(), os.environ, kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": asdict(self.config),
                    "environment_type": f"{type(self).__module__}.{type(self).__name__}",
                }
            }
        }


class FrontierBenchAgent(BaseAgent):
    """Run the repository's editable mini-SWE-agent against a Harbor environment."""

    def __init__(
        self,
        *args,
        mini_config: dict,
        save_workspace: bool = True,
        workspace_timeout: int = 600,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.mini_config = mini_config
        self.save_workspace = save_workspace
        self.workspace_timeout = workspace_timeout

    @staticmethod
    def name() -> str:
        return "mini-swe-agent"

    def version(self) -> str:
        return __version__

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        bridge = HarborEnvironmentBridge(
            environment,
            asyncio.get_running_loop(),
            BridgeConfig.from_dict(self.mini_config.get("environment", {})),
        )
        state: dict[str, Any] = {}
        failure: BaseException | None = None

        def run_mini_agent() -> None:
            agent_config = dict(self.mini_config.get("agent", {}))
            agent_config["output_path"] = self.logs_dir / TRAJECTORY_FILENAME
            state["agent"] = get_agent_class(agent_config.pop("agent_class", "default"))(
                get_model(config=self.mini_config.get("model", {})),
                bridge,
                **agent_config,
            )
            state["info"] = state["agent"].run(instruction)

        worker = asyncio.get_running_loop().run_in_executor(None, run_mini_agent)
        try:
            await asyncio.shield(worker)
        except BaseException as exc:
            failure = exc
            bridge.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(worker), timeout=5)
            except BaseException:
                pass
            raise
        finally:
            bridge.cancel()
            if agent := state.get("agent"):
                info = state.get("info", {})
                context.cost_usd = agent.cost
                context.metadata = {
                    "api_calls": agent.n_calls,
                    "exit_status": info.get("exit_status") or self._last_exit_status(agent.messages),
                    "trajectory": TRAJECTORY_FILENAME,
                    "workspace": WORKSPACE_FILENAME if self.save_workspace else None,
                }
            if self.save_workspace:
                try:
                    await self._save_workspace(environment)
                except BaseException:
                    if failure is None:
                        raise
                    self.logger.exception("Failed to save workspace after agent failure")

    @staticmethod
    def _last_exit_status(messages: list[dict]) -> str:
        return messages[-1].get("extra", {}).get("exit_status", "") if messages else ""

    async def _save_workspace(self, environment: BaseEnvironment) -> None:
        temporary = f"/logs/agent/.{WORKSPACE_FILENAME}.tmp"
        result = await environment.exec(
            f"rm -f {temporary} && tar -czf {temporary} -C /app . && mv {temporary} /logs/agent/{WORKSPACE_FILENAME}",
            timeout_sec=self.workspace_timeout,
        )
        if result.return_code:
            raise RuntimeError(f"Failed to archive /app: {result.stdout or ''}{result.stderr or ''}")
        archive = self.logs_dir / WORKSPACE_FILENAME
        if not archive.is_file() or not archive.stat().st_size:
            raise RuntimeError(f"Workspace archive was not written to {archive}")


class FrontierBenchApptainerEnvironment(SingularityEnvironment):
    """Use a prevalidated task-specific SIF for both agent and verifier."""

    def __init__(
        self,
        *args,
        environment_name: str,
        task_env_config: HarborTaskEnvironmentConfig,
        sif_images: dict[str, str],
        manifest_digest: str,
        source_commit: str,
        **kwargs,
    ):
        self.manifest_digest = manifest_digest
        self.source_commit = source_commit
        if environment_name not in sif_images:
            raise ValueError(f"No SIF image configured for FrontierBench task {environment_name!r}")
        super().__init__(
            *args,
            environment_name=environment_name,
            task_env_config=task_env_config.model_copy(update={"docker_image": sif_images[environment_name]}),
            **kwargs,
        )


def _git(checkout: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(checkout), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def load_image_manifest(path: Path) -> ImageManifest:
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != {"schema_version", "source_commit", "images"}:
        raise ValueError("Image manifest must contain only schema_version, source_commit, and images")
    if (
        type(data["schema_version"]) is not int
        or data["schema_version"] != 1
        or not isinstance(data["source_commit"], str)
        or not isinstance(data["images"], dict)
    ):
        raise ValueError("Image manifest has an invalid schema")
    images: dict[str, ManifestImage] = {}
    for task_name, image in data["images"].items():
        if (
            not isinstance(task_name, str)
            or not isinstance(image, dict)
            or set(image) != {"path", "environment_tree"}
            or not isinstance(image["path"], str)
            or not isinstance(image["environment_tree"], str)
        ):
            raise ValueError(f"Invalid image manifest entry for {task_name!r}")
        images[task_name] = ManifestImage(**image)
    return ImageManifest(data["source_commit"], images, hashlib.sha256(raw).hexdigest())


def unsupported_reason(task_dir: Path) -> str | None:
    environment_dir = task_dir / "environment"
    if any((environment_dir / filename).exists() for filename in _COMPOSE_FILENAMES):
        return "Docker Compose environments are not supported"
    task_config = tomllib.loads((task_dir / "task.toml").read_text())
    if task_config.get("environment", {}).get("gpus", 0) > 0:
        return "GPU tasks are not supported"
    return None


def select_tasks(
    dataset_path: Path,
    *,
    filter_spec: str = "",
    slice_spec: str = "",
    shuffle: bool = False,
) -> TaskSelection:
    tasks_dir = dataset_path / "tasks"
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"FrontierBench tasks directory not found: {tasks_dir}")
    pattern = re.compile(filter_spec)
    matched = [
        path
        for path in sorted(tasks_dir.iterdir())
        if path.is_dir() and (path / "task.toml").is_file() and pattern.match(path.name)
    ]
    unsupported = {path.name: reason for path in matched if (reason := unsupported_reason(path))}
    selected = [path.name for path in matched if path.name not in unsupported]
    if shuffle:
        random.Random(42).shuffle(selected)
    if slice_spec:
        parts = [int(part) if part else None for part in slice_spec.split(":")]
        if len(parts) > 3:
            raise ValueError(f"Invalid slice specification: {slice_spec!r}")
        selected = selected[slice(*parts)]
    if not selected:
        details = f"; unsupported matches: {unsupported}" if unsupported else ""
        raise ValueError(f"No supported FrontierBench tasks matched the selection{details}")
    return TaskSelection(selected, unsupported)


def validate_image_manifest(
    dataset_path: Path,
    manifest_path: Path,
    task_names: list[str],
    *,
    inspect: bool = True,
) -> tuple[ImageManifest, dict[str, str]]:
    dataset_path = dataset_path.expanduser().resolve()
    manifest = load_image_manifest(manifest_path.expanduser().resolve())
    head = _git(dataset_path, "rev-parse", "HEAD")
    if manifest.source_commit != head:
        raise ValueError(f"Image manifest commit {manifest.source_commit} does not match checkout HEAD {head}")
    dirty = _git(dataset_path, "status", "--porcelain", "--", *(f"tasks/{name}" for name in task_names))
    if dirty:
        raise ValueError(f"Selected FrontierBench task files are dirty:\n{dirty}")

    cache_dir = (dataset_path / ".sif-cache").resolve()
    images: dict[str, str] = {}
    apptainer = shutil.which("apptainer") if inspect else None
    if inspect and not apptainer:
        raise FileNotFoundError("apptainer is required to validate and run FrontierBench images")
    for task_name in task_names:
        if task_name not in manifest.images:
            raise ValueError(f"Image manifest has no entry for selected task {task_name!r}")
        image = manifest.images[task_name]
        image_path = (dataset_path / image.path).resolve()
        if not image_path.is_relative_to(cache_dir):
            raise ValueError(f"Image for {task_name!r} must resolve inside {cache_dir}")
        if image_path.suffix != ".sif" or not image_path.is_file():
            raise FileNotFoundError(f"Ready SIF image not found for {task_name!r}: {image_path}")
        tree = _git(dataset_path, "rev-parse", f"HEAD:tasks/{task_name}/environment")
        if image.environment_tree != tree:
            raise ValueError(f"Image for {task_name!r} does not match its environment tree")
        if apptainer:
            subprocess.run([apptainer, "inspect", str(image_path)], check=True, capture_output=True, text=True)
        images[task_name] = str(image_path)
    return manifest, images


@contextmanager
def apptainer_singularity_shim():
    apptainer = shutil.which("apptainer")
    if not apptainer:
        raise FileNotFoundError("apptainer is required to run FrontierBench")
    previous_path = os.environ.get("PATH")
    with tempfile.TemporaryDirectory(prefix="frontierbench-apptainer-") as temporary:
        Path(temporary, "singularity").symlink_to(apptainer)
        os.environ["PATH"] = f"{temporary}{os.pathsep}{previous_path or ''}"
        try:
            yield
        finally:
            if previous_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = previous_path


async def run_harbor(config: JobConfig) -> None:
    await (await Job.create(config)).run()


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    slice_spec: str = typer.Option("", "--slice", help="Slice supported task IDs (e.g., '0:5')", rich_help_panel="Data selection"),
    filter_spec: str = typer.Option("", "--filter", help="Filter task IDs by regex", rich_help_panel="Data selection"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle supported tasks deterministically", rich_help_panel="Data selection"),
    output: str = typer.Option("", "-o", "--output", help="Harbor job directory", rich_help_panel="Basic"),
    workers: int = typer.Option(1, "-w", "--workers", min=1, help="Number of concurrent Harbor trials", rich_help_panel="Basic"),
    model: str | None = typer.Option(None, "-m", "--model", help="Model to use", rich_help_panel="Basic"),
    model_class: str | None = typer.Option(None, "--model-class", help="Model class to use", rich_help_panel="Advanced"),
    agent_class: str | None = typer.Option(None, "--agent-class", help="Agent class to use", rich_help_panel="Advanced"),
    config_spec: list[str] = typer.Option([str(DEFAULT_CONFIG_FILE)], "-c", "--config", help="Config files (merged left to right)", rich_help_panel="Basic"),
    dataset_path: Path = typer.Option(DEFAULT_DATASET_PATH, "--dataset-path", help="FrontierBench checkout", rich_help_panel="Data"),
    image_manifest: Path | None = typer.Option(None, "--image-manifest", help="Prepared SIF manifest (default: CHECKOUT/.sif-cache/manifest.json)", rich_help_panel="Data"),
    save_workspace: bool = typer.Option(True, "--save-workspace/--no-save-workspace", help="Save /app as agent/workspace.tar.gz", rich_help_panel="Artifacts"),
) -> None:
    # fmt: on
    dataset_path = dataset_path.expanduser().resolve()
    selection = select_tasks(
        dataset_path,
        filter_spec=filter_spec,
        slice_spec=slice_spec,
        shuffle=shuffle,
    )
    if selection.unsupported:
        logger.warning(f"Skipping {len(selection.unsupported)} unsupported matching tasks: {selection.unsupported}")
    manifest, sif_images = validate_image_manifest(
        dataset_path,
        image_manifest or dataset_path / ".sif-cache" / DEFAULT_MANIFEST_NAME,
        selection.task_names,
    )

    configs = [get_config_from_spec(spec) for spec in config_spec]
    configs.append(
        {
            "agent": {"agent_class": agent_class or UNSET},
            "model": {"model_name": model or UNSET, "model_class": model_class or UNSET},
        }
    )
    mini_config = recursive_merge(*configs)
    model_name = mini_config.get("model", {}).get("model_name") or os.getenv("MSWEA_MODEL_NAME")
    if not model_name:
        raise ValueError("No model configured; pass --model or set MSWEA_MODEL_NAME")
    mini_config.setdefault("model", {})["model_name"] = model_name

    output_path = (Path(output) if output else Path(f"frontierbench_results_{int(time.time())}")).expanduser().resolve()
    logger.info(f"Running {len(selection.task_names)} FrontierBench tasks in {output_path}")
    job_config = JobConfig(
        job_name=output_path.name,
        jobs_dir=output_path.parent,
        n_concurrent_trials=workers,
        agents=[
            HarborAgentConfig(
                import_path=f"{__name__}:FrontierBenchAgent",
                model_name=model_name,
                kwargs={"mini_config": mini_config, "save_workspace": save_workspace},
            )
        ],
        datasets=[DatasetConfig(path=dataset_path / "tasks", task_names=selection.task_names)],
        environment=HarborEnvironmentConfig(
            import_path=f"{__name__}:FrontierBenchApptainerEnvironment",
            kwargs={
                "sif_images": sif_images,
                "manifest_digest": manifest.digest,
                "source_commit": manifest.source_commit,
            },
        ),
    )
    with apptainer_singularity_shim():
        asyncio.run(run_harbor(job_config))


if __name__ == "__main__":
    app()
