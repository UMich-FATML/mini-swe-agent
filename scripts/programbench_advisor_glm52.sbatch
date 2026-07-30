#!/usr/bin/env bash
#SBATCH --job-name=programbench-advisor-glm52
#SBATCH --partition=main
#SBATCH --account=k2m
#SBATCH --qos=k2m
#SBATCH --array=0,20,33,50,74,81,89,109,136,138,160,161,164,166,188,189,195
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=logs/programbench-advisor-glm52-%A_%a.out
#SBATCH --error=logs/programbench-advisor-glm52-%A_%a.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    ADVISOR_ROOT="${SLURM_SUBMIT_DIR}"
else
    ADVISOR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
if [[ ! -f "${ADVISOR_ROOT}/pixi.toml" ]]; then
    echo "Could not locate the advisor checkout at ${ADVISOR_ROOT}" >&2
    exit 2
fi
cd "${ADVISOR_ROOT}"

TASK_INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
case "${TASK_INDEX}" in
    0|20|33|50|74|81|89|109|136|138|160|161|164|166|188|189|195) ;;
    *)
        echo "ProgramBench task index is not part of the GLM-5.2 advisor rerun: ${TASK_INDEX}" >&2
        exit 2
        ;;
esac

GATEWAY_FILE="/mnt/weka/shrd/public/teams/k2m/comet/gateway.json"
HOSTED_VLLM_API_BASE="$(
    pixi run --as-is python - "${GATEWAY_FILE}" <<'PY'
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

gateway_file = Path(sys.argv[1])
if not gateway_file.is_file():
    raise SystemExit(f"Comet gateway file is missing: {gateway_file}")
try:
    gateway = json.loads(gateway_file.read_text())
except json.JSONDecodeError as error:
    raise SystemExit(f"Invalid JSON in {gateway_file}: {error}") from error
base_url = gateway.get("base_url", "").rstrip("/") if isinstance(gateway, dict) else ""
parsed = urlparse(base_url)
if parsed.scheme not in {"http", "https"} or not parsed.netloc:
    raise SystemExit(f"Invalid base_url in {gateway_file}")
print(f"{base_url}/v1")
PY
)"
export HOSTED_VLLM_API_BASE
export HOSTED_VLLM_API_KEY="$(
    pixi run --as-is python - "${ADVISOR_ROOT}/.env" <<'PY'
import sys

from dotenv import dotenv_values

api_key = dotenv_values(sys.argv[1]).get("COMET_API_KEY")
if not api_key:
    raise SystemExit(f"COMET_API_KEY is missing from {sys.argv[1]}")
print(api_key)
PY
)"
GLM_MODEL="$(
    pixi run --as-is python - <<'PY'
import json
import os
from urllib.request import ProxyHandler, Request, build_opener

request = Request(
    f"{os.environ['HOSTED_VLLM_API_BASE']}/models",
    headers={"Authorization": f"Bearer {os.environ['HOSTED_VLLM_API_KEY']}"},
)
with build_opener(ProxyHandler({})).open(request, timeout=30) as response:
    payload = json.load(response)
models = payload.get("data") if isinstance(payload, dict) else None
if not isinstance(models, list):
    raise SystemExit("GLM gateway returned an invalid model list")
matches = [
    model["id"] for model in models if isinstance(model, dict) and model.get("id") == "glm-5.2-512k-2n"
]
if len(matches) != 1:
    raise SystemExit("GLM gateway must expose exactly one glm-5.2-512k-2n model ID")
print(f"hosted_vllm/{matches[0]}")
PY
)"

RUN_DIR="${PROGRAMBENCH_RUN_DIR:-${ADVISOR_ROOT}/programbench_with_advisor_results_glm52}"
RESUME_DIR="${PROGRAMBENCH_RESUME_DIR:-${ADVISOR_ROOT}/programbench_results_glm52}"
JOB_KEY="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:?SLURM_JOB_ID is required}}_${TASK_INDEX}"
JOB_TMP_ROOT="${SLURM_TMPDIR:-${ADVISOR_ROOT}/.programbench-advisor-cache/tmp/${JOB_KEY}}"
mkdir -p "${RUN_DIR}" "${JOB_TMP_ROOT}" "${ADVISOR_ROOT}/.apptainer/cache"

export TMPDIR="${JOB_TMP_ROOT}"
export HF_HOME="${HF_HOME:-/mnt/weka/home/yuekai.sun/shrd/huggingface}"
export APPTAINER_CACHEDIR="${ADVISOR_ROOT}/.apptainer/cache"
export PROGRAMBENCH_APPTAINER_TMPDIR="${JOB_TMP_ROOT}/evaluation"
export PROGRAMBENCH_APPTAINER_EXECUTABLE="apptainer"
export MSWEA_SINGULARITY_EXECUTABLE="apptainer"
export MSWEA_COST_TRACKING="ignore_errors"

SLICE="${TASK_INDEX}:$((TASK_INDEX + 1))"
INSTANCE_ID="$(
    pixi run --as-is python - "${TASK_INDEX}" <<'PY'
import sys

from programbench.utils.instance_filters import filter_instances
from programbench.utils.load_data import load_all_instances

index = int(sys.argv[1])
instances = filter_instances(
    load_all_instances(include_tests=False),
    slice_spec=f"{index}:{index + 1}",
)
print(instances[0]["instance_id"])
PY
)"

echo "Running advisor for ${INSTANCE_ID} (ProgramBench slice ${SLICE})"
pixi run --as-is mini-extra programbench-with-advisor \
    -c src/minisweagent/config/benchmarks/programbench.yaml \
    -c src/minisweagent/config/benchmarks/programbench_glm52.yaml \
    -c "model.model_kwargs.api_base=${HOSTED_VLLM_API_BASE}" \
    -c model.tokenizer_name=zai-org/glm-5.2-fp8 \
    --model "${GLM_MODEL}" \
    --environment-class singularity \
    --slice "${SLICE}" \
    --resume-from "${RESUME_DIR}" \
    --workers 1 \
    --output "${RUN_DIR}"

INSTANCE_DIR="${RUN_DIR}/${INSTANCE_ID}"
TRAJECTORY="${INSTANCE_DIR}/${INSTANCE_ID}.traj.json"
SUBMISSION="${INSTANCE_DIR}/submission.tar.gz"
WORKSPACE="${INSTANCE_DIR}/workspace.tar.gz"
EVALUATION="${INSTANCE_DIR}/${INSTANCE_ID}.eval.json"
ATTEMPT_DIR="${INSTANCE_DIR}/attempts/001"
ARTIFACTS=(
    "${TRAJECTORY}"
    "${SUBMISSION}"
    "${WORKSPACE}"
    "${EVALUATION}"
    "${ATTEMPT_DIR}/${INSTANCE_ID}.traj.json"
    "${ATTEMPT_DIR}/submission.tar.gz"
    "${ATTEMPT_DIR}/workspace.tar.gz"
    "${ATTEMPT_DIR}/${INSTANCE_ID}.eval.json"
)
for artifact in "${ARTIFACTS[@]}"; do
    if [[ ! -s "${artifact}" ]]; then
        echo "Advisor run did not produce ${artifact}" >&2
        exit 1
    fi
done
pixi run --as-is python -c \
    'import sys; from pathlib import Path; from minisweagent.run.benchmarks.programbench import validate_generation_artifacts; validate_generation_artifacts(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))' \
    "${TRAJECTORY}" "${SUBMISSION}" "${WORKSPACE}"

echo "Completed advisor run for ${INSTANCE_ID}: ${EVALUATION}"
