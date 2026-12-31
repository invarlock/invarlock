#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE_REQ_DIR="${ROOT_DIR}/requirements"
MODE="write"
GROUP="all"

usage() {
  cat <<'EOF'
Usage: scripts/security/refresh_pinned_requirements.sh [options]

Options:
  --write              Rewrite checked-in requirement locks (default).
  --check              Compile into a temporary copy without modifying requirements/.
  --group GROUP        all or workflows (default: all).
  --help, -h           Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --write)
      MODE="write"
      shift
      ;;
    --check)
      MODE="check"
      shift
      ;;
    --group)
      if [[ $# -lt 2 || "${2:-}" == --* ]]; then
        echo "ERROR: --group requires a value." >&2
        exit 2
      fi
      GROUP="${2:-}"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${GROUP}" in
  all|workflows) ;;
  *)
    echo "ERROR: --group must be one of: all, workflows" >&2
    exit 2
    ;;
esac

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv is required to compile pinned requirements." >&2
  exit 127
fi

python3 "${ROOT_DIR}/scripts/security/build_hardened_accelerate_wheel.py" bootstrap
python3 "${ROOT_DIR}/scripts/security/build_restricted_pillow_wheel.py" --all
python3 "${ROOT_DIR}/scripts/security/build_restricted_openai_evals_wheel.py" bootstrap

REQ_DIR="${SOURCE_REQ_DIR}"
TMP_REQ_DIR=""
if [[ "${MODE}" == "check" ]]; then
  TMP_REQ_DIR="$(mktemp -d "${TMPDIR:-/tmp}/invarlock-req-check.XXXXXX")"
  trap 'rm -rf "${TMP_REQ_DIR}"' EXIT
  cp -R "${SOURCE_REQ_DIR}/." "${TMP_REQ_DIR}/"
  REQ_DIR="${TMP_REQ_DIR}"
fi

WORKFLOW_DIR="${REQ_DIR}/workflows"

mkdir -p "${WORKFLOW_DIR}"

compile_pyproject() {
  local output="$1"
  local output_arg="$1"
  shift
  if [[ "${output}" == "${ROOT_DIR}/"* ]]; then
    output_arg="${output#${ROOT_DIR}/}"
  fi
  (
    cd "${ROOT_DIR}"
    uv pip compile pyproject.toml \
      --constraint requirements/security-constraints.in \
      --python-platform x86_64-unknown-linux-gnu \
      --find-links runtime/wheels \
      --generate-hashes \
      --output-file "${output_arg}" \
      "$@"
  )
}

compile_req_platform() {
  local input="$1"
  local output="$2"
  local input_arg="$1"
  local output_arg="$2"
  shift 2
  if [[ "${input}" == "${ROOT_DIR}/"* && "${output}" == "${ROOT_DIR}/"* ]]; then
    input_arg="${input#${ROOT_DIR}/}"
    output_arg="${output#${ROOT_DIR}/}"
  fi
  (
    cd "${ROOT_DIR}"
    uv pip compile "${input_arg}" \
      --constraint requirements/security-constraints.in \
      --find-links runtime/wheels \
      --generate-hashes \
      --output-file "${output_arg}" \
      "$@"
  )
}

compile_release_install() {
  local output="$1"
  local python_version="$2"
  local input="${3:-requirements/workflows/release-install.in}"
  local output_arg="$1"
  if [[ "${output}" == "${ROOT_DIR}/"* ]]; then
    output_arg="${output#${ROOT_DIR}/}"
  fi
  (
    cd "${ROOT_DIR}"
    uv pip compile \
      "${input}" \
      --constraint requirements/security-constraints.in \
      --python-platform x86_64-unknown-linux-gnu \
      --python-version "${python_version}" \
      --find-links runtime/wheels \
      --generate-hashes \
      --custom-compile-command "scripts/security/refresh_pinned_requirements.sh --write --group workflows" \
      --output-file "${output_arg}"
  )
}

run_workflow_locks() {
  compile_pyproject "${WORKFLOW_DIR}/ci-hf-py312.txt" \
    --python-version 3.12 \
    --group runtime-test \
    --group ci

  compile_pyproject "${WORKFLOW_DIR}/core-py312.txt" \
    --python-version 3.12

  compile_pyproject "${WORKFLOW_DIR}/ci-hf-py313.txt" \
    --python-version 3.13 \
    --group runtime-test \
    --group ci

  compile_pyproject "${WORKFLOW_DIR}/docs-ci-py313.txt" \
    --python-version 3.13 \
    --group docs

  compile_pyproject "${WORKFLOW_DIR}/hf-py313.txt" \
    --python-version 3.13 \
    --group hf

  compile_req_platform \
    "${WORKFLOW_DIR}/runtime-image.in" \
    "${WORKFLOW_DIR}/runtime-image-py312.txt" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --torch-backend cpu

  compile_req_platform \
    "${WORKFLOW_DIR}/runtime-image.in" \
    "${WORKFLOW_DIR}/runtime-image-py312-aarch64.txt" \
    --python-version 3.12 \
    --python-platform aarch64-unknown-linux-gnu \
    --torch-backend cpu

  compile_req_platform \
    "${WORKFLOW_DIR}/runtime-image-cu126.in" \
    "${WORKFLOW_DIR}/runtime-image-py312-cu126.txt" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --torch-backend cu126

  compile_req_platform \
    "${WORKFLOW_DIR}/runtime-image-cu129.in" \
    "${WORKFLOW_DIR}/runtime-image-py312-cu129.txt" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --torch-backend cu129

  compile_req_platform \
    "${WORKFLOW_DIR}/multimodal-runtime.in" \
    "${WORKFLOW_DIR}/multimodal-runtime-py312.txt" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --torch-backend cu126 \
    --no-deps

  local harness_full_lock="${WORKFLOW_DIR}/.lm-evaluation-harness-full-py312.txt"
  if [[ -f "${WORKFLOW_DIR}/lm-evaluation-harness-py312.txt" ]]; then
    cp "${WORKFLOW_DIR}/lm-evaluation-harness-py312.txt" "${harness_full_lock}"
  fi
  compile_req_platform \
    "${WORKFLOW_DIR}/lm-evaluation-harness.in" \
    "${harness_full_lock}" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --constraints requirements/workflows/runtime-image.in \
    --torch-backend cpu \
    --custom-compile-command "scripts/security/refresh_pinned_requirements.sh --write --group workflows"
  if ! python3 "${ROOT_DIR}/scripts/security/build_cache_free_lm_eval_wheel.py" \
    filter-lock \
    --input "${harness_full_lock}" \
    --output "${WORKFLOW_DIR}/lm-evaluation-harness-py312.txt"; then
    rm -f "${harness_full_lock}"
    return 1
  fi
  rm -f "${harness_full_lock}"

  local harness_cuda_full_lock="${WORKFLOW_DIR}/.lm-evaluation-harness-full-py312-cu129.txt"
  if [[ -f "${WORKFLOW_DIR}/lm-evaluation-harness-py312-cu129.txt" ]]; then
    cp "${WORKFLOW_DIR}/lm-evaluation-harness-py312-cu129.txt" "${harness_cuda_full_lock}"
  fi
  compile_req_platform \
    "${WORKFLOW_DIR}/lm-evaluation-harness.in" \
    "${harness_cuda_full_lock}" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --constraints requirements/workflows/runtime-image-cu129.in \
    --torch-backend cu129 \
    --custom-compile-command "scripts/security/refresh_pinned_requirements.sh --write --group workflows"
  if ! python3 "${ROOT_DIR}/scripts/security/build_cache_free_lm_eval_wheel.py" \
    filter-lock \
    --input "${harness_cuda_full_lock}" \
    --output "${WORKFLOW_DIR}/lm-evaluation-harness-py312-cu129.txt"; then
    rm -f "${harness_cuda_full_lock}"
    return 1
  fi
  rm -f "${harness_cuda_full_lock}"

  for judge_python in 3.12 3.13; do
    compile_pyproject "${WORKFLOW_DIR}/inspect-judge-tests-py${judge_python/./}.txt" \
      "${WORKFLOW_DIR}/inspect-judge-tests.in" \
      --python-version "${judge_python}" \
      --custom-compile-command "scripts/security/refresh_pinned_requirements.sh --write --group workflows"
  done

  for langfuse_python in 3.12 3.13; do
    compile_pyproject "${WORKFLOW_DIR}/langfuse-sdk-tests-py${langfuse_python/./}.txt" \
      "${WORKFLOW_DIR}/langfuse-sdk-tests.in" \
      --constraint "${WORKFLOW_DIR}/inspect-judge-tests-py${langfuse_python/./}.txt" \
      --python-version "${langfuse_python}" \
      --custom-compile-command "scripts/security/refresh_pinned_requirements.sh --write --group workflows"
  done

  compile_req_platform \
    "${WORKFLOW_DIR}/inspect-ai-runtime.in" \
    "${WORKFLOW_DIR}/inspect-ai-runtime-py312.txt" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --constraints "${WORKFLOW_DIR}/runtime-image.in" \
    --torch-backend cpu \
    --custom-compile-command "scripts/security/refresh_pinned_requirements.sh --write --group workflows"

  compile_req_platform \
    "${WORKFLOW_DIR}/inspect-ai-runtime.in" \
    "${WORKFLOW_DIR}/inspect-ai-runtime-py312-cu129.txt" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --constraints "${WORKFLOW_DIR}/runtime-image-cu129.in" \
    --torch-backend cu129 \
    --custom-compile-command "scripts/security/refresh_pinned_requirements.sh --write --group workflows"

  local evals_full_lock="${WORKFLOW_DIR}/.openai-evals-runtime-full-py312.txt"
  if [[ -f "${WORKFLOW_DIR}/openai-evals-runtime-py312.txt" ]]; then
    cp "${WORKFLOW_DIR}/openai-evals-runtime-py312.txt" "${evals_full_lock}"
  fi
  compile_req_platform \
    "${WORKFLOW_DIR}/openai-evals-runtime.in" \
    "${evals_full_lock}" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --constraints "${WORKFLOW_DIR}/evaluator-transaction-runtime.in" \
    --torch-backend cpu \
    --custom-compile-command "scripts/security/refresh_pinned_requirements.sh --write --group workflows"
  if ! python3 "${ROOT_DIR}/scripts/security/build_restricted_openai_evals_wheel.py" \
    filter-lock \
    --input "${evals_full_lock}" \
    --output "${WORKFLOW_DIR}/openai-evals-runtime-py312.txt"; then
    rm -f "${evals_full_lock}"
    return 1
  fi
  rm -f "${evals_full_lock}"

  local evals_cuda_full_lock="${WORKFLOW_DIR}/.openai-evals-runtime-full-py312-cu129.txt"
  if [[ -f "${WORKFLOW_DIR}/openai-evals-runtime-py312-cu129.txt" ]]; then
    cp "${WORKFLOW_DIR}/openai-evals-runtime-py312-cu129.txt" "${evals_cuda_full_lock}"
  fi
  compile_req_platform \
    "${WORKFLOW_DIR}/openai-evals-runtime.in" \
    "${evals_cuda_full_lock}" \
    --python-version 3.12 \
    --python-platform x86_64-unknown-linux-gnu \
    --constraints "${WORKFLOW_DIR}/evaluator-transaction-runtime-cu129.in" \
    --torch-backend cu129 \
    --custom-compile-command "scripts/security/refresh_pinned_requirements.sh --write --group workflows"
  if ! python3 "${ROOT_DIR}/scripts/security/build_restricted_openai_evals_wheel.py" \
    filter-lock \
    --input "${evals_cuda_full_lock}" \
    --output "${WORKFLOW_DIR}/openai-evals-runtime-py312-cu129.txt"; then
    rm -f "${evals_cuda_full_lock}"
    return 1
  fi
  rm -f "${evals_cuda_full_lock}"

  compile_pyproject "${WORKFLOW_DIR}/precommit-ci-py313.txt" \
    --python-version 3.13 \
    --group precommit

  compile_pyproject "${WORKFLOW_DIR}/release-security-py313.txt" \
    --python-version 3.13 \
    --group release \
    --group security

  compile_release_install "${WORKFLOW_DIR}/release-install-py312.txt" 3.12
  compile_release_install "${WORKFLOW_DIR}/release-install-py313.txt" 3.13
  compile_release_install "${WORKFLOW_DIR}/coverage-report-py313.txt" 3.13 \
    requirements/workflows/coverage-report.in
  compile_release_install "${WORKFLOW_DIR}/release-options-py312.txt" 3.12 \
    requirements/workflows/release-options.in
  compile_release_install "${WORKFLOW_DIR}/release-options-py313.txt" 3.13 \
    requirements/workflows/release-options.in

  compile_pyproject "${WORKFLOW_DIR}/security-ci-py313.txt" \
    --python-version 3.13 \
    --group security
  python3 "${ROOT_DIR}/scripts/security/build_restricted_pillow_wheel.py" --bind-locks "${WORKFLOW_DIR}"
}

case "${GROUP}" in
  all)
    run_workflow_locks
    ;;
  workflows)
    run_workflow_locks
    ;;
esac

if [[ "${MODE}" == "check" ]]; then
  echo "Requirement lock compile check completed without modifying requirements/."
fi
