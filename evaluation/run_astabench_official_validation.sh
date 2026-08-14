#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY_FILE="${KEY_FILE:-$(cd "${PROJECT_ROOT}/../../.." && pwd)/api-key.txt}"
ASTABENCH_ROOT="${ASTABENCH_ROOT:-/private/tmp/asta-bench-v0.3.1}"
SAMPLE_IDS="${SAMPLE_IDS:-${SAMPLE_ID:-specific_7}}"
FULL_VALIDATION="${FULL_VALIDATION:-false}"
ASTA_MAX_ATTEMPTS="${ASTA_MAX_ATTEMPTS:-3}"
WITH_ASTA_TOOLS="${WITH_ASTA_TOOLS:-true}"
ASTA_MODEL_TIMEOUT_SECONDS="${ASTA_MODEL_TIMEOUT_SECONDS:-240}"
ASTA_SAMPLE_TIME_LIMIT_SECONDS="${ASTA_SAMPLE_TIME_LIMIT_SECONDS:-1800}"
ASTA_HOST="asta-tools.allen.ai"

last_assignment_value() {
    local name="$1"
    awk -v expected="${name}" '
        {
            separator = index($0, "=")
            if (separator == 0) {
                next
            }
            key = substr($0, 1, separator - 1)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", key)
            if (tolower(key) != tolower(expected)) {
                next
            }
            value = substr($0, separator + 1)
            gsub(/^[[:space:]"]+|[[:space:]"]+$/, "", value)
            found = value
        }
        END { print found }
    ' "${KEY_FILE}"
}

json_string_value() {
    local name="$1"
    awk -F '"' -v expected="${name}" '
        $2 == expected {
            print $4
            exit
        }
    ' "${KEY_FILE}"
}

append_no_proxy() {
    local current="${1:-}"
    case ",${current}," in
        *",${ASTA_HOST},"*) printf '%s' "${current}" ;;
        ",,") printf '%s' "${ASTA_HOST}" ;;
        *) printf '%s,%s' "${current}" "${ASTA_HOST}" ;;
    esac
}

export no_proxy="$(append_no_proxy "${no_proxy:-}")"
export NO_PROXY="$(append_no_proxy "${NO_PROXY:-${no_proxy}}")"

export ASTA_TOOL_KEY="$(
    awk 'tolower($0) ~ /asta/ {getline; print; exit}' "${KEY_FILE}"
)"
export OPENALEX_API_KEY="$(sed -n '2p' "${KEY_FILE}")"
export SEMANTIC_SCHOLAR_API_KEY="$(sed -n '6p' "${KEY_FILE}")"
export SERPER_API_KEY="$(
    awk 'tolower($0) ~ /^serper/ {getline; print; exit}' "${KEY_FILE}"
)"
export SELECTOR_API_KEY="$(
    awk 'tolower($0) ~ /^deepseek/ {getline; print; exit}' "${KEY_FILE}"
)"
export SELECTOR_BASE_URL="$(
    awk 'tolower($0) ~ /^base_url.*openai/ {print $NF; exit}' "${KEY_FILE}"
)"
export SUPERVISOR_MODEL="${SUPERVISOR_MODEL:-deepseek-v4-pro}"
export CRAWLER_MODEL="${CRAWLER_MODEL:-deepseek-v4-flash}"
export SELECTOR_MODEL="${SELECTOR_MODEL:-deepseek-v4-flash}"
export SELECTOR_REVIEW_MODEL="${SELECTOR_REVIEW_MODEL:-deepseek-v4-pro}"
export OPENAI_API_KEY="$(
    if [[ -n "${OPENAI_API_KEY:-}" ]]; then
        printf '%s' "${OPENAI_API_KEY}"
    else
        json_string_value "OPENAI_API_KEY"
    fi
)"
export OPENAI_BASE_URL="$(
    if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
        printf '%s' "${OPENAI_BASE_URL}"
    else
        last_assignment_value "base_url"
    fi
)"
export ASTA_SCORER_MODEL="$(
    printf '%s' "${ASTA_SCORER_MODEL:-openai/gpt-5.6-terra}"
)"
export ASTA_SCORER_REASONING_EFFORT="$(
    printf '%s' "${ASTA_SCORER_REASONING_EFFORT:-low}"
)"
export ASTA_SCORER_RESPONSES_API="$(
    printf '%s' "${ASTA_SCORER_RESPONSES_API:-true}"
)"
export ASTA_SCORER_TIMEOUT_SECONDS="$(
    printf '%s' "${ASTA_SCORER_TIMEOUT_SECONDS:-${ASTA_MODEL_TIMEOUT_SECONDS}}"
)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export INSPECT_TRACE_FILE="${INSPECT_TRACE_FILE:-${PROJECT_ROOT}/evaluation/reports/astabench-official/trace.log}"
export PAPER_SEARCH_RUN_TRACE_FILE="${PAPER_SEARCH_RUN_TRACE_FILE:-${PROJECT_ROOT}/evaluation/reports/astabench-official/paper-search-run-trace.jsonl}"
ASTA_LOG_DIR="${PROJECT_ROOT}/evaluation/reports/astabench-official"

mkdir -p "$(dirname "${INSPECT_TRACE_FILE}")"
mkdir -p "$(dirname "${PAPER_SEARCH_RUN_TRACE_FILE}")"
mkdir -p "${ASTA_LOG_DIR}"

if [[ -z "${ASTA_TOOL_KEY}" ]]; then
    echo "ASTA_TOOL_KEY was not found in ${KEY_FILE}" >&2
    exit 2
fi
if [[ ! -x "${ASTABENCH_ROOT}/.venv/bin/inspect" ]]; then
    echo "AstaBench InspectAI environment is unavailable: ${ASTABENCH_ROOT}" >&2
    exit 2
fi

requires_semantic=false
if [[ "${FULL_VALIDATION}" == "true" ]] \
    || [[ ",${SAMPLE_IDS}," == *,semantic_* ]]; then
    requires_semantic=true
fi
if [[ "${requires_semantic}" == "true" ]]; then
    if [[ -z "${OPENAI_API_KEY:-}" ]] \
        || [[ "${OPENAI_API_KEY}" == unused-for-specific-case ]]; then
        echo "A real OPENAI_API_KEY is required by the official semantic scorer." >&2
        exit 2
    fi
    if [[ -z "${OPENAI_BASE_URL}" ]]; then
        echo "OPENAI_BASE_URL was not found for the semantic scorer." >&2
        exit 2
    fi
    echo "Asta semantic scorer: model=${ASTA_SCORER_MODEL}" \
        "reasoning=${ASTA_SCORER_REASONING_EFFORT}" \
        "responses_api=${ASTA_SCORER_RESPONSES_API}" \
        "timeout=${ASTA_SCORER_TIMEOUT_SECONDS}s" \
        "endpoint=custom protocol=modified"
else
    export OPENAI_API_KEY="${OPENAI_API_KEY:-unused-for-specific-case}"
fi

attempt=1
scope_args=()
validation_args=(--expected-sample-ids "${SAMPLE_IDS}")
if [[ "${FULL_VALIDATION}" != "true" ]]; then
    scope_args=(--sample-id "${SAMPLE_IDS}" --max-samples 1)
else
    validation_args=(--expected-count 66)
fi
while (( attempt <= ASTA_MAX_ATTEMPTS )); do
    log_marker="$(mktemp)"
    inspect_status=0
    if "${ASTABENCH_ROOT}/.venv/bin/inspect" eval \
        astabench/paper_finder_validation \
        --solver "${PROJECT_ROOT}/src/paper_search/evaluation/astabench_inspect_solver.py@paper_search_solver" \
        --model mockllm/model \
        "${scope_args[@]}" \
        -T "with_search_tools=${WITH_ASTA_TOOLS}" \
        --max-connections 1 \
        --timeout "${ASTA_MODEL_TIMEOUT_SECONDS}" \
        --time-limit "${ASTA_SAMPLE_TIME_LIMIT_SECONDS}" \
        --log-format json \
        --log-dir "${ASTA_LOG_DIR}" \
        --display plain; then
        inspect_status=0
    else
        inspect_status=$?
    fi
    log_file="$(
        find "${ASTA_LOG_DIR}" -maxdepth 1 -type f -name '*.json' \
            -newer "${log_marker}" -print \
            | sort \
            | tail -1
    )"
    rm -f "${log_marker}"
    if [[ -n "${log_file}" ]] \
        && (( inspect_status == 0 )) \
        && "${PROJECT_ROOT}/.venv/bin/python" \
            -m paper_search.evaluation.astabench_run_validation \
            --log "${log_file}" \
            "${validation_args[@]}"; then
        exit 0
    fi
    if (( attempt == ASTA_MAX_ATTEMPTS )); then
        break
    fi
    echo "AstaBench attempt ${attempt} failed; retrying with direct connection." >&2
    sleep 2
    ((attempt += 1))
done

echo "AstaBench failed after ${ASTA_MAX_ATTEMPTS} direct attempts." >&2
exit 1
