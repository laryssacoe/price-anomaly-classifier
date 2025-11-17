#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
SEARCH_FILE="${PROJECT_ROOT}/configs/search_terms.txt"
VENV_BIN="${PROJECT_ROOT}/.venv/bin"
SCRAPER="${VENV_BIN}/price-scrape"
PYTHON="${VENV_BIN}/python"

DATA_DIR="${PROJECT_ROOT}/data"
LOG_DIR="${DATA_DIR}/logs"
RUN_HISTORY="${LOG_DIR}/run_history.csv"

SCRAPE_SITES=${SCRAPE_SITES:-"amazon,ebay,etsy"}
SCRAPE_MAX_LISTINGS=${SCRAPE_MAX_LISTINGS:-80}
SCRAPE_REQUEST_DELAY=${SCRAPE_REQUEST_DELAY:-6}
SCRAPE_RENDER_DELAY=${SCRAPE_RENDER_DELAY:-4}
SCRAPE_STORE_TIMEOUT=${SCRAPE_STORE_TIMEOUT:-45}
SCRAPE_SLEEP_BETWEEN=${SCRAPE_SLEEP_BETWEEN:-10}
SCRAPE_POST_REPORT=${SCRAPE_POST_REPORT:-1}
SCRAPE_POST_REPORT_OUTPUT_DIR=${SCRAPE_POST_REPORT_OUTPUT_DIR:-"${DATA_DIR}/reports"}
SCRAPE_POST_ANOMALIES=${SCRAPE_POST_ANOMALIES:-0}
SCRAPE_POST_ANOMALIES_TOP_K=${SCRAPE_POST_ANOMALIES_TOP_K:-15}
SCRAPE_POST_ANOMALIES_OUTPUT_DIR=${SCRAPE_POST_ANOMALIES_OUTPUT_DIR:-"${DATA_DIR}/anomalies"}

truthy() {
  case "$1" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

sanitize_csv_field() {
  printf '%s' "$1" | sed 's/"/""/g'
}

if [[ ! -f "${SEARCH_FILE}" ]]; then
  echo "Search term list not found at ${SEARCH_FILE}" >&2
  exit 1
fi

if [[ ! -x "${SCRAPER}" ]]; then
  echo "price-scrape CLI not found at ${SCRAPER}. Did you install the project into the virtualenv?" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

if [[ ! -f "${RUN_HISTORY}" ]]; then
  echo "timestamp_utc,search_term,status,row_count,csv_path,parquet_path,sites,max_listings,request_delay,render_delay" > "${RUN_HISTORY}"
fi

SITE_ARGS=()
USED_SITES=()

OLD_IFS=$IFS
IFS=','
for raw_site in ${SCRAPE_SITES}; do
  cleaned="$(printf '%s' "${raw_site}" | tr -d '[:space:]')"
  if [[ -n "${cleaned}" ]]; then
    SITE_ARGS+=(--site "${cleaned}")
    USED_SITES+=("${cleaned}")
  fi
done
IFS=$OLD_IFS

if [[ ${#USED_SITES[@]} -gt 0 ]]; then
  LOG_SITES="${USED_SITES[0]}"
  for ((idx = 1; idx < ${#USED_SITES[@]}; idx++)); do
    LOG_SITES="${LOG_SITES},${USED_SITES[idx]}"
  done
else
  LOG_SITES="all"
fi

while IFS= read -r term || [[ -n "${term}" ]]; do
  trimmed="$(printf '%s' "${term}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"

  if [[ -z "${trimmed}" ]] || [[ "${trimmed}" == \#* ]]; then
    continue
  fi

  timestamp_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  echo "▶ ${timestamp_utc} :: scraping: ${trimmed}"

  output_log="$(mktemp "${TMPDIR:-/tmp}/price-scrape.XXXXXX")"
  status="success"

  if ! "${SCRAPER}" scrape \
    --search-term "${trimmed}" \
    --max-listings "${SCRAPE_MAX_LISTINGS}" \
    --request-delay "${SCRAPE_REQUEST_DELAY}" \
    --render-delay "${SCRAPE_RENDER_DELAY}" \
    --storefront-timeout "${SCRAPE_STORE_TIMEOUT}" \
    "${SITE_ARGS[@]}" \
    2>&1 | tee "${output_log}"; then
    status="error"
  fi

  parse_line="$(${PYTHON} - <<'PY'
import re
import sys
from pathlib import Path

if len(sys.argv) < 2:
    raise SystemExit("missing log path")

log_path = Path(sys.argv[1])
text = log_path.read_text()

collected_match = re.search(r"Collected\s+(\d+)\s+listings", text)
collected = collected_match.group(1) if collected_match else "0"

csv_match = re.search(r"CSV:\s*([^,\s]+)", text)
csv_path = csv_match.group(1) if csv_match else ""

parquet_match = re.search(r"Parquet:\s*([^,\s]+)", text)
parquet_path = parquet_match.group(1) if parquet_match else ""

print("\t".join([collected, csv_path, parquet_path]))
PY
"${output_log}")"

  rm -f "${output_log}"

  old_ifs=$IFS
  IFS=$'\t' read -r row_count csv_path parquet_path <<< "${parse_line}"
  IFS=$old_ifs

  if [[ -z "${row_count}" ]]; then
    row_count="0"
  fi

  if [[ "${status}" == "error" ]]; then
    echo "   ↳ ${trimmed} failed; see logs above"
  else
    echo "   ↳ completed ${trimmed} (${row_count} rows)"
  fi

  sanitized_term="$(sanitize_csv_field "${trimmed}")"
  sanitized_csv="$(sanitize_csv_field "${csv_path}")"
  sanitized_parquet="$(sanitize_csv_field "${parquet_path}")"

  printf '"%s","%s","%s",%s,"%s","%s","%s",%s,%s,%s\n' \
    "${timestamp_utc}" \
    "${sanitized_term}" \
    "${status}" \
    "${row_count:-0}" \
    "${sanitized_csv}" \
    "${sanitized_parquet}" \
    "${LOG_SITES}" \
    "${SCRAPE_MAX_LISTINGS}" \
    "${SCRAPE_REQUEST_DELAY}" \
    "${SCRAPE_RENDER_DELAY}" >> "${RUN_HISTORY}"

  if [[ "${status}" != "success" ]]; then
    continue
  fi

  if (( SCRAPE_SLEEP_BETWEEN > 0 )); then
    echo "   ↳ sleeping ${SCRAPE_SLEEP_BETWEEN}s"
    sleep "${SCRAPE_SLEEP_BETWEEN}"
  fi

done < "${SEARCH_FILE}"

if truthy "${SCRAPE_POST_REPORT}"; then
  mkdir -p "${SCRAPE_POST_REPORT_OUTPUT_DIR}"
  echo "▶ Generating latest report"
  "${SCRAPER}" report \
    --data-dir "${DATA_DIR}" \
    --output-dir "${SCRAPE_POST_REPORT_OUTPUT_DIR}"
fi

if truthy "${SCRAPE_POST_ANOMALIES}"; then
  mkdir -p "${SCRAPE_POST_ANOMALIES_OUTPUT_DIR}"
  echo "▶ Scoring anomalies"
  "${SCRAPER}" anomalies \
    --data-dir "${DATA_DIR}" \
    --output-dir "${SCRAPE_POST_ANOMALIES_OUTPUT_DIR}" \
    --top-k "${SCRAPE_POST_ANOMALIES_TOP_K}"
fi

