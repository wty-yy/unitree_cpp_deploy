#!/usr/bin/env bash
set -euo pipefail

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="${SKILL_DIR}/scripts"
REPO_ROOT="$(cd "${SKILL_DIR}/../.." && pwd)"
DEFAULT_LOGS_ROOT="${GO2_SIM_LOGS_ROOT:-${REPO_ROOT}/logs}"

usage() {
  cat <<EOF
Usage: $(basename "$0") <mode> [options...]

Modes:
  --replay [path] [opts]   Launch Rerun replay UI (defaults to newest run_data_* log
                           if no path/--log/--clip/--latest is given).
  --list [N]               List the newest N Go2 simulation logs (default: 10).
  --scan [opts]            Run scan_sim_log.py (defaults to newest log if --log omitted).
  --extract [opts]         Run extract_sim_bundle.py (pass through all arguments).
  --dispatch [opts]        Run dispatch_to_server_ai.sh (pass through all arguments).
  -h, --help               Show this help message.

Quick Replay Examples:
  ./skills/close-loop-analysis-mujoco/run.sh --replay
  ./skills/close-loop-analysis-mujoco/run.sh --replay --web --web-port 9092
  ./skills/close-loop-analysis-mujoco/run.sh --replay --scene stairs.xml --slice-start 5 --slice-end 25
  ./skills/close-loop-analysis-mujoco/run.sh --replay /path/to/run_data_YYYY-MM-DD_HH-MM-SS
  ./skills/close-loop-analysis-mujoco/run.sh --replay debug_data/<bundle>/<clip_id>
  ./skills/close-loop-analysis-mujoco/run.sh --list 15

Extra replay flags (--replay -h for full list):
  --scene <xml>  --slice-start <s>  --slice-end <s>  --camera follow|free  --bg dark|light
  --hm-hz <hz>   --no-truth-hm      --rebuild        --web [--web-port 9092]  --no-open --rrd <file>
EOF
}

list_logs() {
  local limit="${1:-10}"
  python3 - "$DEFAULT_LOGS_ROOT" "$limit" <<'PY'
import json, sys
from datetime import datetime
from pathlib import Path

root = Path(sys.argv[1]).expanduser().resolve()
limit = max(1, int(sys.argv[2]))
if not root.exists():
    print(f"Logs root not found: {root}", file=sys.stderr)
    sys.exit(1)

csvs = [
    p for p in root.rglob("run_data_*.csv")
    if not p.name.endswith(".sliced.csv") and p.stat().st_size > 0
]
csvs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
if not csvs:
    print(f"No run_data_*.csv logs found under {root}")
    sys.exit(0)

print(f"Newest {min(limit, len(csvs))} / {len(csvs)} Go2 simulation logs under {root}:\n")
for idx, csv_p in enumerate(csvs[:limit], start=1):
    st = csv_p.stat()
    mtime = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    size_mb = st.st_size / (1024 * 1024)
    meta_p = csv_p.with_suffix(".metadata.json")
    scene = "-"
    state = "-"
    policy = "-"
    if meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            state = str(meta.get("state") or "-")
            pdir = str(meta.get("policy_dir") or "")
            if pdir:
                policy = Path(pdir).name
            sc = meta.get("sim_context") or {}
            if isinstance(sc, dict):
                scene = str(sc.get("scene_name") or sc.get("scene_xml_name") or "-")
        except Exception:
            pass
    print(f"[{idx:2d}] {mtime} | {size_mb:5.1f} MB | scene={scene} | state={state} | policy={policy}")
    print(f"     {csv_p.parent}")
PY
}

find_latest_log_dir() {
  python3 - "$DEFAULT_LOGS_ROOT" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1]).expanduser().resolve()
csvs = [
    p for p in root.rglob("run_data_*.csv")
    if not p.name.endswith(".sliced.csv") and p.stat().st_size > 0
]
if not csvs:
    sys.exit(1)
csvs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
print(csvs[0].parent)
PY
}

run_replay() {
  local has_target=0
  local is_help=0
  local skip_next=0
  local arg

  for arg in "$@"; do
    if [[ "$skip_next" -eq 1 ]]; then
      skip_next=0
      continue
    fi
    case "$arg" in
      -h|--help)
        is_help=1
        ;;
      --latest)
        has_target=1
        ;;
      --log|--clip)
        has_target=1
        skip_next=1
        ;;
      --log=*|--clip=*)
        has_target=1
        ;;
      --logs-root|--scene|--slice-start|--slice-end|--rrd|--camera|--bg|--hm-hz|--web-port)
        skip_next=1
        ;;
      --*=*)
        ;;
      -*)
        ;;
      *)
        has_target=1
        ;;
    esac
  done

  if [[ "$is_help" -eq 0 && "$has_target" -eq 0 ]]; then
    exec python3 "${SCRIPTS_DIR}/replay_sim_rerun.py" --latest --logs-root "${DEFAULT_LOGS_ROOT}" "$@"
  else
    exec python3 "${SCRIPTS_DIR}/replay_sim_rerun.py" "$@"
  fi
}

run_scan() {
  local has_log=0
  local is_help=0
  local arg
  for arg in "$@"; do
    case "$arg" in
      -h|--help) is_help=1 ;;
      --log|--log=*) has_log=1 ;;
    esac
  done
  if [[ "$is_help" -eq 0 && "$has_log" -eq 0 ]]; then
    local latest_dir
    latest_dir="$(find_latest_log_dir)" || {
      echo "ERROR: No run_data_*.csv found under ${DEFAULT_LOGS_ROOT}" >&2
      exit 1
    }
    echo "[run.sh] Scanning latest log: ${latest_dir}"
    exec python3 "${SCRIPTS_DIR}/scan_sim_log.py" --log "${latest_dir}" "$@"
  else
    exec python3 "${SCRIPTS_DIR}/scan_sim_log.py" "$@"
  fi
}

if [[ $# -eq 0 ]]; then
  usage
  exit 0
fi

cmd="$1"
shift

case "$cmd" in
  --replay|replay)
    run_replay "$@"
    ;;
  --list|list)
    list_logs "${1:-10}"
    ;;
  --scan|scan)
    run_scan "$@"
    ;;
  --extract|extract)
    exec python3 "${SCRIPTS_DIR}/extract_sim_bundle.py" "$@"
    ;;
  --dispatch|dispatch)
    exec bash "${SCRIPTS_DIR}/dispatch_to_server_ai.sh" "$@"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    # If the user passes a direct log/clip path as first arg, launch replay on it directly.
    if [[ -e "$cmd" ]]; then
      run_replay "$cmd" "$@"
    else
      echo "Unknown option: $cmd" >&2
      echo >&2
      usage >&2
      exit 2
    fi
    ;;
esac
