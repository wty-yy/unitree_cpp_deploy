#!/usr/bin/env bash
# Unified pre-hardware Go2 getup regression gate runner.
# Runs BOTH openloop_gate.py and mujoco_gate.py and exits 0 iff BOTH pass.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

POLICY_DIR=""
LOGS_DIR=""
JSON_DIR=""
QUICK=0
CAPS=""
DELAY_STEPS=""
CLIP_Q_DES=0
MARGIN=""
PD_PEAK_LIMIT=""
PYTHON_BIN="${PYTHON_BIN:-}"

usage() {
    cat <<'EOF'
Usage: run_getup_gate.sh [options]

Options:
  --policy-dir PATH      Policy directory (default: 2026-11-22 baseline getup model)
  --logs-dir PATH        Override real-robot logs directory for openloop_gate.py
  --quick                Run mujoco_gate.py in --quick mode (1 seed, faster horizon)
  --json-dir PATH        Directory to write openloop_gate.json and mujoco_gate.json
  --caps LIST            Override MuJoCo torque caps, e.g. 15,20
  --delay-steps N        Override MuJoCo action delay in 50 Hz steps (default: 1)
  --clip-q-des           Enable URDF safe-margin q_des clipping inside MuJoCo physics
  --margin RAD           Override URDF joint position safety margin (default: 0.05)
  --pd-peak-limit NM     Override open-loop raw PD peak limit (default: 35.0)
  --python PATH          Explicit Python interpreter with onnxruntime/numpy/scipy/yaml
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy-dir)    POLICY_DIR="$2"; shift 2 ;;
        --logs-dir)      LOGS_DIR="$2"; shift 2 ;;
        --quick)         QUICK=1; shift ;;
        --json-dir)      JSON_DIR="$2"; shift 2 ;;
        --caps)          CAPS="$2"; shift 2 ;;
        --delay-steps)   DELAY_STEPS="$2"; shift 2 ;;
        --clip-q-des)    CLIP_Q_DES=1; shift ;;
        --margin)        MARGIN="$2"; shift 2 ;;
        --pd-peak-limit) PD_PEAK_LIMIT="$2"; shift 2 ;;
        --python)        PYTHON_BIN="$2"; shift 2 ;;
        -h|--help)       usage; exit 0 ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

pick_python() {
    local candidates=()
    if [[ -n "$PYTHON_BIN" ]]; then
        candidates+=("$PYTHON_BIN")
    else
        candidates+=(
            "python3"
            "/home/yy/Programs/mambaforge/bin/python3"
            "/home/yy/Coding/robotics/robot_automation/.venv/bin/python"
        )
    fi
    for py in "${candidates[@]}"; do
        if command -v "$py" >/dev/null 2>&1; then
            if "$py" -c "import numpy, onnxruntime, scipy, yaml" >/dev/null 2>&1; then
                echo "$py"
                return 0
            fi
        fi
    done
    return 1
}

PY="$(pick_python)" || {
    echo "ERROR: Could not find a Python interpreter with numpy, onnxruntime, scipy, and pyyaml." >&2
    exit 2
}

OPENLOOP_ARGS=()
MUJOCO_ARGS=()

if [[ -n "$POLICY_DIR" ]]; then
    OPENLOOP_ARGS+=(--policy-dir "$POLICY_DIR")
    MUJOCO_ARGS+=(--policy-dir "$POLICY_DIR")
fi
if [[ -n "$LOGS_DIR" ]]; then
    OPENLOOP_ARGS+=(--logs-dir "$LOGS_DIR")
fi
if [[ "$QUICK" -eq 1 ]]; then
    MUJOCO_ARGS+=(--quick)
fi
if [[ -n "$CAPS" ]]; then
    MUJOCO_ARGS+=(--caps "$CAPS")
fi
if [[ -n "$DELAY_STEPS" ]]; then
    MUJOCO_ARGS+=(--delay-steps "$DELAY_STEPS")
fi
if [[ "$CLIP_Q_DES" -eq 1 ]]; then
    MUJOCO_ARGS+=(--clip-q-des)
fi
if [[ -n "$MARGIN" ]]; then
    OPENLOOP_ARGS+=(--margin "$MARGIN")
    MUJOCO_ARGS+=(--margin "$MARGIN")
fi
if [[ -n "$PD_PEAK_LIMIT" ]]; then
    OPENLOOP_ARGS+=(--pd-peak-limit "$PD_PEAK_LIMIT")
fi
if [[ -n "$JSON_DIR" ]]; then
    mkdir -p "$JSON_DIR"
    OPENLOOP_ARGS+=(--json-out "$JSON_DIR/openloop_gate.json")
    MUJOCO_ARGS+=(--json-out "$JSON_DIR/mujoco_gate.json")
fi

echo ">>> Using Python: $PY"
echo ""

set +e
"$PY" "$SCRIPT_DIR/openloop_gate.py" "${OPENLOOP_ARGS[@]}"
OPENLOOP_RC=$?
echo ""
"$PY" "$SCRIPT_DIR/mujoco_gate.py" "${MUJOCO_ARGS[@]}"
MUJOCO_RC=$?
set -e

status_label() {
    case "$1" in
        0) echo "PASS" ;;
        1) echo "FAIL" ;;
        *) echo "ERROR (exit $1)" ;;
    esac
}

echo ""
echo "===================================================================================================================="
echo "COMBINED GO2 GETUP GATE SUMMARY"
echo "===================================================================================================================="
echo "  1. Open-loop log replay gate : $(status_label "$OPENLOOP_RC")"
echo "  2. MuJoCo closed-loop gate   : $(status_label "$MUJOCO_RC")"
if [[ "$OPENLOOP_RC" -eq 0 && "$MUJOCO_RC" -eq 0 ]]; then
    echo "  OVERALL VERDICT              : PASS"
    echo "===================================================================================================================="
    exit 0
elif [[ "$OPENLOOP_RC" -ge 2 || "$MUJOCO_RC" -ge 2 ]]; then
    echo "  OVERALL VERDICT              : ERROR"
    echo "===================================================================================================================="
    exit 2
else
    echo "  OVERALL VERDICT              : FAIL"
    echo "===================================================================================================================="
    exit 1
fi
