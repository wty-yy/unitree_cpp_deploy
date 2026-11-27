#!/usr/bin/env python3
"""Open-loop regression gate for Go2 getup policies against real 2026-11-23 logs.

Replays both 2026-11-23 failed side-lying real-robot logs under:
  1. Recorded dirty height map (dirty)
  2. All-missing height map (missing: ch0=0.0, ch1=1.0)

Gate criteria:
  Phase 2 (rows[cut+1:], skipping the 1-tick re-entry stale row `cut`):
    - w_getup > 0.95 on ALL frames (explicitly reports min, f=0, f=5)
    - q_des has 0 URDF violations across all 12 joints (exact FL/FR vs RL/RR limits with --margin)
    - Raw PD torque demand |kp*(q_des - q) - kd*dq| peak < --pd-peak-limit (default 35.0 N*m)
  Phase 1 (rows[:cut], upright):
    - median w_getup < 0.02
    - max w_getup < 0.02 on frames with tilt < 10 deg (when present; also reports overall max)

Exit code: 0 iff ALL gates pass, 1 if any gate fails, 2 on usage/runtime errors.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_LOGS_DIR,
    DEFAULT_POLICY_DIR,
    PolicyBundle,
    PolicyJointLimits,
    check_q_des_limits,
    get_policy_joint_limits,
    load_policy_bundle,
    write_json,
)


def discover_log_dirs(logs_dir: Path) -> list[Path]:
    """Return sorted log directories containing CSV files."""
    if not logs_dir.exists():
        raise FileNotFoundError(f"Logs directory not found: {logs_dir}")
    if any(logs_dir.glob("*.csv")):
        return [logs_dir]
    dirs = sorted(
        p for p in logs_dir.iterdir()
        if p.is_dir() and any(p.glob("*.csv"))
    )
    if not dirs:
        raise FileNotFoundError(f"No log directories containing *.csv found in {logs_dir}")
    return dirs


def load_log_data(log_dir: Path, policy: PolicyBundle) -> dict[str, Any]:
    csv_files = sorted(log_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file in {log_dir}")
    csv_path = csv_files[0]

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) < 5:
        raise ValueError(f"Log {csv_path} has too few rows ({len(rows)})")

    def fields(prefix: str, count: int, dtype: Any = np.float64) -> np.ndarray:
        return np.array(
            [[float(r[f"{prefix}_{j}"]) for j in range(count)] for r in rows],
            dtype=dtype,
        )

    t = np.array([float(r["time"]) for r in rows], dtype=np.float64)
    cuts = np.where(np.diff(t) > 0.2)[0] + 1
    if len(cuts) != 1:
        raise ValueError(
            f"Expected exactly 1 phase re-entry gap (>0.2s) in {log_dir.name}, found {len(cuts)}: {cuts.tolist()}"
        )
    cut = int(cuts[0])
    if cut + 1 >= len(rows):
        raise ValueError(f"No Phase 2 rows after cut={cut} in {log_dir.name}")

    hm_shape = policy.height_map_shape
    hm_flat_dim = hm_shape[0] * hm_shape[1] * hm_shape[2]
    hist_dim = 45 * policy.history_length

    history = fields("obs_history", hist_dim, dtype=np.float32)
    height_map = fields("obs_height_map", hm_flat_dim, dtype=np.float32).reshape(-1, *hm_shape)
    q = fields("q", 12, dtype=np.float64)
    dq = fields("dq", 12, dtype=np.float64)
    quat_wxyz = fields("imu_quat", 4, dtype=np.float64)

    # Adjust joint_pos_rel slice in obs_history if candidate policy default_joint_pos differs from log
    meta_files = sorted(log_dir.glob("*.metadata.json"))
    default_pos_adjusted = False
    if meta_files:
        meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
        log_deploy_raw = meta.get("deploy_config_yaml")
        if log_deploy_raw:
            log_deploy = yaml.safe_load(log_deploy_raw)
            log_default = np.asarray(log_deploy.get("default_joint_pos", policy.default_joint_pos), dtype=np.float64)
            delta_default = log_default - policy.default_joint_pos
            if np.max(np.abs(delta_default)) > 1e-6:
                jpos_start = 9 * policy.history_length
                jpos_end = jpos_start + 12 * policy.history_length
                history = history.copy()
                history[:, jpos_start:jpos_end] += np.tile(delta_default.astype(np.float32), policy.history_length)
                default_pos_adjusted = True

    rot_zz = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]]).as_matrix()[:, 2, 2]
    tilt_deg = np.degrees(np.arccos(np.clip(rot_zz, -1.0, 1.0)))

    return {
        "name": log_dir.name,
        "csv_path": csv_path,
        "n_rows": len(rows),
        "cut": cut,
        "time": t,
        "history": history,
        "height_map": height_map,
        "q": q,
        "dq": dq,
        "tilt_deg": tilt_deg,
        "default_pos_adjusted": default_pos_adjusted,
    }


def evaluate_replay(
    log_data: dict[str, Any],
    map_mode: str,
    policy: PolicyBundle,
    limits: PolicyJointLimits,
    p2_w_getup_min: float,
    pd_peak_limit: float,
    p1_w_getup_max: float,
    p1_tilt_deg: float,
) -> dict[str, Any]:
    hm_dirty = log_data["height_map"]
    if map_mode == "dirty":
        hm_in = hm_dirty
    elif map_mode == "missing":
        hm_in = np.zeros_like(hm_dirty, dtype=np.float32)
        hm_in[:, 1, :, :] = 1.0
    else:
        raise ValueError(f"Unknown map_mode: {map_mode}")

    actions, weights = policy.infer(log_data["history"], hm_in)
    if weights is None or policy.getup_index is None:
        raise RuntimeError(
            "Policy ONNX does not expose router_weights; openloop_gate requires a Skill-MoE policy with getup weight"
        )
    w_getup = weights[:, policy.getup_index]
    q_des = policy.actions_to_q_des(actions)

    q = log_data["q"]
    dq = log_data["dq"]
    tilt_deg = log_data["tilt_deg"]
    cut = log_data["cut"]

    p1 = np.arange(0, cut)
    p2 = np.arange(cut + 1, log_data["n_rows"])

    # Phase 2 metrics
    w_p2 = w_getup[p2]
    w_p2_finite = bool(np.all(np.isfinite(w_p2)))
    w_p2_min = float(np.min(w_p2)) if w_p2_finite else float("nan")
    w_p2_f0 = float(w_p2[0]) if len(w_p2) > 0 else float("nan")
    w_p2_f5 = float(w_p2[5]) if len(w_p2) > 5 else None
    w_p2_med = float(np.median(w_p2)) if w_p2_finite else float("nan")
    w_p2_max = float(np.max(w_p2)) if w_p2_finite else float("nan")
    w_p2_below = int(np.sum((~np.isfinite(w_p2)) | (w_p2 <= p2_w_getup_min)))
    p2_w_pass = w_p2_finite and (w_p2_min > p2_w_getup_min)

    q_des_p2 = q_des[p2]
    q_des_check = check_q_des_limits(q_des_p2, limits)
    p2_q_des_pass = q_des_check["safe_violation_count"] == 0

    raw_pd_p2 = np.abs(policy.kp[None, :] * (q_des_p2 - q[p2]) - policy.kd[None, :] * dq[p2])
    pd_finite = bool(np.all(np.isfinite(raw_pd_p2)))
    if pd_finite:
        pfi, pji = np.unravel_index(int(raw_pd_p2.argmax()), raw_pd_p2.shape)
        pd_peak = float(raw_pd_p2[pfi, pji])
        pd_p95 = float(np.percentile(raw_pd_p2, 95))
        pd_worst_frame = int(pfi)
        pd_worst_joint = limits.names[int(pji)]
    else:
        pd_peak = float("inf")
        pd_p95 = float("inf")
        pd_worst_frame = -1
        pd_worst_joint = "NONFINITE"
    p2_pd_pass = pd_finite and (pd_peak < pd_peak_limit)

    p2_pass = p2_w_pass and p2_q_des_pass and p2_pd_pass

    # Phase 1 metrics
    w_p1 = w_getup[p1]
    tilt_p1 = tilt_deg[p1]
    w_p1_finite = bool(np.all(np.isfinite(w_p1)))
    w_p1_med = float(np.median(w_p1)) if w_p1_finite else float("nan")
    w_p1_max_all = float(np.max(w_p1)) if w_p1_finite else float("nan")
    p1_med_pass = w_p1_finite and (w_p1_med < p1_w_getup_max)

    tilt_lt_mask = tilt_p1 < p1_tilt_deg
    tilt_lt_count = int(tilt_lt_mask.sum())
    if tilt_lt_count > 0:
        w_p1_tilt_max: float | None = float(np.max(w_p1[tilt_lt_mask])) if w_p1_finite else float("nan")
        p1_tilt_applicable = True
        p1_tilt_pass = w_p1_finite and (w_p1_tilt_max < p1_w_getup_max)
    else:
        w_p1_tilt_max = None
        p1_tilt_applicable = False
        p1_tilt_pass = True

    p1_pass = p1_med_pass and p1_tilt_pass

    return {
        "log_name": log_data["name"],
        "map_mode": map_mode,
        "cut_row": cut,
        "phase2": {
            "n_frames": int(len(p2)),
            "tilt_min_deg": float(np.min(tilt_deg[p2])),
            "tilt_max_deg": float(np.max(tilt_deg[p2])),
            "w_getup_min": w_p2_min,
            "w_getup_f0": w_p2_f0,
            "w_getup_f5": w_p2_f5,
            "w_getup_median": w_p2_med,
            "w_getup_max": w_p2_max,
            "w_getup_below_threshold_frames": w_p2_below,
            "q_des_limits": q_des_check,
            "raw_pd_peak_nm": pd_peak,
            "raw_pd_p95_nm": pd_p95,
            "raw_pd_worst_joint": pd_worst_joint,
            "raw_pd_worst_frame": pd_worst_frame,
            "gates": {
                "w_getup": p2_w_pass,
                "q_des_urdf": p2_q_des_pass,
                "raw_pd_peak": p2_pd_pass,
            },
            "passed": p2_pass,
        },
        "phase1": {
            "n_frames": int(len(p1)),
            "tilt_min_deg": float(np.min(tilt_p1)),
            "tilt_median_deg": float(np.median(tilt_p1)),
            "tilt_max_deg": float(np.max(tilt_p1)),
            "w_getup_median": w_p1_med,
            "w_getup_max_all": w_p1_max_all,
            "tilt_lt_threshold_deg": p1_tilt_deg,
            "tilt_lt_count": tilt_lt_count,
            "w_getup_tilt_lt_max": w_p1_tilt_max,
            "tilt_lt_applicable": p1_tilt_applicable,
            "gates": {
                "w_getup_median": p1_med_pass,
                "w_getup_tilt_lt": p1_tilt_pass,
            },
            "passed": p1_pass,
        },
        "passed": p2_pass and p1_pass,
    }


def _short_log_name(name: str) -> str:
    if "torque_limit_" in name:
        return "log_" + name.split("torque_limit_")[-1] + "Nm"
    return name[-22:]


def _fmt_opt(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    if not np.isfinite(val):
        return "NaN"
    return f"{val:.{digits}f}"


def print_report(
    policy: PolicyBundle,
    limits: PolicyJointLimits,
    logs_dir: Path,
    results: list[dict[str, Any]],
    thresholds: dict[str, float],
    overall_pass: bool,
) -> None:
    print("=" * 116)
    print("GO2 GETUP OPEN-LOOP REGRESSION GATE")
    print("=" * 116)
    print(f"Policy ONNX   : {policy.onnx_path}")
    print(f"Deploy YAML   : {policy.deploy_yaml_path}")
    print(
        f"Router experts: {policy.expert_order or ['<inferred>']} "
        f"(getup_index={policy.getup_index})"
    )
    print(f"Logs dir      : {logs_dir}")
    print(
        f"Thresholds    : P2 w_getup>{thresholds['p2_w_getup_min']:.2f}, "
        f"q_des margin={limits.margin:.3f} rad (0 viol), "
        f"PD peak<{thresholds['pd_peak_limit']:.1f} N*m | "
        f"P1 w_med<{thresholds['p1_w_getup_max']:.2f}, "
        f"tilt<{thresholds['p1_tilt_deg']:.0f}deg w_max<{thresholds['p1_w_getup_max']:.2f}"
    )

    print("\n[Phase 2: Side-Lying Recovery (rows[cut+1:], skipping re-entry row `cut`)]")
    p2_hdr = (
        f"{'Log':<12} {'Map':<8} {'N':>3}  "
        f"{'w_min':>7} {'w_f0':>7} {'w_f5':>7} {'w_OK':>4}  "
        f"{'q_viol(s/h)':>11} {'worst_q_des':<24}  "
        f"{'PD_pk(Nm)':>9} {'PD_joint':<10}  {'P2':>4}"
    )
    print(p2_hdr)
    print("-" * len(p2_hdr))
    for r in results:
        p2 = r["phase2"]
        ql = p2["q_des_limits"]
        if ql["worst_joint"] is not None:
            wq_str = f"{ql['worst_joint']}@f{ql['worst_frame']}(+{ql['max_safe_breach_rad']:.2f}r)"
        else:
            wq_str = "none"
        viol_str = f"{ql['safe_violation_count']}/{ql['hard_violation_count']}"
        print(
            f"{_short_log_name(r['log_name']):<12} {r['map_mode']:<8} {p2['n_frames']:>3}  "
            f"{_fmt_opt(p2['w_getup_min']):>7} {_fmt_opt(p2['w_getup_f0']):>7} {_fmt_opt(p2['w_getup_f5']):>7} "
            f"{'PASS' if p2['gates']['w_getup'] else 'FAIL':>4}  "
            f"{viol_str:>11} {wq_str:<24}  "
            f"{p2['raw_pd_peak_nm']:>9.2f} {p2['raw_pd_worst_joint']:<10}  "
            f"{'PASS' if p2['passed'] else 'FAIL':>4}"
        )

    print("\n[Phase 1: Upright / Pre-Re-entry (rows[:cut])]")
    p1_hdr = (
        f"{'Log':<12} {'Map':<8} {'N':>4}  "
        f"{'tilt[min,max]':>15}  "
        f"{'w_med':>8} {'med':>4}  "
        f"{'tilt<10(n)':>10} {'w_max<10':>9} {'t10':>4}  "
        f"{'w_max_all':>9}  {'P1':>4}"
    )
    print(p1_hdr)
    print("-" * len(p1_hdr))
    for r in results:
        p1 = r["phase1"]
        tilt_rng = f"[{p1['tilt_min_deg']:4.1f},{p1['tilt_max_deg']:4.1f}]"
        t10_status = (
            "N/A"
            if not p1["tilt_lt_applicable"]
            else ("PASS" if p1["gates"]["w_getup_tilt_lt"] else "FAIL")
        )
        print(
            f"{_short_log_name(r['log_name']):<12} {r['map_mode']:<8} {p1['n_frames']:>4}  "
            f"{tilt_rng:>15}  "
            f"{_fmt_opt(p1['w_getup_median']):>8} {'PASS' if p1['gates']['w_getup_median'] else 'FAIL':>4}  "
            f"{p1['tilt_lt_count']:>10} {_fmt_opt(p1['w_getup_tilt_lt_max']):>9} {t10_status:>4}  "
            f"{_fmt_opt(p1['w_getup_max_all']):>9}  "
            f"{'PASS' if p1['passed'] else 'FAIL':>4}"
        )

    print("\n" + "=" * 116)
    print(f"OPEN-LOOP GATE VERDICT: {'PASS' if overall_pass else 'FAIL'}")
    print("=" * 116)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-hardware open-loop Go2 getup regression gate on 2026-11-23 logs."
    )
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=DEFAULT_POLICY_DIR,
        help=f"Policy directory containing exported/policy.onnx and params/deploy.yaml (default: {DEFAULT_POLICY_DIR})",
    )
    parser.add_argument("--onnx", type=Path, default=None, help="Override path to policy.onnx")
    parser.add_argument("--deploy-yaml", type=Path, default=None, help="Override path to deploy.yaml")
    parser.add_argument("--router-yaml", type=Path, default=None, help="Override path to router.yaml")
    parser.add_argument("--getup-index", type=int, default=None, help="Override getup expert index in router_weights")
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=DEFAULT_LOGS_DIR,
        help=f"Directory containing 2026-11-23 log folders (default: {DEFAULT_LOGS_DIR})",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.05,
        help="URDF joint position safety margin in rad (default: 0.05)",
    )
    parser.add_argument(
        "--pd-peak-limit",
        type=float,
        default=35.0,
        help="Phase 2 max allowed raw PD torque demand |kp*(q_des-q)-kd*dq| in N*m (default: 35.0)",
    )
    parser.add_argument(
        "--p2-w-getup-min",
        type=float,
        default=0.95,
        help="Phase 2 minimum required w_getup across all frames (default: 0.95)",
    )
    parser.add_argument(
        "--p1-w-getup-max",
        type=float,
        default=0.02,
        help="Phase 1 max allowed median w_getup and tilt<10deg max w_getup (default: 0.02)",
    )
    parser.add_argument(
        "--p1-tilt-deg",
        type=float,
        default=10.0,
        help="Phase 1 upright tilt threshold in degrees for max w_getup gate (default: 10.0)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON summary")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        policy_dir = None if (args.onnx is not None and args.deploy_yaml is not None and args.policy_dir == DEFAULT_POLICY_DIR) else args.policy_dir
        policy = load_policy_bundle(
            policy_dir=policy_dir,
            onnx_path=args.onnx,
            deploy_yaml=args.deploy_yaml,
            router_yaml=args.router_yaml,
            getup_index=args.getup_index,
        )
        limits = get_policy_joint_limits(policy.joint_ids_map, margin=args.margin)
        log_dirs = discover_log_dirs(args.logs_dir.expanduser().resolve())
        logs = [load_log_data(ld, policy) for ld in log_dirs]

        results: list[dict[str, Any]] = []
        for log_data in logs:
            for map_mode in ("dirty", "missing"):
                results.append(
                    evaluate_replay(
                        log_data=log_data,
                        map_mode=map_mode,
                        policy=policy,
                        limits=limits,
                        p2_w_getup_min=args.p2_w_getup_min,
                        pd_peak_limit=args.pd_peak_limit,
                        p1_w_getup_max=args.p1_w_getup_max,
                        p1_tilt_deg=args.p1_tilt_deg,
                    )
                )

        # Ensure at least one replay had tilt < p1_tilt_deg frames to validate Phase 1 upright check
        any_p1_tilt = any(r["phase1"]["tilt_lt_applicable"] for r in results)
        overall_pass = all(r["passed"] for r in results) and any_p1_tilt

        thresholds = {
            "margin_rad": args.margin,
            "pd_peak_limit": args.pd_peak_limit,
            "p2_w_getup_min": args.p2_w_getup_min,
            "p1_w_getup_max": args.p1_w_getup_max,
            "p1_tilt_deg": args.p1_tilt_deg,
        }
        print_report(policy, limits, args.logs_dir.expanduser().resolve(), results, thresholds, overall_pass)

        payload = {
            "gate": "openloop_getup_gate",
            "passed": overall_pass,
            "policy": {
                "policy_dir": policy.policy_dir,
                "onnx_path": policy.onnx_path,
                "deploy_yaml_path": policy.deploy_yaml_path,
                "router_yaml_path": policy.router_yaml_path,
                "expert_order": policy.expert_order,
                "getup_index": policy.getup_index,
                "joint_ids_map": list(policy.joint_ids_map),
                "kp": policy.kp.tolist(),
                "kd": policy.kd.tolist(),
            },
            "urdf_limits_policy_order": {
                "joint_names": list(limits.names),
                "urdf_lower": limits.urdf_lower.tolist(),
                "urdf_upper": limits.urdf_upper.tolist(),
                "safe_lower": limits.safe_lower.tolist(),
                "safe_upper": limits.safe_upper.tolist(),
                "margin_rad": limits.margin,
            },
            "logs_dir": args.logs_dir.expanduser().resolve(),
            "thresholds": thresholds,
            "any_phase1_tilt_lt_frames": any_p1_tilt,
            "replays": results,
        }
        if args.json_out is not None:
            saved = write_json(args.json_out, payload)
            print(f"JSON summary saved to: {saved}")

        return 0 if overall_pass else 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
