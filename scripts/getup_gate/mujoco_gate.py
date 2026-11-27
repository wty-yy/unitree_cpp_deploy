#!/usr/bin/env python3
"""Closed-loop MuJoCo stress-test regression gate for Go2 getup policies.

Builds physics_gate.cpp cleanly into /tmp/go2_getup_gate_build (cached by source hash),
models 1 kHz MuJoCo physics with faithful motor-side PD proportional torque limiting
(JointTorqueLimit.h semantics) and configurable action delay (default 1 step = 20 ms).

Matrix coverage:
  - Recovery poses: back, side+, side-
  - Leg configs   : folded ([0, 1.35, -2.45]), fixstand ([0, 0.8, -1.5]), asymmetric
  - Height maps   : flat, spike (local +0.5 m spikes + noise), missing (all missing=1)
  - Torque caps   : 15.0, 20.0 N*m (--caps)
  - Regression    : upright steady-state (stays standing with low w_getup)

Gate criteria:
  - Recovery stand-up success rate >= --min-success-rate (default 0.95)
    (tilt <= 20 deg, z >= 0.28 m, contacts >= 3, |omega| <= 1.0 rad/s held >= 0.1 s)
  - Peak joint velocity |dq| < --max-dq (default 18.0 rad/s)
  - Raw q_des has 0 URDF violations across all 12 joints (exact FL/FR vs RL/RR + --margin)
  - 0 high-speed hard-limit hits (within 0.05 rad of hard stop with inward |dq| >= 3 rad/s,
    or measured q outside hard URDF limits)
  - Upright steady-state regression: 100% stay standing and low w_getup (med < 0.02, tilt<10 max < 0.02)

Exit code: 0 iff ALL gates pass, 1 if any gate fails, 2 on build/runtime errors.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import os
import subprocess
import sys
import time
import zlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_POLICY_DIR,
    REPO_ROOT,
    PolicyBundle,
    PolicyJointLimits,
    check_q_des_limits,
    get_policy_joint_limits,
    load_policy_bundle,
    write_json,
)

BUILD_CACHE_DIR = Path("/tmp/go2_getup_gate_build")
PHYSICS_CPP = SCRIPT_DIR / "physics_gate.cpp"


def find_mujoco_dir(explicit: Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit.expanduser().resolve())
    env_mj = os.environ.get("MUJOCO_DIR")
    if env_mj:
        candidates.append(Path(env_mj).expanduser().resolve())

    # Prefer newest MuJoCo under ~/Programs/mujoco-* (matching debug_ai's mujoco-3.16.0)
    programs_dir = Path.home() / "Programs"
    if programs_dir.is_dir():
        found = sorted(
            programs_dir.glob("mujoco-*"),
            key=lambda p: tuple(int(x) for x in p.name.removeprefix("mujoco-").split(".") if x.isdigit()),
            reverse=True,
        )
        candidates.extend(found)

    candidates.extend([Path("/usr/local"), Path("/opt/mujoco")])
    for cand in candidates:
        hdr = cand / "include/mujoco/mujoco.h"
        lib = cand / "lib/libmujoco.so"
        if hdr.is_file() and lib.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate MuJoCo C headers/lib (include/mujoco/mujoco.h & lib/libmujoco.so). "
        "Pass --mujoco-dir or set MUJOCO_DIR."
    )


def find_scene_xml(explicit: Path | None = None) -> Path:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Scene XML not found: {p}")
        return p

    flat_candidates = [
        REPO_ROOT.parent / "unitree_mujoco_go2/unitree_robots/go2/flat.xml",
        REPO_ROOT / "deploy/robots/go2/flat.xml",
    ]
    for cand in flat_candidates:
        if cand.is_file():
            return cand.resolve()

    # Fallback: synthesize a flat scene wrapper in /tmp referencing deploy/robots/go2/go2.xml
    go2_xml = (REPO_ROOT / "deploy/robots/go2/go2.xml").resolve()
    if not go2_xml.is_file():
        raise FileNotFoundError(
            "Could not locate flat.xml or deploy/robots/go2/go2.xml; pass --scene-xml"
        )
    BUILD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    wrapper = BUILD_CACHE_DIR / "generated_flat_go2.xml"
    wrapper.write_text(
        "<mujoco model=\"go2 flat gate\">\n"
        f"  <include file=\"{go2_xml}\"/>\n"
        "  <worldbody>\n"
        "    <geom name=\"floor\" size=\"0 0 0.05\" type=\"plane\"/>\n"
        "  </worldbody>\n"
        "</mujoco>\n",
        encoding="utf-8",
    )
    return wrapper


def build_and_load_physics(mujoco_dir: Path) -> tuple[ct.CDLL, Path]:
    """Compile physics_gate.cpp into /tmp/go2_getup_gate_build with hash caching."""
    BUILD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    src_bytes = PHYSICS_CPP.read_bytes()
    sig = hashlib.sha256(src_bytes + str(mujoco_dir).encode("utf-8")).hexdigest()[:16]
    so_path = BUILD_CACHE_DIR / f"physics_gate_{sig}.so"

    if not so_path.is_file() or so_path.stat().st_mtime < PHYSICS_CPP.stat().st_mtime:
        tmp_so = BUILD_CACHE_DIR / f"physics_gate_{sig}_{os.getpid()}.so"
        cmd = [
            "g++",
            "-O3",
            "-shared",
            "-fPIC",
            "-std=c++17",
            f"-I{mujoco_dir / 'include'}",
            str(PHYSICS_CPP),
            f"-L{mujoco_dir / 'lib'}",
            f"-Wl,-rpath,{mujoco_dir / 'lib'}",
            "-lmujoco",
            "-o",
            str(tmp_so),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to compile {PHYSICS_CPP}:\nCMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
            )
        os.replace(tmp_so, so_path)

    lib = ct.CDLL(str(so_path))
    arr_f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    arr_i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")

    lib.load_scene.argtypes = [ct.c_char_p, ct.c_double]
    lib.load_scene.restype = ct.c_int
    lib.set_joint_ids_map.argtypes = [arr_i32]
    lib.set_joint_ids_map.restype = ct.c_int
    lib.set_gains.argtypes = [arr_f64, arr_f64]
    lib.set_gains.restype = None
    lib.set_torque_cap.argtypes = [ct.c_double]
    lib.set_torque_cap.restype = None
    lib.set_hard_limit_params.argtypes = [ct.c_double, ct.c_double]
    lib.set_hard_limit_params.restype = None
    lib.get_joint_ranges.argtypes = [arr_f64, arr_f64]
    lib.get_joint_ranges.restype = None
    lib.reset_pose.argtypes = [arr_f64, arr_f64, ct.c_double]
    lib.reset_pose.restype = None
    lib.passive_settle.argtypes = [ct.c_int, ct.c_double]
    lib.passive_settle.restype = ct.c_int
    lib.observe.argtypes = [arr_f64]
    lib.observe.restype = None
    lib.step_control.argtypes = [arr_f64, ct.c_int, ct.c_int, arr_f64]
    lib.step_control.restype = ct.c_int

    return lib, so_path


def make_initial_pose(
    pose: str,
    leg_config: str,
    seed: int,
    nominal: np.ndarray,
    limits: PolicyJointLimits,
) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    tag_hash = zlib.crc32(f"{pose}:{leg_config}".encode("utf-8")) & 0xFFFF
    rng = np.random.default_rng(10_000 + seed * 1009 + tag_hash)

    if pose == "upright":
        angles = rng.uniform([-0.06, -0.06, -np.pi], [0.06, 0.06, np.pi])
    else:
        angles = rng.uniform([-0.12, -0.10, -np.pi], [0.12, 0.10, np.pi])
        roll_offset = {"back": np.pi, "side+": np.pi / 2.0, "side-": -np.pi / 2.0}[pose]
        angles[0] += roll_offset
    quat_xyzw = Rotation.from_euler("xyz", angles).as_quat()
    quat_wxyz = np.ascontiguousarray(quat_xyzw[[3, 0, 1, 2]], dtype=np.float64)

    if pose == "upright":
        q = nominal.copy()
        q += rng.uniform(-0.04, 0.04, 12)
    else:
        if leg_config == "folded":
            q = np.tile([0.0, 1.35, -2.45], 4).astype(np.float64)
        elif leg_config == "fixstand":
            q = np.tile([0.0, 0.8, -1.5], 4).astype(np.float64)
        elif leg_config == "asymmetric":
            q = np.tile([0.0, 1.35, -2.45], 4).astype(np.float64)
            # FL extended, RR abducted & semi-extended (matches probe.py asymmetric stress pose)
            q[1:3] += np.array([-0.6, 0.9])
            q[9:12] += np.array([0.4, -0.4, 0.5])
        else:
            raise ValueError(f"Unknown leg_config: {leg_config}")
        q += rng.uniform(-0.06, 0.06, 12)

    # Keep initial q strictly inside URDF limits with safety buffer so trials never start on hard stops.
    q = np.clip(q, limits.urdf_lower + 0.08, limits.urdf_upper - 0.08)
    return quat_wxyz, np.ascontiguousarray(q, dtype=np.float64), rng


def make_spike_pattern(hm_shape: tuple[int, int, int], rng: np.random.Generator) -> np.ndarray:
    """Create local +0.5 m elevation spike patches mimicking tilted-LiDAR dirty height maps."""
    _, h, w = hm_shape
    spikes = np.zeros((h, w), dtype=np.float32)
    n_patches = int(rng.integers(2, 5))
    for _ in range(n_patches):
        ph = int(rng.integers(2, 5))
        pw = int(rng.integers(2, 4))
        r0 = int(rng.integers(0, h - ph + 1))
        c0 = int(rng.integers(0, w - pw + 1))
        amp = float(rng.uniform(0.45, 0.58))
        spikes[r0 : r0 + ph, c0 : c0 + pw] = amp
    return spikes


def build_height_map(
    mode: str,
    z: float,
    hm_shape: tuple[int, int, int],
    spike_pattern: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    hm = np.zeros((1, *hm_shape), dtype=np.float32)
    if mode == "flat":
        hm[0, 0, :, :] = np.clip(-z, -2.0, 2.0)
        hm[0, 1, :, :] = 0.0
    elif mode == "spike":
        noise = rng.normal(0.0, 0.025, size=(hm_shape[1], hm_shape[2])).astype(np.float32)
        base = np.full((hm_shape[1], hm_shape[2]), -z, dtype=np.float32)
        if spike_pattern is not None:
            base = base + spike_pattern
        hm[0, 0, :, :] = np.clip(base + noise, -2.0, 2.0)
        hm[0, 1, :, :] = 0.0
    elif mode == "missing":
        hm[0, 0, :, :] = 0.0
        hm[0, 1, :, :] = 1.0
    else:
        raise ValueError(f"Unknown height_map mode: {mode}")
    return hm


def run_trial(
    sim: ct.CDLL,
    policy: PolicyBundle,
    limits: PolicyJointLimits,
    pose: str,
    leg_config: str,
    hm_mode: str,
    cap_nm: float,
    seed: int,
    delay_steps: int,
    clip_q_des: bool,
    duration_s: float,
    sim_dt: float,
    lowcmd_period: int,
    passive_settle_s: float,
) -> dict[str, Any]:
    quat_wxyz, q_init, rng = make_initial_pose(pose, leg_config, seed, policy.default_joint_pos, limits)
    sim.set_torque_cap(float(cap_nm))
    sim.reset_pose(quat_wxyz, q_init, 0.005)

    if passive_settle_s > 0.0:
        n_settle = int(round(passive_settle_s / sim_dt))
        if sim.passive_settle(n_settle, 3.0) != 0:
            raise RuntimeError(f"Physics diverged during passive_settle for {pose}/{leg_config}/seed={seed}")

    n_substeps = int(round(policy.step_dt / sim_dt))
    n_ticks = int(round(duration_s / policy.step_dt))
    hold_ticks_req = max(1, int(round(0.1 / policy.step_dt)))

    state = np.zeros(32, dtype=np.float64)
    stats = np.zeros(16, dtype=np.float64)
    sim.observe(state)
    initial_q_hold = state[:12].copy()

    # FIFO action delay queue: before first delayed target arrives, hold initial measured q
    # (matching State_RLBase safe readiness guard).
    target_queue: deque[np.ndarray] = deque(
        [initial_q_hold.copy() for _ in range(delay_steps)],
        maxlen=max(1, delay_steps + 1),
    )

    spike_pattern = make_spike_pattern(policy.height_map_shape, rng) if hm_mode == "spike" else None
    hist_len = policy.history_length
    history: np.ndarray | None = None
    last_action = np.zeros(12, dtype=np.float64)

    q_des_raw_list: list[np.ndarray] = []
    q_des_applied_list: list[np.ndarray] = []
    w_getup_list: list[float] = []
    tilt_list: list[float] = []
    z_list: list[float] = []
    contacts_list: list[int] = []
    omega_list: list[float] = []
    standing_flags: list[bool] = []

    peak_abs_dq = 0.0
    peak_dq_joint = -1
    peak_abs_raw_pd = 0.0
    peak_raw_pd_joint = -1
    peak_abs_applied_tau = 0.0
    inward_hard_hits = 0
    outside_urdf_hits = 0
    total_hard_hits = 0
    max_urdf_excursion = 0.0
    worst_hit_joint = -1
    worst_hit_q = 0.0
    worst_hit_dq = 0.0
    worst_hit_score = -1.0
    nan_diverged = False

    held = 0
    first_stand_s: float | None = None
    is_upright = pose == "upright"

    s_ang = policy.obs_scales["base_ang_vel"]
    s_grav = policy.obs_scales["projected_gravity"]
    s_cmd = policy.obs_scales["velocity_commands"]
    s_q = policy.obs_scales["joint_pos_rel"]
    s_dq = policy.obs_scales["joint_vel_rel"]
    s_act = policy.obs_scales["last_action"]

    c_ang = policy.obs_clips["base_ang_vel"]
    c_grav = policy.obs_clips["projected_gravity"]
    c_cmd = policy.obs_clips["velocity_commands"]
    c_q = policy.obs_clips["joint_pos_rel"]
    c_dq = policy.obs_clips["joint_vel_rel"]
    c_act = policy.obs_clips["last_action"]

    for tick in range(n_ticks):
        sim.observe(state)
        q_now = state[:12]
        dq_now = state[12:24]
        ang_vel = state[24:27]
        proj_grav = state[27:30]
        z_now = float(state[30])
        contacts = int(round(state[31]))

        up_cos = float(np.clip(-proj_grav[2], -1.0, 1.0))
        tilt_deg = float(np.degrees(np.arccos(up_cos)))
        omega_norm = float(np.linalg.norm(ang_vel))

        frame = np.concatenate(
            [
                np.clip(ang_vel, c_ang[0], c_ang[1]) * s_ang,
                np.clip(proj_grav, c_grav[0], c_grav[1]) * s_grav,
                np.clip(np.zeros(3), c_cmd[0], c_cmd[1]) * s_cmd,
                np.clip(q_now - policy.default_joint_pos, c_q[0], c_q[1]) * s_q,
                np.clip(dq_now, c_dq[0], c_dq[1]) * s_dq,
                np.clip(last_action, c_act[0], c_act[1]) * s_act,
            ]
        ).astype(np.float32)

        if history is None:
            history = np.tile(frame, (hist_len, 1))
        else:
            history[:-1] = history[1:]
            history[-1] = frame

        # Match deploy observation history layout: term-major concatenation of 10-frame histories.
        obs_hist = np.concatenate(
            [blk.reshape(-1) for blk in np.split(history, [3, 6, 9, 21, 33], axis=1)]
        )[None, :]
        hm = build_height_map(hm_mode, z_now, policy.height_map_shape, spike_pattern, rng)

        actions, weights = policy.infer(obs_hist, hm)
        action = actions[0]
        w_getup = (
            float(weights[0, policy.getup_index])
            if (weights is not None and policy.getup_index is not None)
            else 0.0
        )

        # Keep last_action unclipped to match C++ JointPositionLimit behavior.
        last_action = action.copy()
        q_des_raw = policy.actions_to_q_des(action)
        q_des_raw_list.append(q_des_raw)

        if clip_q_des:
            q_des_cmd = np.where(
                np.isfinite(q_des_raw),
                np.clip(q_des_raw, limits.safe_lower, limits.safe_upper),
                q_now,
            )
        else:
            q_des_cmd = q_des_raw.copy()

        if delay_steps == 0:
            applied_target = np.ascontiguousarray(q_des_cmd, dtype=np.float64)
        else:
            applied_target = np.ascontiguousarray(target_queue.popleft(), dtype=np.float64)
            target_queue.append(q_des_cmd.copy())
        q_des_applied_list.append(applied_target)

        w_getup_list.append(w_getup)
        tilt_list.append(tilt_deg)
        z_list.append(z_now)
        contacts_list.append(contacts)
        omega_list.append(omega_norm)

        is_standing = (
            tilt_deg <= 20.0
            and z_now >= 0.28
            and contacts >= 3
            and omega_norm <= 1.0
        )
        standing_flags.append(is_standing)
        held = (held + 1) if is_standing else 0
        if not is_upright and held >= hold_ticks_req:
            first_stand_s = round((tick + 1) * policy.step_dt, 3)
            break

        rc = sim.step_control(applied_target, n_substeps, lowcmd_period, stats)
        if stats[0] > peak_abs_dq:
            peak_abs_dq = float(stats[0])
            peak_dq_joint = int(stats[1])
        if stats[2] > peak_abs_raw_pd:
            peak_abs_raw_pd = float(stats[2])
            peak_raw_pd_joint = int(stats[3])
        if stats[4] > peak_abs_applied_tau:
            peak_abs_applied_tau = float(stats[4])

        inward_hard_hits += int(stats[5])
        outside_urdf_hits += int(stats[6])
        total_hard_hits += int(stats[7])
        if stats[8] > max_urdf_excursion:
            max_urdf_excursion = float(stats[8])
        if int(stats[7]) > 0:
            score = float(stats[8]) * 100.0 + abs(float(stats[11]))
            if score > worst_hit_score:
                worst_hit_score = score
                worst_hit_joint = int(stats[9])
                worst_hit_q = float(stats[10])
                worst_hit_dq = float(stats[11])

        if rc != 0 or stats[14] > 0.5:
            nan_diverged = True
            break

    q_des_raw_arr = np.asarray(q_des_raw_list, dtype=np.float64)
    q_des_applied_arr = np.asarray(q_des_applied_list, dtype=np.float64)
    q_des_raw_check = check_q_des_limits(q_des_raw_arr, limits)
    q_des_applied_check = check_q_des_limits(q_des_applied_arr, limits)

    w_arr = np.asarray(w_getup_list, dtype=np.float64)
    tilt_arr = np.asarray(tilt_list, dtype=np.float64)
    z_arr = np.asarray(z_list, dtype=np.float64)

    if is_upright:
        # After 0.2 s initial transient, must remain upright (tilt<=20, z>=0.28) and
        # maintain stable support in the final 1.0 s (|omega|<=1.0, median contacts>=3).
        settle_idx = min(len(tilt_arr), int(round(0.2 / policy.step_dt)))
        tail_n = max(1, int(round(1.0 / policy.step_dt)))
        post_tilt = tilt_arr[settle_idx:] if settle_idx < len(tilt_arr) else tilt_arr
        post_z = z_arr[settle_idx:] if settle_idx < len(z_arr) else z_arr
        tail_contacts = np.asarray(contacts_list[-tail_n:], dtype=np.float64)
        tail_omega = np.asarray(omega_list[-tail_n:], dtype=np.float64)
        upright_stayed_standing = (
            not nan_diverged
            and len(post_tilt) > 0
            and bool(np.all(post_tilt <= 20.0))
            and bool(np.all(post_z >= 0.28))
            and bool(np.all(tail_omega <= 1.0))
            and bool(np.median(tail_contacts) >= 3.0)
        )
        stand_success = upright_stayed_standing
    else:
        stand_success = (not nan_diverged) and (first_stand_s is not None)

    tilt10_mask = tilt_arr < 10.0
    w_tilt10_max = float(np.max(w_arr[tilt10_mask])) if np.any(tilt10_mask) else None

    return {
        "pose": pose,
        "leg_config": leg_config,
        "height_map": hm_mode,
        "cap_nm": float(cap_nm),
        "seed": int(seed),
        "ticks": int(len(w_arr)),
        "duration_s": round(len(w_arr) * policy.step_dt, 3),
        "stand_success": bool(stand_success),
        "first_stand_s": first_stand_s,
        "nan_diverged": nan_diverged,
        "initial_tilt_deg": float(tilt_arr[0]) if len(tilt_arr) else None,
        "final_tilt_deg": float(tilt_arr[-1]) if len(tilt_arr) else None,
        "min_z_m": float(np.min(z_arr)) if len(z_arr) else None,
        "final_z_m": float(z_arr[-1]) if len(z_arr) else None,
        "w_getup_f0": float(w_arr[0]) if len(w_arr) else None,
        "w_getup_min": float(np.min(w_arr)) if len(w_arr) else None,
        "w_getup_median": float(np.median(w_arr)) if len(w_arr) else None,
        "w_getup_max": float(np.max(w_arr)) if len(w_arr) else None,
        "w_getup_tilt10_max": w_tilt10_max,
        "tilt10_frames": int(tilt10_mask.sum()),
        "peak_abs_dq": peak_abs_dq,
        "peak_dq_joint": limits.names[peak_dq_joint] if 0 <= peak_dq_joint < 12 else None,
        "peak_abs_raw_pd_nm": peak_abs_raw_pd,
        "peak_raw_pd_joint": limits.names[peak_raw_pd_joint] if 0 <= peak_raw_pd_joint < 12 else None,
        "peak_abs_applied_tau_nm": peak_abs_applied_tau,
        "raw_q_des_safe_violations": q_des_raw_check["safe_violation_count"],
        "raw_q_des_hard_violations": q_des_raw_check["hard_violation_count"],
        "raw_q_des_max_safe_breach_rad": q_des_raw_check["max_safe_breach_rad"],
        "raw_q_des_worst_joint": q_des_raw_check["worst_joint"],
        "applied_q_des_safe_violations": q_des_applied_check["safe_violation_count"],
        "inward_hard_hits": inward_hard_hits,
        "outside_urdf_hits": outside_urdf_hits,
        "total_hard_limit_hits": total_hard_hits,
        "max_urdf_excursion_rad": max_urdf_excursion,
        "worst_hit_joint": limits.names[worst_hit_joint] if 0 <= worst_hit_joint < 12 else None,
        "worst_hit_q_rad": worst_hit_q if worst_hit_joint >= 0 else None,
        "worst_hit_dq_rad_s": worst_hit_dq if worst_hit_joint >= 0 else None,
    }


def summarize_results(
    trials: list[dict[str, Any]],
    min_success_rate: float,
    max_dq: float,
    upright_w_getup_max: float,
    clip_q_des: bool,
) -> dict[str, Any]:
    recovery = [t for t in trials if t["pose"] != "upright"]
    upright = [t for t in trials if t["pose"] == "upright"]

    rec_n = len(recovery)
    rec_succ = sum(1 for t in recovery if t["stand_success"])
    rec_rate = (rec_succ / rec_n) if rec_n > 0 else 1.0

    up_n = len(upright)
    up_succ = sum(1 for t in upright if t["stand_success"])
    up_w_meds = [t["w_getup_median"] for t in upright if t["w_getup_median"] is not None]
    up_w_t10 = [t["w_getup_tilt10_max"] for t in upright if t["w_getup_tilt10_max"] is not None]
    up_w_max_all = max((t["w_getup_max"] for t in upright if t["w_getup_max"] is not None), default=0.0)
    up_w_med_max = max(up_w_meds, default=0.0)
    up_w_t10_max = max(up_w_t10, default=None)

    peak_dq_trial = max(trials, key=lambda t: t["peak_abs_dq"]) if trials else None
    global_peak_dq = peak_dq_trial["peak_abs_dq"] if peak_dq_trial else 0.0

    total_raw_q_des_viol = sum(t["raw_q_des_safe_violations"] for t in trials)
    total_raw_q_des_hard_viol = sum(t["raw_q_des_hard_violations"] for t in trials)
    trials_with_q_des_viol = sum(1 for t in trials if t["raw_q_des_safe_violations"] > 0)
    total_applied_q_des_viol = sum(t["applied_q_des_safe_violations"] for t in trials)

    total_inward_hits = sum(t["inward_hard_hits"] for t in trials)
    total_outside_hits = sum(t["outside_urdf_hits"] for t in trials)
    total_hard_hits = sum(t["total_hard_limit_hits"] for t in trials)
    trials_with_hard_hits = sum(1 for t in trials if t["total_hard_limit_hits"] > 0)
    max_urdf_exc = max((t["max_urdf_excursion_rad"] for t in trials), default=0.0)
    nan_trials = sum(1 for t in trials if t["nan_diverged"])

    gate_rec_success = (rec_n == 0) or (rec_rate >= min_success_rate)
    gate_peak_dq = global_peak_dq < max_dq
    gate_q_des = total_raw_q_des_viol == 0
    gate_hard_hits = total_hard_hits == 0
    gate_no_nan = nan_trials == 0
    gate_upright_stand = (up_n == 0) or (up_succ == up_n)
    gate_upright_w = (
        up_n == 0
        or (
            up_w_med_max < upright_w_getup_max
            and (up_w_t10_max is None or up_w_t10_max < upright_w_getup_max)
        )
    )
    gate_upright = gate_upright_stand and gate_upright_w

    overall_pass = (
        gate_rec_success
        and gate_peak_dq
        and gate_q_des
        and gate_hard_hits
        and gate_no_nan
        and gate_upright
    )

    return {
        "passed": overall_pass,
        "clip_q_des_enabled": clip_q_des,
        "total_trials": len(trials),
        "recovery": {
            "n_trials": rec_n,
            "success_count": rec_succ,
            "success_rate": rec_rate,
            "min_success_rate": min_success_rate,
            "passed": gate_rec_success,
        },
        "upright": {
            "n_trials": up_n,
            "standing_count": up_succ,
            "max_median_w_getup": up_w_med_max,
            "max_tilt10_w_getup": up_w_t10_max,
            "max_all_w_getup": up_w_max_all,
            "w_getup_threshold": upright_w_getup_max,
            "standing_passed": gate_upright_stand,
            "w_getup_passed": gate_upright_w,
            "passed": gate_upright,
        },
        "safety": {
            "peak_abs_dq": global_peak_dq,
            "max_dq_limit": max_dq,
            "peak_dq_trial": (
                f"{peak_dq_trial['pose']}/{peak_dq_trial['leg_config']}/{peak_dq_trial['height_map']}/"
                f"{peak_dq_trial['cap_nm']:.0f}Nm/s{peak_dq_trial['seed']}:{peak_dq_trial['peak_dq_joint']}"
                if peak_dq_trial
                else None
            ),
            "raw_q_des_safe_violations": total_raw_q_des_viol,
            "raw_q_des_hard_violations": total_raw_q_des_hard_viol,
            "trials_with_q_des_violations": trials_with_q_des_viol,
            "applied_q_des_safe_violations": total_applied_q_des_viol,
            "inward_hard_limit_hits": total_inward_hits,
            "outside_urdf_hits": total_outside_hits,
            "total_hard_limit_hits": total_hard_hits,
            "trials_with_hard_limit_hits": trials_with_hard_hits,
            "max_urdf_excursion_rad": max_urdf_exc,
            "nan_diverged_trials": nan_trials,
        },
        "gates": {
            "recovery_success": gate_rec_success,
            "peak_dq": gate_peak_dq,
            "q_des_urdf": gate_q_des,
            "hard_limit_hits": gate_hard_hits,
            "upright_regression": gate_upright,
            "no_nan": gate_no_nan,
        },
    }


def print_report(
    policy: PolicyBundle,
    limits: PolicyJointLimits,
    scene_xml: Path,
    so_path: Path,
    args: argparse.Namespace,
    trials: list[dict[str, Any]],
    summary: dict[str, Any],
    elapsed_s: float,
) -> None:
    print("=" * 116)
    print("GO2 GETUP MUJOCO CLOSED-LOOP REGRESSION GATE")
    print("=" * 116)
    print(f"Policy ONNX : {policy.onnx_path}")
    print(f"Scene XML   : {scene_xml}")
    print(f"Physics .so : {so_path}")
    print(
        f"Config      : mode={'quick' if args.quick else 'full'}, seeds={args.seeds}, "
        f"caps={args.caps}, delay={args.delay_steps} step ({args.delay_steps * policy.step_dt * 1000:.0f} ms), "
        f"lowcmd={args.lowcmd_hz} Hz / sim=1000 Hz, clip_q_des={args.clip_q_des}, margin={limits.margin:.3f} rad"
    )
    print(f"Elapsed     : {elapsed_s:.2f} s ({len(trials)} trials)")

    # Group recovery breakdown by (pose, leg_config)
    rec_trials = [t for t in trials if t["pose"] != "upright"]
    if rec_trials:
        print("\n[Recovery Breakdown by Pose x Leg Config]")
        hdr = (
            f"{'Pose':<7} {'LegCfg':<11} {'Stand':>7} {'Rate':>6}  "
            f"{'Peak|dq|':>8} {'RawPD_pk':>8}  {'q_viol(tr)':>11} {'HardHits(tr)':>13}  {'MaxExc':>7}"
        )
        print(hdr)
        print("-" * len(hdr))
        pose_leg_keys = sorted({(t["pose"], t["leg_config"]) for t in rec_trials})
        for pose, leg_cfg in pose_leg_keys:
            sub = [t for t in rec_trials if t["pose"] == pose and t["leg_config"] == leg_cfg]
            succ = sum(1 for t in sub if t["stand_success"])
            pk_dq = max(t["peak_abs_dq"] for t in sub)
            pk_pd = max(t["peak_abs_raw_pd_nm"] for t in sub)
            qv = sum(t["raw_q_des_safe_violations"] for t in sub)
            qv_tr = sum(1 for t in sub if t["raw_q_des_safe_violations"] > 0)
            hh = sum(t["total_hard_limit_hits"] for t in sub)
            hh_tr = sum(1 for t in sub if t["total_hard_limit_hits"] > 0)
            exc = max(t["max_urdf_excursion_rad"] for t in sub)
            print(
                f"{pose:<7} {leg_cfg:<11} {succ:>3}/{len(sub):<3} {100.0 * succ / len(sub):5.1f}%  "
                f"{pk_dq:>8.2f} {pk_pd:>8.1f}  {f'{qv}({qv_tr})':>11} {f'{hh}({hh_tr})':>13}  {exc:>7.4f}"
            )

        print("\n[Recovery Breakdown by Height Map x Torque Cap]")
        hdr2 = (
            f"{'HeightMap':<10} {'Cap(Nm)':>7} {'Stand':>7} {'Rate':>6}  "
            f"{'Peak|dq|':>8} {'w_f0_min':>8}  {'q_viol(tr)':>11} {'HardHits(tr)':>13}"
        )
        print(hdr2)
        print("-" * len(hdr2))
        hm_cap_keys = sorted({(t["height_map"], t["cap_nm"]) for t in rec_trials})
        for hm_mode, cap_nm in hm_cap_keys:
            sub = [t for t in rec_trials if t["height_map"] == hm_mode and t["cap_nm"] == cap_nm]
            succ = sum(1 for t in sub if t["stand_success"])
            pk_dq = max(t["peak_abs_dq"] for t in sub)
            w0_min = min((t["w_getup_f0"] for t in sub if t["w_getup_f0"] is not None), default=0.0)
            qv = sum(t["raw_q_des_safe_violations"] for t in sub)
            qv_tr = sum(1 for t in sub if t["raw_q_des_safe_violations"] > 0)
            hh = sum(t["total_hard_limit_hits"] for t in sub)
            hh_tr = sum(1 for t in sub if t["total_hard_limit_hits"] > 0)
            print(
                f"{hm_mode:<10} {cap_nm:>7.1f} {succ:>3}/{len(sub):<3} {100.0 * succ / len(sub):5.1f}%  "
                f"{pk_dq:>8.2f} {w0_min:>8.4f}  {f'{qv}({qv_tr})':>11} {f'{hh}({hh_tr})':>13}"
            )

    up_trials = [t for t in trials if t["pose"] == "upright"]
    if up_trials:
        print("\n[Upright Steady-State Regression]")
        hdr3 = (
            f"{'HeightMap':<10} {'Cap(Nm)':>7} {'Stand':>7}  "
            f"{'w_med_max':>9} {'w_t10_max':>9} {'w_max_all':>9}  "
            f"{'Peak|dq|':>8} {'q_viol':>7} {'HardHits':>9}"
        )
        print(hdr3)
        print("-" * len(hdr3))
        up_keys = sorted({(t["height_map"], t["cap_nm"]) for t in up_trials})
        for hm_mode, cap_nm in up_keys:
            sub = [t for t in up_trials if t["height_map"] == hm_mode and t["cap_nm"] == cap_nm]
            succ = sum(1 for t in sub if t["stand_success"])
            w_med = max(t["w_getup_median"] for t in sub)
            t10_vals = [t["w_getup_tilt10_max"] for t in sub if t["w_getup_tilt10_max"] is not None]
            w_t10_str = f"{max(t10_vals):.4f}" if t10_vals else "N/A"
            w_all = max(t["w_getup_max"] for t in sub)
            pk_dq = max(t["peak_abs_dq"] for t in sub)
            qv = sum(t["raw_q_des_safe_violations"] for t in sub)
            hh = sum(t["total_hard_limit_hits"] for t in sub)
            print(
                f"{hm_mode:<10} {cap_nm:>7.1f} {succ:>3}/{len(sub):<3}  "
                f"{w_med:>9.4f} {w_t10_str:>9} {w_all:>9.4f}  "
                f"{pk_dq:>8.2f} {qv:>7} {hh:>9}"
            )

    s = summary["safety"]
    r = summary["recovery"]
    u = summary["upright"]
    g = summary["gates"]
    print("\n[Gate Checklist]")
    print(
        f"  [{'PASS' if g['recovery_success'] else 'FAIL'}] Recovery stand-up : "
        f"{r['success_count']}/{r['n_trials']} ({100.0 * r['success_rate']:.1f}%) "
        f">= {100.0 * r['min_success_rate']:.1f}%"
    )
    print(
        f"  [{'PASS' if g['peak_dq'] else 'FAIL'}] Peak joint |dq|   : "
        f"{s['peak_abs_dq']:.2f} rad/s < {s['max_dq_limit']:.1f} rad/s "
        f"(worst: {s['peak_dq_trial']})"
    )
    print(
        f"  [{'PASS' if g['q_des_urdf'] else 'FAIL'}] q_des URDF limits : "
        f"{s['raw_q_des_safe_violations']} safe / {s['raw_q_des_hard_violations']} hard violations "
        f"across {s['trials_with_q_des_violations']}/{summary['total_trials']} trials (must be 0)"
    )
    print(
        f"  [{'PASS' if g['hard_limit_hits'] else 'FAIL'}] Hard-limit hits   : "
        f"{s['total_hard_limit_hits']} total "
        f"(inward={s['inward_hard_limit_hits']}, outside_urdf={s['outside_urdf_hits']}, "
        f"max_exc={s['max_urdf_excursion_rad']:.4f} rad, "
        f"trials={s['trials_with_hard_limit_hits']}/{summary['total_trials']}) (must be 0)"
    )
    t10_str = f"{u['max_tilt10_w_getup']:.4f}" if u["max_tilt10_w_getup"] is not None else "N/A"
    print(
        f"  [{'PASS' if g['upright_regression'] else 'FAIL'}] Upright regression: "
        f"standing {u['standing_count']}/{u['n_trials']}, "
        f"max_med_w={u['max_median_w_getup']:.4f} (<{u['w_getup_threshold']:.2f}), "
        f"max_t10_w={t10_str} (<{u['w_getup_threshold']:.2f}), max_all_w={u['max_all_w_getup']:.4f}"
    )
    print(
        f"  [{'PASS' if g['no_nan'] else 'FAIL'}] Numerical finite  : "
        f"{s['nan_diverged_trials']} diverged trials (must be 0)"
    )

    print("\n" + "=" * 116)
    print(f"MUJOCO GATE VERDICT: {'PASS' if summary['passed'] else 'FAIL'}")
    print("=" * 116)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-hardware MuJoCo closed-loop Go2 getup regression gate."
    )
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=DEFAULT_POLICY_DIR,
        help=f"Policy directory (default: {DEFAULT_POLICY_DIR})",
    )
    parser.add_argument("--onnx", type=Path, default=None, help="Override path to policy.onnx")
    parser.add_argument("--deploy-yaml", type=Path, default=None, help="Override path to deploy.yaml")
    parser.add_argument("--router-yaml", type=Path, default=None, help="Override path to router.yaml")
    parser.add_argument("--getup-index", type=int, default=None, help="Override getup expert index")
    parser.add_argument("--scene-xml", type=Path, default=None, help="Override MuJoCo flat scene XML")
    parser.add_argument("--mujoco-dir", type=Path, default=None, help="Override MuJoCo installation directory")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast verification mode (1 seed, 6s recovery / 2s upright horizon, covers all axes)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Number of random seeds per combo (default: 3 in full mode, 1 in --quick mode)",
    )
    parser.add_argument(
        "--poses",
        type=str,
        default="back,side+,side-,upright",
        help="Comma-separated poses (default: back,side+,side-,upright)",
    )
    parser.add_argument(
        "--leg-configs",
        type=str,
        default="folded,fixstand,asymmetric",
        help="Comma-separated recovery leg configs (default: folded,fixstand,asymmetric)",
    )
    parser.add_argument(
        "--height-maps",
        type=str,
        default="flat,spike,missing",
        help="Comma-separated height map modes (default: flat,spike,missing)",
    )
    parser.add_argument(
        "--caps",
        type=str,
        default="15.0,20.0",
        help="Comma-separated motor-side PD torque caps in N*m (default: 15.0,20.0)",
    )
    parser.add_argument(
        "--delay-steps",
        type=int,
        default=1,
        help="Action delay in policy steps (default: 1 step = 20 ms)",
    )
    parser.add_argument(
        "--clip-q-des",
        action="store_true",
        help="Apply URDF safe-margin clipping to q_des sent to physics (raw q_des gate still enforced)",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.05,
        help="URDF joint position safety margin in rad (default: 0.05)",
    )
    parser.add_argument(
        "--max-dq",
        type=float,
        default=18.0,
        help="Peak allowed joint velocity |dq| in rad/s (default: 18.0)",
    )
    parser.add_argument(
        "--min-success-rate",
        type=float,
        default=0.95,
        help="Minimum required recovery stand-up success rate in [0,1] (default: 0.95)",
    )
    parser.add_argument(
        "--upright-w-getup-max",
        type=float,
        default=0.02,
        help="Max allowed upright median & tilt<10deg w_getup (default: 0.02)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Max recovery rollout duration in seconds (default: 8.0 full, 6.0 --quick)",
    )
    parser.add_argument(
        "--upright-duration",
        type=float,
        default=None,
        help="Upright steady-state rollout duration in seconds (default: 3.0 full, 2.0 --quick)",
    )
    parser.add_argument(
        "--lowcmd-hz",
        type=int,
        choices=[500, 1000],
        default=500,
        help="Motor-side PD proportional limit refresh rate in Hz inside 1 kHz physics (default: 500)",
    )
    parser.add_argument(
        "--passive-settle-s",
        type=float,
        default=0.0,
        help="Optional passive damping settle duration before policy entry in seconds (default: 0.0)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.seeds is None:
        args.seeds = 1 if args.quick else 3
    if args.duration is None:
        args.duration = 6.0 if args.quick else 8.0
    if args.upright_duration is None:
        args.upright_duration = 2.0 if args.quick else 3.0

    try:
        if args.delay_steps < 0:
            raise ValueError(f"--delay-steps must be >= 0, got {args.delay_steps}")
        if args.seeds < 1:
            raise ValueError(f"--seeds must be >= 1, got {args.seeds}")

        poses = [p.strip() for p in args.poses.split(",") if p.strip()]
        leg_configs = [c.strip() for c in args.leg_configs.split(",") if c.strip()]
        height_maps = [h.strip() for h in args.height_maps.split(",") if h.strip()]
        caps = [float(x.strip()) for x in args.caps.split(",") if x.strip()]

        policy_dir = (
            None
            if (args.onnx is not None and args.deploy_yaml is not None and args.policy_dir == DEFAULT_POLICY_DIR)
            else args.policy_dir
        )
        policy = load_policy_bundle(
            policy_dir=policy_dir,
            onnx_path=args.onnx,
            deploy_yaml=args.deploy_yaml,
            router_yaml=args.router_yaml,
            getup_index=args.getup_index,
        )
        limits = get_policy_joint_limits(policy.joint_ids_map, margin=args.margin)

        mujoco_dir = find_mujoco_dir(args.mujoco_dir)
        scene_xml = find_scene_xml(args.scene_xml)
        sim, so_path = build_and_load_physics(mujoco_dir)

        sim_dt = 0.001  # 1 kHz physics integration
        lowcmd_period = 1000 // args.lowcmd_hz
        rc = sim.load_scene(str(scene_xml).encode("utf-8"), sim_dt)
        if rc != 0:
            raise RuntimeError(f"physics_gate.load_scene failed with code {rc}")
        jmap_i32 = np.ascontiguousarray(policy.joint_ids_map, dtype=np.int32)
        if sim.set_joint_ids_map(jmap_i32) != 0:
            raise RuntimeError(f"Invalid joint_ids_map: {policy.joint_ids_map}")
        sim.set_gains(
            np.ascontiguousarray(policy.kp, dtype=np.float64),
            np.ascontiguousarray(policy.kd, dtype=np.float64),
        )
        sim.set_hard_limit_params(0.05, 3.0)

        # Sanity-check MuJoCo XML joint ranges match exact Go2 URDF constants.
        mj_lo = np.zeros(12, dtype=np.float64)
        mj_hi = np.zeros(12, dtype=np.float64)
        sim.get_joint_ranges(mj_lo, mj_hi)
        if not (np.allclose(mj_lo, limits.urdf_lower, atol=1e-4) and np.allclose(mj_hi, limits.urdf_upper, atol=1e-4)):
            raise RuntimeError(
                f"Scene XML joint ranges do not match Go2 URDF limits!\n"
                f"  XML lower: {mj_lo}\n  Expected : {limits.urdf_lower}\n"
                f"  XML upper: {mj_hi}\n  Expected : {limits.urdf_upper}"
            )

        t0 = time.perf_counter()
        trials: list[dict[str, Any]] = []
        for pose in poses:
            cfg_list = ["nominal"] if pose == "upright" else leg_configs
            dur = args.upright_duration if pose == "upright" else args.duration
            for leg_cfg in cfg_list:
                for hm_mode in height_maps:
                    for cap_nm in caps:
                        for seed in range(args.seeds):
                            trials.append(
                                run_trial(
                                    sim=sim,
                                    policy=policy,
                                    limits=limits,
                                    pose=pose,
                                    leg_config=leg_cfg,
                                    hm_mode=hm_mode,
                                    cap_nm=cap_nm,
                                    seed=seed,
                                    delay_steps=args.delay_steps,
                                    clip_q_des=args.clip_q_des,
                                    duration_s=dur,
                                    sim_dt=sim_dt,
                                    lowcmd_period=lowcmd_period,
                                    passive_settle_s=args.passive_settle_s,
                                )
                            )
        elapsed_s = time.perf_counter() - t0

        summary = summarize_results(
            trials=trials,
            min_success_rate=args.min_success_rate,
            max_dq=args.max_dq,
            upright_w_getup_max=args.upright_w_getup_max,
            clip_q_des=args.clip_q_des,
        )
        print_report(policy, limits, scene_xml, so_path, args, trials, summary, elapsed_s)

        payload = {
            "gate": "mujoco_getup_gate",
            "passed": summary["passed"],
            "elapsed_s": round(elapsed_s, 3),
            "policy": {
                "policy_dir": policy.policy_dir,
                "onnx_path": policy.onnx_path,
                "deploy_yaml_path": policy.deploy_yaml_path,
                "router_yaml_path": policy.router_yaml_path,
                "expert_order": policy.expert_order,
                "getup_index": policy.getup_index,
                "joint_ids_map": list(policy.joint_ids_map),
            },
            "config": {
                "quick": args.quick,
                "seeds": args.seeds,
                "poses": poses,
                "leg_configs": leg_configs,
                "height_maps": height_maps,
                "caps_nm": caps,
                "delay_steps": args.delay_steps,
                "delay_ms": args.delay_steps * policy.step_dt * 1000.0,
                "clip_q_des": args.clip_q_des,
                "margin_rad": args.margin,
                "max_dq_rad_s": args.max_dq,
                "min_success_rate": args.min_success_rate,
                "upright_w_getup_max": args.upright_w_getup_max,
                "duration_s": args.duration,
                "upright_duration_s": args.upright_duration,
                "sim_hz": 1000,
                "lowcmd_hz": args.lowcmd_hz,
                "passive_settle_s": args.passive_settle_s,
                "scene_xml": scene_xml,
                "mujoco_dir": mujoco_dir,
            },
            "summary": summary,
            "trials": trials,
        }
        if args.json_out is not None:
            saved = write_json(args.json_out, payload)
            print(f"JSON summary saved to: {saved}")

        return 0 if summary["passed"] else 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
