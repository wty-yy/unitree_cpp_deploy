"""Shared constants, URDF limits, and policy loading helpers for Go2 getup gates."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_DIR = (
    REPO_ROOT
    / "logs/go2/go2_rl_lab/skill_moe/"
    / "2026-11-22_04-45-35_skill2_mixed_getup_calf080_mirror_finetune_gpu7"
)
DEFAULT_LOGS_DIR = DEFAULT_POLICY_DIR / "logs"

# Exact Go2 URDF joint limits from deploy/robots/go2/go2.xml in SDK actuator order
# (FR, FL, RR, RL; each leg: hip, thigh, calf).
# Note: front thighs (FL, FR) and rear thighs (RL, RR) have DIFFERENT ranges!
SDK_JOINT_NAMES: tuple[str, ...] = (
    "FR_hip",
    "FR_thigh",
    "FR_calf",
    "FL_hip",
    "FL_thigh",
    "FL_calf",
    "RR_hip",
    "RR_thigh",
    "RR_calf",
    "RL_hip",
    "RL_thigh",
    "RL_calf",
)

SDK_URDF_LOWER = np.array(
    [
        -1.0472, -1.5708, -2.7227,   # FR (front thigh)
        -1.0472, -1.5708, -2.7227,   # FL (front thigh)
        -1.0472, -0.5236, -2.7227,   # RR (rear thigh)
        -1.0472, -0.5236, -2.7227,   # RL (rear thigh)
    ],
    dtype=np.float64,
)

SDK_URDF_UPPER = np.array(
    [
        1.0472, 3.4907, -0.83776,    # FR (front thigh)
        1.0472, 3.4907, -0.83776,    # FL (front thigh)
        1.0472, 4.5379, -0.83776,    # RR (rear thigh)
        1.0472, 4.5379, -0.83776,    # RL (rear thigh)
    ],
    dtype=np.float64,
)

SDK_URDF_EFFORT = np.array(
    [23.7, 23.7, 45.43] * 4,
    dtype=np.float64,
)

# Policy index -> SDK index mapping for standard Go2 policies (policy order: FL, FR, RL, RR).
DEFAULT_JOINT_IDS_MAP: tuple[int, ...] = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)


@dataclass(frozen=True)
class PolicyJointLimits:
    names: tuple[str, ...]
    joint_ids_map: tuple[int, ...]
    urdf_lower: np.ndarray
    urdf_upper: np.ndarray
    safe_lower: np.ndarray
    safe_upper: np.ndarray
    urdf_effort: np.ndarray
    margin: float


def get_policy_joint_limits(
    joint_ids_map: list[int] | tuple[int, ...] | None = None,
    margin: float = 0.05,
) -> PolicyJointLimits:
    """Return 12-joint URDF limits ordered in policy space via joint_ids_map."""
    if margin < 0.0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    jmap = tuple(int(i) for i in (joint_ids_map if joint_ids_map is not None else DEFAULT_JOINT_IDS_MAP))
    if len(jmap) != 12 or sorted(jmap) != list(range(12)):
        raise ValueError(f"joint_ids_map must be a permutation of 0..11, got {jmap}")
    idx = np.array(jmap, dtype=np.int64)
    names = tuple(SDK_JOINT_NAMES[i] for i in jmap)
    urdf_lower = SDK_URDF_LOWER[idx].copy()
    urdf_upper = SDK_URDF_UPPER[idx].copy()
    safe_lower = urdf_lower + margin
    safe_upper = urdf_upper - margin
    if np.any(safe_lower >= safe_upper):
        raise ValueError(f"margin={margin} collapses at least one URDF joint range")
    urdf_effort = SDK_URDF_EFFORT[idx].copy()
    return PolicyJointLimits(
        names=names,
        joint_ids_map=jmap,
        urdf_lower=urdf_lower,
        urdf_upper=urdf_upper,
        safe_lower=safe_lower,
        safe_upper=safe_upper,
        urdf_effort=urdf_effort,
        margin=margin,
    )


@dataclass
class PolicyBundle:
    policy_dir: Path | None
    onnx_path: Path
    deploy_yaml_path: Path
    router_yaml_path: Path | None
    deploy: dict[str, Any]
    session: ort.InferenceSession
    history_input_name: str
    height_map_input_name: str | None
    action_output_name: str
    router_output_name: str | None
    expert_order: list[str]
    getup_index: int | None
    joint_ids_map: tuple[int, ...]
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    action_offset: np.ndarray
    action_clip_low: np.ndarray | None
    action_clip_high: np.ndarray | None
    kp: np.ndarray
    kd: np.ndarray
    step_dt: float
    height_map_shape: tuple[int, int, int]
    history_length: int
    obs_scales: dict[str, np.ndarray]
    obs_clips: dict[str, tuple[float, float]]

    def infer(self, history: np.ndarray, height_map: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        feeds: dict[str, np.ndarray] = {
            self.history_input_name: np.ascontiguousarray(history, dtype=np.float32),
        }
        if self.height_map_input_name is not None:
            if height_map is None:
                raise ValueError("Policy requires height_map input but None was provided")
            feeds[self.height_map_input_name] = np.ascontiguousarray(height_map, dtype=np.float32)

        out_names = [self.action_output_name]
        if self.router_output_name is not None:
            out_names.append(self.router_output_name)
        outputs = self.session.run(out_names, feeds)
        actions = np.asarray(outputs[0], dtype=np.float64)
        weights = np.asarray(outputs[1], dtype=np.float64) if len(outputs) > 1 else None
        return actions, weights

    def actions_to_q_des(self, actions: np.ndarray) -> np.ndarray:
        act = np.asarray(actions, dtype=np.float64)
        if self.action_clip_low is not None and self.action_clip_high is not None:
            act = np.clip(act, self.action_clip_low, self.action_clip_high)
        return act * self.action_scale + self.action_offset


def resolve_policy_paths(
    policy_dir: str | Path | None = None,
    onnx_path: str | Path | None = None,
    deploy_yaml: str | Path | None = None,
    router_yaml: str | Path | None = None,
) -> tuple[Path | None, Path, Path, Path | None]:
    pdir = Path(policy_dir).expanduser().resolve() if policy_dir else None
    if onnx_path is None:
        if pdir is None:
            pdir = DEFAULT_POLICY_DIR
        onnx_p = pdir / "exported/policy.onnx"
    else:
        onnx_p = Path(onnx_path).expanduser().resolve()

    if deploy_yaml is None:
        if pdir is None:
            # Infer policy_dir from .../exported/policy.onnx
            candidate = onnx_p.parent.parent / "params/deploy.yaml"
            if candidate.exists():
                pdir = onnx_p.parent.parent
                deploy_p = candidate
            else:
                raise FileNotFoundError(
                    "Could not infer deploy.yaml from --onnx; please pass --deploy-yaml or --policy-dir"
                )
        else:
            deploy_p = pdir / "params/deploy.yaml"
    else:
        deploy_p = Path(deploy_yaml).expanduser().resolve()

    if router_yaml is not None:
        router_p: Path | None = Path(router_yaml).expanduser().resolve()
    else:
        candidates = [onnx_p.parent / "router.yaml"]
        if pdir is not None:
            candidates.append(pdir / "exported/router.yaml")
        router_p = next((c for c in candidates if c.exists()), None)

    if not onnx_p.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_p}")
    if not deploy_p.is_file():
        raise FileNotFoundError(f"deploy.yaml not found: {deploy_p}")
    if router_yaml is not None and router_p is not None and not router_p.is_file():
        raise FileNotFoundError(f"router.yaml not found: {router_p}")

    return pdir, onnx_p, deploy_p, router_p


def _as_vec(val: Any, length: int, default: float) -> np.ndarray:
    if val is None:
        return np.full(length, default, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(length, float(arr), dtype=np.float64)
    if arr.shape != (length,):
        raise ValueError(f"Expected vector of length {length}, got shape {arr.shape}")
    return arr


def load_policy_bundle(
    policy_dir: str | Path | None = None,
    onnx_path: str | Path | None = None,
    deploy_yaml: str | Path | None = None,
    router_yaml: str | Path | None = None,
    getup_index: int | None = None,
) -> PolicyBundle:
    pdir, onnx_p, deploy_p, router_p = resolve_policy_paths(
        policy_dir=policy_dir,
        onnx_path=onnx_path,
        deploy_yaml=deploy_yaml,
        router_yaml=router_yaml,
    )
    deploy = yaml.safe_load(deploy_p.read_text(encoding="utf-8"))
    if not isinstance(deploy, dict):
        raise ValueError(f"Invalid deploy.yaml: {deploy_p}")

    jmap = tuple(int(i) for i in deploy.get("joint_ids_map", DEFAULT_JOINT_IDS_MAP))
    default_joint_pos = _as_vec(deploy.get("default_joint_pos"), 12, 0.0)
    kp = _as_vec(deploy.get("stiffness"), 12, 25.0)
    kd = _as_vec(deploy.get("damping"), 12, 0.5)
    step_dt = float(deploy.get("step_dt", 0.02))

    jpa = deploy.get("actions", {}).get("JointPositionAction", {})
    action_scale = _as_vec(jpa.get("scale"), 12, 0.25)
    action_offset = (
        _as_vec(jpa.get("offset"), 12, 0.0)
        if jpa.get("offset") is not None
        else default_joint_pos.copy()
    )

    clip_cfg = jpa.get("clip")
    action_clip_low: np.ndarray | None = None
    action_clip_high: np.ndarray | None = None
    if clip_cfg is not None:
        clip_arr = np.asarray(clip_cfg, dtype=np.float64)
        if clip_arr.shape == (12, 2):
            action_clip_low = clip_arr[:, 0]
            action_clip_high = clip_arr[:, 1]
        elif clip_arr.shape == (2,):
            action_clip_low = np.full(12, clip_arr[0], dtype=np.float64)
            action_clip_high = np.full(12, clip_arr[1], dtype=np.float64)

    hm_shape_raw = deploy.get("height_map", {}).get("image_shape", [2, 17, 11])
    height_map_shape = (int(hm_shape_raw[0]), int(hm_shape_raw[1]), int(hm_shape_raw[2]))

    hist_cfg = deploy.get("observations", {}).get("history", {})
    history_length = 10
    obs_scales: dict[str, np.ndarray] = {}
    obs_clips: dict[str, tuple[float, float]] = {}
    obs_defaults = {
        "base_ang_vel": (3, 0.25),
        "projected_gravity": (3, 1.0),
        "velocity_commands": (3, 1.0),
        "joint_pos_rel": (12, 1.0),
        "joint_vel_rel": (12, 0.05),
        "last_action": (12, 1.0),
    }
    for term, (dim, def_scale) in obs_defaults.items():
        tcfg = hist_cfg.get(term, {}) if isinstance(hist_cfg, dict) else {}
        if "history_length" in tcfg:
            history_length = int(tcfg["history_length"])
        obs_scales[term] = _as_vec(tcfg.get("scale"), dim, def_scale)
        tclip = tcfg.get("clip", [-100.0, 100.0])
        obs_clips[term] = (float(tclip[0]), float(tclip[1]))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_p), opts, providers=["CPUExecutionProvider"])

    in_names = [i.name for i in session.get_inputs()]
    out_names = [o.name for o in session.get_outputs()]
    history_input_name = "history" if "history" in in_names else in_names[0]
    height_map_input_name = (
        "height_map"
        if "height_map" in in_names
        else (in_names[1] if len(in_names) > 1 else None)
    )
    action_output_name = "actions" if "actions" in out_names else out_names[0]
    router_output_name = (
        "router_weights"
        if "router_weights" in out_names
        else (out_names[1] if len(out_names) > 1 else None)
    )

    expert_order: list[str] = []
    if router_p is not None and router_p.is_file():
        rcfg = yaml.safe_load(router_p.read_text(encoding="utf-8"))
        if isinstance(rcfg, dict) and isinstance(rcfg.get("expert_order"), list):
            expert_order = [str(x) for x in rcfg["expert_order"]]

    resolved_getup_idx = getup_index
    if resolved_getup_idx is None and router_output_name is not None:
        lower_names = [name.lower() for name in expert_order]
        if "getup" in lower_names:
            resolved_getup_idx = lower_names.index("getup")
        else:
            # Fallback to index 1 for 2-expert [mixed, getup] models
            out_shape = next(o.shape for o in session.get_outputs() if o.name == router_output_name)
            n_experts = out_shape[-1] if isinstance(out_shape[-1], int) else 2
            resolved_getup_idx = 1 if n_experts >= 2 else 0

    return PolicyBundle(
        policy_dir=pdir,
        onnx_path=onnx_p,
        deploy_yaml_path=deploy_p,
        router_yaml_path=router_p,
        deploy=deploy,
        session=session,
        history_input_name=history_input_name,
        height_map_input_name=height_map_input_name,
        action_output_name=action_output_name,
        router_output_name=router_output_name,
        expert_order=expert_order,
        getup_index=resolved_getup_idx,
        joint_ids_map=jmap,
        default_joint_pos=default_joint_pos,
        action_scale=action_scale,
        action_offset=action_offset,
        action_clip_low=action_clip_low,
        action_clip_high=action_clip_high,
        kp=kp,
        kd=kd,
        step_dt=step_dt,
        height_map_shape=height_map_shape,
        history_length=history_length,
        obs_scales=obs_scales,
        obs_clips=obs_clips,
    )


def check_q_des_limits(
    q_des: np.ndarray,
    limits: PolicyJointLimits,
) -> dict[str, Any]:
    """Check q_des (shape [N, 12]) against 12-joint URDF limits with and without margin."""
    arr = np.asarray(q_des, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] != 12:
        raise ValueError(f"Expected q_des last dim 12, got {arr.shape}")

    nonfinite_mask = ~np.isfinite(arr)
    nonfinite_count = int(nonfinite_mask.sum())

    finite_arr = np.where(nonfinite_mask, 0.0, arr)
    safe_lo_breach = np.maximum(0.0, limits.safe_lower[None, :] - finite_arr)
    safe_hi_breach = np.maximum(0.0, finite_arr - limits.safe_upper[None, :])
    safe_breach = np.maximum(safe_lo_breach, safe_hi_breach)

    hard_lo_breach = np.maximum(0.0, limits.urdf_lower[None, :] - finite_arr)
    hard_hi_breach = np.maximum(0.0, finite_arr - limits.urdf_upper[None, :])
    hard_breach = np.maximum(hard_lo_breach, hard_hi_breach)

    safe_viol_mask = (safe_breach > 0.0) | nonfinite_mask
    hard_viol_mask = (hard_breach > 0.0) | nonfinite_mask

    safe_violation_count = int(safe_viol_mask.sum())
    safe_violation_frames = int(safe_viol_mask.any(axis=1).sum())
    hard_violation_count = int(hard_viol_mask.sum())
    hard_violation_frames = int(hard_viol_mask.any(axis=1).sum())

    per_joint_safe = {
        limits.names[j]: int(safe_viol_mask[:, j].sum())
        for j in range(12)
        if safe_viol_mask[:, j].any()
    }

    worst_joint: str | None = None
    worst_frame: int | None = None
    worst_q_des: float | None = None
    worst_safe_limit: float | None = None
    worst_urdf_limit: float | None = None
    max_safe_breach = float(safe_breach.max()) if arr.size else 0.0
    max_hard_breach = float(hard_breach.max()) if arr.size else 0.0

    if nonfinite_count > 0:
        fi, ji = np.argwhere(nonfinite_mask)[0]
        worst_frame = int(fi)
        worst_joint = limits.names[int(ji)]
        worst_q_des = None
    elif safe_violation_count > 0:
        fi, ji = np.unravel_index(int(safe_breach.argmax()), safe_breach.shape)
        worst_frame = int(fi)
        worst_joint = limits.names[int(ji)]
        worst_q_des = float(arr[fi, ji])
        if safe_hi_breach[fi, ji] >= safe_lo_breach[fi, ji]:
            worst_safe_limit = float(limits.safe_upper[ji])
            worst_urdf_limit = float(limits.urdf_upper[ji])
        else:
            worst_safe_limit = float(limits.safe_lower[ji])
            worst_urdf_limit = float(limits.urdf_lower[ji])

    return {
        "n_frames": int(arr.shape[0]),
        "margin_rad": float(limits.margin),
        "safe_violation_count": safe_violation_count,
        "safe_violation_frames": safe_violation_frames,
        "hard_violation_count": hard_violation_count,
        "hard_violation_frames": hard_violation_frames,
        "nonfinite_count": nonfinite_count,
        "max_safe_breach_rad": max_safe_breach,
        "max_hard_breach_rad": max_hard_breach,
        "worst_joint": worst_joint,
        "worst_frame": worst_frame,
        "worst_q_des_rad": worst_q_des,
        "worst_safe_limit_rad": worst_safe_limit,
        "worst_urdf_limit_rad": worst_urdf_limit,
        "per_joint_safe_violations": per_joint_safe,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return out_path
