#!/usr/bin/env python3
"""Scan a unitree_cpp_deploy_go2 MuJoCo simulation log (run_data_*.csv + metadata + events).

Usage:
    python3 skills/close-loop-analysis-mujoco/scripts/scan_sim_log.py \
        --log /path/to/run_data_YYYY-MM-DD_HH-MM-SS \
        [--scene stairs.xml] [--window 0:20:approach] [--step 1.0] [--json-out scan.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_THIS_REPO_ROOT = Path(__file__).resolve().parents[3]
DEPLOY_REPO_ROOT = (
    _THIS_REPO_ROOT
    if (_THIS_REPO_ROOT / "deploy").is_dir()
    else _THIS_REPO_ROOT.parent / "unitree_cpp_deploy_go2"
)
_ENV_MUJOCO_ROOT = os.environ.get("UNITREE_MUJOCO_GO2_ROOT", "").strip()
MUJOCO_REPO_ROOT = (
    Path(_ENV_MUJOCO_ROOT).expanduser().resolve()
    if _ENV_MUJOCO_ROOT
    else (
        _THIS_REPO_ROOT
        if (_THIS_REPO_ROOT / "unitree_robots" / "go2").is_dir()
        else _THIS_REPO_ROOT.parent / "unitree_mujoco_go2"
    )
)
UNITREE_GO2_ROBOTS_DIR = MUJOCO_REPO_ROOT / "unitree_robots" / "go2"
SIMULATE_CONFIG_YAML = MUJOCO_REPO_ROOT / "simulate" / "config.yaml"

GO2_JOINTS_HW: tuple[str, ...] = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)
GO2_FEET: tuple[str, ...] = ("FR", "FL", "RR", "RL")
DEFAULT_JOINT_IDS_MAP: list[int] = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]


def _safe_float(tok: str) -> float:
    if not tok:
        return math.nan
    try:
        return float(tok)
    except ValueError:
        return math.nan


def resolve_log_paths(log_arg: Path) -> dict[str, Any]:
    """Resolve CSV, metadata.json, and events.jsonl from a CSV path or run_data_* directory."""
    p = log_arg.expanduser().resolve()
    if p.is_dir():
        candidates = sorted(
            c for c in p.glob("run_data_*.csv") if not c.name.endswith(".sliced.csv")
        )
        if not candidates:
            candidates = sorted(c for c in p.glob("*.csv") if not c.name.endswith(".sliced.csv"))
        if not candidates:
            raise FileNotFoundError(f"No run_data_*.csv found in directory: {p}")
        csv_path = candidates[0]
        run_dir = p
    elif p.is_file():
        csv_path = p
        run_dir = p.parent
    else:
        raise FileNotFoundError(f"Log path does not exist: {p}")

    stem = csv_path.stem
    if stem.endswith(".sliced"):
        stem = stem[: -len(".sliced")]
    meta_path = csv_path.with_name(f"{stem}.metadata.json")
    if not meta_path.is_file():
        metas = sorted(run_dir.glob("*.metadata.json"))
        meta_path = metas[0] if metas else None  # type: ignore[assignment]

    events_path: Path | None = csv_path.with_name(f"{stem}.events.jsonl")
    if not events_path.is_file():
        ev_cands = sorted(run_dir.glob("*.events.jsonl"))
        events_path = ev_cands[0] if ev_cands else None

    return {
        "run_dir": run_dir,
        "csv_path": csv_path,
        "metadata_path": meta_path if (meta_path and meta_path.is_file()) else None,
        "events_path": events_path if (events_path and events_path.is_file()) else None,
        "stem": stem,
    }


def load_metadata(meta_path: Path | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return (metadata_dict, deploy_cfg_dict, fsm_cfg_dict)."""
    if meta_path is None or not meta_path.is_file():
        return {}, {}, {}
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    deploy_cfg: dict[str, Any] = {}
    fsm_cfg: dict[str, Any] = {}
    if isinstance(metadata.get("deploy_config_yaml"), str):
        parsed = yaml.safe_load(metadata["deploy_config_yaml"])
        if isinstance(parsed, dict):
            deploy_cfg = parsed
    if isinstance(metadata.get("fsm_config_yaml"), str):
        parsed = yaml.safe_load(metadata["fsm_config_yaml"])
        if isinstance(parsed, dict):
            fsm_cfg = parsed
    return metadata, deploy_cfg, fsm_cfg


def load_events(events_path: Path | None) -> list[dict[str, Any]]:
    if events_path is None or not events_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return out


def load_simulate_config(sim_cfg_path: Path = SIMULATE_CONFIG_YAML) -> dict[str, Any]:
    if not sim_cfg_path.is_file():
        return {}
    try:
        data = yaml.safe_load(sim_cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _read_protobuf_varint(buf: bytes, pos: int) -> tuple[int, int] | None:
    shift = 0
    val = 0
    n = len(buf)
    while pos < n and shift < 64:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
    return None


def _valid_expert_names(names: Any, expected_dim: int | None = None) -> list[str] | None:
    if not isinstance(names, list) or len(names) < 2:
        return None
    out: list[str] = []
    for item in names:
        if not isinstance(item, str) or not item or len(item) > 128:
            return None
        if any(ch in item for ch in ("\r", "\n", "\t")):
            return None
        out.append(item)
    if expected_dim is not None and expected_dim > 0 and len(out) != expected_dim:
        return None
    return out


def extract_onnx_expert_order(
    onnx_path: Path, expected_dim: int | None = None
) -> list[str] | None:
    """Pure-stdlib scan of ONNX protobuf metadata_props for key='expert_order' JSON array."""
    if not onnx_path.is_file():
        return None
    data = onnx_path.read_bytes()

    # Exact protobuf StringStringEntryProto layout:
    # field 1 (key): 0x0a 0x0c "expert_order" followed by field 2 (value): 0x12 <varint len> <utf8>
    needle = b"\x0a\x0cexpert_order\x12"
    pos = 0
    while True:
        idx = data.find(needle, pos)
        if idx == -1:
            break
        vstart = idx + len(needle)
        vr = _read_protobuf_varint(data, vstart)
        if vr is not None:
            vlen, dstart = vr
            if 2 <= vlen <= 4096 and dstart + vlen <= len(data):
                raw = data[dstart : dstart + vlen]
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                    valid = _valid_expert_names(parsed, expected_dim=expected_dim)
                    if valid is not None:
                        return valid
                except Exception:
                    pass
        pos = idx + len(needle)

    # Fallback: scan near any occurrence of b"expert_order" for a JSON string array.
    pos = 0
    while True:
        idx = data.find(b"expert_order", pos)
        if idx == -1:
            break
        window = data[idx : min(len(data), idx + 512)]
        m = re.search(rb'\[\s*"[^"\]]+"(?:\s*,\s*"[^"\]]+")+\s*\]', window)
        if m:
            try:
                parsed = json.loads(m.group(0).decode("utf-8"))
                valid = _valid_expert_names(parsed, expected_dim=expected_dim)
                if valid is not None:
                    return valid
            except Exception:
                pass
        pos = idx + 12
    return None


def resolve_expert_names(
    policy_dir: Path | None, num_weights: int | None = None
) -> tuple[list[str], str]:
    """Resolve expert names: ONNX metadata -> router.yaml -> fallback expert_0..K-1."""
    if policy_dir is not None:
        onnx_path = policy_dir / "exported" / "policy.onnx"
        names = extract_onnx_expert_order(onnx_path, expected_dim=num_weights)
        if names is not None:
            return names, "onnx_metadata"

        router_yaml = policy_dir / "exported" / "router.yaml"
        if router_yaml.is_file():
            try:
                cfg = yaml.safe_load(router_yaml.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    valid = _valid_expert_names(cfg.get("expert_order"), expected_dim=num_weights)
                    if valid is not None:
                        return valid, "router_yaml"
            except Exception:
                pass

    if num_weights is not None and num_weights > 0:
        return [f"expert_{i}" for i in range(num_weights)], "fallback_indices"
    return [], "none"


def _resolve_scene_candidate(raw: str | Path, go2_dir: Path) -> Path | None:
    s = str(raw).strip()
    if not s:
        return None
    p = Path(s).expanduser()
    if p.is_file():
        return p.resolve()
    if not p.is_absolute():
        cand = (go2_dir / p).resolve()
        if cand.is_file():
            return cand
        if not s.endswith(".xml"):
            cand2 = (go2_dir / f"{s}.xml").resolve()
            if cand2.is_file():
                return cand2
    return None


def resolve_scene_xml(
    explicit_scene: str | Path | None,
    metadata: dict[str, Any],
    mujoco_repo_root: Path = MUJOCO_REPO_ROOT,
) -> tuple[Path | None, str]:
    """Resolve scene XML in priority order: explicit -> metadata.sim_context -> simulate/config.yaml."""
    go2_dir = mujoco_repo_root / "unitree_robots" / "go2"

    if explicit_scene is not None and str(explicit_scene).strip():
        resolved = _resolve_scene_candidate(explicit_scene, go2_dir)
        if resolved is None:
            raise FileNotFoundError(
                f"Explicit scene XML not found: {explicit_scene} (also checked under {go2_dir})"
            )
        return resolved, "explicit_override"

    sim_ctx = metadata.get("sim_context")
    if isinstance(sim_ctx, dict):
        for key in ("scene_path", "scene_name"):
            val = sim_ctx.get(key)
            if isinstance(val, str) and val.strip():
                resolved = _resolve_scene_candidate(val, go2_dir)
                if resolved is not None:
                    return resolved, f"metadata_sim_context.{key}"

    sim_cfg = load_simulate_config(mujoco_repo_root / "simulate" / "config.yaml")
    robot_scene = sim_cfg.get("robot_scene")
    if isinstance(robot_scene, str) and robot_scene.strip():
        resolved = _resolve_scene_candidate(robot_scene, go2_dir)
        if resolved is not None:
            return resolved, "simulate_config_yaml"

    return None, "unresolved"


def load_sim_log_csv(csv_path: Path) -> dict[str, Any]:
    """Load run_data_*.csv into lossless float64 matrix + column index + wall_time list."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV file is empty: {csv_path}") from exc

        ncols = len(header)
        wall_idx = header.index("wall_time") if "wall_time" in header else -1
        num_indices = [i for i in range(ncols) if i != wall_idx]
        num_col_map = {header[orig_i]: pos for pos, orig_i in enumerate(num_indices)}

        wall_times: list[str] = []
        rows_num: list[list[float]] = []

        for row in reader:
            if not row or len(row) < ncols:
                continue
            if wall_idx >= 0:
                wall_times.append(row[wall_idx])
            vals = [_safe_float(row[i]) for i in num_indices]
            rows_num.append(vals)

    mat = (
        np.asarray(rows_num, dtype=np.float64)
        if rows_num
        else np.empty((0, len(num_indices)), dtype=np.float64)
    )
    return {
        "header": header,
        "num_col_map": num_col_map,
        "mat": mat,
        "wall_time": wall_times,
        "n_rows": int(mat.shape[0]),
    }


def get_col(csv_data: dict[str, Any], name: str, default: float = math.nan) -> np.ndarray:
    col_map: dict[str, int] = csv_data["num_col_map"]
    mat: np.ndarray = csv_data["mat"]
    if name in col_map:
        return mat[:, col_map[name]].copy()
    return np.full(csv_data["n_rows"], default, dtype=np.float64)


def get_prefix_cols(
    csv_data: dict[str, Any], prefix: str, expected_len: int | None = None
) -> tuple[np.ndarray, bool]:
    """Fetch indexed columns `<prefix>_0`, `<prefix>_1`, ... in numeric suffix order."""
    col_map: dict[str, int] = csv_data["num_col_map"]
    mat: np.ndarray = csv_data["mat"]
    n = csv_data["n_rows"]
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    found: list[tuple[int, int]] = []
    for name, idx in col_map.items():
        m = pat.match(name)
        if m:
            found.append((int(m.group(1)), idx))
    found.sort(key=lambda x: x[0])

    if not found:
        width = expected_len if expected_len is not None else 0
        return np.full((n, width), math.nan, dtype=np.float64), False

    if expected_len is not None:
        out = np.full((n, expected_len), math.nan, dtype=np.float64)
        for k, cidx in found:
            if 0 <= k < expected_len:
                out[:, k] = mat[:, cidx]
        return out, True

    max_k = found[-1][0] + 1
    out = np.full((n, max_k), math.nan, dtype=np.float64)
    for k, cidx in found:
        out[:, k] = mat[:, cidx]
    return out, True


def _obs_term_cfg_from_deploy(
    deploy_cfg: dict[str, Any], group_name: str, term_name: str
) -> dict[str, Any]:
    obs = deploy_cfg.get("observations")
    if not isinstance(obs, dict):
        return {}
    if group_name == "obs":
        val = obs.get(term_name)
        if isinstance(val, dict):
            return val
    grp = obs.get(group_name)
    if isinstance(grp, dict) and isinstance(grp.get(term_name), dict):
        return grp[term_name]
    val = obs.get(term_name)
    return val if isinstance(val, dict) else {}


def decode_cmd_vel_from_obs(
    csv_data: dict[str, Any], metadata: dict[str, Any], deploy_cfg: dict[str, Any]
) -> tuple[np.ndarray, str]:
    """Decode actual unscaled policy velocity command [vx, vy, wz] from obs_history / obs_terms."""
    n = csv_data["n_rows"]
    nan_cmd = np.full((n, 3), math.nan, dtype=np.float64)

    obs_terms = metadata.get("observation_terms")
    if not isinstance(obs_terms, list):
        obs_terms = []
    use_gym_history = bool(
        metadata.get(
            "observations_use_gym_history",
            (deploy_cfg.get("observations") or {}).get("use_gym_history", False)
            if isinstance(deploy_cfg.get("observations"), dict)
            else False,
        )
    )

    # Locate which group holds velocity_commands.
    target_group = "history"
    target_term = "velocity_commands"
    for entry in obs_terms:
        if isinstance(entry, dict) and entry.get("term") == target_term:
            target_group = str(entry.get("group", "history"))
            break

    term_cfg = _obs_term_cfg_from_deploy(deploy_cfg, target_group, target_term)
    raw_scale = term_cfg.get("scale", [1.0, 1.0, 1.0])
    if isinstance(raw_scale, (int, float)):
        scale = np.array([float(raw_scale)] * 3, dtype=np.float64)
    elif isinstance(raw_scale, list) and len(raw_scale) >= 3:
        scale = np.array([float(raw_scale[0]), float(raw_scale[1]), float(raw_scale[2])], dtype=np.float64)
    else:
        scale = np.ones(3, dtype=np.float64)
    scale = np.where(np.abs(scale) > 1e-12, scale, 1.0)

    # Strategy 1: direct obs_terms column (`obs_history_velocity_commands_*` or `obs_velocity_commands_*`)
    term_prefix = (
        f"obs_{target_term}" if target_group == "obs" else f"obs_{target_group}_{target_term}"
    )
    direct_arr, has_direct = get_prefix_cols(csv_data, term_prefix)
    if has_direct and direct_arr.shape[1] >= 3:
        # ObservationTermCfg::get() concatenates oldest-first, so newest step is last 3 cols.
        return direct_arr[:, -3:] / scale[None, :], f"obs_term:{term_prefix}"

    # Strategy 2: group observation vector (`obs_history_*` or `obs_*`)
    group_prefix = "obs" if target_group == "obs" else f"obs_{target_group}"
    group_arr, has_group = get_prefix_cols(csv_data, group_prefix)
    if has_group and group_arr.shape[1] >= 3 and obs_terms:
        group_terms = [
            t for t in obs_terms if isinstance(t, dict) and str(t.get("group", "")) == target_group
        ]
        if group_terms:
            # Resolve per-term (name, flattened_size, history_length, dim)
            parsed_terms: list[tuple[str, int, int, int]] = []
            for t in group_terms:
                tname = str(t.get("term", ""))
                fsize = int(t.get("flattened_size", 0))
                tcfg = _obs_term_cfg_from_deploy(deploy_cfg, target_group, tname)
                hlen = max(1, int(tcfg.get("history_length", 1)))
                if fsize > 0 and fsize % hlen == 0:
                    tdim = fsize // hlen
                else:
                    tdim = fsize
                    hlen = 1
                parsed_terms.append((tname, fsize, hlen, tdim))

            total_expected = sum(x[1] for x in parsed_terms)
            if total_expected <= group_arr.shape[1]:
                if not use_gym_history:
                    offset = 0
                    for tname, fsize, hlen, tdim in parsed_terms:
                        if tname == target_term and tdim >= 3:
                            start = offset + (hlen - 1) * tdim
                            end = start + 3
                            if end <= group_arr.shape[1]:
                                return (
                                    group_arr[:, start:end] / scale[None, :],
                                    f"obs_group:{group_prefix}[{start}:{end}]",
                                )
                        offset += fsize
                else:
                    # Gym history interleaves all terms per timestep h=0..H-1 (oldest first).
                    hlen = parsed_terms[0][2]
                    frame_dim = sum(x[3] for x in parsed_terms)
                    in_frame_offset = 0
                    for tname, _fsize, _th, tdim in parsed_terms:
                        if tname == target_term and tdim >= 3:
                            start = (hlen - 1) * frame_dim + in_frame_offset
                            end = start + 3
                            if end <= group_arr.shape[1]:
                                return (
                                    group_arr[:, start:end] / scale[None, :],
                                    f"obs_group_gym:{group_prefix}[{start}:{end}]",
                                )
                        in_frame_offset += tdim

    # Strategy 3: fixed command columns when active
    cmd_fixed, has_fixed = get_prefix_cols(csv_data, "cmd_fixed", expected_len=3)
    if has_fixed:
        active = get_col(csv_data, "cmd_fixed_active", default=0.0) > 0.5
        out = nan_cmd.copy()
        out[active] = cmd_fixed[active]
        return out, "cmd_fixed_only"

    return nan_cmd, "unavailable"


def quat_wxyz_to_rpy(quat_wxyz: np.ndarray) -> np.ndarray:
    """Vectorized quaternion (w, x, y, z) -> (roll, pitch, yaw) in radians."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    nrm = np.linalg.norm(q, axis=-1, keepdims=True)
    valid = np.isfinite(nrm[..., 0]) & (nrm[..., 0] > 1e-6)
    qn = np.where(valid[..., None], q / np.where(valid[..., None], nrm, 1.0), np.nan)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], axis=-1)


def compute_tilt_deg(quat_wxyz: np.ndarray, body_rpy: np.ndarray) -> np.ndarray:
    """Angle in degrees between body +Z and world +Z (0=upright, 180=inverted)."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    nrm = np.linalg.norm(q, axis=-1)
    valid_q = np.isfinite(nrm) & (nrm > 1e-6)
    tilt = np.full(q.shape[0], math.nan, dtype=np.float64)
    if np.any(valid_q):
        qn = q[valid_q] / nrm[valid_q, None]
        # R[2, 2] = 1 - 2*(x^2 + y^2) = w^2 - x^2 - y^2 + z^2
        r22 = np.clip(1.0 - 2.0 * (qn[:, 1] ** 2 + qn[:, 2] ** 2), -1.0, 1.0)
        tilt[valid_q] = np.degrees(np.arccos(r22))
    missing = ~valid_q
    if np.any(missing):
        r = body_rpy[missing, 0]
        p = body_rpy[missing, 1]
        ok = np.isfinite(r) & np.isfinite(p)
        cos_t = np.clip(np.cos(r) * np.cos(p), -1.0, 1.0)
        sub = np.full(int(np.sum(missing)), math.nan, dtype=np.float64)
        sub[ok] = np.degrees(np.arccos(cos_t[ok]))
        tilt[missing] = sub
    return tilt


def resolve_heightmap_geometry(
    obs_hm_ncols: int,
    metadata: dict[str, Any],
    deploy_cfg: dict[str, Any],
    sim_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Resolve [2, W, 11] heightmap width, origin_xy, resolution, and forward_offset_m."""
    sim_ctx = metadata.get("sim_context") if isinstance(metadata.get("sim_context"), dict) else {}
    hm_deploy = deploy_cfg.get("height_map") if isinstance(deploy_cfg.get("height_map"), dict) else {}

    width = 17
    if obs_hm_ncols in (2 * 17 * 11, 2 * 9 * 11):
        width = obs_hm_ncols // 22
    else:
        img_shape = hm_deploy.get("image_shape")
        if isinstance(img_shape, list) and len(img_shape) == 3 and int(img_shape[1]) in (9, 17):
            width = int(img_shape[1])
        elif isinstance(sim_ctx.get("forward_elevation"), bool):
            width = 9 if sim_ctx["forward_elevation"] else 17
        elif isinstance(sim_cfg.get("forward_elevation"), bool):
            width = 9 if sim_cfg["forward_elevation"] else 17

    base_x = 0.0 if width == 9 else -0.8
    if "elevation_forward_offset" in sim_ctx or "shift_elevation_forward" in sim_ctx:
        shift = bool(sim_ctx.get("shift_elevation_forward", True))
        fwd_off = float(sim_ctx.get("elevation_forward_offset", 0.3)) if shift else 0.0
        off_source = "metadata_sim_context"
    elif "forward_offset" in hm_deploy and hm_deploy["forward_offset"] is not None:
        fwd_off = float(hm_deploy["forward_offset"])
        off_source = "deploy_yaml"
    else:
        shift = bool(sim_cfg.get("shift_elevation_forward", True))
        fwd_off = float(sim_cfg.get("elevation_forward_offset", 0.3)) if shift else 0.0
        off_source = "simulate_config_yaml"

    origin_x = round(base_x + fwd_off, 6)
    origin_y = -0.5
    return {
        "width": width,
        "height": 11,
        "resolution": 0.1,
        "forward_offset_m": round(fwd_off, 6),
        "origin_xy": [origin_x, origin_y],
        "offset_source": off_source,
    }


def _finite_stats(arr: np.ndarray) -> dict[str, float | None]:
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return {"min": None, "max": None, "mean": None, "p50": None, "p95": None}
    return {
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
        "p50": round(float(np.percentile(vals, 50)), 4),
        "p95": round(float(np.percentile(vals, 95)), 4),
    }


def _fmt_opt(v: float | None, fmt: str = ".3f", na: str = "nan") -> str:
    if v is None or not math.isfinite(v):
        return na
    return format(v, fmt)


def parse_window_arg(raw: str) -> tuple[float, float, str]:
    parts = raw.split(":")
    if len(parts) < 2 or len(parts) > 3:
        raise argparse.ArgumentTypeError(f"Invalid --window {raw!r}; expected start:end[:label]")
    t0 = float(parts[0])
    t1 = float(parts[1])
    if t1 <= t0:
        raise argparse.ArgumentTypeError(f"Window end must exceed start: {raw!r}")
    label = parts[2] if len(parts) == 3 and parts[2] else f"win_{t0:.0f}_{t1:.0f}"
    return t0, t1, label


def summarize_slice_stats(
    mask: np.ndarray,
    t_run: np.ndarray,
    base_pos: np.ndarray,
    sport_valid: np.ndarray,
    body_rpy: np.ndarray,
    tilt_deg: np.ndarray,
    ang_vel: np.ndarray,
    dq: np.ndarray,
    tau: np.ndarray,
    cmd_vel: np.ndarray,
    cmd_boost: np.ndarray,
    foot_force: np.ndarray,
    hm_valid_cell_ratio: np.ndarray,
    weights: np.ndarray,
    expert_names: list[str],
    inf_seq: np.ndarray,
) -> dict[str, Any]:
    n = int(np.sum(mask))
    if n == 0:
        return {"n_rows": 0}

    t_s = t_run[mask]
    bp = base_pos[mask]
    sv = sport_valid[mask]
    rpy = body_rpy[mask]
    tl = tilt_deg[mask]
    av = ang_vel[mask]
    dq_m = dq[mask]
    tau_m = tau[mask]
    cmd = cmd_vel[mask]
    bst = cmd_boost[mask]
    ff = foot_force[mask]
    hm_r = hm_valid_cell_ratio[mask]
    w_m = weights[mask]
    seq_m = inf_seq[mask]

    # World pose valid check
    bp_finite = np.all(np.isfinite(bp), axis=1)
    pose_ok = (sv > 0.5) & bp_finite
    sport_valid_ratio = float(np.mean(pose_ok))
    world_travel: dict[str, float | None] = {
        "dx_m": None,
        "dy_m": None,
        "path_xy_m": None,
        "z_min_m": None,
        "z_max_m": None,
        "x_range_m": None,
        "y_range_m": None,
    }
    if np.any(pose_ok):
        p_ok = bp[pose_ok]
        dx = float(p_ok[-1, 0] - p_ok[0, 0])
        dy = float(p_ok[-1, 1] - p_ok[0, 1])
        path_xy = (
            float(np.sum(np.hypot(np.diff(p_ok[:, 0]), np.diff(p_ok[:, 1]))))
            if p_ok.shape[0] >= 2
            else 0.0
        )
        world_travel = {
            "dx_m": round(dx, 4),
            "dy_m": round(dy, 4),
            "path_xy_m": round(path_xy, 4),
            "z_min_m": round(float(np.min(p_ok[:, 2])), 4),
            "z_max_m": round(float(np.max(p_ok[:, 2])), 4),
            "x_min_m": round(float(np.min(p_ok[:, 0])), 4),
            "x_max_m": round(float(np.max(p_ok[:, 0])), 4),
            "y_min_m": round(float(np.min(p_ok[:, 1])), 4),
            "y_max_m": round(float(np.max(p_ok[:, 1])), 4),
        }

    # Foot force summary
    ff_finite = np.isfinite(ff)
    ff_max = float(np.nanmax(ff)) if np.any(ff_finite) else math.nan
    ff_active = bool(math.isfinite(ff_max) and ff_max > 1.0)
    ff_per_foot: dict[str, dict[str, float | None]] = {}
    for fi, tag in enumerate(GO2_FEET):
        col = ff[:, fi]
        ok = np.isfinite(col)
        ff_per_foot[tag] = {
            "max": round(float(np.max(col[ok])), 2) if np.any(ok) else None,
            "gt10_ratio": round(float(np.mean(col[ok] > 10.0)), 4) if np.any(ok) else None,
        }

    # Expert occupancy
    expert_occ: dict[str, dict[str, float]] = {}
    switches = 0
    if w_m.shape[1] > 0:
        valid_w = np.all(np.isfinite(w_m), axis=1)
        if np.any(valid_w):
            wv = w_m[valid_w]
            sel = np.argmax(wv, axis=1)
            switches = int(np.sum(sel[1:] != sel[:-1])) if sel.size >= 2 else 0
            for k in range(wv.shape[1]):
                ename = expert_names[k] if k < len(expert_names) else f"expert_{k}"
                expert_occ[ename] = {
                    "selected_ratio": round(float(np.mean(sel == k)), 4),
                    "mean_weight": round(float(np.mean(wv[:, k])), 4),
                    "max_weight": round(float(np.max(wv[:, k])), 4),
                }

    # Peaks
    roll_deg_abs = np.abs(np.degrees(rpy[:, 0]))
    pitch_deg_abs = np.abs(np.degrees(rpy[:, 1]))
    av_norm = np.linalg.norm(av, axis=1)
    peak_roll_deg = float(np.nanmax(roll_deg_abs)) if np.any(np.isfinite(roll_deg_abs)) else math.nan
    peak_pitch_deg = float(np.nanmax(pitch_deg_abs)) if np.any(np.isfinite(pitch_deg_abs)) else math.nan
    peak_tilt_deg = float(np.nanmax(tl)) if np.any(np.isfinite(tl)) else math.nan
    peak_ang_vel = float(np.nanmax(av_norm)) if np.any(np.isfinite(av_norm)) else math.nan
    peak_dq = float(np.nanmax(np.abs(dq_m))) if np.any(np.isfinite(dq_m)) else math.nan
    peak_tau = float(np.nanmax(np.abs(tau_m))) if np.any(np.isfinite(tau_m)) else math.nan

    # Unique inference_seq
    seq_ok = seq_m[np.isfinite(seq_m)].astype(np.int64)
    uniq_seq = int(np.unique(seq_ok).size) if seq_ok.size else 0

    hm_ok = hm_r[np.isfinite(hm_r)]
    hm_stats = {
        "mean_valid_cell_ratio": round(float(np.mean(hm_ok)), 4) if hm_ok.size else None,
        "min_valid_cell_ratio": round(float(np.min(hm_ok)), 4) if hm_ok.size else None,
        "frames_any_valid_ratio": round(float(np.mean(hm_ok > 0.0)), 4) if hm_ok.size else None,
    }

    cmd_stats = {}
    for ci, cname in enumerate(("vx", "vy", "wz")):
        cmd_stats[cname] = _finite_stats(cmd[:, ci])

    return {
        "n_rows": n,
        "t_run_range_s": [round(float(t_s[0]), 4), round(float(t_s[-1]), 4)],
        "duration_s": round(float(t_s[-1] - t_s[0]), 4),
        "unique_inference_seq": uniq_seq,
        "sportmodestate_valid_ratio": round(sport_valid_ratio, 4),
        "world_travel": world_travel,
        "foot_force_active": ff_active,
        "foot_force_max": None if not math.isfinite(ff_max) else round(ff_max, 2),
        "foot_force_per_foot": ff_per_foot,
        "obs_height_map": hm_stats,
        "peak_abs_roll_deg": None if not math.isfinite(peak_roll_deg) else round(peak_roll_deg, 2),
        "peak_abs_pitch_deg": None if not math.isfinite(peak_pitch_deg) else round(peak_pitch_deg, 2),
        "peak_tilt_deg": None if not math.isfinite(peak_tilt_deg) else round(peak_tilt_deg, 2),
        "peak_ang_vel_rad_s": None if not math.isfinite(peak_ang_vel) else round(peak_ang_vel, 3),
        "peak_abs_dq_rad_s": None if not math.isfinite(peak_dq) else round(peak_dq, 3),
        "peak_abs_tau_nm": None if not math.isfinite(peak_tau) else round(peak_tau, 3),
        "cmd_vel_policy": cmd_stats,
        "cmd_boost_ratio": round(float(np.nanmean(bst > 0.5)), 4) if np.any(np.isfinite(bst)) else 0.0,
        "expert_occupancy": expert_occ,
        "expert_switches": switches,
    }


def scan_sim_log(
    log_path: Path,
    explicit_scene: str | Path | None = None,
    windows: list[tuple[float, float, str]] | None = None,
    step_s: float = 1.0,
) -> dict[str, Any]:
    paths = resolve_log_paths(log_path)
    metadata, deploy_cfg, fsm_cfg = load_metadata(paths["metadata_path"])
    events = load_events(paths["events_path"])
    csv_data = load_sim_log_csv(paths["csv_path"])
    sim_cfg = load_simulate_config()

    n = csv_data["n_rows"]
    if n == 0:
        raise ValueError(f"Log CSV has 0 data rows: {paths['csv_path']}")

    t_run = get_col(csv_data, "time")
    onnx_ms = get_col(csv_data, "onnx_inference_ms")
    inf_seq = get_col(csv_data, "inference_seq")

    weights, has_weights = get_prefix_cols(csv_data, "weight")
    num_weights = weights.shape[1] if has_weights else 0

    policy_dir_str = metadata.get("policy_dir")
    policy_dir = Path(policy_dir_str).expanduser() if isinstance(policy_dir_str, str) and policy_dir_str else None
    if policy_dir is not None and not policy_dir.is_dir():
        # Try parent of logs/ directory if log was relocated
        cand = paths["run_dir"].parent.parent
        if (cand / "exported").is_dir():
            policy_dir = cand

    expert_names, expert_source = resolve_expert_names(policy_dir, num_weights=num_weights or None)
    scene_xml, scene_source = resolve_scene_xml(explicit_scene, metadata)

    cmd_vel, cmd_source = decode_cmd_vel_from_obs(csv_data, metadata, deploy_cfg)
    cmd_boost = get_col(csv_data, "cmd_boost", default=0.0)

    imu_quat, has_quat = get_prefix_cols(csv_data, "imu_quat", expected_len=4)
    imu_rpy, has_rpy = get_prefix_cols(csv_data, "imu_rpy", expected_len=3)
    if not has_rpy and has_quat:
        body_rpy = quat_wxyz_to_rpy(imu_quat)
    elif has_rpy and has_quat:
        body_rpy = np.where(np.isfinite(imu_rpy), imu_rpy, quat_wxyz_to_rpy(imu_quat))
    else:
        body_rpy = imu_rpy
    tilt_deg = compute_tilt_deg(imu_quat, body_rpy)

    ang_vel, _ = get_prefix_cols(csv_data, "ang_vel", expected_len=3)
    dq, _ = get_prefix_cols(csv_data, "dq", expected_len=12)
    tau, _ = get_prefix_cols(csv_data, "tau", expected_len=12)
    foot_force, _ = get_prefix_cols(csv_data, "foot_force", expected_len=4)

    base_pos, has_base_pos = get_prefix_cols(csv_data, "base_pos", expected_len=3)
    has_sport_col = "sportmodestate_valid" in csv_data["num_col_map"]
    if has_sport_col:
        sport_valid = get_col(csv_data, "sportmodestate_valid", default=0.0)
    elif has_base_pos:
        sport_valid = np.all(np.isfinite(base_pos), axis=1).astype(np.float64)
    else:
        sport_valid = np.zeros(n, dtype=np.float64)

    obs_hm, has_obs_hm = get_prefix_cols(csv_data, "obs_height_map")
    hm_geom = resolve_heightmap_geometry(obs_hm.shape[1] if has_obs_hm else 0, metadata, deploy_cfg, sim_cfg)
    hm_w = int(hm_geom["width"])
    hm_cells = hm_w * 11
    if has_obs_hm and obs_hm.shape[1] == 2 * hm_cells:
        missing_mask = obs_hm[:, hm_cells:]
        hm_valid_cell_ratio = np.mean(missing_mask < 0.5, axis=1)
    else:
        hm_valid_cell_ratio = np.full(n, math.nan, dtype=np.float64)

    dt_arr = np.diff(t_run)
    dt_pos = dt_arr[np.isfinite(dt_arr) & (dt_arr > 0)]
    nominal_hz = round(float(1.0 / np.median(dt_pos)), 2) if dt_pos.size else None

    full_mask = np.ones(n, dtype=bool)
    full_stats = summarize_slice_stats(
        full_mask,
        t_run,
        base_pos,
        sport_valid,
        body_rpy,
        tilt_deg,
        ang_vel,
        dq,
        tau,
        cmd_vel,
        cmd_boost,
        foot_force,
        hm_valid_cell_ratio,
        weights,
        expert_names,
        inf_seq,
    )

    sim_ctx = metadata.get("sim_context") if isinstance(metadata.get("sim_context"), dict) else None
    lowcmd_events = [e for e in events if e.get("kind") == "lowcmd"]
    temp_events = [e for e in events if e.get("kind") == "temperature"]

    # Print clean summary
    print(f"\n==================== {paths['csv_path'].name} ====================")
    print(f"  log_file:     {paths['csv_path']}")
    print(
        f"  duration:     {full_stats['duration_s']:.3f} s  "
        f"t_run=[{full_stats['t_run_range_s'][0]:.3f} .. {full_stats['t_run_range_s'][1]:.3f}] s  "
        f"rows={n}  hz≈{nominal_hz}  unique_inference_seq={full_stats['unique_inference_seq']}"
    )
    onnx_st = _finite_stats(onnx_ms)
    print(
        f"  onnx_ms:      p50={_fmt_opt(onnx_st['p50'], '.2f')}  "
        f"p95={_fmt_opt(onnx_st['p95'], '.2f')}  max={_fmt_opt(onnx_st['max'], '.2f')}"
    )
    print(f"  fsm_state:    {metadata.get('state', '(unknown)')}")
    print(f"  policy_dir:   {policy_dir_str or '(unknown)'}")
    print(f"  experts:      {expert_names}  (source={expert_source})")
    print(f"  scene_xml:    {scene_xml or '(unresolved)'}  (source={scene_source})")

    if sim_ctx is not None:
        cam = sim_ctx.get("camera_height_map") if isinstance(sim_ctx.get("camera_height_map"), dict) else {}
        print(
            f"  sim_context:  PRESENT  mujoco={sim_ctx.get('mujoco_version')}  "
            f"scene_name={sim_ctx.get('scene_name')}  "
            f"camera_hm_enabled={cam.get('enabled')}  "
            f"motor_torque_scale={sim_ctx.get('motor_torque_scale')}  "
            f"joint_torque_scales={sim_ctx.get('joint_torque_scales')}"
        )
    else:
        print("  sim_context:  ABSENT (older log without rt/go2/sim_context; using fallback scene resolution)")

    wt = full_stats["world_travel"]
    if has_sport_col or has_base_pos:
        print(
            f"  sportmode:    valid={full_stats['sportmodestate_valid_ratio']*100:.1f}%  "
            f"travel=(dx={_fmt_opt(wt.get('dx_m'), '+.2f')}, dy={_fmt_opt(wt.get('dy_m'), '+.2f')}, "
            f"path={_fmt_opt(wt.get('path_xy_m'), '.2f')}m)  "
            f"z=[{_fmt_opt(wt.get('z_min_m'), '.3f')} .. {_fmt_opt(wt.get('z_max_m'), '.3f')}]m"
        )
    else:
        print("  sportmode:    ABSENT (no base_pos/base_vel columns in CSV)")

    ff_bits = " ".join(
        f"{tag}:max={_fmt_opt(full_stats['foot_force_per_foot'][tag]['max'], '.1f')}"
        for tag in GO2_FEET
    )
    print(
        f"  foot_force:   active={full_stats['foot_force_active']}  "
        f"max={_fmt_opt(full_stats['foot_force_max'], '.1f')}  ({ff_bits})"
    )

    hm_s = full_stats["obs_height_map"]
    if has_obs_hm:
        print(
            f"  obs_hm:       shape=[2, {hm_w}, 11]  origin_xy={hm_geom['origin_xy']}  "
            f"fwd_offset={hm_geom['forward_offset_m']}m ({hm_geom['offset_source']})  "
            f"valid_cells_mean={_fmt_opt(None if hm_s['mean_valid_cell_ratio'] is None else hm_s['mean_valid_cell_ratio']*100, '.1f')}%  "
            f"frames_any_valid={_fmt_opt(None if hm_s['frames_any_valid_ratio'] is None else hm_s['frames_any_valid_ratio']*100, '.1f')}%"
        )
    else:
        print(f"  obs_hm:       ABSENT in CSV (expected shape=[2, {hm_w}, 11], origin_xy={hm_geom['origin_xy']})")

    c_vx = full_stats["cmd_vel_policy"]["vx"]
    c_vy = full_stats["cmd_vel_policy"]["vy"]
    c_wz = full_stats["cmd_vel_policy"]["wz"]
    print(
        f"  cmd_policy:   source={cmd_source}  boost={full_stats['cmd_boost_ratio']*100:.1f}%  "
        f"vx=[{_fmt_opt(c_vx['min'], '+.2f')}..{_fmt_opt(c_vx['max'], '+.2f')}]  "
        f"vy=[{_fmt_opt(c_vy['min'], '+.2f')}..{_fmt_opt(c_vy['max'], '+.2f')}]  "
        f"wz=[{_fmt_opt(c_wz['min'], '+.2f')}..{_fmt_opt(c_wz['max'], '+.2f')}]"
    )
    print(
        f"  peaks:        |roll|={_fmt_opt(full_stats['peak_abs_roll_deg'], '.1f')}deg  "
        f"|pitch|={_fmt_opt(full_stats['peak_abs_pitch_deg'], '.1f')}deg  "
        f"tilt={_fmt_opt(full_stats['peak_tilt_deg'], '.1f')}deg  "
        f"|gyro|={_fmt_opt(full_stats['peak_ang_vel_rad_s'], '.2f')}rad/s  "
        f"|dq|={_fmt_opt(full_stats['peak_abs_dq_rad_s'], '.2f')}rad/s  "
        f"|tau|={_fmt_opt(full_stats['peak_abs_tau_nm'], '.2f')}Nm"
    )
    if full_stats["expert_occupancy"]:
        occ_str = "  ".join(
            f"{k}:{v['selected_ratio']*100:.1f}%(mean={v['mean_weight']:.2f})"
            for k, v in full_stats["expert_occupancy"].items()
        )
        print(f"  expert_occ:   {occ_str}  switches={full_stats['expert_switches']}")
    print(f"  events_jsonl: lowcmd_changes={len(lowcmd_events)}  temperature_changes={len(temp_events)}")

    window_reports: list[dict[str, Any]] = []
    for t0, t1, label in windows or []:
        wmask = (t_run >= t0) & (t_run <= t1)
        wstats = summarize_slice_stats(
            wmask,
            t_run,
            base_pos,
            sport_valid,
            body_rpy,
            tilt_deg,
            ang_vel,
            dq,
            tau,
            cmd_vel,
            cmd_boost,
            foot_force,
            hm_valid_cell_ratio,
            weights,
            expert_names,
            inf_seq,
        )
        print(f"\n--- WINDOW [{label}] [{t0:.2f}s .. {t1:.2f}s] (rows={wstats['n_rows']}) ---")
        if wstats["n_rows"] == 0:
            print("  (no rows in window)")
            window_reports.append({"label": label, "start_s": t0, "end_s": t1, "summary": wstats, "bins": []})
            continue

        wwt = wstats["world_travel"]
        wocc = "  ".join(
            f"{k}:{v['selected_ratio']*100:.1f}%" for k, v in wstats["expert_occupancy"].items()
        )
        print(
            f"  summary:      dur={wstats['duration_s']:.2f}s  seq={wstats['unique_inference_seq']}  "
            f"sport_valid={wstats['sportmodestate_valid_ratio']*100:.0f}%  "
            f"dx={_fmt_opt(wwt.get('dx_m'), '+.2f')} dy={_fmt_opt(wwt.get('dy_m'), '+.2f')} "
            f"z=[{_fmt_opt(wwt.get('z_min_m'), '.2f')}..{_fmt_opt(wwt.get('z_max_m'), '.2f')}]"
        )
        print(
            f"                peaks: |r|={_fmt_opt(wstats['peak_abs_roll_deg'], '.1f')} "
            f"|p|={_fmt_opt(wstats['peak_abs_pitch_deg'], '.1f')} "
            f"tilt={_fmt_opt(wstats['peak_tilt_deg'], '.1f')}deg  "
            f"|dq|={_fmt_opt(wstats['peak_abs_dq_rad_s'], '.1f')}  "
            f"|tau|={_fmt_opt(wstats['peak_abs_tau_nm'], '.1f')}Nm  "
            f"experts=[{wocc}]"
        )

        bins: list[dict[str, Any]] = []
        if step_s > 0:
            cur = t0
            while cur < t1 - 1e-9:
                nxt = min(t1, cur + step_s)
                bmask = (t_run >= cur) & (t_run < nxt if nxt < t1 else t_run <= nxt)
                bn = int(np.sum(bmask))
                if bn == 0:
                    cur = nxt
                    continue
                b_bp = base_pos[bmask]
                b_sv = (sport_valid[bmask] > 0.5) & np.all(np.isfinite(b_bp), axis=1)
                bz = float(b_bp[b_sv][-1, 2]) if np.any(b_sv) else math.nan
                bx = float(b_bp[b_sv][-1, 0]) if np.any(b_sv) else math.nan
                b_rpy = np.degrees(body_rpy[bmask])
                r_pk = float(b_rpy[np.nanargmax(np.abs(b_rpy[:, 0])), 0]) if np.any(np.isfinite(b_rpy[:, 0])) else math.nan
                p_pk = float(b_rpy[np.nanargmax(np.abs(b_rpy[:, 1])), 1]) if np.any(np.isfinite(b_rpy[:, 1])) else math.nan
                b_cmd = cmd_vel[bmask]
                cvx = float(np.nanmean(b_cmd[:, 0])) if np.any(np.isfinite(b_cmd[:, 0])) else math.nan
                cvy = float(np.nanmean(b_cmd[:, 1])) if np.any(np.isfinite(b_cmd[:, 1])) else math.nan
                cwz = float(np.nanmean(b_cmd[:, 2])) if np.any(np.isfinite(b_cmd[:, 2])) else math.nan
                b_tau_pk = float(np.nanmax(np.abs(tau[bmask]))) if np.any(np.isfinite(tau[bmask])) else math.nan
                b_hm = float(np.nanmean(hm_valid_cell_ratio[bmask])) if np.any(np.isfinite(hm_valid_cell_ratio[bmask])) else math.nan
                sel_name = ""
                if weights.shape[1] > 0:
                    bw = weights[bmask]
                    okw = np.all(np.isfinite(bw), axis=1)
                    if np.any(okw):
                        mean_w = np.mean(bw[okw], axis=0)
                        si = int(np.argmax(mean_w))
                        sel_name = expert_names[si] if si < len(expert_names) else f"expert_{si}"
                print(
                    f"  [{cur:6.2f}..{nxt:6.2f}s] n={bn:3d} x={_fmt_opt(bx, '+6.2f', '   nan')} "
                    f"z={_fmt_opt(bz, '5.2f', '  nan')} | "
                    f"r={_fmt_opt(r_pk, '+5.1f', '  nan')} p={_fmt_opt(p_pk, '+5.1f', '  nan')} | "
                    f"cmd=({_fmt_opt(cvx, '+4.2f', ' nan')},{_fmt_opt(cvy, '+4.2f', ' nan')},{_fmt_opt(cwz, '+4.2f', ' nan')}) | "
                    f"sel={sel_name:8s} tau={_fmt_opt(b_tau_pk, '4.1f', ' nan')} "
                    f"hm={_fmt_opt(None if not math.isfinite(b_hm) else b_hm*100, '5.1f', '  nan')}%"
                )
                bins.append(
                    {
                        "t0_s": round(cur, 3),
                        "t1_s": round(nxt, 3),
                        "n_rows": bn,
                        "x_m": None if not math.isfinite(bx) else round(bx, 4),
                        "z_m": None if not math.isfinite(bz) else round(bz, 4),
                        "roll_peak_deg": None if not math.isfinite(r_pk) else round(r_pk, 2),
                        "pitch_peak_deg": None if not math.isfinite(p_pk) else round(p_pk, 2),
                        "cmd_mean": [
                            None if not math.isfinite(v) else round(v, 3) for v in (cvx, cvy, cwz)
                        ],
                        "selected_expert": sel_name,
                        "peak_abs_tau_nm": None if not math.isfinite(b_tau_pk) else round(b_tau_pk, 2),
                        "hm_valid_ratio": None if not math.isfinite(b_hm) else round(b_hm, 4),
                    }
                )
                cur = nxt

        window_reports.append(
            {"label": label, "start_s": t0, "end_s": t1, "summary": wstats, "bins": bins}
        )

    return {
        "csv_path": str(paths["csv_path"]),
        "run_dir": str(paths["run_dir"]),
        "metadata_path": str(paths["metadata_path"]) if paths["metadata_path"] else None,
        "events_path": str(paths["events_path"]) if paths["events_path"] else None,
        "fsm_state": metadata.get("state"),
        "policy_dir": policy_dir_str,
        "expert_names": expert_names,
        "expert_names_source": expert_source,
        "scene_xml": str(scene_xml) if scene_xml else None,
        "scene_xml_source": scene_source,
        "sim_context": sim_ctx,
        "height_map_geometry": hm_geom,
        "cmd_vel_policy_source": cmd_source,
        "nominal_hz": nominal_hz,
        "onnx_inference_ms": onnx_st,
        "events_counts": {"lowcmd": len(lowcmd_events), "temperature": len(temp_events)},
        "summary": full_stats,
        "windows": window_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log",
        type=Path,
        required=True,
        help="Path to run_data_*.csv or its containing run_data_* directory.",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Optional MuJoCo scene XML override (path or filename under unitree_robots/go2/).",
    )
    parser.add_argument(
        "--window",
        type=parse_window_arg,
        action="append",
        default=[],
        help="Time window in seconds (t_run_s): start:end[:label] (repeatable).",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=1.0,
        help="Bin width in seconds for --window timeline table (0 to suppress bins; default: 1.0).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save structured JSON scan report.",
    )
    args = parser.parse_args()

    report = scan_sim_log(
        log_path=args.log,
        explicit_scene=args.scene,
        windows=args.window,
        step_s=args.step,
    )
    if args.json_out is not None:
        out_path = args.json_out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
