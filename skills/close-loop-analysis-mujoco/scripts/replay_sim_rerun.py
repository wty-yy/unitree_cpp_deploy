#!/usr/bin/env python3
"""Interactive Rerun replay viewer for Unitree Go2 MuJoCo simulation logs & bundles.

Modeled after robot_automation's recording Rerun interface (dark FLU 3D view with
smooth orbital robot-follow camera, gradient trajectory ribbons, and synchronized
velocity / SkillMoE / foot-clearance / joint time-series plots), extended with:
  - Full 3D MuJoCo scene geometry (boxes, cylinders, capsules, meshes, heightfields)
  - Exact 50 Hz articulated Go2 V25 visual model (+ toggleable collision envelopes)
  - 3D & 2D Policy Heightmap vs MuJoCo Ground-Truth Heightmap comparison
  - Per-foot contact/clearance markers, 4-foot 3D swing arcs, and exact 3D non-foot
    collision impact highlights with a factual timestamp index.

Usage examples:
  # Replay newest run_data_* log automatically
  python3 skills/close-loop-analysis-mujoco/scripts/replay_sim_rerun.py --latest

  # Replay a specific raw State_RLBase log (directory or CSV)
  python3 skills/close-loop-analysis-mujoco/scripts/replay_sim_rerun.py \\
      /path/to/run_data_2026-12-16_14-30-00

  # Replay a specific time window or explicit scene XML
  python3 skills/close-loop-analysis-mujoco/scripts/replay_sim_rerun.py \\
      /path/to/run_data_... --scene stairs.xml --slice-start 5 --slice-end 25

  # Replay an already-extracted closed-loop bundle clip directory
  python3 skills/close-loop-analysis-mujoco/scripts/replay_sim_rerun.py \\
      debug_data/<bundle>/<clip_id>

  # Export .rrd without opening GUI, or serve in browser via Rerun web viewer
  python3 skills/close-loop-analysis-mujoco/scripts/replay_sim_rerun.py --latest --no-open --rrd /tmp/run.rrd
  python3 skills/close-loop-analysis-mujoco/scripts/replay_sim_rerun.py --latest --web --web-port 9092
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Auto-reexec with an interpreter that has `rerun-sdk` installed (e.g.
# robot_automation/.env/bin/python) when invoked from bare /usr/bin/python3.
# ---------------------------------------------------------------------------
SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
REPO_ROOT = SCRIPT_PATH.parents[3]


def _ensure_rerun_python() -> None:
    try:
        import rerun  # noqa: F401
        return
    except ImportError:
        pass

    if os.environ.get("_GO2_RERUN_REEXEC") == "1":
        sys.stderr.write(
            "[replay_sim_rerun] ERROR: `rerun` (rerun-sdk) is not installed in "
            f"{sys.executable}.\n"
            "Set RERUN_PYTHON=/path/to/python-with-rerun or install rerun-sdk.\n"
        )
        sys.exit(1)

    candidates: list[Path] = []
    env_py = os.environ.get("RERUN_PYTHON", "").strip()
    if env_py:
        candidates.append(Path(env_py).expanduser())
    ra_root = REPO_ROOT.parent / "robot_automation"
    candidates.extend(
        [
            ra_root / ".env" / "bin" / "python",
            ra_root / ".venv" / "bin" / "python",
        ]
    )
    rerun_cli = shutil.which("rerun")
    if rerun_cli:
        cli_bin = Path(rerun_cli).resolve().parent
        candidates.extend([cli_bin / "python", cli_bin / "python3"])

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            env = dict(os.environ)
            env["_GO2_RERUN_REEXEC"] = "1"
            os.execve(str(cand), [str(cand), str(SCRIPT_PATH), *sys.argv[1:]], env)

    sys.stderr.write(
        "[replay_sim_rerun] ERROR: Could not locate a Python interpreter with `rerun-sdk`.\n"
        "Checked RERUN_PYTHON and ../robot_automation/{.env,.venv}/bin/python.\n"
    )
    sys.exit(1)


_ensure_rerun_python()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from importlib.metadata import distribution  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import rerun as rr  # noqa: E402
import rerun.blueprint as rrb  # noqa: E402

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_sim_bundle import (  # noqa: E402
    DEPLOY_REPO_ROOT,
    OUTPUT_FRAME_DOUBLES,
    compute_q_des_from_action_raw,
    ensure_replay_probe_binary,
)
from scan_sim_log import (  # noqa: E402
    DEFAULT_JOINT_IDS_MAP,
    GO2_FEET,
    GO2_JOINTS_HW,
    MUJOCO_REPO_ROOT,
    compute_tilt_deg,
    decode_cmd_vel_from_obs,
    get_col,
    get_prefix_cols,
    load_metadata,
    load_sim_log_csv,
    load_simulate_config,
    quat_wxyz_to_rpy,
    resolve_expert_names,
    resolve_heightmap_geometry,
    resolve_log_paths,
    resolve_scene_xml,
)

# ---------------------------------------------------------------------------
# Color palettes aligned with robot_automation/recording/rerun_export.py
# ---------------------------------------------------------------------------
CANVAS_BG_RGB = [22, 26, 33]

VELOCITY_SERIES = (
    ("/motion/velocity/linear/vx_cmd", [229, 192, 123], "cmd vx (m/s)", 1.7),
    ("/motion/velocity/linear/vx_actual", [97, 175, 239], "actual vx (m/s)", 2.1),
    ("/motion/velocity/linear/vy_cmd", [198, 120, 221], "cmd vy (m/s)", 1.7),
    ("/motion/velocity/linear/vy_actual", [86, 182, 194], "actual vy (m/s)", 2.1),
    ("/motion/velocity/angular/wz_cmd", [224, 108, 117], "cmd wz (rad/s)", 1.7),
    ("/motion/velocity/angular/wz_actual", [152, 195, 121], "actual wz (rad/s)", 2.1),
)

EXPERT_SERIES_COLORS = (
    [97, 175, 239],   # sky blue
    [229, 192, 123],  # warm gold
    [152, 195, 121],  # sage green
    [198, 120, 221],  # lavender
    [86, 182, 194],   # cyan
    [224, 108, 117],  # coral
    [209, 154, 102],  # amber
    [180, 190, 254],  # periwinkle
)

FOOT_COLORS = {
    "FR": [245, 185, 85],   # warm amber
    "FL": [97, 175, 239],   # sky blue
    "RR": [198, 120, 221],  # lavender
    "RL": [86, 182, 194],   # teal
}

FOLLOW_ALPHA_XY = 0.20
FOLLOW_ALPHA_Z = 0.14
FOLLOW_SNAP_JUMP_M = 1.50
DEFAULT_LOGS_ROOT = DEPLOY_REPO_ROOT / "logs"
DEFAULT_RRD_DIR = DEPLOY_REPO_ROOT / "debug_data" / "rerun_cache"
PROBE_CPP_PATH = SCRIPT_DIR / "mujoco_replay_probe.cpp"


class _StageProgress:
    """Lightweight dependency-free progress bar (single-line TTY bar, clean non-TTY fallback)."""

    def __init__(self, label: str, total: int = 100, width: int = 24) -> None:
        self.label = label
        self.total = max(1, int(total))
        self.width = width
        self.t0 = time.perf_counter()
        self.is_tty = sys.stderr.isatty()
        self._last_draw = 0.0
        self._last_pct = -1
        self._closed = False
        if self.is_tty:
            self.update(0, force=True)
        else:
            print(f"{self.label} ...", file=sys.stderr, flush=True)

    def update(self, current: int, detail: str = "", *, force: bool = False) -> None:
        now = time.perf_counter()
        cur = max(0, min(self.total, int(current)))
        pct = int(round(100.0 * cur / self.total))
        if not force:
            if self.is_tty and (now - self._last_draw < 0.05 and pct == self._last_pct):
                return
            if not self.is_tty:
                return
        self._last_draw = now
        self._last_pct = pct
        filled = int(round(self.width * cur / self.total))
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = now - self.t0
        suffix = f" {detail}" if detail else ""
        if self.is_tty:
            sys.stderr.write(f"\r{self.label} [{bar}] {pct:3d}% ({cur}/{self.total}) {elapsed:.1f}s{suffix}\033[K")
            sys.stderr.flush()

    def finish(self, summary: str = "") -> None:
        if self._closed:
            return
        self._closed = True
        elapsed = time.perf_counter() - self.t0
        bar = "█" * self.width
        extra = f" · {summary}" if summary else ""
        if self.is_tty:
            sys.stderr.write(f"\r{self.label} [{bar}] 100% ({elapsed:.1f}s){extra}\033[K\n")
            sys.stderr.flush()
        else:
            print(f"{self.label} done ({elapsed:.1f}s){extra}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Math & visual utility helpers
# ---------------------------------------------------------------------------
def _wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float32)
    return np.ascontiguousarray(arr[..., [1, 2, 3, 0]], dtype=np.float32)


def _quat_wxyz_z_axis(q_wxyz: list[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = (float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n > 1e-12:
        w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)],
        dtype=np.float64,
    )


def _slug(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", name.strip().lower()).strip("_")
    return s or "item"


def _lerp_rgb(t: float, a: tuple[int, int, int], b: tuple[int, int, int], c: tuple[int, int, int]) -> list[int]:
    t = float(np.clip(t, 0.0, 1.0))
    va, vb, vc = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), np.asarray(c, dtype=np.float64)
    rgb = va + (vb - va) * (t * 2.0) if t < 0.5 else vb + (vc - vb) * ((t - 0.5) * 2.0)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8).tolist()


def _gradient_strips(
    points: np.ndarray,
    start_rgb: tuple[int, int, int],
    mid_rgb: tuple[int, int, int],
    end_rgb: tuple[int, int, int],
    chunk_points: int = 12,
    max_jump_m: float = 0.8,
) -> tuple[list[np.ndarray], list[list[int]]]:
    """Split a trajectory into jump-free overlapping strips with a chronological color gradient."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or len(pts) < 2:
        return [], []
    finite = np.all(np.isfinite(pts), axis=1)
    segments: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    for i in range(len(pts)):
        if not finite[i]:
            if len(cur) >= 2:
                segments.append(np.asarray(cur, dtype=np.float32))
            cur = []
            continue
        if cur and float(np.linalg.norm(pts[i] - cur[-1])) > max_jump_m:
            if len(cur) >= 2:
                segments.append(np.asarray(cur, dtype=np.float32))
            cur = [pts[i]]
        else:
            if not cur or float(np.linalg.norm(pts[i] - cur[-1])) >= 0.008 or i == len(pts) - 1:
                cur.append(pts[i])
    if len(cur) >= 2:
        segments.append(np.asarray(cur, dtype=np.float32))

    strips: list[np.ndarray] = []
    step = max(2, chunk_points - 1)
    for seg in segments:
        for start in range(0, len(seg) - 1, step):
            chunk = seg[start : start + chunk_points]
            if len(chunk) >= 2:
                strips.append(chunk)
    if not strips:
        return [], []
    denom = max(1, len(strips) - 1)
    colors = [_lerp_rgb(i / denom, start_rgb, mid_rgb, end_rgb) for i in range(len(strips))]
    return strips, colors


def _elevation_colors(z_vals: np.ndarray, z_min: float | None = None, z_max: float | None = None) -> np.ndarray:
    """Color 3D elevation samples cleanly using RA's height palette."""
    z = np.asarray(z_vals, dtype=np.float64)
    if len(z) == 0:
        return np.empty((0, 3), dtype=np.uint8)
    lo = float(np.min(z)) if z_min is None else float(z_min)
    hi = float(np.max(z)) if z_max is None else float(z_max)
    span = max(0.05, hi - lo)
    t = np.clip((z - lo) / span, 0.0, 1.0)
    r = 45.0 + 210.0 * t
    g = 75.0 + 155.0 * np.sin(t * math.pi)
    b = 175.0 - 130.0 * t
    return np.clip(np.column_stack((r, g, b)), 0, 255).astype(np.uint8)


def _refine_robot_rgba(rgba: list[float]) -> list[int]:
    """Keep CAD material contrast crisp on Rerun's dark canvas (lift pure black slightly)."""
    r, g, b, a = [float(np.clip(v, 0.0, 1.0)) for v in rgba]
    if r < 0.08 and g < 0.08 and b < 0.08:
        r, g, b = 0.12, 0.145, 0.185
    elif r > 0.94 and g > 0.94 and b > 0.94:
        r, g, b = 0.85, 0.88, 0.92
    return [int(round(r * 255)), int(round(g * 255)), int(round(b * 255)), int(round(a * 255))]


def _refine_terrain_rgba(rgba: list[float], is_terrain: bool) -> list[int]:
    r, g, b, a = [float(np.clip(v, 0.0, 1.0)) for v in rgba]
    # Default MuJoCo gray (0.5, 0.5, 0.5) looks nicer with a subtle cool slate tint on dark BG.
    if abs(r - 0.5) < 0.03 and abs(g - 0.5) < 0.03 and abs(b - 0.5) < 0.03:
        r, g, b = (0.36, 0.42, 0.50) if is_terrain else (0.30, 0.35, 0.42)
    elif r > 0.92 and g > 0.92 and b > 0.92:
        r, g, b = 0.58, 0.63, 0.70
    return [int(round(r * 255)), int(round(g * 255)), int(round(b * 255)), int(round(a * 255))]


def _build_ground_grid(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    floor_z: float = 0.0,
    margin_m: float = 8.0,
    min_half_span_m: float = 10.0,
    max_span_m: float = 200.0,
) -> tuple[list[np.ndarray], tuple[float, float, float, float]]:
    """Build a continuous ground grid + bounds covering all terrain geoms & trajectory."""
    cx = 0.5 * (x_bounds[0] + x_bounds[1])
    cy = 0.5 * (y_bounds[0] + y_bounds[1])
    half_x = min(max_span_m * 0.5, max(min_half_span_m, 0.5 * (x_bounds[1] - x_bounds[0]) + margin_m))
    half_y = min(max_span_m * 0.5, max(min_half_span_m, 0.5 * (y_bounds[1] - y_bounds[0]) + margin_m))

    span = max(2.0 * half_x, 2.0 * half_y)
    spacing_m = 1.0 if span <= 100.0 else 2.0

    x0 = float(math.floor((cx - half_x) / spacing_m) * spacing_m)
    x1 = float(math.ceil((cx + half_x) / spacing_m) * spacing_m)
    y0 = float(math.floor((cy - half_y) / spacing_m) * spacing_m)
    y1 = float(math.ceil((cy + half_y) / spacing_m) * spacing_m)
    z = float(floor_z)
    lines: list[np.ndarray] = []
    for x in np.arange(x0, x1 + spacing_m * 0.5, spacing_m):
        lines.append(np.array([[x, y0, z], [x, y1, z]], dtype=np.float32))
    for y in np.arange(y0, y1 + spacing_m * 0.5, spacing_m):
        lines.append(np.array([[x0, y, z], [x1, y, z]], dtype=np.float32))
    return lines, (x0, x1, y0, y1)


def _render_hm_2d_policy(elev: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Render compact native [W, 11, 3] top-down 2D policy heightmap (front=UP, left=LEFT)."""
    e_img = elev[::-1, ::-1]
    m_img = mask[::-1, ::-1] >= 0.5

    # Map relative height [-0.65, +0.55] m -> perceptual color gradient
    t = np.clip((e_img - (-0.65)) / 1.20, 0.0, 1.0)
    rgb = np.zeros((*e_img.shape, 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(45.0 + 210.0 * t, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(75.0 + 155.0 * np.sin(t * math.pi), 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(175.0 - 130.0 * t, 0, 255).astype(np.uint8)
    rgb[m_img] = np.array([120, 32, 48], dtype=np.uint8)  # dark crimson for missing cells
    return rgb


def _render_hm_2d_error(
    pol_elev: np.ndarray,
    pol_mask: np.ndarray,
    tru_elev: np.ndarray,
    tru_mask: np.ndarray,
) -> np.ndarray:
    """Render compact native [W, 11, 3] diverging 2D error map (policy - truth, clipped to +-0.15 m)."""
    diff = (pol_elev - tru_elev)[::-1, ::-1]
    invalid = ((pol_mask >= 0.5) | (tru_mask >= 0.5))[::-1, ::-1]

    d = np.clip(diff / 0.15, -1.0, 1.0)
    rgb = np.full((*diff.shape, 3), [38, 44, 54], dtype=np.uint8)
    pos = d > 0.0
    neg = d < 0.0
    # Positive (policy higher than truth) -> warm orange-red
    dp = d[pos]
    rgb[pos, 0] = np.clip(38 + 215 * dp, 0, 255).astype(np.uint8)
    rgb[pos, 1] = np.clip(44 + 76 * dp * (1.0 - 0.5 * dp), 0, 255).astype(np.uint8)
    rgb[pos, 2] = np.clip(54 - 16 * dp, 0, 255).astype(np.uint8)
    # Negative (policy lower than truth) -> sky-cyan
    dn = -d[neg]
    rgb[neg, 0] = np.clip(38 + 20 * dn, 0, 255).astype(np.uint8)
    rgb[neg, 1] = np.clip(44 + 148 * dn, 0, 255).astype(np.uint8)
    rgb[neg, 2] = np.clip(54 + 198 * dn, 0, 255).astype(np.uint8)
    rgb[invalid] = np.array([22, 26, 33], dtype=np.uint8)
    return rgb


# ---------------------------------------------------------------------------
# Input discovery & loading (both raw logs and extracted bundle clips)
# ---------------------------------------------------------------------------
def find_latest_log_csv(logs_root: Path) -> Path:
    if not logs_root.exists():
        raise FileNotFoundError(f"Logs root does not exist: {logs_root}")
    candidates = list(logs_root.rglob("run_data_*.csv"))
    candidates = [p for p in candidates if not p.name.endswith(".sliced.csv") and p.stat().st_size > 0]
    if not candidates:
        raise FileNotFoundError(f"No run_data_*.csv logs found under {logs_root}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _run_probe_for_replay(
    probe_bin: Path,
    scene_xml: Path,
    in_mat: np.ndarray,
    tmp_dir: Path,
    hm_geom: dict[str, Any] | None,
    compute_truth_hm: bool,
) -> dict[str, Any]:
    """Run mujoco_replay_probe with 3D scene geometry, body poses, and contact points."""
    in_bin = tmp_dir / "probe_in.bin"
    out_bin = tmp_dir / "probe_out.bin"
    ev_jsonl = tmp_dir / "probe_events.jsonl"
    cp_jsonl = tmp_dir / "probe_contact_pts.jsonl"
    bp_bin = tmp_dir / "body_poses.bin"
    scene3d_dir = tmp_dir / "scene_3d"
    truth_hm_bin = tmp_dir / "truth_hm.bin"

    np.ascontiguousarray(in_mat, dtype=np.float64).tofile(in_bin)
    cmd = [
        str(probe_bin),
        str(scene_xml),
        str(in_bin),
        str(out_bin),
        str(ev_jsonl),
        "--export-scene-3d",
        str(scene3d_dir),
        "--body-poses",
        str(bp_bin),
        "--contact-points",
        str(cp_jsonl),
        "--progress",
    ]
    if compute_truth_hm and hm_geom is not None:
        cmd.extend(
            [
                "--truth-hm",
                str(truth_hm_bin),
                str(int(hm_geom["width"])),
                f"{float(hm_geom['origin_xy'][0]):.6f}",
            ]
        )

    n = in_mat.shape[0]
    hm_tag = "truth_hm=on" if (compute_truth_hm and hm_geom is not None) else "truth_hm=off"
    bar = _StageProgress(f"[2/4] MuJoCo replay ({scene_xml.name}, {hm_tag})", total=max(1, n))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stderr_lines: list[str] = []
    assert proc.stderr is not None
    for raw_line in proc.stderr:
        line = raw_line.strip()
        if line.startswith("PROGRESS "):
            parts = line.split()
            if len(parts) >= 3:
                try:
                    bar.update(int(parts[1]))
                except ValueError:
                    pass
        elif line:
            stderr_lines.append(line)
    stdout_text = proc.stdout.read() if proc.stdout is not None else ""
    rc = proc.wait()
    if rc != 0:
        if bar.is_tty:
            sys.stderr.write("\n")
        raise RuntimeError(
            f"mujoco_replay_probe failed on {scene_xml}:\nCMD: {' '.join(cmd)}\nSTDERR:\n"
            + "\n".join(stderr_lines)
        )
    bar.finish(f"{n} frames")

    probe_summary = json.loads(stdout_text.strip().splitlines()[-1])
    out_mat = np.fromfile(out_bin, dtype=np.float64).reshape(n, OUTPUT_FRAME_DOUBLES).copy()

    scene_3d = json.loads((scene3d_dir / "scene_3d.json").read_text(encoding="utf-8"))
    meshes_bytes = (scene3d_dir / scene_3d["meshes_bin"]).read_bytes()
    n_rb = len(scene_3d["robot_bodies"])
    body_poses = np.fromfile(bp_bin, dtype=np.float32).reshape(n, n_rb, 7).copy()

    truth_hm: np.ndarray | None = None
    if compute_truth_hm and hm_geom is not None and truth_hm_bin.is_file():
        hm_w = int(hm_geom["width"])
        truth_hm = np.fromfile(truth_hm_bin, dtype=np.float32).reshape(n, 2, hm_w, 11).copy()

    contact_points_by_frame: dict[int, list[dict[str, Any]]] = {}
    if cp_jsonl.is_file():
        for line in cp_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            contact_points_by_frame[int(obj["frame"])] = obj.get("contacts", [])

    nonfoot_events: list[dict[str, Any]] = []
    if ev_jsonl.is_file():
        for line in ev_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            nonfoot_events.append(json.loads(line))

    return {
        "probe_summary": probe_summary,
        "out_mat": out_mat,
        "scene_3d": scene_3d,
        "meshes_bytes": meshes_bytes,
        "body_poses": body_poses,
        "truth_hm": truth_hm,
        "contact_points_by_frame": contact_points_by_frame,
        "nonfoot_events": nonfoot_events,
    }


def _load_from_raw_log(
    log_path: Path,
    scene_override: str | None,
    slice_start: float | None,
    slice_end: float | None,
    no_truth_hm: bool,
    probe_bin: Path,
) -> dict[str, Any]:
    paths = resolve_log_paths(log_path)
    csv_mb = paths["csv_path"].stat().st_size / (1024 * 1024)
    t_csv0 = time.perf_counter()
    print(f"[1/4] Parsing CSV ({paths['csv_path'].name}, {csv_mb:.1f} MiB) ...", file=sys.stderr, flush=True)
    metadata, deploy_cfg, _fsm_cfg = load_metadata(paths["metadata_path"])
    csv_data = load_sim_log_csv(paths["csv_path"])
    sim_cfg = load_simulate_config()
    print(
        f"[1/4] Parsed {csv_data['n_rows']} rows in {time.perf_counter() - t_csv0:.1f}s",
        file=sys.stderr,
        flush=True,
    )

    total_rows = int(csv_data["n_rows"])
    if total_rows == 0:
        raise ValueError(f"CSV has 0 data rows: {paths['csv_path']}")

    t_run_all = get_col(csv_data, "time")
    t_min_all = float(np.nanmin(t_run_all))
    t_max_all = float(np.nanmax(t_run_all))

    s_start = t_min_all if slice_start is None else max(t_min_all, float(slice_start))
    s_end = t_max_all if slice_end is None else min(t_max_all, float(slice_end))
    mask = np.isfinite(t_run_all) & (t_run_all >= s_start - 1e-9) & (t_run_all <= s_end + 1e-9)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        raise ValueError(f"Empty slice [{s_start}, {s_end}] (log spans [{t_min_all:.2f}, {t_max_all:.2f}])")

    n = len(idx)
    t_run_s = t_run_all[idx].astype(np.float64)
    t_s = t_run_s - float(t_run_s[0])

    scene_xml, scene_source = resolve_scene_xml(scene_override, metadata)
    if scene_xml is None or not scene_xml.is_file():
        raise FileNotFoundError(f"Could not resolve MuJoCo scene XML (source={scene_source})")

    raw_jmap = metadata.get("joint_ids_map") or deploy_cfg.get("joint_ids_map") or DEFAULT_JOINT_IDS_MAP
    joint_ids_map = [int(x) for x in raw_jmap]

    policy_dir_str = metadata.get("policy_dir")
    policy_dir = Path(policy_dir_str).expanduser() if isinstance(policy_dir_str, str) and policy_dir_str else None
    if policy_dir is not None and not policy_dir.is_dir():
        cand = paths["run_dir"].parent.parent
        if (cand / "exported").is_dir():
            policy_dir = cand

    weights_all, has_weights = get_prefix_cols(csv_data, "weight")
    num_weights = weights_all.shape[1] if has_weights else 0
    expert_names, _exp_src = resolve_expert_names(policy_dir, num_weights=num_weights or None)
    expert_weights = weights_all[idx].astype(np.float64) if has_weights else np.zeros((n, 0), dtype=np.float64)

    # Extract pose / IMU / commands / joints using exact State_RLBase prefixes
    imu_pos_all, has_base_pos = get_prefix_cols(csv_data, "base_pos", expected_len=3)
    imu_vel_all, _ = get_prefix_cols(csv_data, "base_vel", expected_len=3)
    imu_pos = imu_pos_all[idx]
    imu_vel = imu_vel_all[idx]

    if "sportmodestate_valid" in csv_data["num_col_map"]:
        sv_f = get_col(csv_data, "sportmodestate_valid", default=0.0)[idx]
        has_sport_valid = (sv_f > 0.5) & np.all(np.isfinite(imu_pos), axis=1)
    elif has_base_pos:
        has_sport_valid = np.all(np.isfinite(imu_pos), axis=1)
    else:
        has_sport_valid = np.zeros(n, dtype=bool)

    imu_quat = get_prefix_cols(csv_data, "imu_quat", expected_len=4)[0][idx]
    imu_rpy_raw, has_rpy = get_prefix_cols(csv_data, "imu_rpy", expected_len=3)
    imu_rpy_sl = imu_rpy_raw[idx]
    quat_rpy = quat_wxyz_to_rpy(imu_quat)
    body_rpy = np.where(np.isfinite(imu_rpy_sl), imu_rpy_sl, quat_rpy) if has_rpy else quat_rpy
    body_gyro = get_prefix_cols(csv_data, "ang_vel", expected_len=3)[0][idx]

    q_policy = get_prefix_cols(csv_data, "q", expected_len=12)[0][idx]
    dq_policy = get_prefix_cols(csv_data, "dq", expected_len=12)[0][idx]
    tau_policy = get_prefix_cols(csv_data, "tau", expected_len=12)[0][idx]
    action_raw = get_prefix_cols(csv_data, "action_raw", expected_len=12)[0][idx]
    lowcmd_q_policy = get_prefix_cols(csv_data, "lowcmd_q", expected_len=12)[0][idx]
    q_des_csv, has_q_des_csv = get_prefix_cols(csv_data, "q_des", expected_len=12)
    q_des_policy = q_des_csv[idx] if has_q_des_csv else compute_q_des_from_action_raw(action_raw, deploy_cfg)

    q_hw = np.full((n, 12), math.nan, dtype=np.float64)
    dq_hw = np.full((n, 12), math.nan, dtype=np.float64)
    tau_hw = np.full((n, 12), math.nan, dtype=np.float64)
    lowcmd_q_hw = np.full((n, 12), math.nan, dtype=np.float64)
    for pi, hw_i in enumerate(joint_ids_map):
        q_hw[:, hw_i] = q_policy[:, pi]
        dq_hw[:, hw_i] = dq_policy[:, pi]
        tau_hw[:, hw_i] = tau_policy[:, pi]
        lowcmd_q_hw[:, hw_i] = lowcmd_q_policy[:, pi]

    foot_force_raw = get_prefix_cols(csv_data, "foot_force", expected_len=4)[0][idx]
    cmd_vel_all, _ = decode_cmd_vel_from_obs(csv_data, metadata, deploy_cfg)
    cmd_vel_policy = cmd_vel_all[idx]

    # Policy heightmap
    obs_hm_all, has_obs_hm = get_prefix_cols(csv_data, "obs_height_map")
    hm_geom = resolve_heightmap_geometry(obs_hm_all.shape[1] if has_obs_hm else 0, metadata, deploy_cfg, sim_cfg)
    hm_w = int(hm_geom["width"])
    hm_cells = hm_w * 11
    policy_hm_present = bool(has_obs_hm and obs_hm_all.shape[1] == 2 * hm_cells)
    policy_hm: np.ndarray | None = None
    if policy_hm_present:
        policy_hm = obs_hm_all[idx].astype(np.float32).reshape(n, 2, hm_w, 11)
    hm_geom = dict(hm_geom)
    hm_geom["present"] = policy_hm_present

    # Prepare binary input for mujoco_replay_probe
    in_mat = np.zeros((n, 26), dtype=np.float64)
    in_mat[:, 0] = has_sport_valid.astype(np.float64)
    in_mat[:, 1:4] = imu_pos
    in_mat[:, 4:7] = imu_vel
    in_mat[:, 7:11] = imu_quat
    in_mat[:, 11:14] = body_gyro
    in_mat[:, 14:26] = q_hw

    do_truth_hm = (not no_truth_hm) and bool(np.any(has_sport_valid))
    with tempfile.TemporaryDirectory(prefix="go2_rerun_probe_") as td:
        probe_res = _run_probe_for_replay(
            probe_bin=probe_bin,
            scene_xml=scene_xml,
            in_mat=in_mat,
            tmp_dir=Path(td),
            hm_geom=hm_geom,
            compute_truth_hm=do_truth_hm,
        )

    out_mat = probe_res["out_mat"]
    return {
        "title": paths["stem"],
        "source_kind": "raw_log",
        "source_path": str(paths["csv_path"]),
        "scene_xml": str(scene_xml),
        "scene_source": scene_source,
        "policy_dir": str(policy_dir) if policy_dir else str(metadata.get("policy_dir") or ""),
        "fsm_state": str(metadata.get("state") or ""),
        "sim_context": metadata.get("sim_context") if isinstance(metadata.get("sim_context"), dict) else None,
        "t_s": t_s,
        "t_run_s": t_run_s,
        "has_world_pose": has_sport_valid,
        "base_pos_world": out_mat[:, 0:3],
        "base_vel_world": out_mat[:, 3:6],
        "base_vel_body": out_mat[:, 6:9],
        "terrain_z_under_base": out_mat[:, 9],
        "body_quat_wxyz": imu_quat,
        "body_rpy": body_rpy,
        "body_gyro": body_gyro,
        "cmd_vel_policy": cmd_vel_policy,
        "expert_names": expert_names,
        "expert_weights": expert_weights,
        "q_hw": q_hw,
        "dq_hw": dq_hw,
        "tau_hw": tau_hw,
        "q_policy": q_policy,
        "q_des_policy": q_des_policy,
        "lowcmd_q_policy": lowcmd_q_policy,
        "foot_force_raw": foot_force_raw,
        "foot_pos_world": out_mat[:, 10:22].reshape(n, 4, 3),
        "foot_pos_level": out_mat[:, 34:46].reshape(n, 4, 3),
        "foot_clearance_z": out_mat[:, 50:54],
        "foot_signed_dist": out_mat[:, 54:58],
        "foot_in_contact": out_mat[:, 58:62],
        "foot_penetration": out_mat[:, 62:66],
        "nonfoot_contact_count": np.where(np.isfinite(out_mat[:, 66]), np.rint(out_mat[:, 66]), 0).astype(np.int32),
        "nonfoot_min_dist": out_mat[:, 67],
        "hm_geom": hm_geom,
        "policy_hm": policy_hm,
        "truth_hm": probe_res["truth_hm"],
        "scene_3d": probe_res["scene_3d"],
        "meshes_bytes": probe_res["meshes_bytes"],
        "body_poses": probe_res["body_poses"],
        "contact_points_by_frame": probe_res["contact_points_by_frame"],
        "nonfoot_events": probe_res["nonfoot_events"],
    }


def _load_from_clip_dir(
    clip_dir: Path,
    scene_override: str | None,
    probe_bin: Path,
) -> dict[str, Any]:
    clip_dir = clip_dir.resolve()
    tel_path = clip_dir / "telemetry_50hz.npz"
    if not tel_path.is_file():
        raise FileNotFoundError(f"Not a bundle clip directory (missing telemetry_50hz.npz): {clip_dir}")

    t_clip0 = time.perf_counter()
    print(f"[1/4] Loading bundle clip ({clip_dir.name}) ...", file=sys.stderr, flush=True)
    tel = np.load(tel_path, allow_pickle=False)
    print(
        f"[1/4] Loaded {len(tel['t_s'])} frames from telemetry_50hz.npz in {time.perf_counter() - t_clip0:.1f}s",
        file=sys.stderr,
        flush=True,
    )
    clip_meta = (
        json.loads((clip_dir / "clip_meta.json").read_text(encoding="utf-8"))
        if (clip_dir / "clip_meta.json").is_file()
        else {}
    )
    prov_path = clip_dir / "sim_context" / "policy_provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
    sim_ctx_path = clip_dir / "sim_context" / "sim_context.json"
    sim_ctx = json.loads(sim_ctx_path.read_text(encoding="utf-8")) if sim_ctx_path.is_file() else None

    # Resolve best visual scene XML (prefer local full visual XML if present, fallback to physics-only)
    scene_xml: Path | None = None
    scene_source = "clip"
    if scene_override:
        p = Path(scene_override).expanduser()
        if not p.is_file():
            p = MUJOCO_REPO_ROOT / "unitree_robots" / "go2" / scene_override
        if p.is_file():
            scene_xml = p.resolve()
            scene_source = "cli_override"
    if scene_xml is None:
        orig_str = prov.get("scene_xml_resolved")
        if orig_str and Path(orig_str).is_file():
            scene_xml = Path(orig_str).resolve()
            scene_source = "provenance_visual"
    if scene_xml is None:
        sname = prov.get("scene_xml_name")
        if sname and (MUJOCO_REPO_ROOT / "unitree_robots" / "go2" / sname).is_file():
            scene_xml = (MUJOCO_REPO_ROOT / "unitree_robots" / "go2" / sname).resolve()
            scene_source = "local_repo_visual"
    if scene_xml is None:
        phys_xml = clip_dir / "sim_context" / "scene" / "scene_physics_only.xml"
        if phys_xml.is_file():
            scene_xml = phys_xml.resolve()
            scene_source = "bundle_physics_only"
    if scene_xml is None:
        raise FileNotFoundError(f"Could not find scene XML for clip {clip_dir}")

    t_s = tel["t_s"].astype(np.float64)
    t_run_s = tel["t_run_s"].astype(np.float64)
    n = len(t_s)

    imu_pos = tel["imu_pos_world"].astype(np.float64)
    imu_vel = tel["imu_vel_world"].astype(np.float64)
    imu_quat = tel["body_quat_wxyz"].astype(np.float64)
    body_gyro = tel["body_gyro"].astype(np.float64)
    q_hw = tel["q_hw"].astype(np.float64)
    has_world = np.all(np.isfinite(tel["base_pos_world"]), axis=1) & np.all(np.isfinite(imu_pos), axis=1)

    in_mat = np.zeros((n, 26), dtype=np.float64)
    in_mat[:, 0] = has_world.astype(np.float64)
    in_mat[:, 1:4] = imu_pos
    in_mat[:, 4:7] = imu_vel
    in_mat[:, 7:11] = imu_quat
    in_mat[:, 11:14] = body_gyro
    in_mat[:, 14:26] = q_hw

    # Load precomputed heightmaps from elevation_slice.npz
    policy_hm: np.ndarray | None = None
    truth_hm: np.ndarray | None = None
    hm_geom: dict[str, Any] = {
        "present": False,
        "width": 17,
        "height": 11,
        "origin_xy": [-0.5, -0.5],
        "resolution": 0.1,
    }
    elev_path = clip_dir / "elevation_slice.npz"
    if elev_path.is_file():
        ez = np.load(elev_path, allow_pickle=False)
        origin_xy = ez["origin_xy"].tolist() if "origin_xy" in ez else [-0.5, -0.5]
        res_m = float(ez["resolution"]) if "resolution" in ez else 0.1
        if "policy_hm" in ez and bool(ez["policy_hm_present"]):
            policy_hm = ez["policy_hm"].astype(np.float32)
            hm_geom = {
                "present": True,
                "width": int(policy_hm.shape[2]),
                "height": int(policy_hm.shape[3]),
                "origin_xy": origin_xy,
                "resolution": res_m,
            }
        if "truth_hm" in ez:
            truth_hm = ez["truth_hm"].astype(np.float32)
            hm_geom["width"] = int(truth_hm.shape[2])
            hm_geom["origin_xy"] = origin_xy
            hm_geom["resolution"] = res_m

    with tempfile.TemporaryDirectory(prefix="go2_rerun_clip_") as td:
        probe_res = _run_probe_for_replay(
            probe_bin=probe_bin,
            scene_xml=scene_xml,
            in_mat=in_mat,
            tmp_dir=Path(td),
            hm_geom=hm_geom,
            compute_truth_hm=False,
        )

    foot_pos_world = np.stack([tel[f"foot_{tag}_pos_world"] for tag in GO2_FEET], axis=1)
    foot_pos_level = np.stack([tel[f"foot_{tag}_pos_level"] for tag in GO2_FEET], axis=1)
    foot_clearance_z = np.column_stack([tel[f"foot_{tag}_clearance_z"] for tag in GO2_FEET])
    foot_signed_dist = np.column_stack([tel[f"foot_{tag}_signed_dist"] for tag in GO2_FEET])
    foot_in_contact = np.column_stack([tel[f"foot_{tag}_in_contact"] for tag in GO2_FEET])
    foot_penetration = np.column_stack([tel[f"foot_{tag}_penetration"] for tag in GO2_FEET])

    expert_names = [str(x) for x in tel["expert_names"].tolist()] if "expert_names" in tel else []
    return {
        "title": str(clip_meta.get("clip_id") or clip_dir.name),
        "source_kind": "bundle_clip",
        "source_path": str(clip_dir),
        "scene_xml": str(scene_xml),
        "scene_source": scene_source,
        "policy_dir": str(prov.get("policy_dir") or ""),
        "fsm_state": str(prov.get("fsm_state") or ""),
        "sim_context": sim_ctx,
        "t_s": t_s,
        "t_run_s": t_run_s,
        "has_world_pose": has_world,
        "base_pos_world": tel["base_pos_world"].astype(np.float64),
        "base_vel_world": tel["base_vel_world"].astype(np.float64),
        "base_vel_body": tel["base_vel_body"].astype(np.float64),
        "terrain_z_under_base": tel["terrain_z_under_base"].astype(np.float64),
        "body_quat_wxyz": imu_quat,
        "body_rpy": tel["body_rpy"].astype(np.float64),
        "body_gyro": body_gyro,
        "cmd_vel_policy": tel["cmd_vel_policy"].astype(np.float64),
        "expert_names": expert_names,
        "expert_weights": tel["expert_weights"].astype(np.float64),
        "q_hw": q_hw,
        "dq_hw": tel["dq_hw"].astype(np.float64),
        "tau_hw": tel["tau_hw"].astype(np.float64),
        "q_policy": tel["q_policy"].astype(np.float64),
        "q_des_policy": tel["q_des_policy"].astype(np.float64),
        "lowcmd_q_policy": tel["lowcmd_q_policy"].astype(np.float64),
        "foot_force_raw": tel["foot_force_raw"].astype(np.float64),
        "foot_pos_world": foot_pos_world.astype(np.float64),
        "foot_pos_level": foot_pos_level.astype(np.float64),
        "foot_clearance_z": foot_clearance_z.astype(np.float64),
        "foot_signed_dist": foot_signed_dist.astype(np.float64),
        "foot_in_contact": foot_in_contact.astype(np.float64),
        "foot_penetration": foot_penetration.astype(np.float64),
        "nonfoot_contact_count": np.maximum(0, tel["nonfoot_contact_count"].astype(np.int32)),
        "nonfoot_min_dist": tel["nonfoot_min_dist"].astype(np.float64),
        "hm_geom": hm_geom,
        "policy_hm": policy_hm,
        "truth_hm": truth_hm,
        "scene_3d": probe_res["scene_3d"],
        "meshes_bytes": probe_res["meshes_bytes"],
        "body_poses": probe_res["body_poses"],
        "contact_points_by_frame": probe_res["contact_points_by_frame"],
        "nonfoot_events": probe_res["nonfoot_events"],
    }


# ---------------------------------------------------------------------------
# Rerun Blueprint construction (RA-inspired layout with Go2 MuJoCo tabs)
# ---------------------------------------------------------------------------
def _orbital_eye(position: list[float], look_target: list[float]) -> rrb.EyeControls3D:
    return rrb.EyeControls3D(
        kind=rrb.Eye3DKind.Orbital,
        position=position,
        look_target=look_target,
        eye_up=[0, 0, 1],
    )


def build_sim_blueprint(
    *,
    camera: str = "follow",
    bg_theme: str = "dark",
    has_experts: bool = False,
    has_policy_hm: bool = False,
    has_truth_hm: bool = False,
    free_center: tuple[float, float, float] = (0.0, 0.0, 0.35),
    free_span: float = 4.0,
) -> rrb.Blueprint:
    canvas_bg = (
        rrb.Background(kind=rrb.BackgroundKind.GradientBright)
        if bg_theme == "light"
        else rrb.Background(color=CANVAS_BG_RGB)
    )
    no_grid = rrb.LineGrid3D(visible=False)

    follow_eye = _orbital_eye([-1.25, -1.45, 0.78], [0.0, 0.0, -0.04])
    cx, cy, cz = free_center
    dist = max(2.8, min(14.0, free_span * 0.95 + 1.8))
    free_eye = _orbital_eye([cx - dist * 0.65, cy - dist * 0.75, cz + dist * 0.55], [cx, cy, cz])

    # Main 3D tabs (1-click switch between Follow, Free, Collision, and Heightmap Compare)
    main_3d_views: list[Any] = [
        rrb.Spatial3DView(
            name="3D Follow · Go2 + Terrain",
            origin="/world/follow",
            contents=[
                "/world/**",
                "-/world/robot_collision/**",
                "-/world/heightmap/truth_valid",
            ],
            background=canvas_bg,
            eye_controls=follow_eye,
            line_grid=no_grid,
        ),
        rrb.Spatial3DView(
            name="3D Free · Global Scene",
            origin="/world",
            contents=[
                "/world/**",
                "-/world/robot_collision/**",
                "-/world/heightmap/truth_valid",
            ],
            background=canvas_bg,
            eye_controls=free_eye,
            line_grid=no_grid,
        ),
        rrb.Spatial3DView(
            name="3D Collision & Contacts",
            origin="/world/follow",
            contents=[
                "/world/**",
                "-/world/heightmap/**",
            ],
            background=canvas_bg,
            eye_controls=follow_eye,
            line_grid=no_grid,
        ),
    ]
    if has_policy_hm or has_truth_hm:
        main_3d_views.append(
            rrb.Spatial3DView(
                name="3D Heightmap · Policy vs Truth",
                origin="/world/follow",
                contents=[
                    "/world/follow",
                    "/world/robot/**",
                    "/world/heightmap/**",
                    "/world/feet/**",
                    "/world/contacts/**",
                    "/world/terrain/floor_grid",
                ],
                background=canvas_bg,
                eye_controls=_orbital_eye([-1.50, -1.50, 1.15], [0.15, 0.0, -0.10]),
                line_grid=no_grid,
            )
        )

    active_3d_tab = 1 if camera == "free" else 0
    main_3d_tabs = rrb.Tabs(*main_3d_views, active_tab=active_3d_tab, name="3D Replay")

    # Bottom TimeSeries tabs (Default tab mirrors RA's vx / vy / wz / SkillMoE strip!)
    vel_views: list[Any] = [
        rrb.TimeSeriesView(
            name="vx · cmd vs actual (m/s)",
            origin="/motion/velocity/linear",
            contents=["/motion/velocity/linear/vx_cmd", "/motion/velocity/linear/vx_actual"],
        ),
        rrb.TimeSeriesView(
            name="vy · cmd vs actual (m/s)",
            origin="/motion/velocity/linear",
            contents=["/motion/velocity/linear/vy_cmd", "/motion/velocity/linear/vy_actual"],
        ),
        rrb.TimeSeriesView(
            name="wz · cmd vs actual (rad/s)",
            origin="/motion/velocity/angular",
            contents=["/motion/velocity/angular/wz_cmd", "/motion/velocity/angular/wz_actual"],
        ),
    ]
    vel_shares = [1.0, 1.0, 1.0]
    if has_experts:
        vel_views.append(
            rrb.TimeSeriesView(
                name="SkillMoE · expert weights",
                origin="/motion/policy_selection/weights",
                contents=["/motion/policy_selection/weights/**"],
                axis_y=rrb.ScalarAxis(range=(0.0, 1.05)),
            )
        )
        vel_shares.append(1.35)

    strip_vel = rrb.Horizontal(*vel_views, column_shares=vel_shares, name="Velocity & SkillMoE")
    strip_feet = rrb.Horizontal(
        rrb.TimeSeriesView(
            name="Foot Clearance Z (m)",
            origin="/feet/clearance_z",
            contents=["/feet/clearance_z/**"],
        ),
        rrb.TimeSeriesView(
            name="Foot 3D Signed Dist (m)",
            origin="/feet/signed_dist",
            contents=["/feet/signed_dist/**"],
        ),
        rrb.TimeSeriesView(
            name="Foot Force (N) & Non-Foot Hits",
            origin="/feet/contacts",
            contents=["/feet/contacts/**"],
        ),
        column_shares=[1.0, 1.0, 1.0],
        name="Feet & Contacts",
    )
    strip_body = rrb.Horizontal(
        rrb.TimeSeriesView(
            name="Attitude · Roll / Pitch / Tilt (deg)",
            origin="/body/attitude",
            contents=["/body/attitude/**"],
        ),
        rrb.TimeSeriesView(
            name="Base Z & Terrain Z & AGL (m)",
            origin="/body/height",
            contents=["/body/height/**"],
        ),
        rrb.TimeSeriesView(
            name="Foot Level Z (m)",
            origin="/feet/level_z",
            contents=["/feet/level_z/**"],
        ),
        column_shares=[1.0, 1.0, 1.0],
        name="Attitude & Height",
    )
    strip_joints = rrb.Horizontal(
        rrb.TimeSeriesView(
            name="Max |tau| per Leg (Nm)",
            origin="/joints/torque_leg_max",
            contents=["/joints/torque_leg_max/**"],
        ),
        rrb.TimeSeriesView(
            name="Max |q_des - q| per Leg (rad)",
            origin="/joints/track_err_leg_max",
            contents=["/joints/track_err_leg_max/**"],
        ),
        rrb.TimeSeriesView(
            name="Max |dq| per Leg (rad/s)",
            origin="/joints/vel_leg_max",
            contents=["/joints/vel_leg_max/**"],
        ),
        column_shares=[1.0, 1.0, 1.0],
        name="Joints & Torques",
    )
    bottom_tabs = rrb.Tabs(strip_vel, strip_feet, strip_body, strip_joints, active_tab=0)

    # Left sidebar (Summary + 2D Heightmap + Global 3D Mini-Overview)
    left_panels: list[Any] = [
        rrb.TextDocumentView(
            name="Run Summary & Events",
            origin="/info/summary",
            contents=["/info/summary"],
        )
    ]
    left_shares: list[float] = [0.36]

    if has_policy_hm:
        hm_2d_views: list[Any] = [
            rrb.Spatial2DView(
                name="Policy HM (2D)",
                origin="/heightmap_2d/policy",
                background=canvas_bg,
            )
        ]
        if has_truth_hm:
            hm_2d_views.append(
                rrb.Spatial2DView(
                    name="HM Err (Pol - Truth)",
                    origin="/heightmap_2d/error",
                    background=canvas_bg,
                )
            )
        left_panels.append(
            rrb.Tabs(*hm_2d_views, active_tab=0) if len(hm_2d_views) > 1 else hm_2d_views[0]
        )
        left_shares.append(0.30)

    left_panels.append(
        rrb.Spatial3DView(
            name="Global Overview",
            origin="/world",
            contents=[
                "/world/terrain/**",
                "/world/robot/**",
                "/world/trajectory/**",
                "/world/contacts/**",
            ],
            background=canvas_bg,
            eye_controls=free_eye,
            line_grid=no_grid,
        )
    )
    left_shares.append(0.34 if has_policy_hm else 0.64)

    layout = rrb.Horizontal(
        rrb.Vertical(*left_panels, row_shares=left_shares),
        rrb.Vertical(main_3d_tabs, bottom_tabs, row_shares=[0.71, 0.29]),
        column_shares=[0.22, 0.78],
    )

    return rrb.Blueprint(
        layout,
        rrb.TimePanel(state="expanded", timeline="recording", play_state="paused"),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        auto_layout=False,
        auto_views=False,
    )


# ---------------------------------------------------------------------------
# Logging MuJoCo geometry + telemetry into Rerun RecordingStream
# ---------------------------------------------------------------------------
def _unpack_mesh(mesh_meta: dict[str, Any], blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vn = int(mesh_meta["vert_count"])
    fn = int(mesh_meta["face_count"])
    verts = np.frombuffer(
        blob, dtype="<f4", count=vn * 3, offset=int(mesh_meta["vert_byte_offset"])
    ).reshape(vn, 3)
    norms = np.frombuffer(
        blob, dtype="<f4", count=vn * 3, offset=int(mesh_meta["norm_byte_offset"])
    ).reshape(vn, 3)
    faces = np.frombuffer(
        blob, dtype="<u4", count=fn * 3, offset=int(mesh_meta["face_byte_offset"])
    ).reshape(fn, 3)
    return verts, norms, faces


def _log_static_terrain(
    stream: rr.RecordingStream,
    scene_3d: dict[str, Any],
    meshes_bytes: bytes,
    traj_points: np.ndarray,
    bg_theme: str = "dark",
) -> None:
    meshes_meta = scene_3d["meshes"]

    boxes_c, boxes_hs, boxes_q, boxes_col = [], [], [], []
    cyl_c, cyl_l, cyl_r, cyl_q, cyl_col = [], [], [], [], []
    cap_t, cap_l, cap_r, cap_q, cap_col = [], [], [], [], []
    ell_c, ell_hs, ell_q, ell_col = [], [], [], []

    floor_z = 0.0
    has_plane = False
    mesh_count = 0

    # Track full world XY bounds across ALL terrain geoms + trajectory + origin
    min_x, max_x = 0.0, 0.0
    min_y, max_y = 0.0, 0.0

    def _expand_xy(x0: float, x1: float, y0: float, y1: float) -> None:
        nonlocal min_x, max_x, min_y, max_y
        if math.isfinite(x0):
            min_x = min(min_x, x0)
        if math.isfinite(x1):
            max_x = max(max_x, x1)
        if math.isfinite(y0):
            min_y = min(min_y, y0)
        if math.isfinite(y1):
            max_y = max(max_y, y1)

    if traj_points.ndim == 2 and len(traj_points) > 0:
        valid_t = traj_points[np.all(np.isfinite(traj_points), axis=1)]
        if len(valid_t) > 0:
            _expand_xy(
                float(np.min(valid_t[:, 0])),
                float(np.max(valid_t[:, 0])),
                float(np.min(valid_t[:, 1])),
                float(np.max(valid_t[:, 1])),
            )

    for sg in scene_3d["static_geoms"]:
        gtype = sg["type"]
        pos = np.asarray(sg["pos"], dtype=np.float64)
        qwxyz = np.asarray(sg["quat_wxyz"], dtype=np.float64)
        qxyzw = _wxyz_to_xyzw(qwxyz)
        size = np.asarray(sg["size"], dtype=np.float64)
        is_terrain = bool(sg["is_terrain"])
        has_tex = bool(sg.get("has_texture", False))
        rgba = _refine_terrain_rgba(sg["rgba"], is_terrain=is_terrain)

        if gtype == "plane":
            has_plane = True
            floor_z = float(pos[2])
            continue

        # Skip ultra-thin visual-only textured decal labels (would appear as blank white stickers)
        if not is_terrain and has_tex and gtype == "box" and float(np.min(size)) <= 0.0025:
            continue

        if gtype == "box":
            r_xy = float(math.hypot(size[0], size[1]) + size[2])
            _expand_xy(float(pos[0]) - r_xy, float(pos[0]) + r_xy, float(pos[1]) - r_xy, float(pos[1]) + r_xy)
            boxes_c.append(pos.astype(np.float32))
            boxes_hs.append(size.astype(np.float32))
            boxes_q.append(qxyzw)
            boxes_col.append(rgba)
        elif gtype == "cylinder":
            r_xy = float(size[0] + size[1])
            _expand_xy(float(pos[0]) - r_xy, float(pos[0]) + r_xy, float(pos[1]) - r_xy, float(pos[1]) + r_xy)
            cyl_c.append(pos.astype(np.float32))
            cyl_l.append(float(2.0 * size[1]))
            cyl_r.append(float(size[0]))
            cyl_q.append(qxyzw)
            cyl_col.append(rgba)
        elif gtype == "capsule":
            r_xy = float(size[0] + size[1])
            _expand_xy(float(pos[0]) - r_xy, float(pos[0]) + r_xy, float(pos[1]) - r_xy, float(pos[1]) + r_xy)
            hl = float(size[1])
            z_axis = _quat_wxyz_z_axis(qwxyz)
            cap_t.append((pos - z_axis * hl).astype(np.float32))
            cap_l.append(float(2.0 * hl))
            cap_r.append(float(size[0]))
            cap_q.append(qxyzw)
            cap_col.append(rgba)
        elif gtype == "sphere":
            r_xy = float(size[0])
            _expand_xy(float(pos[0]) - r_xy, float(pos[0]) + r_xy, float(pos[1]) - r_xy, float(pos[1]) + r_xy)
            ell_c.append(pos.astype(np.float32))
            ell_hs.append(np.array([size[0], size[0], size[0]], dtype=np.float32))
            ell_q.append(qxyzw)
            ell_col.append(rgba)
        elif gtype == "ellipsoid":
            r_xy = float(np.max(size))
            _expand_xy(float(pos[0]) - r_xy, float(pos[0]) + r_xy, float(pos[1]) - r_xy, float(pos[1]) + r_xy)
            ell_c.append(pos.astype(np.float32))
            ell_hs.append(size.astype(np.float32))
            ell_q.append(qxyzw)
            ell_col.append(rgba)
        elif gtype in ("mesh", "hfield") and int(sg["mesh_idx"]) >= 0:
            mm = meshes_meta[int(sg["mesh_idx"])]
            verts, norms, faces = _unpack_mesh(mm, meshes_bytes)
            if len(verts) > 0:
                r_xy = float(np.max(np.linalg.norm(verts, axis=1)))
                _expand_xy(float(pos[0]) - r_xy, float(pos[0]) + r_xy, float(pos[1]) - r_xy, float(pos[1]) + r_xy)
            ent = f"/world/terrain/mesh_{mesh_count}_{_slug(sg['name'])}"
            mesh_count += 1
            stream.log(
                ent,
                rr.Transform3D(translation=pos.astype(np.float32), quaternion=rr.Quaternion(xyzw=qxyzw)),
                static=True,
                strict=True,
            )
            if gtype == "hfield":
                vcolors = _elevation_colors(verts[:, 2])
                stream.log(
                    ent,
                    rr.Mesh3D(
                        vertex_positions=verts,
                        triangle_indices=faces,
                        vertex_normals=norms,
                        vertex_colors=vcolors,
                    ),
                    static=True,
                    strict=True,
                )
            else:
                stream.log(
                    ent,
                    rr.Mesh3D(
                        vertex_positions=verts,
                        triangle_indices=faces,
                        vertex_normals=norms,
                        albedo_factor=rgba,
                    ),
                    static=True,
                    strict=True,
                )

    if boxes_c:
        stream.log(
            "/world/terrain/boxes",
            rr.Boxes3D(
                centers=np.asarray(boxes_c, dtype=np.float32),
                half_sizes=np.asarray(boxes_hs, dtype=np.float32),
                quaternions=np.asarray(boxes_q, dtype=np.float32),
                colors=np.asarray(boxes_col, dtype=np.uint8),
                fill_mode=rr.components.FillMode.Solid,
            ),
            static=True,
            strict=True,
        )
    if cyl_c:
        stream.log(
            "/world/terrain/cylinders",
            rr.Cylinders3D(
                centers=np.asarray(cyl_c, dtype=np.float32),
                lengths=np.asarray(cyl_l, dtype=np.float32),
                radii=np.asarray(cyl_r, dtype=np.float32),
                quaternions=np.asarray(cyl_q, dtype=np.float32),
                colors=np.asarray(cyl_col, dtype=np.uint8),
                fill_mode=rr.components.FillMode.Solid,
            ),
            static=True,
            strict=True,
        )
    if cap_t:
        stream.log(
            "/world/terrain/capsules",
            rr.Capsules3D(
                translations=np.asarray(cap_t, dtype=np.float32),
                lengths=np.asarray(cap_l, dtype=np.float32),
                radii=np.asarray(cap_r, dtype=np.float32),
                quaternions=np.asarray(cap_q, dtype=np.float32),
                colors=np.asarray(cap_col, dtype=np.uint8),
                fill_mode=rr.components.FillMode.Solid,
            ),
            static=True,
            strict=True,
        )
    if ell_c:
        stream.log(
            "/world/terrain/ellipsoids",
            rr.Ellipsoids3D(
                centers=np.asarray(ell_c, dtype=np.float32),
                half_sizes=np.asarray(ell_hs, dtype=np.float32),
                quaternions=np.asarray(ell_q, dtype=np.float32),
                colors=np.asarray(ell_col, dtype=np.uint8),
                fill_mode=rr.components.FillMode.Solid,
            ),
            static=True,
            strict=True,
        )

    # Full-scene ground floor plate + 1m reference grid spanning ALL terrain geoms & trajectory
    fz = floor_z if has_plane else 0.0
    grid, (gx0, gx1, gy0, gy1) = _build_ground_grid(
        (min_x, max_x), (min_y, max_y), floor_z=fz, margin_m=8.0, min_half_span_m=10.0
    )
    if grid:
        if has_plane:
            cx, cy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
            hx, hy = max(1.0, 0.5 * (gx1 - gx0)), max(1.0, 0.5 * (gy1 - gy0))
            plate_col = [214, 220, 230, 235] if bg_theme == "light" else [36, 43, 55, 235]
            stream.log(
                "/world/terrain/floor_plate",
                rr.Boxes3D(
                    centers=[[cx, cy, fz - 0.005]],
                    half_sizes=[[hx, hy, 0.004]],
                    colors=[plate_col],
                    fill_mode=rr.components.FillMode.Solid,
                ),
                static=True,
                strict=True,
            )
        grid_col = [168, 178, 194] if bg_theme == "light" else [64, 76, 96]
        stream.log(
            "/world/terrain/floor_grid",
            rr.LineStrips3D(grid, colors=grid_col, radii=rr.Radius.ui_points(0.8)),
            static=True,
            strict=True,
        )


def _log_static_robot_geoms(
    stream: rr.RecordingStream,
    scene_3d: dict[str, Any],
    meshes_bytes: bytes,
) -> None:
    meshes_meta = scene_3d["meshes"]
    robot_has_visual = any(g["is_visual"] for rb in scene_3d["robot_bodies"] for g in rb["geoms"])
    for rb in scene_3d["robot_bodies"]:
        bname = rb["name"]
        vis_prefix = f"/world/robot/{bname}"
        col_prefix = f"/world/robot_collision/{bname}"

        col_boxes = [[], [], [], []]
        col_cyls = [[], [], [], [], []]
        col_caps = [[], [], [], [], []]
        col_ells = [[], [], [], []]

        vis_idx = 0
        for g in rb["geoms"]:
            gtype = g["type"]
            lpos = np.asarray(g["local_pos"], dtype=np.float64)
            lqwxyz = np.asarray(g["local_quat_wxyz"], dtype=np.float64)
            lqxyzw = _wxyz_to_xyzw(lqwxyz)
            size = np.asarray(g["size"], dtype=np.float64)
            is_vis = bool(g["is_visual"])
            is_col = bool(g["is_collision"])
            is_foot = bool(g["is_foot"])

            # 1. Visual layer (falls back to collision primitives only when whole XML is physics-only)
            if is_vis or not robot_has_visual:
                rgba = _refine_robot_rgba(g["rgba"])
                ent = f"{vis_prefix}/g{vis_idx}_{_slug(g['name'])}"
                vis_idx += 1
                if gtype == "mesh" and int(g["mesh_idx"]) >= 0:
                    verts, norms, faces = _unpack_mesh(meshes_meta[int(g["mesh_idx"])], meshes_bytes)
                    stream.log(
                        ent,
                        rr.Transform3D(translation=lpos.astype(np.float32), quaternion=rr.Quaternion(xyzw=lqxyzw)),
                        static=True,
                        strict=True,
                    )
                    stream.log(
                        ent,
                        rr.Mesh3D(
                            vertex_positions=verts,
                            triangle_indices=faces,
                            vertex_normals=norms,
                            albedo_factor=rgba,
                        ),
                        static=True,
                        strict=True,
                    )
                elif gtype == "box":
                    stream.log(
                        ent,
                        rr.Boxes3D(
                            centers=[lpos.astype(np.float32)],
                            half_sizes=[size.astype(np.float32)],
                            quaternions=[lqxyzw],
                            colors=[rgba],
                            fill_mode=rr.components.FillMode.Solid,
                        ),
                        static=True,
                        strict=True,
                    )
                elif gtype == "cylinder":
                    stream.log(
                        ent,
                        rr.Cylinders3D(
                            centers=[lpos.astype(np.float32)],
                            lengths=[float(2.0 * size[1])],
                            radii=[float(size[0])],
                            quaternions=[lqxyzw],
                            colors=[rgba],
                            fill_mode=rr.components.FillMode.Solid,
                        ),
                        static=True,
                        strict=True,
                    )
                elif gtype == "sphere":
                    stream.log(
                        ent,
                        rr.Ellipsoids3D(
                            centers=[lpos.astype(np.float32)],
                            half_sizes=[[float(size[0])] * 3],
                            quaternions=[lqxyzw],
                            colors=[rgba],
                            fill_mode=rr.components.FillMode.Solid,
                        ),
                        static=True,
                        strict=True,
                    )

            # 2. Collision envelope overlay layer
            if is_col:
                c_rgba = [90, 225, 130, 190] if is_foot else [245, 168, 42, 175]
                if gtype == "box":
                    col_boxes[0].append(lpos.astype(np.float32))
                    col_boxes[1].append(size.astype(np.float32))
                    col_boxes[2].append(lqxyzw)
                    col_boxes[3].append(c_rgba)
                elif gtype == "cylinder":
                    col_cyls[0].append(lpos.astype(np.float32))
                    col_cyls[1].append(float(2.0 * size[1]))
                    col_cyls[2].append(float(size[0]))
                    col_cyls[3].append(lqxyzw)
                    col_cyls[4].append(c_rgba)
                elif gtype == "capsule":
                    hl = float(size[1])
                    z_axis = _quat_wxyz_z_axis(lqwxyz)
                    col_caps[0].append((lpos - z_axis * hl).astype(np.float32))
                    col_caps[1].append(float(2.0 * hl))
                    col_caps[2].append(float(size[0]))
                    col_caps[3].append(lqxyzw)
                    col_caps[4].append(c_rgba)
                elif gtype in ("sphere", "ellipsoid"):
                    hs = [float(size[0])] * 3 if gtype == "sphere" else size.astype(np.float32).tolist()
                    col_ells[0].append(lpos.astype(np.float32))
                    col_ells[1].append(hs)
                    col_ells[2].append(lqxyzw)
                    col_ells[3].append(c_rgba)

        if col_boxes[0]:
            stream.log(
                f"{col_prefix}/boxes",
                rr.Boxes3D(
                    centers=np.asarray(col_boxes[0], dtype=np.float32),
                    half_sizes=np.asarray(col_boxes[1], dtype=np.float32),
                    quaternions=np.asarray(col_boxes[2], dtype=np.float32),
                    colors=np.asarray(col_boxes[3], dtype=np.uint8),
                    fill_mode=rr.components.FillMode.MajorWireframe,
                ),
                static=True,
                strict=True,
            )
        if col_cyls[0]:
            stream.log(
                f"{col_prefix}/cylinders",
                rr.Cylinders3D(
                    centers=np.asarray(col_cyls[0], dtype=np.float32),
                    lengths=np.asarray(col_cyls[1], dtype=np.float32),
                    radii=np.asarray(col_cyls[2], dtype=np.float32),
                    quaternions=np.asarray(col_cyls[3], dtype=np.float32),
                    colors=np.asarray(col_cyls[4], dtype=np.uint8),
                    fill_mode=rr.components.FillMode.MajorWireframe,
                ),
                static=True,
                strict=True,
            )
        if col_caps[0]:
            stream.log(
                f"{col_prefix}/capsules",
                rr.Capsules3D(
                    translations=np.asarray(col_caps[0], dtype=np.float32),
                    lengths=np.asarray(col_caps[1], dtype=np.float32),
                    radii=np.asarray(col_caps[2], dtype=np.float32),
                    quaternions=np.asarray(col_caps[3], dtype=np.float32),
                    colors=np.asarray(col_caps[4], dtype=np.uint8),
                    fill_mode=rr.components.FillMode.MajorWireframe,
                ),
                static=True,
                strict=True,
            )
        if col_ells[0]:
            stream.log(
                f"{col_prefix}/ellipsoids",
                rr.Ellipsoids3D(
                    centers=np.asarray(col_ells[0], dtype=np.float32),
                    half_sizes=np.asarray(col_ells[1], dtype=np.float32),
                    quaternions=np.asarray(col_ells[2], dtype=np.float32),
                    colors=np.asarray(col_ells[3], dtype=np.uint8),
                    fill_mode=rr.components.FillMode.MajorWireframe,
                ),
                static=True,
                strict=True,
            )


def _group_nonfoot_episodes(events: list[dict[str, Any]], t_s: np.ndarray, t_run_s: np.ndarray, gap_s: float = 0.25) -> list[dict[str, Any]]:
    """Group frame-level non-foot contact events into concise episodes for quick timeline scrubbing."""
    if not events:
        return []
    episodes: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for ev in events:
        fr = int(ev["frame"])
        if fr < 0 or fr >= len(t_s):
            continue
        ts = float(t_s[fr])
        tr = float(t_run_s[fr])
        md = float(ev.get("min_dist_m", 0.0))
        pairs = ev.get("pairs", [])
        if cur is None or ts - cur["end_t_s"] > gap_s:
            cur = {
                "start_t_s": ts,
                "end_t_s": ts,
                "start_t_run_s": tr,
                "end_t_run_s": tr,
                "frames": 1,
                "min_dist_m": md,
                "pair_counts": {},
            }
            episodes.append(cur)
        else:
            cur["end_t_s"] = ts
            cur["end_t_run_s"] = tr
            cur["frames"] += 1
            if md < cur["min_dist_m"]:
                cur["min_dist_m"] = md
        for p in pairs:
            cur["pair_counts"][p] = cur["pair_counts"].get(p, 0) + 1
    return episodes


def _build_summary_markdown(data: dict[str, Any]) -> str:
    t_s = data["t_s"]
    t_run_s = data["t_run_s"]
    n = len(t_s)
    dur = float(t_s[-1] - t_s[0]) if n >= 2 else 0.0
    hz = (n - 1) / dur if dur > 1e-6 else 0.0
    has_world_ratio = float(np.mean(data["has_world_pose"])) if n > 0 else 0.0

    bp = data["base_pos_world"]
    bp_ok = np.all(np.isfinite(bp), axis=1)
    if np.any(bp_ok):
        p_ok = bp[bp_ok]
        path_xy = float(np.sum(np.hypot(np.diff(p_ok[:, 0]), np.diff(p_ok[:, 1])))) if len(p_ok) >= 2 else 0.0
        travel_str = (
            f"dx={p_ok[-1,0]-p_ok[0,0]:+.2f} m, dy={p_ok[-1,1]-p_ok[0,1]:+.2f} m, "
            f"path={path_xy:.2f} m, z=[{np.min(p_ok[:,2]):.2f}, {np.max(p_ok[:,2]):.2f}] m"
        )
    else:
        travel_str = "N/A (legacy log without `base_pos`; robot anchored at origin with lowest foot on z=0)"

    tilt = compute_tilt_deg(data["body_quat_wxyz"], data["body_rpy"])
    max_tilt = float(np.nanmax(tilt)) if np.any(np.isfinite(tilt)) else float("nan")
    nf_frames = int(np.sum(data["nonfoot_contact_count"] > 0))
    episodes = _group_nonfoot_episodes(data["nonfoot_events"], t_s, t_run_s)

    lines = [
        f"# {data['title']}",
        "",
        f"- **Scene**: `{Path(data['scene_xml']).name}` ({data['scene_source']})",
        f"- **Source**: `{data['source_kind']}` · `{n}` frames · `{dur:.2f} s` (~{hz:.1f} Hz)",
        f"- **t_run_s**: `[{float(t_run_s[0]):.2f}, {float(t_run_s[-1]):.2f}] s` (timeline `recording` starts at `0.00 s`)",
        f"- **FSM / Policy**: `{data['fsm_state'] or 'N/A'}` · `{Path(data['policy_dir']).name if data['policy_dir'] else 'N/A'}`",
        f"- **World Pose**: `{has_world_ratio * 100:.0f}%` valid · {travel_str}",
        f"- **Max Tilt**: `{max_tilt:.1f}°` · **Non-foot Contact Frames**: `{nf_frames}`",
    ]

    sim_ctx = data.get("sim_context")
    if isinstance(sim_ctx, dict):
        chm = sim_ctx.get("camera_height_map", {})
        chm_on = chm.get("enabled") if isinstance(chm, dict) else sim_ctx.get("enable_camera_height_map")
        lines.append(
            f"- **Sim Context**: `camera_height_map={chm_on}`, `dt={sim_ctx.get('sim_dt')}`, "
            f"`torque_scale={sim_ctx.get('torque_scale')}`"
        )

    # Heightmap accuracy summary
    pol_hm = data.get("policy_hm")
    tru_hm = data.get("truth_hm")
    if pol_hm is not None:
        valid_ratio = float(np.mean(pol_hm[:, 1, :, :] < 0.5)) * 100.0
        hm_line = f"- **Policy HM**: `{pol_hm.shape[2]}x{pol_hm.shape[3]}`, valid `{valid_ratio:.1f}%`"
        if tru_hm is not None:
            ov = data["has_world_pose"][:, None, None] & (pol_hm[:, 1] < 0.5) & (tru_hm[:, 1] < 0.5)
            if np.any(ov):
                diff = np.abs(pol_hm[:, 0][ov] - tru_hm[:, 0][ov])
                hm_line += f" · vs Truth MAE `{float(np.mean(diff))*100:.2f} cm`, max `{float(np.max(diff))*100:.2f} cm`"
        lines.append(hm_line)

    # Foot clearance quick table
    if np.any(np.isfinite(data["foot_clearance_z"])):
        lines.extend(["", "## Foot Clearance & Contact", "", "| Foot | Min Clear (cm) | Max Clear (cm) | Contact Duty | Max Pen (mm) |", "|---|---:|---:|---:|---:|"])
        for fi, tag in enumerate(GO2_FEET):
            cz = data["foot_clearance_z"][:, fi]
            ic = data["foot_in_contact"][:, fi]
            pn = data["foot_penetration"][:, fi]
            cmin = f"{float(np.nanmin(cz))*100:.1f}" if np.any(np.isfinite(cz)) else "-"
            cmax = f"{float(np.nanmax(cz))*100:.1f}" if np.any(np.isfinite(cz)) else "-"
            duty = f"{float(np.nanmean(ic))*100:.0f}%" if np.any(np.isfinite(ic)) else "-"
            pmax = f"{float(np.nanmax(pn))*1000:.1f}" if np.any(np.isfinite(pn)) else "-"
            lines.append(f"| {tag} | {cmin} | {cmax} | {duty} | {pmax} |")

    # Non-foot collision episode table
    if episodes:
        lines.extend(
            [
                "",
                "## Non-Foot Contact Episodes (jump to `t_s`)",
                "",
                "| # | `t_s` (s) | `t_run_s` | Min Dist (mm) | Top Pair |",
                "|---:|---|---|---:|---|",
            ]
        )
        for ei, ep in enumerate(episodes[:25], start=1):
            top_pair = max(ep["pair_counts"].items(), key=lambda kv: kv[1])[0] if ep["pair_counts"] else "-"
            t_span = (
                f"{ep['start_t_s']:.2f}"
                if abs(ep["end_t_s"] - ep["start_t_s"]) < 0.025
                else f"{ep['start_t_s']:.2f}–{ep['end_t_s']:.2f}"
            )
            tr_span = f"{ep['start_t_run_s']:.2f}s"
            lines.append(f"| {ei} | `{t_span}` | {tr_span} | {ep['min_dist_m']*1000:.1f} | `{top_pair}` |")
        if len(episodes) > 25:
            lines.append(f"\n_({len(episodes) - 25} more episodes omitted)_")
    else:
        lines.extend(["", "## Non-Foot Contacts", "", "None detected in this slice."])

    return "\n".join(lines) + "\n"


def _log_scalar_columns(
    stream: rr.RecordingStream,
    path: str,
    t_s: np.ndarray,
    values: np.ndarray,
    color: list[int],
    name: str,
    width: float = 1.9,
) -> None:
    vals = np.asarray(values, dtype=np.float64)
    if not np.any(np.isfinite(vals)):
        return
    stream.log(path, rr.SeriesLines(colors=[color], names=[name], widths=[width]), static=True, strict=True)
    stream.send_columns(
        path,
        indexes=[rr.TimeColumn("recording", duration=t_s)],
        columns=rr.Scalars.columns(scalars=vals),
        strict=True,
    )


def export_to_rrd(
    data: dict[str, Any],
    rrd_path: Path,
    *,
    camera: str = "follow",
    bg_theme: str = "dark",
    hm_hz: float = 15.0,
) -> None:
    rrd_path.parent.mkdir(parents=True, exist_ok=True)
    t_s = np.asarray(data["t_s"], dtype=np.float64)
    n = len(t_s)
    if n == 0:
        raise ValueError("Cannot export empty replay (0 frames)")

    # Visual base trajectory (uses body_poses[:, 0, :3], which has graceful fallback for legacy logs)
    body_poses = data["body_poses"]  # [N, n_bodies, 7] float32: xpos[3], xquat_wxyz[4]
    vis_base_pos = body_poses[:, 0, :3].astype(np.float64)
    valid_bp = np.all(np.isfinite(vis_base_pos), axis=1)

    if np.any(valid_bp):
        vp = vis_base_pos[valid_bp]
        free_center = (
            float(0.5 * (np.min(vp[:, 0]) + np.max(vp[:, 0]))),
            float(0.5 * (np.min(vp[:, 1]) + np.max(vp[:, 1]))),
            float(np.median(vp[:, 2])),
        )
        free_span = float(max(np.ptp(vp[:, 0]), np.ptp(vp[:, 1]), 2.5))
    else:
        free_center = (0.0, 0.0, 0.35)
        free_span = 3.5

    has_experts = data["expert_weights"].shape[1] > 0
    has_policy_hm = data["policy_hm"] is not None
    has_truth_hm = data["truth_hm"] is not None

    blueprint = build_sim_blueprint(
        camera=camera,
        bg_theme=bg_theme,
        has_experts=has_experts,
        has_policy_hm=has_policy_hm,
        has_truth_hm=has_truth_hm,
        free_center=free_center,
        free_span=free_span,
    )

    recording_id = f"go2_sim_{_slug(data['title'])}"
    stream = rr.RecordingStream(
        "go2_mujoco_replay",
        recording_id=recording_id,
        batcher_config=rr.ChunkBatcherConfig(flush_tick=5.0, flush_num_bytes=32 * 1024 * 1024, flush_num_rows=32768),
    )
    stream.save(rrd_path, default_blueprint=blueprint)

    bar = _StageProgress(f"[3/4] Writing .rrd ({rrd_path.name})", total=100)

    # 1. Coordinate convention & summary doc
    stream.log("/world", rr.ViewCoordinates.FLU, static=True, strict=True)
    stream.log(
        "/info/summary",
        rr.TextDocument(_build_summary_markdown(data), media_type=rr.MediaType.MARKDOWN),
        static=True,
        strict=True,
    )

    # 2. Static MuJoCo terrain + static Go2 V25 visual & collision geometries
    bar.update(5, "static scene & robot")
    _log_static_terrain(
        stream,
        data["scene_3d"],
        data["meshes_bytes"],
        vis_base_pos[valid_bp] if np.any(valid_bp) else np.zeros((0, 3)),
        bg_theme=bg_theme,
    )
    _log_static_robot_geoms(stream, data["scene_3d"], data["meshes_bytes"])
    bar.update(18, "body transforms")

    # 3. Articulated 50 Hz transforms for every robot body (visual + collision) via send_columns
    time_col = [rr.TimeColumn("recording", duration=t_s)]
    for bi, rb in enumerate(data["scene_3d"]["robot_bodies"]):
        bname = rb["name"]
        poses_b = body_poses[:, bi, :]  # [N, 7]
        ok = np.all(np.isfinite(poses_b), axis=1)
        if not np.any(ok):
            continue
        t_ok = [rr.TimeColumn("recording", duration=t_s[ok])]
        trans = np.ascontiguousarray(poses_b[ok, 0:3], dtype=np.float32)
        quats = _wxyz_to_xyzw(poses_b[ok, 3:7])
        cols = rr.Transform3D.columns(translation=trans, quaternion=quats)
        stream.send_columns(f"/world/robot/{bname}", indexes=t_ok, columns=cols, strict=True)
        if any(g["is_collision"] for g in rb["geoms"]):
            stream.send_columns(f"/world/robot_collision/{bname}", indexes=t_ok, columns=cols, strict=True)

    # 4. Smooth orbital follow anchor (/world/follow) matching RA's smoothing behavior
    follow_pts = np.zeros((n, 3), dtype=np.float32)
    prev_f: np.ndarray | None = None
    for i in range(n):
        raw = vis_base_pos[i]
        if not np.all(np.isfinite(raw)):
            follow_pts[i] = prev_f if prev_f is not None else np.array([0.0, 0.0, 0.35], dtype=np.float32)
            continue
        if prev_f is None or float(np.linalg.norm(raw - prev_f)) >= FOLLOW_SNAP_JUMP_M:
            sm = raw.copy()
        else:
            sm = np.array(
                [
                    prev_f[0] + FOLLOW_ALPHA_XY * (raw[0] - prev_f[0]),
                    prev_f[1] + FOLLOW_ALPHA_XY * (raw[1] - prev_f[1]),
                    prev_f[2] + FOLLOW_ALPHA_Z * (raw[2] - prev_f[2]),
                ],
                dtype=np.float64,
            )
        prev_f = sm
        follow_pts[i] = sm.astype(np.float32)

    stream.send_columns(
        "/world/follow",
        indexes=time_col,
        columns=rr.Transform3D.columns(translation=follow_pts),
        strict=True,
    )

    # 5. World base trajectory (static full ribbon + start/end + temporal recent ribbon + heading/cmd arrows)
    has_world_any = bool(np.any(data["has_world_pose"]))
    if has_world_any and np.sum(valid_bp) >= 2:
        full_strips, full_cols = _gradient_strips(
            vis_base_pos, (78, 124, 156), (98, 174, 152), (196, 212, 132), chunk_points=12
        )
        if full_strips:
            stream.log(
                "/world/trajectory/history",
                rr.LineStrips3D(full_strips, colors=full_cols, radii=0.0045),
                static=True,
                strict=True,
            )
        vp = vis_base_pos[valid_bp]
        stream.log(
            "/world/trajectory/endpoints",
            rr.Points3D(
                [vp[0].astype(np.float32), vp[-1].astype(np.float32)],
                radii=[0.04, 0.04],
                colors=[[152, 195, 121], [224, 108, 117]],
                labels=["Start", "End"],
                show_labels=True,
            ),
            static=True,
            strict=True,
        )

    # Temporal heading arrow, cmd_vel arrow, recent base trail, and recent 4-foot swing trails
    dur = float(t_s[-1] - t_s[0]) if n >= 2 else 0.0
    approx_hz = (n - 1) / dur if dur > 1e-6 else 50.0
    trail_stride = max(1, int(round(approx_hz / 10.0)))
    arrow_stride = max(1, int(round(approx_hz / 15.0)))
    recent_window_s = 3.0
    foot_trail_window_s = 1.2

    # Reconstruct visual 4-foot positions (exact world if has_world, else shifted by vis_base_pos)
    foot_pos_vis = data["foot_pos_world"].copy()
    if not has_world_any:
        # Fallback: place feet in visual frame from base_pos_vis + R(quat) @ foot_pos_base -> approximate using foot_pos_level + yaw
        # Better: compute directly from body_poses of *_calf or foot_pos_level around vis_base_pos
        for i in range(n):
            yaw = float(data["body_rpy"][i, 2]) if math.isfinite(float(data["body_rpy"][i, 2])) else 0.0
            cy, sy = math.cos(yaw), math.sin(yaw)
            for fi in range(4):
                pl = data["foot_pos_level"][i, fi]
                if np.all(np.isfinite(pl)) and np.all(np.isfinite(vis_base_pos[i])):
                    foot_pos_vis[i, fi, 0] = vis_base_pos[i, 0] + cy * pl[0] - sy * pl[1]
                    foot_pos_vis[i, fi, 1] = vis_base_pos[i, 1] + sy * pl[0] + cy * pl[1]
                    foot_pos_vis[i, fi, 2] = vis_base_pos[i, 2] + pl[2]

    for i in range(0, n, arrow_stride):
        if not np.all(np.isfinite(vis_base_pos[i])):
            continue
        yaw = float(data["body_rpy"][i, 2]) if math.isfinite(float(data["body_rpy"][i, 2])) else 0.0
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float32)
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float32)
        origin = vis_base_pos[i].astype(np.float32) + np.array([0.0, 0.0, 0.04], dtype=np.float32)

        origins = [origin]
        vectors = [fwd * 0.42]
        colors = [[229, 192, 123]]

        cmd = data["cmd_vel_policy"][i]
        if math.isfinite(float(cmd[0])) and math.isfinite(float(cmd[1])):
            cmd_vec = fwd * float(cmd[0]) + left * float(cmd[1])
            if float(np.linalg.norm(cmd_vec)) > 0.02:
                origins.append(origin + np.array([0.0, 0.0, 0.06], dtype=np.float32))
                vectors.append(cmd_vec * 0.45)
                colors.append([86, 182, 194])

        stream.set_time("recording", duration=float(t_s[i]))
        stream.log(
            "/world/trajectory/heading",
            rr.Arrows3D(origins=origins, vectors=vectors, colors=colors, radii=0.011),
            strict=True,
        )

    bar.update(32, "trajectories")
    for i in range(0, n, trail_stride):
        t_cur = float(t_s[i])
        stream.set_time("recording", duration=t_cur)
        if has_world_any:
            j0 = int(np.searchsorted(t_s, t_cur - recent_window_s, side="left"))
            if i - j0 >= 2:
                r_strips, r_cols = _gradient_strips(
                    vis_base_pos[j0 : i + 1], (78, 156, 108), (132, 214, 134), (186, 248, 152), chunk_points=6
                )
                if r_strips:
                    stream.log(
                        "/world/trajectory/recent",
                        rr.LineStrips3D(r_strips, colors=r_cols, radii=0.0085),
                        strict=True,
                    )

        # 4-foot recent 3D swing ribbons
        f0 = int(np.searchsorted(t_s, t_cur - foot_trail_window_s, side="left"))
        if i - f0 >= 2:
            f_strips = []
            f_cols = []
            for fi, tag in enumerate(GO2_FEET):
                pts_f = foot_pos_vis[f0 : i + 1, fi, :]
                ok_f = np.all(np.isfinite(pts_f), axis=1)
                if np.sum(ok_f) >= 2:
                    f_strips.append(pts_f[ok_f].astype(np.float32))
                    f_cols.append(FOOT_COLORS[tag])
            if f_strips:
                stream.log(
                    "/world/trajectory/feet",
                    rr.LineStrips3D(f_strips, colors=f_cols, radii=0.004),
                    strict=True,
                )

    # 6. Per-frame 4-foot status markers + exact 3D non-foot collision points
    bar.update(45, "feet & contacts")
    prev_had_nonfoot = False
    contact_pts_map = data["contact_points_by_frame"]
    foot_prog_step = max(1, n // 25)
    for i in range(n):
        if i % foot_prog_step == 0:
            bar.update(45 + int(25 * i / max(1, n)), "feet & contacts")
        stream.set_time("recording", duration=float(t_s[i]))

        # Foot contact / clearance color-coded spheres
        f_pts = []
        f_cols = []
        f_labels = []
        for fi, tag in enumerate(GO2_FEET):
            p = foot_pos_vis[i, fi]
            if not np.all(np.isfinite(p)):
                continue
            sd = float(data["foot_signed_dist"][i, fi])
            cz = float(data["foot_clearance_z"][i, fi])
            ic = float(data["foot_in_contact"][i, fi])
            ff = float(data["foot_force_raw"][i, fi])
            if math.isfinite(sd) and sd < -0.003:
                col = [245, 85, 85]        # penetration (red)
            elif (math.isfinite(ic) and ic > 0.5) or (math.isfinite(ff) and ff > 15.0):
                col = [110, 220, 120]      # contact (green)
            elif math.isfinite(cz) and cz <= 0.03:
                col = [245, 200, 75]       # low swing clearance (yellow)
            else:
                col = [90, 195, 245]       # swing (cyan)
            f_pts.append(p.astype(np.float32))
            f_cols.append(col)
            lbl = f"{tag}" + (f" {cz*100:.1f}cm" if math.isfinite(cz) else "")
            f_labels.append(lbl)
        if f_pts:
            stream.log(
                "/world/feet/status",
                rr.Points3D(f_pts, radii=0.025, colors=f_cols, labels=f_labels, show_labels=False),
                strict=True,
            )

        # Non-foot collision 3D markers (appear on hit frames, clear immediately after)
        cpts = contact_pts_map.get(i)
        if cpts:
            pts = np.asarray([c["pos"] for c in cpts], dtype=np.float32)
            lbls = [f"{c['pair']} ({float(c['dist'])*1000:.1f}mm)" for c in cpts]
            stream.log(
                "/world/contacts/nonfoot",
                rr.Points3D(
                    pts,
                    radii=0.036,
                    colors=np.tile(np.array([255, 62, 62], dtype=np.uint8), (len(cpts), 1)),
                    labels=lbls,
                    show_labels=True,
                ),
                strict=True,
            )
            prev_had_nonfoot = True
        elif prev_had_nonfoot:
            stream.log(
                "/world/contacts/nonfoot",
                rr.Points3D(np.empty((0, 3), dtype=np.float32)),
                strict=True,
            )
            prev_had_nonfoot = False

    # 7. 3D & 2D Policy Heightmap (+ Ground-Truth Heightmap comparison)
    pol_hm = data.get("policy_hm")
    tru_hm = data.get("truth_hm")
    hm_geom = data.get("hm_geom") or {}
    if pol_hm is not None or tru_hm is not None:
        hm_w = int(hm_geom.get("width", pol_hm.shape[2] if pol_hm is not None else tru_hm.shape[2]))
        origin_x, origin_y = float(hm_geom.get("origin_xy", [-0.5, -0.5])[0]), float(hm_geom.get("origin_xy", [-0.5, -0.5])[1])
        res = float(hm_geom.get("resolution", 0.1))
        lx = origin_x + res * np.arange(hm_w, dtype=np.float64)[:, None]  # [W, 1]
        ly = origin_y + res * np.arange(11, dtype=np.float64)[None, :]    # [1, 11]
        hm_stride = max(1, int(round(approx_hz / max(1.0, float(hm_hz)))))

        # Static 2D robot-center indicator box on the egocentric heightmap views (front=UP, left=LEFT)
        cx_idx = int(round((0.0 - origin_x) / res))
        cy_idx = int(round((0.0 - origin_y) / res))
        if 0 <= cx_idx < hm_w and 0 <= cy_idx < 11:
            row_center = float(hm_w - 1 - cx_idx)
            col_center = float(11 - 1 - cy_idx)
            center_box = rr.Boxes2D(
                mins=[[col_center, row_center]],
                sizes=[[1.0, 1.0]],
                colors=[[245, 248, 255]],
                labels=["Go2"],
                show_labels=False,
            )
            if pol_hm is not None:
                stream.log("/heightmap_2d/policy/robot_center", center_box, static=True, strict=True)
            if pol_hm is not None and tru_hm is not None:
                stream.log("/heightmap_2d/error/robot_center", center_box, static=True, strict=True)

        hm_indices = range(0, n, hm_stride)
        hm_total = max(1, len(hm_indices))
        for hi, i in enumerate(hm_indices):
            if hi % max(1, hm_total // 20) == 0:
                bar.update(70 + int(20 * hi / hm_total), "heightmaps")
            if not np.all(np.isfinite(vis_base_pos[i])):
                continue
            bx, by, bz = float(vis_base_pos[i, 0]), float(vis_base_pos[i, 1]), float(vis_base_pos[i, 2])
            yaw = float(data["body_rpy"][i, 2]) if math.isfinite(float(data["body_rpy"][i, 2])) else 0.0
            cy, sy = math.cos(yaw), math.sin(yaw)
            wx = bx + cy * lx - sy * ly  # [W, 11]
            wy = by + sy * lx + cy * ly  # [W, 11]

            stream.set_time("recording", duration=float(t_s[i]))
            if pol_hm is not None:
                pe = pol_hm[i, 0]
                pm = pol_hm[i, 1]
                valid = (pm < 0.5) & np.isfinite(pe)
                if np.any(valid):
                    pts_p = np.column_stack((wx[valid], wy[valid], bz + pe[valid])).astype(np.float32)
                    cols_p = _elevation_colors(pe[valid], z_min=-0.65, z_max=0.55)
                    stream.log(
                        "/world/heightmap/policy_valid",
                        rr.Points3D(pts_p, radii=0.017, colors=cols_p),
                        strict=True,
                    )
                else:
                    stream.log("/world/heightmap/policy_valid", rr.Points3D(np.empty((0, 3), dtype=np.float32)), strict=True)

                miss = pm >= 0.5
                if np.any(miss):
                    pts_m = np.column_stack((wx[miss], wy[miss], np.full(int(np.sum(miss)), bz - 0.32))).astype(np.float32)
                    stream.log(
                        "/world/heightmap/policy_missing",
                        rr.Points3D(pts_m, radii=0.009, colors=[165, 45, 65]),
                        strict=True,
                    )
                else:
                    stream.log("/world/heightmap/policy_missing", rr.Points3D(np.empty((0, 3), dtype=np.float32)), strict=True)

                img_pol = _render_hm_2d_policy(pe, pm)
                stream.log("/heightmap_2d/policy", rr.Image(img_pol), strict=True)

            if tru_hm is not None and bool(data["has_world_pose"][i]):
                te = tru_hm[i, 0]
                tm = tru_hm[i, 1]
                valid_t = (tm < 0.5) & np.isfinite(te)
                if np.any(valid_t):
                    pts_t = np.column_stack((wx[valid_t], wy[valid_t], bz + te[valid_t])).astype(np.float32)
                    stream.log(
                        "/world/heightmap/truth_valid",
                        rr.Points3D(pts_t, radii=0.014, colors=[86, 215, 200]),
                        strict=True,
                    )
                if pol_hm is not None:
                    img_err = _render_hm_2d_error(pol_hm[i, 0], pol_hm[i, 1], te, tm)
                    stream.log("/heightmap_2d/error", rr.Image(img_err), strict=True)

    bar.update(92, "scalar series")
    # 8. Synchronized 50 Hz scalar time-series via send_columns
    # 8a. Velocity (cmd vs actual, RA exact paths & palette)
    cmd_vel = data["cmd_vel_policy"]
    bvb = data["base_vel_body"]
    gyro_z = data["body_gyro"][:, 2]
    vel_payloads = (
        cmd_vel[:, 0],
        bvb[:, 0],
        cmd_vel[:, 1],
        bvb[:, 1],
        cmd_vel[:, 2],
        gyro_z,
    )
    for (path, color, name, width), arr in zip(VELOCITY_SERIES, vel_payloads, strict=True):
        _log_scalar_columns(stream, path, t_s, arr, color, name, width)

    # 8b. SkillMoE expert weights (RA exact paths & palette)
    if has_experts:
        w = data["expert_weights"]
        names = data["expert_names"]
        for k in range(w.shape[1]):
            ename = names[k] if k < len(names) else f"expert_{k}"
            path = f"/motion/policy_selection/weights/e{k}_{_slug(ename)}"
            color = EXPERT_SERIES_COLORS[k % len(EXPERT_SERIES_COLORS)]
            _log_scalar_columns(stream, path, t_s, w[:, k], color, ename, 2.0)

    # 8c. Foot clearance Z, 3D signed distance, level Z, forces, and non-foot hits
    for fi, tag in enumerate(GO2_FEET):
        col = FOOT_COLORS[tag]
        _log_scalar_columns(stream, f"/feet/clearance_z/{tag}", t_s, data["foot_clearance_z"][:, fi], col, f"{tag} clear_z", 1.9)
        _log_scalar_columns(stream, f"/feet/signed_dist/{tag}", t_s, data["foot_signed_dist"][:, fi], col, f"{tag} signed_d", 1.9)
        _log_scalar_columns(stream, f"/feet/level_z/{tag}", t_s, data["foot_pos_level"][:, fi, 2], col, f"{tag} z_level", 1.9)
        ff = data["foot_force_raw"][:, fi]
        if np.any(np.isfinite(ff)) and float(np.nanmax(np.abs(ff))) > 1e-3:
            _log_scalar_columns(stream, f"/feet/contacts/force_{tag}", t_s, ff, col, f"{tag} force (N)", 1.6)
    _log_scalar_columns(
        stream,
        "/feet/contacts/nonfoot_hits",
        t_s,
        data["nonfoot_contact_count"].astype(np.float64),
        [255, 72, 72],
        "nonfoot_contact_count",
        2.4,
    )

    # 8d. Attitude (Roll / Pitch / Tilt deg) & Base Height / Terrain Z / AGL
    rpy_deg = np.degrees(data["body_rpy"])
    tilt_deg = compute_tilt_deg(data["body_quat_wxyz"], data["body_rpy"])
    _log_scalar_columns(stream, "/body/attitude/roll_deg", t_s, rpy_deg[:, 0], [97, 175, 239], "roll (deg)", 1.9)
    _log_scalar_columns(stream, "/body/attitude/pitch_deg", t_s, rpy_deg[:, 1], [229, 192, 123], "pitch (deg)", 1.9)
    _log_scalar_columns(stream, "/body/attitude/tilt_deg", t_s, tilt_deg, [224, 108, 117], "tilt (deg)", 2.1)

    base_z = data["base_pos_world"][:, 2]
    tz_base = data["terrain_z_under_base"]
    agl = base_z - tz_base
    _log_scalar_columns(stream, "/body/height/base_z", t_s, base_z, [97, 175, 239], "base_z (m)", 2.0)
    _log_scalar_columns(stream, "/body/height/terrain_z", t_s, tz_base, [152, 195, 121], "terrain_z (m)", 1.8)
    _log_scalar_columns(stream, "/body/height/base_agl", t_s, agl, [229, 192, 123], "base AGL (m)", 2.0)

    # 8e. Per-leg peak torque, tracking error, and joint velocity (compact & clear)
    tau_hw = data["tau_hw"]
    dq_hw = data["dq_hw"]
    track_err_pol = np.abs(data["q_des_policy"] - data["q_policy"])
    if not np.any(np.isfinite(track_err_pol)):
        track_err_pol = np.abs(data["lowcmd_q_policy"] - data["q_policy"])
    # Map policy-order tracking error into hardware leg slices (FR=0..2, FL=3..5, RR=6..8, RL=9..11)
    for fi, tag in enumerate(GO2_FEET):
        col = FOOT_COLORS[tag]
        sl = slice(3 * fi, 3 * fi + 3)
        tau_leg = np.nanmax(np.abs(tau_hw[:, sl]), axis=1) if np.any(np.isfinite(tau_hw[:, sl])) else np.full(n, math.nan)
        dq_leg = np.nanmax(np.abs(dq_hw[:, sl]), axis=1) if np.any(np.isfinite(dq_hw[:, sl])) else np.full(n, math.nan)
        _log_scalar_columns(stream, f"/joints/torque_leg_max/{tag}", t_s, tau_leg, col, f"{tag} max |tau|", 1.8)
        _log_scalar_columns(stream, f"/joints/vel_leg_max/{tag}", t_s, dq_leg, col, f"{tag} max |dq|", 1.8)
    if np.any(np.isfinite(track_err_pol)):
        err_max = np.nanmax(track_err_pol, axis=1)
        err_mean = np.nanmean(track_err_pol, axis=1)
        _log_scalar_columns(stream, "/joints/track_err_leg_max/max", t_s, err_max, [224, 108, 117], "max |q_des - q|", 2.0)
        _log_scalar_columns(stream, "/joints/track_err_leg_max/mean", t_s, err_mean, [97, 175, 239], "mean |q_des - q|", 1.8)

    bar.update(98, "flushing")
    stream.flush()
    sz_mb = rrd_path.stat().st_size / (1024 * 1024)
    bar.finish(f"{sz_mb:.2f} MiB")


# ---------------------------------------------------------------------------
# Rerun viewer launcher (native desktop or browser web viewer)
# ---------------------------------------------------------------------------
def _find_rerun_cli() -> Path:
    try:
        pkg = distribution("rerun-sdk")
        for item in pkg.files or []:
            if item.parts[-2:] == ("rerun_cli", "rerun"):
                p = Path(pkg.locate_file(item))
                if os.access(p, os.X_OK):
                    return p
    except Exception:
        pass
    sibling = Path(sys.executable).resolve().parent / "rerun"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return sibling
    found = shutil.which("rerun")
    if found:
        return Path(found)
    raise RuntimeError("Could not locate native `rerun` CLI binary.")


def _pick_free_port(preferred: int, max_tries: int = 50) -> int:
    """Return `preferred` if available on 127.0.0.1, else pick the next free port."""
    if preferred <= 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])
    for port in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _launch_viewer(rrd_path: Path, *, web: bool, web_port: int, wait: bool) -> None:
    cli = _find_rerun_cli()
    env = dict(os.environ)
    env["CI"] = "1"
    env.pop("FORCE_RERUN_ANALYTICS", None)

    if web:
        chosen_port = _pick_free_port(web_port)
        cmd = [
            str(cli),
            "--serve-web",
            "--bind",
            "127.0.0.1",
            "--web-viewer-port",
            str(chosen_port),
            "--port",
            "0",
            str(rrd_path),
        ]
        print(f"[replay_sim_rerun] Serving Rerun web viewer at http://127.0.0.1:{chosen_port} (Ctrl+C to stop)")
        subprocess.run(cmd, env=env, check=False)
        return

    # Use ephemeral local gRPC port (--port 0) so multiple Rerun windows can run side-by-side without colliding on 9876.
    cmd = [str(cli), "--bind", "127.0.0.1", "--port", "0", str(rrd_path)]
    print(f"[replay_sim_rerun] Opening Rerun Viewer: {rrd_path}")
    if wait:
        subprocess.run(cmd, env=env, check=False)
    else:
        subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Replay Go2 MuJoCo simulation logs or closed-loop bundle clips in an RA-style Rerun UI."
    )
    p.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Path to raw run_data_* log (dir or CSV) OR an extracted bundle clip directory.",
    )
    p.add_argument("--log", default=None, help="Explicit path to raw run_data_* log (dir or CSV).")
    p.add_argument("--clip", default=None, help="Explicit path to an extracted bundle clip directory.")
    p.add_argument(
        "--latest",
        action="store_true",
        help=f"Automatically pick the newest run_data_*.csv under --logs-root (default: {DEFAULT_LOGS_ROOT}).",
    )
    p.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT), help="Root directory searched by --latest.")
    p.add_argument("--scene", default=None, help="Override MuJoCo scene XML (path or filename under unitree_robots/go2/).")
    p.add_argument("--slice-start", type=float, default=None, help="Start time in log t_run_s (seconds, raw log mode).")
    p.add_argument("--slice-end", type=float, default=None, help="End time in log t_run_s (seconds, raw log mode).")
    p.add_argument("--rrd", default=None, help="Output .rrd path (default: debug_data/rerun_cache/<name>.rrd).")
    p.add_argument("--camera", choices=("follow", "free"), default="follow", help="Initial active 3D view tab.")
    p.add_argument("--bg", choices=("dark", "light"), default="dark", help="3D viewport background & floor theme (default: dark).")
    p.add_argument("--hm-hz", type=float, default=15.0, help="Heightmap 3D/2D logging rate in Hz (default: 15).")
    p.add_argument("--no-truth-hm", action="store_true", help="Skip MuJoCo ground-truth heightmap raycast.")
    p.add_argument("--no-open", action="store_true", help="Export .rrd only; do not launch Rerun viewer.")
    p.add_argument("--rebuild", action="store_true", help="Force rebuild .rrd even if a matching cached .rrd exists.")
    p.add_argument("--web", action="store_true", help="Open via Rerun web viewer (--serve-web) instead of desktop GUI.")
    p.add_argument("--web-port", type=int, default=9092, help="Port for --web mode (default: 9092).")
    p.add_argument("--wait", action="store_true", help="Keep script attached until the desktop Rerun window exits.")
    return p.parse_args(argv)


def _compute_cache_key(
    mode: str,
    target_path: Path,
    args: argparse.Namespace,
) -> tuple[str, dict[str, Any]]:
    """Build cache key + default title without reading the whole CSV."""
    src_files: list[dict[str, Any]] = []
    if mode == "clip":
        title = target_path.name
        meta_p = target_path / "clip_meta.json"
        if meta_p.is_file():
            try:
                title = str(json.loads(meta_p.read_text(encoding="utf-8")).get("clip_id") or title)
            except Exception:
                pass
        for rel in ("telemetry_50hz.npz", "elevation_slice.npz", "sim_context/policy_provenance.json"):
            fp = target_path / rel
            if fp.is_file():
                st = fp.stat()
                src_files.append({"path": str(fp.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    else:
        paths = resolve_log_paths(target_path)
        title = paths["stem"]
        for k in ("csv_path", "metadata_path"):
            fp = paths.get(k)
            if fp is not None and fp.is_file():
                st = fp.stat()
                src_files.append({"path": str(fp.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns})

    sim_cfg_p = MUJOCO_REPO_ROOT / "simulate" / "config.yaml"
    script_sig = {
        "replay_mtime_ns": SCRIPT_PATH.stat().st_mtime_ns,
        "probe_mtime_ns": PROBE_CPP_PATH.stat().st_mtime_ns if PROBE_CPP_PATH.is_file() else 0,
        "sim_cfg_mtime_ns": sim_cfg_p.stat().st_mtime_ns if (args.scene is None and sim_cfg_p.is_file()) else 0,
    }
    key = {
        "cache_v": 2,
        "mode": mode,
        "sources": src_files,
        "scene": args.scene,
        "slice_start": args.slice_start,
        "slice_end": args.slice_end,
        "camera": args.camera,
        "bg": args.bg,
        "hm_hz": float(args.hm_hz),
        "no_truth_hm": bool(args.no_truth_hm),
        "script_sig": script_sig,
    }
    return title, key


def main(argv: list[str] | None = None) -> int:
    t_total0 = time.perf_counter()
    args = parse_args(argv)

    # Resolve input target before doing heavy CSV / MuJoCo work so cache hits are instant
    mode: str
    resolved_target: Path
    if args.clip:
        mode = "clip"
        resolved_target = Path(args.clip).expanduser().resolve()
    elif args.log:
        mode = "raw"
        resolved_target = Path(args.log).expanduser().resolve()
    elif args.target:
        tpath = Path(args.target).expanduser().resolve()
        if tpath.is_dir() and (tpath / "telemetry_50hz.npz").is_file():
            mode = "clip"
        else:
            mode = "raw"
        resolved_target = tpath
    elif args.latest:
        mode = "raw"
        resolved_target = find_latest_log_csv(Path(args.logs_root).expanduser().resolve())
        print(f"[replay_sim_rerun] Latest log: {resolved_target}", file=sys.stderr, flush=True)
    else:
        print("ERROR: Provide a log/clip path, --log, --clip, or --latest. Run with -h for help.", file=sys.stderr)
        return 2

    title, cache_key = _compute_cache_key(mode, resolved_target, args)
    if args.rrd:
        rrd_path = Path(args.rrd).expanduser().resolve()
    else:
        suffix = ""
        if args.slice_start is not None or args.slice_end is not None:
            s0 = "0" if args.slice_start is None else f"{args.slice_start:g}"
            s1 = "end" if args.slice_end is None else f"{args.slice_end:g}"
            suffix += f"_{s0}s_{s1}s"
        if args.bg != "dark":
            suffix += f"_{args.bg}"
        rrd_path = (DEFAULT_RRD_DIR / f"{_slug(title)}{suffix}.rrd").resolve()

    cache_meta_path = rrd_path.with_suffix(rrd_path.suffix + ".cache.json")
    cache_hit = False
    if not args.rebuild and rrd_path.is_file() and cache_meta_path.is_file():
        try:
            cached = json.loads(cache_meta_path.read_text(encoding="utf-8"))
            if cached == cache_key:
                cache_hit = True
        except Exception:
            cache_hit = False

    if cache_hit:
        sz_mb = rrd_path.stat().st_size / (1024 * 1024)
        print(
            f"[cache] Reusing cached .rrd ({sz_mb:.2f} MiB, pass --rebuild to regenerate): {rrd_path}",
            file=sys.stderr,
            flush=True,
        )
    else:
        probe_bin = ensure_replay_probe_binary()
        if mode == "clip":
            data = _load_from_clip_dir(resolved_target, args.scene, probe_bin)
        else:
            data = _load_from_raw_log(
                resolved_target, args.scene, args.slice_start, args.slice_end, args.no_truth_hm, probe_bin
            )
        export_to_rrd(data, rrd_path, camera=args.camera, bg_theme=args.bg, hm_hz=args.hm_hz)
        try:
            cache_meta_path.write_text(json.dumps(cache_key, indent=2), encoding="utf-8")
        except OSError:
            pass
        sz_mb = rrd_path.stat().st_size / (1024 * 1024)
        print(
            f"[4/4] Ready in {time.perf_counter() - t_total0:.1f}s: {rrd_path} ({sz_mb:.2f} MiB)",
            file=sys.stderr,
            flush=True,
        )

    if not args.no_open:
        if not args.web and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            print(
                "[replay_sim_rerun] No DISPLAY/WAYLAND_DISPLAY detected; skipped desktop launch. "
                f"Open manually with: rerun {rrd_path}  (or rerun with --web)",
                file=sys.stderr,
            )
        else:
            _launch_viewer(rrd_path, web=args.web, web_port=args.web_port, wait=args.wait)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
