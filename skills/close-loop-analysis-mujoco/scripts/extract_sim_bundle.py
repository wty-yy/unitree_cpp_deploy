#!/usr/bin/env python3
"""Extract video-free, high-precision MuJoCo simulation closed-loop diagnostic bundles.

Supports two CLI modes:
  1. Multi-clip spec mode:
     python3 skills/close-loop-analysis-mujoco/scripts/extract_sim_bundle.py \
         --spec clips_spec.json --out-dir debug_data/<bundle> [--include-meshes] [--no-truth-hm] [--overwrite]

  2. Quick single-clip mode:
     python3 skills/close-loop-analysis-mujoco/scripts/extract_sim_bundle.py \
         --log /path/to/run_data_YYYY-MM-DD_HH-MM-SS [--clip-id clip01] [--scene stairs.xml] \
         [--slice-start 5.0] [--slice-end 25.0] [--core-start 8.0] [--core-end 22.0] \
         [--notes "Factual symptom description"] --out-dir debug_data/<bundle> \
         [--include-meshes] [--no-truth-hm] [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scan_sim_log import (  # noqa: E402
    DEFAULT_JOINT_IDS_MAP,
    DEPLOY_REPO_ROOT,
    GO2_FEET,
    GO2_JOINTS_HW,
    MUJOCO_REPO_ROOT,
    SIMULATE_CONFIG_YAML,
    compute_tilt_deg,
    decode_cmd_vel_from_obs,
    get_col,
    get_prefix_cols,
    load_events,
    load_metadata,
    load_sim_log_csv,
    load_simulate_config,
    quat_wxyz_to_rpy,
    resolve_expert_names,
    resolve_heightmap_geometry,
    resolve_log_paths,
    resolve_scene_xml,
)

PROBE_CPP_PATH = SCRIPT_DIR / "mujoco_replay_probe.cpp"
DEFAULT_MUJOCO_DIR = MUJOCO_REPO_ROOT / "simulate" / "mujoco"
DEPLOY_GO2_CONFIG_YAML = DEPLOY_REPO_ROOT / "deploy" / "robots" / "go2" / "config" / "config.yaml"
BUILD_CACHE_DIR = Path("/tmp/go2_sim_bundle_build")

# Exact struct OutputFrame float64 layout in mujoco_replay_probe.cpp (68 doubles).
OUTPUT_FRAME_DOUBLES = 68


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def _git_info(repo_dir: Path) -> dict[str, Any]:
    if not (repo_dir / ".git").exists():
        return {"present": False, "path": str(repo_dir)}
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {
            "present": True,
            "commit": commit,
            "branch": branch,
            "dirty": bool(status),
        }
    except Exception:
        return {"present": False, "path": str(repo_dir)}


def ensure_replay_probe_binary(mujoco_dir: Path = DEFAULT_MUJOCO_DIR) -> Path:
    """Auto-compile mujoco_replay_probe.cpp cached by source + mujoco path hash."""
    if not PROBE_CPP_PATH.is_file():
        raise FileNotFoundError(f"Missing probe C++ source: {PROBE_CPP_PATH}")
    mj_resolved = mujoco_dir.expanduser().resolve()
    mj_inc = mj_resolved / "include"
    mj_lib = mj_resolved / "lib"
    if not (mj_inc / "mujoco" / "mujoco.h").is_file():
        raise FileNotFoundError(f"MuJoCo headers not found under {mj_inc}")
    if not any(mj_lib.glob("libmujoco.so*")):
        raise FileNotFoundError(f"libmujoco.so not found under {mj_lib}")

    h = hashlib.sha256()
    h.update(PROBE_CPP_PATH.read_bytes())
    h.update(str(mj_resolved).encode("utf-8"))
    h.update(b"g++ -O3 -std=c++17")
    sha16 = h.hexdigest()[:16]

    BUILD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = BUILD_CACHE_DIR / f"mujoco_replay_probe_{sha16}"
    if bin_path.is_file() and os.access(bin_path, os.X_OK):
        return bin_path

    tmp_bin = BUILD_CACHE_DIR / f".mujoco_replay_probe_{sha16}.{os.getpid()}.tmp"
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        f"-I{mj_inc}",
        str(PROBE_CPP_PATH),
        f"-L{mj_lib}",
        f"-Wl,-rpath,{mj_lib}",
        "-lmujoco",
        "-o",
        str(tmp_bin),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp_bin.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to compile {PROBE_CPP_PATH}:\nCMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr}"
        )
    os.chmod(tmp_bin, 0o755)
    os.replace(tmp_bin, bin_path)
    return bin_path


def central_diff_nonuniform(arr: np.ndarray, t: np.ndarray, max_gap_s: float = 0.2) -> np.ndarray:
    """Gap-aware central finite difference along axis 0 for 1D or 2D arrays."""
    out = np.full_like(arr, math.nan, dtype=np.float64)
    n = arr.shape[0]
    if n < 2:
        return out

    dt = np.diff(t)
    valid_step = np.isfinite(dt) & (dt > 1e-6) & (dt <= max_gap_s)

    for i in range(n):
        has_prev = i > 0 and valid_step[i - 1]
        has_next = i < n - 1 and valid_step[i]
        if has_prev and has_next:
            denom = t[i + 1] - t[i - 1]
            if denom > 1e-6:
                out[i] = (arr[i + 1] - arr[i - 1]) / denom
        elif has_next:
            out[i] = (arr[i + 1] - arr[i]) / dt[i]
        elif has_prev:
            out[i] = (arr[i] - arr[i - 1]) / dt[i - 1]
    return out


def compute_q_des_from_action_raw(
    action_raw: np.ndarray, deploy_cfg: dict[str, Any]
) -> np.ndarray:
    """Replicate isaaclab::JointAction::process_actions: clamp(raw * scale + offset, clip)."""
    n = action_raw.shape[0]
    dof = action_raw.shape[1]
    if dof == 0:
        return np.full((n, 12), math.nan, dtype=np.float64)

    actions_cfg = deploy_cfg.get("actions") if isinstance(deploy_cfg.get("actions"), dict) else {}
    jpa = actions_cfg.get("JointPositionAction")
    if not isinstance(jpa, dict):
        # Pick first dict action term if named differently
        for val in actions_cfg.values():
            if isinstance(val, dict):
                jpa = val
                break
    if not isinstance(jpa, dict):
        return np.full_like(action_raw, math.nan, dtype=np.float64)

    def _to_vec(val: Any, default_val: float) -> np.ndarray:
        if isinstance(val, (int, float)):
            return np.full(dof, float(val), dtype=np.float64)
        if isinstance(val, list) and len(val) == dof:
            return np.asarray([float(x) for x in val], dtype=np.float64)
        return np.full(dof, default_val, dtype=np.float64)

    scale = _to_vec(jpa.get("scale"), 1.0)
    offset_raw = jpa.get("offset", deploy_cfg.get("default_joint_pos"))
    offset = _to_vec(offset_raw, 0.0)
    q_des = action_raw * scale[None, :] + offset[None, :]

    clip_cfg = jpa.get("clip")
    if isinstance(clip_cfg, list) and clip_cfg:
        if isinstance(clip_cfg[0], list) and len(clip_cfg) == dof:
            lo = np.asarray([float(c[0]) for c in clip_cfg], dtype=np.float64)
            hi = np.asarray([float(c[1]) for c in clip_cfg], dtype=np.float64)
            q_des = np.clip(q_des, lo[None, :], hi[None, :])
        elif len(clip_cfg) == 2 and isinstance(clip_cfg[0], (int, float)):
            q_des = np.clip(q_des, float(clip_cfg[0]), float(clip_cfg[1]))
    return q_des


def _resolve_asset_file(
    xml_dir: Path, raw_file: str, subdir_candidates: list[str]
) -> Path | None:
    p = Path(raw_file)
    if p.is_absolute():
        return p.resolve() if p.is_file() else None
    for sub in subdir_candidates:
        cand = (xml_dir / sub / raw_file).resolve() if sub else (xml_dir / raw_file).resolve()
        if cand.is_file():
            return cand
    return None


def _is_robot_xml(root: ET.Element) -> bool:
    if any(True for _ in root.iter("freejoint")):
        return True
    if any(True for _ in root.iter("actuator")):
        return True
    for body in root.iter("body"):
        if body.attrib.get("name") in ("base_link", "base"):
            return True
    return False


def _strip_visual_and_external_meshes(root: ET.Element, strip_meshdir: bool = True) -> set[str]:
    """Remove external <mesh file=...> and visual-only geoms referencing them; preserve inline meshes."""
    stripped_mesh_names: set[str] = set()
    for asset in root.iter("asset"):
        to_remove = []
        for child in list(asset):
            if child.tag == "mesh" and "file" in child.attrib:
                mname = child.attrib.get("name") or Path(child.attrib["file"]).stem
                stripped_mesh_names.add(mname)
                to_remove.append(child)
        for child in to_remove:
            asset.remove(child)

    # Remove visual geoms or any geom referencing a stripped external mesh.
    for parent in root.iter():
        for child in list(parent):
            if child.tag != "geom":
                continue
            cls = child.attrib.get("class", "")
            mesh_ref = child.attrib.get("mesh", "")
            if cls == "visual" or (mesh_ref and mesh_ref in stripped_mesh_names):
                parent.remove(child)

    if strip_meshdir:
        for comp in root.iter("compiler"):
            comp.attrib.pop("meshdir", None)
            comp.attrib.pop("assetdir", None)

    return stripped_mesh_names


def export_scene_package(
    scene_xml_path: Path,
    out_scene_dir: Path,
    include_meshes: bool = False,
) -> dict[str, Any]:
    """Copy verbatim scene + recursive includes + hfields/textures, and build standalone physics-only XML."""
    out_scene_dir.mkdir(parents=True, exist_ok=True)
    scene_xml_path = scene_xml_path.resolve()
    base_dir = scene_xml_path.parent

    copied_files: list[str] = []
    xml_sha256s: dict[str, str] = {}
    included_robot_rel: str | None = None
    included_robot_src: Path | None = None

    # Track global compiler dirs (robot XML often defines meshdir="assets" inherited by scene)
    discovered_meshdirs: list[str] = []
    discovered_texturedirs: list[str] = []
    visited_xmls: set[Path] = set()
    xml_records: list[tuple[Path, Path]] = []  # (src_path, dst_path)

    def _copy_xml_recursive(src_xml: Path, dst_xml: Path) -> None:
        nonlocal included_robot_rel, included_robot_src
        if src_xml in visited_xmls:
            return
        visited_xmls.add(src_xml)
        dst_xml.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_xml, dst_xml)
        rel = str(dst_xml.relative_to(out_scene_dir))
        copied_files.append(rel)
        xml_sha256s[rel] = _sha256_file(dst_xml)
        xml_records.append((src_xml, dst_xml))

        tree = ET.parse(src_xml)
        root = tree.getroot()
        for comp in root.iter("compiler"):
            md = comp.attrib.get("meshdir") or comp.attrib.get("assetdir")
            td = comp.attrib.get("texturedir") or comp.attrib.get("assetdir")
            if md and md not in discovered_meshdirs:
                discovered_meshdirs.append(md)
            if td and td not in discovered_texturedirs:
                discovered_texturedirs.append(td)

        for inc in root.iter("include"):
            inc_file = inc.attrib.get("file", "").strip()
            if not inc_file:
                continue
            inc_src = (src_xml.parent / inc_file).resolve()
            if not inc_src.is_file():
                raise FileNotFoundError(f"Included XML not found: {inc_file} (from {src_xml})")
            # Preserve relative path under dst_xml.parent unless it escapes out_scene_dir
            cand_dst = (dst_xml.parent / inc_file).resolve()
            try:
                cand_dst.relative_to(out_scene_dir.resolve())
                inc_dst = cand_dst
            except ValueError:
                inc_dst = out_scene_dir / "includes" / inc_src.name

            inc_tree = ET.parse(inc_src)
            if included_robot_src is None and _is_robot_xml(inc_tree.getroot()):
                included_robot_src = inc_src
                included_robot_rel = inc_file
            _copy_xml_recursive(inc_src, inc_dst)

    main_dst = out_scene_dir / scene_xml_path.name
    _copy_xml_recursive(scene_xml_path, main_dst)

    mesh_search = [*discovered_meshdirs, "assets", ""]
    tex_search = [*discovered_texturedirs, "", "assets"]

    # Copy <hfield> PNGs, <texture file=...> PNGs, and optional <mesh file=...>
    hfield_rewrite_map: dict[str, str] = {}
    texture_rewrite_map: dict[str, str] = {}
    missing_textures: set[str] = set()
    copied_mesh_count = 0

    for src_xml, dst_xml in xml_records:
        root = ET.parse(src_xml).getroot()
        for hf in root.iter("hfield"):
            fraw = hf.attrib.get("file", "").strip()
            if not fraw:
                continue
            src_hf = _resolve_asset_file(src_xml.parent, fraw, mesh_search)
            if src_hf is None:
                raise FileNotFoundError(f"Missing hfield PNG {fraw!r} referenced by {src_xml}")
            hname = hf.attrib.get("name", src_hf.stem)
            safe_dst_rel = f"hfields/{hname}_{src_hf.name}"
            safe_dst = out_scene_dir / safe_dst_rel
            safe_dst.parent.mkdir(parents=True, exist_ok=True)
            if not safe_dst.exists():
                shutil.copy2(src_hf, safe_dst)
                copied_files.append(safe_dst_rel)
                xml_sha256s[safe_dst_rel] = _sha256_file(safe_dst)
            hfield_rewrite_map[fraw] = safe_dst_rel

            # Also mirror into original relative location under out_scene_dir if inside base_dir
            try:
                orig_rel = src_hf.relative_to(base_dir)
                orig_dst = out_scene_dir / orig_rel
                orig_dst.parent.mkdir(parents=True, exist_ok=True)
                if not orig_dst.exists():
                    shutil.copy2(src_hf, orig_dst)
                    copied_files.append(str(orig_rel))
                    xml_sha256s[str(orig_rel)] = _sha256_file(orig_dst)
            except ValueError:
                pass

        for tex in root.iter("texture"):
            fraw = tex.attrib.get("file", "").strip()
            if not fraw:
                continue
            src_tex = _resolve_asset_file(src_xml.parent, fraw, tex_search)
            if src_tex is None:
                missing_textures.add(fraw)
                continue
            try:
                orig_rel = src_tex.relative_to(base_dir)
                orig_dst = out_scene_dir / orig_rel
                orig_dst.parent.mkdir(parents=True, exist_ok=True)
                if not orig_dst.exists():
                    shutil.copy2(src_tex, orig_dst)
                    copied_files.append(str(orig_rel))
                texture_rewrite_map[fraw] = str(orig_rel)
            except ValueError:
                tex_rel = f"textures/{src_tex.name}"
                tex_dst = out_scene_dir / tex_rel
                tex_dst.parent.mkdir(parents=True, exist_ok=True)
                if not tex_dst.exists():
                    shutil.copy2(src_tex, tex_dst)
                    copied_files.append(tex_rel)
                texture_rewrite_map[fraw] = tex_rel

        if include_meshes:
            local_meshdir = discovered_meshdirs[0] if discovered_meshdirs else "assets"
            for comp in root.iter("compiler"):
                if comp.attrib.get("meshdir"):
                    local_meshdir = comp.attrib["meshdir"]
            for m_el in root.iter("mesh"):
                fraw = m_el.attrib.get("file", "").strip()
                if not fraw:
                    continue
                src_m = _resolve_asset_file(src_xml.parent, fraw, [local_meshdir, *mesh_search])
                if src_m is None:
                    continue
                dst_m = out_scene_dir / local_meshdir / fraw
                dst_m.parent.mkdir(parents=True, exist_ok=True)
                if not dst_m.exists():
                    shutil.copy2(src_m, dst_m)
                    copied_mesh_count += 1

    # Generate standalone robot_physics_only.xml + scene_physics_only.xml
    robot_phys_path = out_scene_dir / "robot_physics_only.xml"
    scene_phys_path = out_scene_dir / "scene_physics_only.xml"

    if included_robot_src is not None:
        rtree = ET.parse(included_robot_src)
        rroot = rtree.getroot()
        _strip_visual_and_external_meshes(rroot, strip_meshdir=True)
        rtree.write(robot_phys_path, encoding="utf-8", xml_declaration=False)
        copied_files.append("robot_physics_only.xml")
        xml_sha256s["robot_physics_only.xml"] = _sha256_file(robot_phys_path)

        stree = ET.parse(scene_xml_path)
        sroot = stree.getroot()
        for inc in sroot.iter("include"):
            if inc.attrib.get("file", "").strip() == included_robot_rel:
                inc.attrib["file"] = "robot_physics_only.xml"
        for hf in sroot.iter("hfield"):
            fraw = hf.attrib.get("file", "").strip()
            if fraw in hfield_rewrite_map:
                hf.attrib["file"] = hfield_rewrite_map[fraw]
        for tex in sroot.iter("texture"):
            fraw = tex.attrib.get("file", "").strip()
            if fraw in texture_rewrite_map:
                tex.attrib["file"] = texture_rewrite_map[fraw]
        _strip_visual_and_external_meshes(sroot, strip_meshdir=True)
        stree.write(scene_phys_path, encoding="utf-8", xml_declaration=False)
        copied_files.append("scene_physics_only.xml")
        xml_sha256s["scene_physics_only.xml"] = _sha256_file(scene_phys_path)
    else:
        # Standalone single-file scene XML (no separate robot include)
        stree = ET.parse(scene_xml_path)
        sroot = stree.getroot()
        for hf in sroot.iter("hfield"):
            fraw = hf.attrib.get("file", "").strip()
            if fraw in hfield_rewrite_map:
                hf.attrib["file"] = hfield_rewrite_map[fraw]
        for tex in sroot.iter("texture"):
            fraw = tex.attrib.get("file", "").strip()
            if fraw in texture_rewrite_map:
                tex.attrib["file"] = texture_rewrite_map[fraw]
        _strip_visual_and_external_meshes(sroot, strip_meshdir=True)
        stree.write(scene_phys_path, encoding="utf-8", xml_declaration=False)
        shutil.copy2(scene_phys_path, robot_phys_path)
        copied_files.extend(["scene_physics_only.xml", "robot_physics_only.xml"])
        xml_sha256s["scene_physics_only.xml"] = _sha256_file(scene_phys_path)
        xml_sha256s["robot_physics_only.xml"] = _sha256_file(robot_phys_path)

    return {
        "verbatim_scene_file": scene_xml_path.name,
        "physics_only_scene_file": "scene_physics_only.xml",
        "physics_only_robot_file": "robot_physics_only.xml",
        "included_robot_xml": included_robot_rel,
        "include_meshes": include_meshes,
        "copied_mesh_count": copied_mesh_count,
        "files": sorted(set(copied_files)),
        "xml_sha256s": xml_sha256s,
    }


def export_sim_context(
    out_ctx_dir: Path,
    scene_xml_path: Path,
    scene_source: str,
    metadata: dict[str, Any],
    deploy_cfg: dict[str, Any],
    policy_dir: Path | None,
    expert_names: list[str],
    expert_source: str,
    joint_ids_map: list[int],
    probe_summary: dict[str, Any],
    include_meshes: bool = False,
) -> dict[str, Any]:
    out_ctx_dir.mkdir(parents=True, exist_ok=True)
    exported_files: list[str] = []

    # 1. Scene package
    scene_info = export_scene_package(
        scene_xml_path=scene_xml_path,
        out_scene_dir=out_ctx_dir / "scene",
        include_meshes=include_meshes,
    )
    exported_files.extend(f"sim_context/scene/{f}" for f in scene_info["files"])

    # 2. simulate_config.yaml + live sim_context.json if present
    if SIMULATE_CONFIG_YAML.is_file():
        shutil.copy2(SIMULATE_CONFIG_YAML, out_ctx_dir / "simulate_config.yaml")
        exported_files.append("sim_context/simulate_config.yaml")

    sim_ctx_live = metadata.get("sim_context")
    if isinstance(sim_ctx_live, dict):
        (out_ctx_dir / "sim_context.json").write_text(
            json.dumps(sim_ctx_live, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        exported_files.append("sim_context/sim_context.json")

    # 3. deploy.yaml
    deploy_yaml_text = metadata.get("deploy_config_yaml")
    if isinstance(deploy_yaml_text, str) and deploy_yaml_text.strip():
        (out_ctx_dir / "deploy.yaml").write_text(deploy_yaml_text, encoding="utf-8")
        exported_files.append("sim_context/deploy.yaml")
    elif policy_dir is not None and (policy_dir / "params" / "deploy.yaml").is_file():
        shutil.copy2(policy_dir / "params" / "deploy.yaml", out_ctx_dir / "deploy.yaml")
        exported_files.append("sim_context/deploy.yaml")

    # 4. fsm_config.yaml
    fsm_yaml_text = metadata.get("fsm_config_yaml")
    if isinstance(fsm_yaml_text, str) and fsm_yaml_text.strip():
        (out_ctx_dir / "fsm_config.yaml").write_text(fsm_yaml_text, encoding="utf-8")
        exported_files.append("sim_context/fsm_config.yaml")
    elif DEPLOY_GO2_CONFIG_YAML.is_file():
        shutil.copy2(DEPLOY_GO2_CONFIG_YAML, out_ctx_dir / "fsm_config.yaml")
        exported_files.append("sim_context/fsm_config.yaml")

    # 5. router.yaml if present
    if policy_dir is not None and (policy_dir / "exported" / "router.yaml").is_file():
        shutil.copy2(policy_dir / "exported" / "router.yaml", out_ctx_dir / "router.yaml")
        exported_files.append("sim_context/router.yaml")

    # 6. go2_joints.json
    jnames_hw = probe_summary.get("joint_names_hw") or list(GO2_JOINTS_HW)
    jlim_hw = probe_summary.get("joint_limits_hw") or [None] * 12
    clim_hw = probe_summary.get("ctrl_limits_hw") or [None] * 12
    policy_order_names = [jnames_hw[idx] for idx in joint_ids_map]

    def_pos_pol = deploy_cfg.get("default_joint_pos")
    kp_pol = deploy_cfg.get("stiffness")
    kd_pol = deploy_cfg.get("damping")

    joints_doc = {
        "robot": "unitree_go2_12dof",
        "dof": 12,
        "hardware_order": jnames_hw,
        "policy_joint_ids_map": joint_ids_map,
        "policy_order": policy_order_names,
        "joint_order_note": (
            "Raw State_RLBase CSV columns q/dq/tau/lowcmd_q are recorded in policy order "
            "(joint_ids_map). In telemetry_50hz.npz BOTH orders are provided: "
            "q_hw/dq_hw/tau_hw/lowcmd_q_hw use SDK hardware order (FR, FL, RR, RL) matching "
            "MuJoCo actuators, while q_policy/dq_policy/tau_policy/action_raw/q_des_policy/"
            "lowcmd_q_policy satisfy arr_policy[:, i] == arr_hw[:, policy_joint_ids_map[i]]."
        ),
        "imu_local_pos_in_base_m": probe_summary.get("imu_local_pos"),
        "foot_sphere_radii_m": dict(zip(GO2_FEET, probe_summary.get("foot_radii") or [0.022] * 4)),
        "joints_hw": [
            {
                "hw_index": i,
                "name": jnames_hw[i],
                "mjcf_position_range_rad": jlim_hw[i],
                "mjcf_ctrl_range_nm": clim_hw[i],
            }
            for i in range(12)
        ],
        "deploy_policy_order_params": {
            "default_joint_pos_rad": def_pos_pol,
            "stiffness_kp": kp_pol,
            "damping_kd": kd_pol,
        },
    }
    (out_ctx_dir / "go2_joints.json").write_text(
        json.dumps(joints_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    exported_files.append("sim_context/go2_joints.json")

    # 7. policy_provenance.json
    onnx_path = (policy_dir / "exported" / "policy.onnx") if policy_dir is not None else None
    onnx_sha = _sha256_file(onnx_path) if (onnx_path is not None and onnx_path.is_file()) else None
    provenance = {
        "fsm_state": metadata.get("state"),
        "policy_dir": str(policy_dir) if policy_dir is not None else metadata.get("policy_dir"),
        "policy_dir_name": policy_dir.name if policy_dir is not None else None,
        "onnx_path": str(onnx_path) if (onnx_path is not None and onnx_path.is_file()) else None,
        "onnx_sha256": onnx_sha,
        "expert_names": expert_names,
        "expert_names_source": expert_source,
        "scene_xml_resolved": str(scene_xml_path),
        "scene_xml_name": scene_xml_path.name,
        "scene_xml_source": scene_source,
        "mujoco_version": probe_summary.get("mujoco_version"),
        "git_commits": {
            "unitree_mujoco_go2": _git_info(MUJOCO_REPO_ROOT),
            "unitree_cpp_deploy_go2": _git_info(DEPLOY_REPO_ROOT),
        },
        "xml_sha256s": scene_info["xml_sha256s"],
    }
    (out_ctx_dir / "policy_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    exported_files.append("sim_context/policy_provenance.json")

    return {
        "files": sorted(set(exported_files)),
        "scene": scene_info,
        "provenance": provenance,
    }


def _copy_raw_log_and_optional_slice(
    paths: dict[str, Any],
    out_raw_dir: Path,
    slice_indices: np.ndarray,
    total_rows: int,
) -> dict[str, Any]:
    out_raw_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    for key in ("csv_path", "metadata_path", "events_path"):
        src: Path | None = paths.get(key)
        if src is not None and src.is_file():
            dst = out_raw_dir / src.name
            shutil.copy2(src, dst)
            copied.append(f"raw_log/{src.name}")

    sliced_csv_rel: str | None = None
    if len(slice_indices) < total_rows:
        sliced_name = f"{paths['stem']}.sliced.csv"
        sliced_dst = out_raw_dir / sliced_name
        keep_set = set(int(i) for i in slice_indices.tolist())
        with (
            paths["csv_path"].open("r", encoding="utf-8", newline="") as fin,
            sliced_dst.open("w", encoding="utf-8", newline="") as fout,
        ):
            reader = csv.reader(fin)
            writer = csv.writer(fout)
            header = next(reader)
            ncols = len(header)
            writer.writerow(header)
            data_idx = 0
            for row in reader:
                if not row or len(row) < ncols:
                    continue
                if data_idx in keep_set:
                    writer.writerow(row)
                data_idx += 1
        sliced_csv_rel = f"raw_log/{sliced_name}"
        copied.append(sliced_csv_rel)

    return {"files": copied, "sliced_csv": sliced_csv_rel}


def _write_telemetry_csv(
    csv_out: Path,
    tel: dict[str, np.ndarray],
    expert_names: list[str],
    hm_valid_ratio: np.ndarray,
) -> None:
    n = int(tel["t_s"].shape[0])
    k_exp = int(tel["expert_weights"].shape[1])
    exp_cols = [
        f"w_{expert_names[k]}" if k < len(expert_names) else f"weight_{k}" for k in range(k_exp)
    ]

    header = [
        "t_s",
        "t_run_s",
        "unix_time",
        "inference_seq",
        "onnx_inference_ms",
        "lowstate_tick",
        "sportmodestate_valid",
        "sportmodestate_age_ms",
        "base_x",
        "base_y",
        "base_z",
        "base_vx_world",
        "base_vy_world",
        "base_vz_world",
        "base_vx_body",
        "base_vy_body",
        "base_vz_body",
        "terrain_z_under_base",
        "base_agl_z",
        "imu_x",
        "imu_y",
        "imu_z",
        "imu_vx",
        "imu_vy",
        "imu_vz",
        "roll_rad",
        "pitch_rad",
        "yaw_rad",
        "roll_deg",
        "pitch_deg",
        "tilt_deg",
        "gyro_x",
        "gyro_y",
        "gyro_z",
        "acc_x",
        "acc_y",
        "acc_z",
        "cmd_vx",
        "cmd_vy",
        "cmd_wz",
        "cmd_joy_x",
        "cmd_joy_y",
        "cmd_joy_wz",
        "cmd_boost",
        "selected_expert_id",
        "selected_expert_name",
        *exp_cols,
        *[f"q_hw_{j}" for j in range(12)],
        *[f"dq_hw_{j}" for j in range(12)],
        *[f"tau_hw_{j}" for j in range(12)],
        *[f"action_raw_{j}" for j in range(12)],
        *[f"q_des_policy_{j}" for j in range(12)],
        *[f"lowcmd_q_hw_{j}" for j in range(12)],
        *[f"foot_force_{tag}" for tag in GO2_FEET],
        *[f"foot_contact_raw_{tag}" for tag in GO2_FEET],
    ]
    for tag in GO2_FEET:
        header.extend(
            [
                f"foot_{tag}_x_world",
                f"foot_{tag}_y_world",
                f"foot_{tag}_z_world",
                f"foot_{tag}_x_base",
                f"foot_{tag}_y_base",
                f"foot_{tag}_z_base",
                f"foot_{tag}_z_level",
                f"foot_{tag}_vz_level",
                f"foot_{tag}_terrain_z",
                f"foot_{tag}_clearance_z",
                f"foot_{tag}_signed_dist",
                f"foot_{tag}_in_contact",
                f"foot_{tag}_penetration",
            ]
        )
    header.extend(
        [
            "min_foot_z_level",
            "front_mean_foot_z_level",
            "rear_mean_foot_z_level",
            "left_mean_foot_z_level",
            "right_mean_foot_z_level",
            "nonfoot_contact_count",
            "nonfoot_min_dist",
            "hm_valid_ratio",
        ]
    )

    tilt_deg = compute_tilt_deg(tel["body_quat_wxyz"], tel["body_rpy"])

    def _f(v: float, prec: int = 6) -> str:
        if not math.isfinite(v):
            return ""
        return f"{v:.{prec}f}"

    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(n):
            sel_id = int(tel["selected_expert_id"][i])
            sel_name = expert_names[sel_id] if 0 <= sel_id < len(expert_names) else ""
            bp = tel["base_pos_world"][i]
            bv = tel["base_vel_world"][i]
            bvb = tel["base_vel_body"][i]
            tzb = float(tel["terrain_z_under_base"][i])
            agl = float(bp[2] - tzb) if (math.isfinite(bp[2]) and math.isfinite(tzb)) else math.nan
            ip = tel["imu_pos_world"][i]
            iv = tel["imu_vel_world"][i]
            rpy = tel["body_rpy"][i]
            gy = tel["body_gyro"][i]
            ac = tel["body_acc"][i]
            cm = tel["cmd_vel_policy"][i]
            cj = tel["cmd_joystick_raw"][i]

            row: list[Any] = [
                _f(float(tel["t_s"][i]), 6),
                _f(float(tel["t_run_s"][i]), 6),
                _f(float(tel["unix_time"][i]), 3),
                int(tel["inference_seq"][i]),
                _f(float(tel["onnx_inference_ms"][i]), 4),
                int(tel["lowstate_tick"][i]),
                int(tel["sportmodestate_valid"][i]),
                _f(float(tel["sportmodestate_age_ms"][i]), 3),
                _f(float(bp[0])),
                _f(float(bp[1])),
                _f(float(bp[2])),
                _f(float(bv[0])),
                _f(float(bv[1])),
                _f(float(bv[2])),
                _f(float(bvb[0])),
                _f(float(bvb[1])),
                _f(float(bvb[2])),
                _f(tzb),
                _f(agl),
                _f(float(ip[0])),
                _f(float(ip[1])),
                _f(float(ip[2])),
                _f(float(iv[0])),
                _f(float(iv[1])),
                _f(float(iv[2])),
                _f(float(rpy[0])),
                _f(float(rpy[1])),
                _f(float(rpy[2])),
                _f(math.degrees(float(rpy[0])) if math.isfinite(float(rpy[0])) else math.nan, 3),
                _f(math.degrees(float(rpy[1])) if math.isfinite(float(rpy[1])) else math.nan, 3),
                _f(float(tilt_deg[i]), 3),
                _f(float(gy[0])),
                _f(float(gy[1])),
                _f(float(gy[2])),
                _f(float(ac[0])),
                _f(float(ac[1])),
                _f(float(ac[2])),
                _f(float(cm[0]), 4),
                _f(float(cm[1]), 4),
                _f(float(cm[2]), 4),
                _f(float(cj[0]), 4),
                _f(float(cj[1]), 4),
                _f(float(cj[2]), 4),
                int(tel["cmd_boost"][i]),
                sel_id,
                sel_name,
            ]
            for k in range(k_exp):
                row.append(_f(float(tel["expert_weights"][i, k]), 5))
            for arr_key in ("q_hw", "dq_hw", "tau_hw", "action_raw", "q_des_policy", "lowcmd_q_hw"):
                vec = tel[arr_key][i]
                for j in range(12):
                    row.append(_f(float(vec[j]), 5))
            for fi in range(4):
                row.append(_f(float(tel["foot_force_raw"][i, fi]), 2))
            for fi in range(4):
                row.append(_f(float(tel["foot_contact_raw"][i, fi]), 1))
            for tag in GO2_FEET:
                pw = tel[f"foot_{tag}_pos_world"][i]
                pb = tel[f"foot_{tag}_pos_base"][i]
                pl = tel[f"foot_{tag}_pos_level"][i]
                row.extend(
                    [
                        _f(float(pw[0])),
                        _f(float(pw[1])),
                        _f(float(pw[2])),
                        _f(float(pb[0])),
                        _f(float(pb[1])),
                        _f(float(pb[2])),
                        _f(float(pl[2])),
                        _f(float(tel[f"foot_{tag}_vz_level"][i]), 4),
                        _f(float(tel[f"foot_{tag}_terrain_z"][i])),
                        _f(float(tel[f"foot_{tag}_clearance_z"][i])),
                        _f(float(tel[f"foot_{tag}_signed_dist"][i])),
                        _f(float(tel[f"foot_{tag}_in_contact"][i]), 1),
                        _f(float(tel[f"foot_{tag}_penetration"][i])),
                    ]
                )
            row.extend(
                [
                    _f(float(tel["min_foot_z_level"][i])),
                    _f(float(tel["front_mean_foot_z_level"][i])),
                    _f(float(tel["rear_mean_foot_z_level"][i])),
                    _f(float(tel["left_mean_foot_z_level"][i])),
                    _f(float(tel["right_mean_foot_z_level"][i])),
                    int(tel["nonfoot_contact_count"][i]),
                    _f(float(tel["nonfoot_min_dist"][i])),
                    _f(float(hm_valid_ratio[i]), 4),
                ]
            )
            w.writerow(row)


def _validate_sim_clip(
    clip_dir: Path,
    probe_bin: Path,
    expected_n: int,
    expected_terrain_geoms: int,
    expect_truth_hm: bool,
    mujoco_dir: Path = DEFAULT_MUJOCO_DIR,
) -> dict[str, Any]:
    """Mandatory end-of-extraction self-validation."""
    phys_xml = clip_dir / "sim_context" / "scene" / "scene_physics_only.xml"
    if not phys_xml.is_file():
        raise RuntimeError(f"Validation failed: missing {phys_xml}")

    # 1. Verify standalone scene_physics_only.xml compiles cleanly from an isolated cwd
    res = subprocess.run(
        [str(probe_bin), "--validate-only", str(phys_xml)],
        cwd="/tmp",
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Validation failed: scene_physics_only.xml failed to compile in MuJoCo:\n{res.stderr}"
        )
    phys_info = json.loads(res.stdout.strip().splitlines()[-1])
    if int(phys_info.get("n_actuators", -1)) != 12:
        raise RuntimeError(f"Validation failed: expected 12 actuators, got {phys_info}")
    if int(phys_info.get("n_terrain_geoms", -1)) != expected_terrain_geoms:
        raise RuntimeError(
            f"Validation failed: scene_physics_only.xml terrain geoms "
            f"({phys_info.get('n_terrain_geoms')}) != original scene ({expected_terrain_geoms})"
        )

    # 1b. Also run MuJoCo's official `compile` tool if present
    compile_bin = mujoco_dir.expanduser().resolve() / "bin" / "compile"
    compile_bin_ok = None
    if compile_bin.is_file() and os.access(compile_bin, os.X_OK):
        with tempfile.TemporaryDirectory(prefix="mj_compile_val_") as td:
            out_mjb = Path(td) / "model.mjb"
            cres = subprocess.run(
                [str(compile_bin), str(phys_xml), str(out_mjb)],
                cwd="/tmp",
                capture_output=True,
                text=True,
            )
            if cres.returncode != 0 or not out_mjb.is_file():
                raise RuntimeError(
                    f"Validation failed: MuJoCo compile binary rejected {phys_xml}:\n{cres.stdout}\n{cres.stderr}"
                )
            compile_bin_ok = True

    # 2. Verify telemetry_50hz.npz loads cleanly with allow_pickle=False & matching length
    required_tel_keys = [
        "t_s",
        "t_run_s",
        "unix_time",
        "inference_seq",
        "onnx_inference_ms",
        "lowstate_tick",
        "sportmodestate_valid",
        "sportmodestate_age_ms",
        "imu_pos_world",
        "imu_vel_world",
        "base_pos_world",
        "base_vel_world",
        "base_vel_body",
        "terrain_z_under_base",
        "body_quat_wxyz",
        "body_rpy",
        "body_gyro",
        "body_acc",
        "cmd_vel_policy",
        "cmd_joystick_raw",
        "cmd_boost",
        "expert_names",
        "expert_weights",
        "selected_expert_id",
        "joint_names_hw",
        "policy_joint_ids_map",
        "q_hw",
        "dq_hw",
        "tau_hw",
        "lowcmd_q_hw",
        "q_policy",
        "dq_policy",
        "tau_policy",
        "action_raw",
        "q_des_policy",
        "lowcmd_q_policy",
        "foot_force_raw",
        "foot_contact_raw",
        "min_foot_z_level",
        "front_mean_foot_z_level",
        "rear_mean_foot_z_level",
        "left_mean_foot_z_level",
        "right_mean_foot_z_level",
        "nonfoot_contact_count",
        "nonfoot_min_dist",
    ]
    for tag in GO2_FEET:
        required_tel_keys.extend(
            [
                f"foot_{tag}_pos_world",
                f"foot_{tag}_pos_base",
                f"foot_{tag}_pos_level",
                f"foot_{tag}_vel_world",
                f"foot_{tag}_vel_base",
                f"foot_{tag}_vz_level",
                f"foot_{tag}_terrain_z",
                f"foot_{tag}_clearance_z",
                f"foot_{tag}_signed_dist",
                f"foot_{tag}_in_contact",
                f"foot_{tag}_penetration",
            ]
        )

    with np.load(clip_dir / "telemetry_50hz.npz", allow_pickle=False) as tel:
        missing = [k for k in required_tel_keys if k not in tel.files]
        if missing:
            raise RuntimeError(f"Validation failed: telemetry_50hz.npz missing keys: {missing}")
        tel_n = int(tel["t_s"].shape[0])
        if tel_n != expected_n or tel_n <= 0:
            raise RuntimeError(f"Validation failed: telemetry_50hz.npz rows {tel_n} != {expected_n}")
        for k in ("t_run_s", "base_pos_world", "q_hw", "q_policy", "foot_FR_pos_base"):
            if int(tel[k].shape[0]) != expected_n:
                raise RuntimeError(f"Validation failed: telemetry key {k} shape {tel[k].shape} != N={expected_n}")

    # 3. Verify elevation_slice.npz
    with np.load(clip_dir / "elevation_slice.npz", allow_pickle=False) as elev:
        for k in ("t_s", "inference_seq", "policy_hm", "origin_xy", "resolution", "forward_offset_m"):
            if k not in elev.files:
                raise RuntimeError(f"Validation failed: elevation_slice.npz missing key {k}")
        if int(elev["t_s"].shape[0]) != expected_n:
            raise RuntimeError(f"Validation failed: elevation_slice t_s len != {expected_n}")
        pol_shape = tuple(int(x) for x in elev["policy_hm"].shape)
        if pol_shape[0] != expected_n or pol_shape[1] != 2 or pol_shape[3] != 11:
            raise RuntimeError(f"Validation failed: unexpected policy_hm shape {pol_shape}")
        has_truth_hm = "truth_hm" in elev.files
        if expect_truth_hm and not has_truth_hm:
            raise RuntimeError("Validation failed: expected truth_hm in elevation_slice.npz")
        if has_truth_hm and tuple(int(x) for x in elev["truth_hm"].shape) != pol_shape:
            raise RuntimeError(
                f"Validation failed: truth_hm shape {elev['truth_hm'].shape} != policy_hm shape {pol_shape}"
            )

    # 4. Verify nonfoot_contacts.jsonl
    nf_path = clip_dir / "nonfoot_contacts.jsonl"
    if not nf_path.is_file():
        raise RuntimeError(f"Validation failed: missing {nf_path}")
    nf_events = 0
    with nf_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            fr = int(obj["frame"])
            if fr < 0 or fr >= expected_n:
                raise RuntimeError(f"Validation failed: nonfoot_contacts frame {fr} out of [0, {expected_n})")
            nf_events += 1

    return {
        "valid": True,
        "scene_physics_only_compiled": True,
        "mujoco_compile_bin_ok": compile_bin_ok,
        "scene_physics_only_terrain_geoms": int(phys_info["n_terrain_geoms"]),
        "scene_physics_only_geoms": int(phys_info["n_geoms"]),
        "telemetry_rows": tel_n,
        "elevation_policy_hm_shape": list(pol_shape),
        "elevation_has_truth_hm": has_truth_hm,
        "nonfoot_contact_event_rows": nf_events,
    }


def _build_clip_readme(clip_meta: dict[str, Any]) -> str:
    """Build factual quantitative telemetry summary ONLY (zero speculative root-cause claims)."""
    cid = clip_meta["clip_id"]
    s0, s1 = clip_meta["slice_window_run_s"]
    c0, c1 = clip_meta["core_window_run_s"]
    cs0, cs1 = clip_meta["core_window_slice_s"]
    st = clip_meta["telemetry_summary"]
    hm = clip_meta["elevation"]
    val = clip_meta.get("validation") or {}
    sc = clip_meta["scene"]

    def _f(v: float | None, fmt: str = ".3f") -> str:
        if v is None or not math.isfinite(v):
            return "n/a"
        return format(v, fmt)

    lines = [
        f"# Simulation Clip `{cid}`",
        "",
        "Factual quantitative summary extracted from `unitree_cpp_deploy_go2` + `unitree_mujoco_go2` logs.",
        "",
        "## Overview",
        f"- **Category**: `{clip_meta.get('category', '')}`",
        f"- **Source log**: `{clip_meta['source_log_name']}`",
        f"- **FSM state**: `{clip_meta.get('fsm_state')}`",
        f"- **Policy dir**: `{clip_meta.get('policy_dir_name')}` (ONNX SHA-256: `{str(clip_meta.get('onnx_sha256') or 'n/a')[:16]}`)",
        f"- **Experts**: `{clip_meta.get('expert_names', [])}` (source: `{clip_meta.get('expert_names_source')}`)",
        f"- **Scene XML**: `{sc['scene_xml_name']}` (source: `{sc['scene_xml_source']}`, terrain geoms: `{sc['n_terrain_geoms']}`)",
        f"- **Live `sim_context` in metadata**: `{clip_meta['sim_context_present']}`",
        f"- **Slice window (`t_run_s`)**: `[{s0:.3f}, {s1:.3f}] s` (duration `{clip_meta['duration_s']:.3f} s`, `{clip_meta['telemetry_rows']}` rows, unique `inference_seq`: `{st['unique_inference_seq']}`)",
        f"- **Core window**: `t_run_s=[{c0:.3f}, {c1:.3f}] s` (`t_s=[{cs0:.3f}, {cs1:.3f}] s`)",
        f"- **Notes (factual)**: {clip_meta.get('notes', '')}",
        "",
        "## Quantitative Telemetry Summary",
        f"- **World pose (`sportmodestate`) valid**: `{st['sportmodestate_valid_ratio']*100:.1f}%` (`{st['valid_world_pose_frames']}/{clip_meta['telemetry_rows']}` frames)",
        f"- **Base world travel**: `dx={_f(st['base_travel'].get('dx_m'), '+.3f')} m`, `dy={_f(st['base_travel'].get('dy_m'), '+.3f')} m`, `path_xy={_f(st['base_travel'].get('path_xy_m'), '.3f')} m`, `base_z=[{_f(st['base_travel'].get('z_min_m'))}, {_f(st['base_travel'].get('z_max_m'))}] m`",
        f"- **Attitude peaks**: `|roll|={_f(st['peak_abs_roll_deg'], '.1f')} deg`, `|pitch|={_f(st['peak_abs_pitch_deg'], '.1f')} deg`, `tilt={_f(st['peak_tilt_deg'], '.1f')} deg`, `|gyro|={_f(st['peak_ang_vel_rad_s'], '.2f')} rad/s`",
        f"- **Actuation peaks**: `|dq|={_f(st['peak_abs_dq_rad_s'], '.2f')} rad/s`, `|tau|={_f(st['peak_abs_tau_nm'], '.2f')} Nm`, `onnx_ms p50/p95/max = {_f(st['onnx_inference_ms'].get('p50'), '.2f')}/{_f(st['onnx_inference_ms'].get('p95'), '.2f')}/{_f(st['onnx_inference_ms'].get('max'), '.2f')} ms`",
        f"- **Policy command (`cmd_vel_policy`, source=`{st['cmd_vel_policy_source']}`)**: `vx=[{_f(st['cmd_vel_policy']['vx'].get('min'), '+.2f')}, {_f(st['cmd_vel_policy']['vx'].get('max'), '+.2f')}]`, `vy=[{_f(st['cmd_vel_policy']['vy'].get('min'), '+.2f')}, {_f(st['cmd_vel_policy']['vy'].get('max'), '+.2f')}]`, `wz=[{_f(st['cmd_vel_policy']['wz'].get('min'), '+.2f')}, {_f(st['cmd_vel_policy']['wz'].get('max'), '+.2f')}]`, `boost_ratio={st['cmd_boost_ratio']*100:.1f}%`",
        f"- **Foot force raw**: active=`{st['foot_force_active']}`, max=`{_f(st['foot_force_max'], '.1f')}`",
    ]

    # Expert occupancy
    if st.get("expert_occupancy"):
        occ_bits = ", ".join(
            f"`{k}`: {v['selected_ratio']*100:.1f}% (mean w={v['mean_weight']:.3f})"
            for k, v in st["expert_occupancy"].items()
        )
        lines.append(f"- **Expert occupancy** (switches=`{st['expert_switches']}`): {occ_bits}")

    # Foot replay summary
    fk_sum = st.get("foot_replay_summary") or {}
    if fk_sum:
        lines.append("")
        lines.append("### Offline MuJoCo Replay Foot & Contact Metrics")
        lines.append("| Foot | Min Clear Z (m) | Max Clear Z (m) | Min Signed Dist (m) | Contact Duty | Max Pen (m) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for tag in GO2_FEET:
            fs = fk_sum.get(tag) or {}
            duty = fs.get("contact_duty_ratio")
            duty_s = f"{duty*100:.1f}%" if duty is not None else "n/a"
            lines.append(
                f"| `{tag}` | {_f(fs.get('min_clearance_z_m'), '+.4f')} | {_f(fs.get('max_clearance_z_m'), '+.4f')} | "
                f"{_f(fs.get('min_signed_dist_m'), '+.4f')} | {duty_s} | {_f(fs.get('max_penetration_m'), '.4f')} |"
            )
        lines.append(
            f"- **Non-foot robot@terrain contacts**: `{st['nonfoot_contact_frames']}` frames "
            f"(worst `min_dist_m={_f(st.get('nonfoot_worst_min_dist_m'), '+.4f')}`)"
        )
        top_pairs = st.get("nonfoot_top_pairs") or []
        if top_pairs:
            pstr = ", ".join(f"`{p['pair']}` ({p['count']})" for p in top_pairs[:8])
            lines.append(f"- **Top non-foot contact pairs**: {pstr}")

    lines.extend(
        [
            "",
            "### Heightmap (`elevation_slice.npz`)",
            f"- **Grid**: `[N, 2, {hm['width']}, {hm['height']}]`, `resolution={hm['resolution']} m`, `origin_xy={hm['origin_xy']}`, `forward_offset_m={hm['forward_offset_m']} m`",
            f"- **`policy_hm` logged**: `{hm['policy_hm_present']}`, mean valid-cell ratio: `{_f(None if hm['policy_hm_mean_valid_ratio'] is None else hm['policy_hm_mean_valid_ratio']*100, '.1f')}%`",
            f"- **`truth_hm` replayed**: `{hm['truth_hm_present']}` (`{hm['truth_hm_valid_frames']}` valid frames)",
        ]
    )
    if hm.get("policy_vs_truth_mae_m") is not None:
        lines.append(
            f"- **`policy_hm` vs `truth_hm` (overlap valid cells)**: "
            f"MAE=`{hm['policy_vs_truth_mae_m']:.4f} m`, RMSE=`{hm['policy_vs_truth_rmse_m']:.4f} m`, "
            f"max|err|=`{hm['policy_vs_truth_max_abs_err_m']:.4f} m`"
        )

    lines.extend(
        [
            "",
            "## Files",
            "- `raw_log/` — Verbatim `run_data_*.{csv,metadata.json,events.jsonl}`"
            + (" + sliced CSV" if clip_meta.get("raw_log", {}).get("sliced_csv") else ""),
            f"- `telemetry_50hz.npz` / `telemetry_50hz.csv` — Lossless float64/int32 arrays (`{clip_meta['telemetry_rows']}` rows)",
            "- `elevation_slice.npz` — `[N, 2, W, 11]` `policy_hm` and offline MuJoCo `truth_hm`",
            f"- `nonfoot_contacts.jsonl` — Frame-indexed non-foot robot@terrain collision events (`{st['nonfoot_contact_frames']}` rows)",
            f"- `sim_context/` — Complete MuJoCo scene XMLs + standalone `scene/scene_physics_only.xml` (verified compile=`{val.get('scene_physics_only_compiled')}`), configs, joints, provenance",
            "",
        ]
    )
    return "\n".join(lines)


def extract_one_clip(
    clip_spec: dict[str, Any],
    out_root: Path,
    probe_bin: Path,
    *,
    mujoco_dir: Path = DEFAULT_MUJOCO_DIR,
    include_meshes: bool = False,
    no_truth_hm: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    raw_log_arg = clip_spec.get("log_path") or clip_spec.get("log") or clip_spec.get("log_dir")
    if not raw_log_arg:
        raise ValueError(f"Clip spec missing 'log_path': {clip_spec}")

    paths = resolve_log_paths(Path(str(raw_log_arg)))
    clip_id = str(clip_spec.get("clip_id") or paths["stem"]).strip()
    clip_dir = out_root / clip_id
    if clip_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory exists (pass --overwrite): {clip_dir}")
        shutil.rmtree(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)

    metadata, deploy_cfg, _fsm_cfg = load_metadata(paths["metadata_path"])
    events = load_events(paths["events_path"])
    csv_data = load_sim_log_csv(paths["csv_path"])
    sim_cfg = load_simulate_config()

    total_rows = csv_data["n_rows"]
    if total_rows == 0:
        raise ValueError(f"CSV has 0 data rows: {paths['csv_path']}")

    t_run_all = get_col(csv_data, "time")
    t_min_all = float(np.nanmin(t_run_all))
    t_max_all = float(np.nanmax(t_run_all))

    raw_s0 = clip_spec.get("slice_start_s")
    raw_s1 = clip_spec.get("slice_end_s")
    slice_start_s = t_min_all if raw_s0 is None else max(t_min_all, float(raw_s0))
    slice_end_s = t_max_all if raw_s1 is None else min(t_max_all, float(raw_s1))
    if slice_end_s < slice_start_s:
        raise ValueError(
            f"[{clip_id}] Invalid slice window [{slice_start_s}, {slice_end_s}] "
            f"for log span [{t_min_all:.3f}, {t_max_all:.3f}]"
        )

    mask = (t_run_all >= slice_start_s - 1e-9) & (t_run_all <= slice_end_s + 1e-9)
    slice_indices = np.nonzero(mask)[0]
    n = int(slice_indices.size)
    if n == 0:
        raise ValueError(
            f"[{clip_id}] 0 rows in slice window [{slice_start_s}, {slice_end_s}] "
            f"(log span [{t_min_all:.3f}, {t_max_all:.3f}])"
        )

    actual_s0 = float(t_run_all[slice_indices[0]])
    actual_s1 = float(t_run_all[slice_indices[-1]])
    core_start_s = actual_s0 if clip_spec.get("core_start_s") is None else float(clip_spec["core_start_s"])
    core_end_s = actual_s1 if clip_spec.get("core_end_s") is None else float(clip_spec["core_end_s"])
    dur_s = actual_s1 - actual_s0

    # Resolve scene XML (priority: clip_spec/cli -> metadata.sim_context -> simulate/config.yaml)
    explicit_scene = clip_spec.get("scene_xml") or clip_spec.get("scene")
    scene_xml_path, scene_source = resolve_scene_xml(explicit_scene, metadata)
    if scene_xml_path is None:
        raise FileNotFoundError(
            f"[{clip_id}] Could not resolve MuJoCo scene XML; pass --scene or set scene_xml in spec."
        )
    if clip_spec.get("_scene_from_cli"):
        scene_source = "cli_override"
    elif explicit_scene:
        scene_source = "clip_spec"

    # Resolve policy dir & experts
    policy_dir_str = metadata.get("policy_dir")
    policy_dir = Path(policy_dir_str).expanduser() if isinstance(policy_dir_str, str) and policy_dir_str else None
    if policy_dir is not None and not policy_dir.is_dir():
        cand = paths["run_dir"].parent.parent
        if (cand / "exported").is_dir():
            policy_dir = cand

    weights_all, has_weights = get_prefix_cols(csv_data, "weight")
    num_weights = weights_all.shape[1] if has_weights else 0
    expert_names, expert_source = resolve_expert_names(policy_dir, num_weights=num_weights or None)

    # Joint ID mapping: policy_q[i] = hw_q[joint_ids_map[i]]
    raw_jmap = metadata.get("joint_ids_map") or deploy_cfg.get("joint_ids_map") or DEFAULT_JOINT_IDS_MAP
    joint_ids_map = [int(x) for x in raw_jmap]
    if len(joint_ids_map) != 12 or sorted(joint_ids_map) != list(range(12)):
        raise ValueError(f"[{clip_id}] Invalid joint_ids_map: {joint_ids_map}")

    print(
        f"[{clip_id}] {paths['csv_path'].name}: slice [{actual_s0:.2f}s, {actual_s1:.2f}s] "
        f"(rows={n}/{total_rows}, dur={dur_s:.2f}s, scene={scene_xml_path.name} [{scene_source}])"
    )

    # Extract sliced columns
    t_run_s = t_run_all[slice_indices]
    t_s = t_run_s - actual_s0
    unix_time = get_col(csv_data, "unix_time")[slice_indices]
    onnx_ms = get_col(csv_data, "onnx_inference_ms")[slice_indices]
    inf_seq_f = get_col(csv_data, "inference_seq", default=-1.0)[slice_indices]
    inference_seq = np.where(np.isfinite(inf_seq_f), np.rint(inf_seq_f), -1).astype(np.int32)
    tick_f = get_col(csv_data, "lowstate_tick", default=0.0)[slice_indices]
    lowstate_tick = np.where(np.isfinite(tick_f), np.rint(tick_f), 0).astype(np.int64)

    # SportModeState / IMU pose
    imu_pos_all, has_base_pos = get_prefix_cols(csv_data, "base_pos", expected_len=3)
    imu_vel_all, _ = get_prefix_cols(csv_data, "base_vel", expected_len=3)
    imu_pos_world = imu_pos_all[slice_indices]
    imu_vel_world = imu_vel_all[slice_indices]
    if "sportmodestate_valid" in csv_data["num_col_map"]:
        sv_f = get_col(csv_data, "sportmodestate_valid", default=0.0)[slice_indices]
        sport_valid_raw = (sv_f > 0.5) & np.all(np.isfinite(imu_pos_world), axis=1)
    elif has_base_pos:
        sport_valid_raw = np.all(np.isfinite(imu_pos_world), axis=1)
    else:
        sport_valid_raw = np.zeros(n, dtype=bool)
    sportmodestate_valid = sport_valid_raw.astype(np.int32)
    sportmodestate_age_ms = get_col(csv_data, "sportmodestate_age_ms")[slice_indices]

    # IMU attitude/gyro/acc
    body_quat_wxyz = get_prefix_cols(csv_data, "imu_quat", expected_len=4)[0][slice_indices]
    imu_rpy_raw, has_rpy = get_prefix_cols(csv_data, "imu_rpy", expected_len=3)
    imu_rpy_sl = imu_rpy_raw[slice_indices]
    quat_rpy = quat_wxyz_to_rpy(body_quat_wxyz)
    body_rpy = np.where(np.isfinite(imu_rpy_sl), imu_rpy_sl, quat_rpy) if has_rpy else quat_rpy
    body_gyro = get_prefix_cols(csv_data, "ang_vel", expected_len=3)[0][slice_indices]
    body_acc = get_prefix_cols(csv_data, "imu_acc", expected_len=3)[0][slice_indices]

    # Commands
    cmd_vel_all, cmd_source = decode_cmd_vel_from_obs(csv_data, metadata, deploy_cfg)
    cmd_vel_policy = cmd_vel_all[slice_indices]
    cmd_joystick_raw = get_prefix_cols(csv_data, "cmd_ns", expected_len=3)[0][slice_indices]
    cmd_boost_f = get_col(csv_data, "cmd_boost", default=0.0)[slice_indices]
    cmd_boost = np.where(np.isfinite(cmd_boost_f), (cmd_boost_f > 0.5).astype(np.int32), 0).astype(np.int32)

    # Experts
    expert_weights = weights_all[slice_indices] if has_weights else np.empty((n, 0), dtype=np.float64)
    selected_expert_id = np.full(n, -1, dtype=np.int32)
    if expert_weights.shape[1] > 0:
        valid_w = np.all(np.isfinite(expert_weights), axis=1)
        if np.any(valid_w):
            selected_expert_id[valid_w] = np.argmax(expert_weights[valid_w], axis=1).astype(np.int32)

    # Joints: CSV records q, dq, tau, lowcmd_q in joint_ids_map (policy) order!
    q_policy = get_prefix_cols(csv_data, "q", expected_len=12)[0][slice_indices]
    dq_policy = get_prefix_cols(csv_data, "dq", expected_len=12)[0][slice_indices]
    tau_policy = get_prefix_cols(csv_data, "tau", expected_len=12)[0][slice_indices]
    lowcmd_q_policy = get_prefix_cols(csv_data, "lowcmd_q", expected_len=12)[0][slice_indices]
    action_raw = get_prefix_cols(csv_data, "action_raw", expected_len=12)[0][slice_indices]

    q_des_csv, has_q_des_csv = get_prefix_cols(csv_data, "q_des", expected_len=12)
    if has_q_des_csv:
        q_des_policy = q_des_csv[slice_indices]
    else:
        q_des_policy = compute_q_des_from_action_raw(action_raw, deploy_cfg)

    def _policy_to_hw(arr_pol: np.ndarray) -> np.ndarray:
        arr_hw = np.full_like(arr_pol, math.nan, dtype=np.float64)
        for pol_i, hw_i in enumerate(joint_ids_map):
            arr_hw[:, hw_i] = arr_pol[:, pol_i]
        return arr_hw

    q_hw = _policy_to_hw(q_policy)
    dq_hw = _policy_to_hw(dq_policy)
    tau_hw = _policy_to_hw(tau_policy)
    lowcmd_q_hw = _policy_to_hw(lowcmd_q_policy)

    foot_force_raw = get_prefix_cols(csv_data, "foot_force", expected_len=4)[0][slice_indices]
    foot_contact_raw = get_prefix_cols(csv_data, "foot_contact", expected_len=4)[0][slice_indices]

    # Heightmap from CSV
    obs_hm_all, has_obs_hm = get_prefix_cols(csv_data, "obs_height_map")
    hm_geom = resolve_heightmap_geometry(obs_hm_all.shape[1] if has_obs_hm else 0, metadata, deploy_cfg, sim_cfg)
    hm_w = int(hm_geom["width"])
    hm_cells = hm_w * 11
    hm_origin_x = float(hm_geom["origin_xy"][0])

    policy_hm_present = bool(has_obs_hm and obs_hm_all.shape[1] == 2 * hm_cells)
    if policy_hm_present:
        policy_hm = obs_hm_all[slice_indices].astype(np.float32).reshape(n, 2, hm_w, 11)
        hm_valid_ratio = np.mean(policy_hm[:, 1, :, :] < 0.5, axis=(1, 2)).astype(np.float64)
    else:
        policy_hm = np.zeros((n, 2, hm_w, 11), dtype=np.float32)
        policy_hm[:, 1, :, :] = 1.0
        hm_valid_ratio = np.full(n, math.nan, dtype=np.float64)

    # -----------------------------------------------------------------------
    # Step 1: Run offline MuJoCo replay probe
    # -----------------------------------------------------------------------
    valid_world_count = int(np.sum(sport_valid_raw))
    run_truth_hm = (not no_truth_hm) and (valid_world_count > 0)
    print(
        f"  [1/5] Running mujoco_replay_probe on {scene_xml_path.name} "
        f"(frames={n}, valid_world_pose={valid_world_count}, truth_hm={run_truth_hm}) ..."
    )

    in_table = np.empty((n, 26), dtype=np.float64)
    in_table[:, 0] = sport_valid_raw.astype(np.float64)
    in_table[:, 1:4] = imu_pos_world
    in_table[:, 4:7] = imu_vel_world
    in_table[:, 7:11] = body_quat_wxyz
    in_table[:, 11:14] = body_gyro
    in_table[:, 14:26] = q_hw

    with tempfile.TemporaryDirectory(prefix="go2_replay_") as td:
        td_path = Path(td)
        in_bin = td_path / "input.bin"
        out_bin = td_path / "output.bin"
        raw_nf_jsonl = td_path / "nonfoot.jsonl"
        truth_hm_bin = td_path / "truth_hm.bin"

        in_table.tofile(in_bin)
        cmd = [
            str(probe_bin),
            str(scene_xml_path),
            str(in_bin),
            str(out_bin),
            str(raw_nf_jsonl),
        ]
        if run_truth_hm:
            cmd.extend(["--truth-hm", str(truth_hm_bin), str(hm_w), f"{hm_origin_x:.6f}"])

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"[{clip_id}] mujoco_replay_probe failed (rc={res.returncode}):\n{res.stderr}"
            )
        probe_summary = json.loads(res.stdout.strip().splitlines()[-1])

        out_arr = np.fromfile(out_bin, dtype=np.float64)
        if out_arr.size != n * OUTPUT_FRAME_DOUBLES:
            raise RuntimeError(
                f"[{clip_id}] Unexpected probe output size {out_arr.size} != {n * OUTPUT_FRAME_DOUBLES}"
            )
        out_mat = out_arr.reshape(n, OUTPUT_FRAME_DOUBLES)

        truth_hm: np.ndarray | None = None
        if run_truth_hm:
            hm_raw = np.fromfile(truth_hm_bin, dtype=np.float32)
            if hm_raw.size != n * 2 * hm_cells:
                raise RuntimeError(
                    f"[{clip_id}] Unexpected truth_hm size {hm_raw.size} != {n * 2 * hm_cells}"
                )
            truth_hm = hm_raw.reshape(n, 2, hm_w, 11).copy()

        # Enrich nonfoot_contacts.jsonl with timestamps and inference_seq
        nonfoot_dst = clip_dir / "nonfoot_contacts.jsonl"
        pair_counts: dict[str, int] = {}
        nf_lines_written = 0
        with (
            raw_nf_jsonl.open("r", encoding="utf-8") as fin,
            nonfoot_dst.open("w", encoding="utf-8") as fout,
        ):
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                ev = json.loads(s)
                fr = int(ev["frame"])
                enriched = {
                    "frame": fr,
                    "t_s": round(float(t_s[fr]), 6),
                    "t_run_s": round(float(t_run_s[fr]), 6),
                    "inference_seq": int(inference_seq[fr]),
                    "nonfoot_count": int(ev["nonfoot_count"]),
                    "min_dist_m": round(float(ev["min_dist_m"]), 6),
                    "pairs": ev.get("pairs", []),
                }
                for pair in enriched["pairs"]:
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
                fout.write(json.dumps(enriched, ensure_ascii=False) + "\n")
                nf_lines_written += 1

    # Unpack OutputFrame columns
    base_pos_world = out_mat[:, 0:3].copy()
    base_vel_world = out_mat[:, 3:6].copy()
    base_vel_body = out_mat[:, 6:9].copy()
    terrain_z_under_base = out_mat[:, 9].copy()
    foot_pos_world_all = out_mat[:, 10:22].reshape(n, 4, 3).copy()
    foot_pos_base_all = out_mat[:, 22:34].reshape(n, 4, 3).copy()
    foot_pos_level_all = out_mat[:, 34:46].reshape(n, 4, 3).copy()
    foot_terrain_z_all = out_mat[:, 46:50].copy()
    foot_clearance_z_all = out_mat[:, 50:54].copy()
    foot_signed_dist_all = out_mat[:, 54:58].copy()
    foot_in_contact_all = out_mat[:, 58:62].copy()
    foot_penetration_all = out_mat[:, 62:66].copy()
    nonfoot_cnt_f = out_mat[:, 66]
    nonfoot_contact_count = np.where(np.isfinite(nonfoot_cnt_f), np.rint(nonfoot_cnt_f), -1).astype(
        np.int32
    )
    nonfoot_min_dist = out_mat[:, 67].copy()

    # Level Z summaries
    z_lvl = foot_pos_level_all[:, :, 2]  # [N, 4] in order FR, FL, RR, RL
    any_z = np.any(np.isfinite(z_lvl), axis=1)
    min_foot_z_level = np.full(n, math.nan, dtype=np.float64)
    if np.any(any_z):
        min_foot_z_level[any_z] = np.nanmin(z_lvl[any_z], axis=1)
    front_mean_foot_z_level = 0.5 * (z_lvl[:, 0] + z_lvl[:, 1])  # FR + FL
    rear_mean_foot_z_level = 0.5 * (z_lvl[:, 2] + z_lvl[:, 3])   # RR + RL
    left_mean_foot_z_level = 0.5 * (z_lvl[:, 1] + z_lvl[:, 3])   # FL + RL
    right_mean_foot_z_level = 0.5 * (z_lvl[:, 0] + z_lvl[:, 2])  # FR + RR

    # Build telemetry_50hz dictionary
    tel: dict[str, np.ndarray] = {
        "t_s": t_s,
        "t_run_s": t_run_s,
        "unix_time": unix_time,
        "inference_seq": inference_seq,
        "onnx_inference_ms": onnx_ms,
        "lowstate_tick": lowstate_tick,
        "sportmodestate_valid": sportmodestate_valid,
        "sportmodestate_age_ms": sportmodestate_age_ms,
        "imu_pos_world": imu_pos_world,
        "imu_vel_world": imu_vel_world,
        "base_pos_world": base_pos_world,
        "base_vel_world": base_vel_world,
        "base_vel_body": base_vel_body,
        "terrain_z_under_base": terrain_z_under_base,
        "body_quat_wxyz": body_quat_wxyz,
        "body_rpy": body_rpy,
        "body_gyro": body_gyro,
        "body_acc": body_acc,
        "cmd_vel_policy": cmd_vel_policy,
        "cmd_joystick_raw": cmd_joystick_raw,
        "cmd_boost": cmd_boost,
        "expert_names": np.asarray(expert_names, dtype=str),
        "expert_weights": expert_weights,
        "selected_expert_id": selected_expert_id,
        "joint_names_hw": np.asarray(probe_summary.get("joint_names_hw") or list(GO2_JOINTS_HW), dtype=str),
        "policy_joint_ids_map": np.asarray(joint_ids_map, dtype=np.int32),
        "q_hw": q_hw,
        "dq_hw": dq_hw,
        "tau_hw": tau_hw,
        "lowcmd_q_hw": lowcmd_q_hw,
        "q_policy": q_policy,
        "dq_policy": dq_policy,
        "tau_policy": tau_policy,
        "action_raw": action_raw,
        "q_des_policy": q_des_policy,
        "lowcmd_q_policy": lowcmd_q_policy,
        "foot_force_raw": foot_force_raw,
        "foot_contact_raw": foot_contact_raw,
        "min_foot_z_level": min_foot_z_level,
        "front_mean_foot_z_level": front_mean_foot_z_level,
        "rear_mean_foot_z_level": rear_mean_foot_z_level,
        "left_mean_foot_z_level": left_mean_foot_z_level,
        "right_mean_foot_z_level": right_mean_foot_z_level,
        "nonfoot_contact_count": nonfoot_contact_count,
        "nonfoot_min_dist": nonfoot_min_dist,
    }
    for fi, tag in enumerate(GO2_FEET):
        pw = foot_pos_world_all[:, fi, :]
        pb = foot_pos_base_all[:, fi, :]
        pl = foot_pos_level_all[:, fi, :]
        tel[f"foot_{tag}_pos_world"] = pw
        tel[f"foot_{tag}_pos_base"] = pb
        tel[f"foot_{tag}_pos_level"] = pl
        tel[f"foot_{tag}_vel_world"] = central_diff_nonuniform(pw, t_run_s)
        tel[f"foot_{tag}_vel_base"] = central_diff_nonuniform(pb, t_run_s)
        tel[f"foot_{tag}_vz_level"] = central_diff_nonuniform(pl[:, 2], t_run_s)
        tel[f"foot_{tag}_terrain_z"] = foot_terrain_z_all[:, fi]
        tel[f"foot_{tag}_clearance_z"] = foot_clearance_z_all[:, fi]
        tel[f"foot_{tag}_signed_dist"] = foot_signed_dist_all[:, fi]
        tel[f"foot_{tag}_in_contact"] = foot_in_contact_all[:, fi]
        tel[f"foot_{tag}_penetration"] = foot_penetration_all[:, fi]

    # -----------------------------------------------------------------------
    # Step 2: Write telemetry_50hz.npz, telemetry_50hz.csv, elevation_slice.npz
    # -----------------------------------------------------------------------
    print("  [2/5] Writing telemetry_50hz.{npz,csv} and elevation_slice.npz ...")
    np.savez_compressed(clip_dir / "telemetry_50hz.npz", **tel)
    _write_telemetry_csv(clip_dir / "telemetry_50hz.csv", tel, expert_names, hm_valid_ratio)

    elev_payload: dict[str, Any] = {
        "t_s": t_s,
        "t_run_s": t_run_s,
        "inference_seq": inference_seq,
        "policy_hm": policy_hm,
        "policy_hm_present": np.asarray(policy_hm_present, dtype=bool),
        "origin_xy": np.asarray(hm_geom["origin_xy"], dtype=np.float64),
        "resolution": np.asarray(hm_geom["resolution"], dtype=np.float64),
        "forward_offset_m": np.asarray(hm_geom["forward_offset_m"], dtype=np.float64),
        "truth_hm_valid_mask": sport_valid_raw.astype(bool) if truth_hm is not None else np.zeros(n, dtype=bool),
    }
    if truth_hm is not None:
        elev_payload["truth_hm"] = truth_hm
    np.savez_compressed(clip_dir / "elevation_slice.npz", **elev_payload)

    # -----------------------------------------------------------------------
    # Step 3: Copy raw_log/ and export sim_context/
    # -----------------------------------------------------------------------
    print("  [3/5] Archiving raw_log/ and exporting sim_context/ ...")
    raw_info = _copy_raw_log_and_optional_slice(paths, clip_dir / "raw_log", slice_indices, total_rows)
    ctx_info = export_sim_context(
        out_ctx_dir=clip_dir / "sim_context",
        scene_xml_path=scene_xml_path,
        scene_source=scene_source,
        metadata=metadata,
        deploy_cfg=deploy_cfg,
        policy_dir=policy_dir,
        expert_names=expert_names,
        expert_source=expert_source,
        joint_ids_map=joint_ids_map,
        probe_summary=probe_summary,
        include_meshes=include_meshes,
    )

    # -----------------------------------------------------------------------
    # Step 4: Compute factual summary, write clip_meta.json & README.md
    # -----------------------------------------------------------------------
    print("  [4/5] Computing factual summary, writing clip_meta.json & README.md ...")
    tilt_deg = compute_tilt_deg(body_quat_wxyz, body_rpy)

    # Base world travel
    bp_ok = np.all(np.isfinite(base_pos_world), axis=1)
    base_travel: dict[str, float | None] = {
        "dx_m": None,
        "dy_m": None,
        "path_xy_m": None,
        "z_min_m": None,
        "z_max_m": None,
    }
    if np.any(bp_ok):
        p_ok = base_pos_world[bp_ok]
        base_travel = {
            "dx_m": round(float(p_ok[-1, 0] - p_ok[0, 0]), 4),
            "dy_m": round(float(p_ok[-1, 1] - p_ok[0, 1]), 4),
            "path_xy_m": round(
                float(np.sum(np.hypot(np.diff(p_ok[:, 0]), np.diff(p_ok[:, 1]))))
                if p_ok.shape[0] >= 2
                else 0.0,
                4,
            ),
            "z_min_m": round(float(np.min(p_ok[:, 2])), 4),
            "z_max_m": round(float(np.max(p_ok[:, 2])), 4),
        }

    # Foot replay summary
    foot_replay_summary: dict[str, dict[str, float | None]] = {}
    for tag in GO2_FEET:
        cz = tel[f"foot_{tag}_clearance_z"]
        sd = tel[f"foot_{tag}_signed_dist"]
        ic = tel[f"foot_{tag}_in_contact"]
        pn = tel[f"foot_{tag}_penetration"]
        foot_replay_summary[tag] = {
            "min_clearance_z_m": round(float(np.nanmin(cz)), 5) if np.any(np.isfinite(cz)) else None,
            "max_clearance_z_m": round(float(np.nanmax(cz)), 5) if np.any(np.isfinite(cz)) else None,
            "min_signed_dist_m": round(float(np.nanmin(sd)), 5) if np.any(np.isfinite(sd)) else None,
            "contact_duty_ratio": round(float(np.nanmean(ic)), 4) if np.any(np.isfinite(ic)) else None,
            "max_penetration_m": round(float(np.nanmax(pn)), 5) if np.any(np.isfinite(pn)) else None,
        }

    # Policy vs truth heightmap diff
    pol_truth_mae = pol_truth_rmse = pol_truth_max = None
    if policy_hm_present and truth_hm is not None:
        overlap = (
            sport_valid_raw[:, None, None]
            & (policy_hm[:, 1, :, :] < 0.5)
            & (truth_hm[:, 1, :, :] < 0.5)
        )
        if np.any(overlap):
            diff = np.abs(policy_hm[:, 0, :, :][overlap] - truth_hm[:, 0, :, :][overlap])
            pol_truth_mae = round(float(np.mean(diff)), 5)
            pol_truth_rmse = round(float(np.sqrt(np.mean(diff * diff))), 5)
            pol_truth_max = round(float(np.max(diff)), 5)

    # Expert occupancy
    expert_occ: dict[str, dict[str, float]] = {}
    expert_switches = 0
    if expert_weights.shape[1] > 0:
        valid_w = selected_expert_id >= 0
        if np.any(valid_w):
            sel_v = selected_expert_id[valid_w]
            wv = expert_weights[valid_w]
            expert_switches = int(np.sum(sel_v[1:] != sel_v[:-1])) if sel_v.size >= 2 else 0
            for k in range(wv.shape[1]):
                ename = expert_names[k] if k < len(expert_names) else f"expert_{k}"
                expert_occ[ename] = {
                    "selected_ratio": round(float(np.mean(sel_v == k)), 4),
                    "mean_weight": round(float(np.mean(wv[:, k])), 4),
                    "max_weight": round(float(np.max(wv[:, k])), 4),
                }

    def _stat3(arr: np.ndarray) -> dict[str, float | None]:
        v = arr[np.isfinite(arr)]
        if v.size == 0:
            return {"min": None, "max": None, "mean": None}
        return {
            "min": round(float(np.min(v)), 4),
            "max": round(float(np.max(v)), 4),
            "mean": round(float(np.mean(v)), 4),
        }

    onnx_v = onnx_ms[np.isfinite(onnx_ms)]
    onnx_stats = (
        {
            "p50": round(float(np.percentile(onnx_v, 50)), 3),
            "p95": round(float(np.percentile(onnx_v, 95)), 3),
            "max": round(float(np.max(onnx_v)), 3),
        }
        if onnx_v.size
        else {"p50": None, "p95": None, "max": None}
    )

    ff_max = float(np.nanmax(foot_force_raw)) if np.any(np.isfinite(foot_force_raw)) else math.nan
    nf_dists = nonfoot_min_dist[np.isfinite(nonfoot_min_dist)]
    top_nf_pairs = [
        {"pair": k, "count": v}
        for k, v in sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
    ]

    seq_ok = inference_seq[inference_seq >= 0]
    roll_deg_abs = np.abs(np.degrees(body_rpy[:, 0]))
    pitch_deg_abs = np.abs(np.degrees(body_rpy[:, 1]))
    av_norm = np.linalg.norm(body_gyro, axis=1)

    telemetry_summary = {
        "unique_inference_seq": int(np.unique(seq_ok).size) if seq_ok.size else 0,
        "valid_world_pose_frames": valid_world_count,
        "sportmodestate_valid_ratio": round(float(valid_world_count / n), 4),
        "base_travel": base_travel,
        "peak_abs_roll_deg": round(float(np.nanmax(roll_deg_abs)), 2) if np.any(np.isfinite(roll_deg_abs)) else None,
        "peak_abs_pitch_deg": round(float(np.nanmax(pitch_deg_abs)), 2) if np.any(np.isfinite(pitch_deg_abs)) else None,
        "peak_tilt_deg": round(float(np.nanmax(tilt_deg)), 2) if np.any(np.isfinite(tilt_deg)) else None,
        "peak_ang_vel_rad_s": round(float(np.nanmax(av_norm)), 3) if np.any(np.isfinite(av_norm)) else None,
        "peak_abs_dq_rad_s": round(float(np.nanmax(np.abs(dq_hw))), 3) if np.any(np.isfinite(dq_hw)) else None,
        "peak_abs_tau_nm": round(float(np.nanmax(np.abs(tau_hw))), 3) if np.any(np.isfinite(tau_hw)) else None,
        "onnx_inference_ms": onnx_stats,
        "cmd_vel_policy_source": cmd_source,
        "cmd_vel_policy": {
            "vx": _stat3(cmd_vel_policy[:, 0]),
            "vy": _stat3(cmd_vel_policy[:, 1]),
            "wz": _stat3(cmd_vel_policy[:, 2]),
        },
        "cmd_boost_ratio": round(float(np.mean(cmd_boost > 0)), 4),
        "foot_force_active": bool(math.isfinite(ff_max) and ff_max > 1.0),
        "foot_force_max": None if not math.isfinite(ff_max) else round(ff_max, 2),
        "expert_occupancy": expert_occ,
        "expert_switches": expert_switches,
        "foot_replay_summary": foot_replay_summary,
        "nonfoot_contact_frames": nf_lines_written,
        "nonfoot_worst_min_dist_m": round(float(np.min(nf_dists)), 5) if nf_dists.size else None,
        "nonfoot_top_pairs": top_nf_pairs,
        "events_jsonl_counts": {
            "lowcmd": sum(1 for e in events if e.get("kind") == "lowcmd"),
            "temperature": sum(1 for e in events if e.get("kind") == "temperature"),
        },
    }

    elevation_meta = {
        "width": hm_w,
        "height": 11,
        "resolution": hm_geom["resolution"],
        "origin_xy": hm_geom["origin_xy"],
        "forward_offset_m": hm_geom["forward_offset_m"],
        "offset_source": hm_geom["offset_source"],
        "policy_hm_present": policy_hm_present,
        "policy_hm_mean_valid_ratio": (
            round(float(np.nanmean(hm_valid_ratio)), 4) if policy_hm_present else None
        ),
        "truth_hm_present": truth_hm is not None,
        "truth_hm_valid_frames": valid_world_count if truth_hm is not None else 0,
        "policy_vs_truth_mae_m": pol_truth_mae,
        "policy_vs_truth_rmse_m": pol_truth_rmse,
        "policy_vs_truth_max_abs_err_m": pol_truth_max,
    }

    clip_meta: dict[str, Any] = {
        "bundle_format": "go2_mujoco_sim_closed_loop_v1",
        "clip_id": clip_id,
        "issue_number": clip_spec.get("issue_number"),
        "category": clip_spec.get("category", "policy"),
        "robot": "go2",
        "source_log_name": paths["csv_path"].name,
        "source_run_dir": paths["run_dir"].name,
        "fsm_state": metadata.get("state"),
        "policy_dir_name": policy_dir.name if policy_dir is not None else None,
        "onnx_sha256": ctx_info["provenance"]["onnx_sha256"],
        "expert_names": expert_names,
        "expert_names_source": expert_source,
        "sim_context_present": isinstance(metadata.get("sim_context"), dict),
        "slice_window_run_s": [round(actual_s0, 4), round(actual_s1, 4)],
        "core_window_run_s": [round(core_start_s, 4), round(core_end_s, 4)],
        "core_window_slice_s": [round(core_start_s - actual_s0, 4), round(core_end_s - actual_s0, 4)],
        "duration_s": round(dur_s, 4),
        "telemetry_rows": n,
        "source_total_rows": total_rows,
        "notes": str(clip_spec.get("notes") or ""),
        "scene": {
            "scene_xml_name": scene_xml_path.name,
            "scene_xml_source": scene_source,
            "n_terrain_geoms": int(probe_summary["n_terrain_geoms"]),
            "mujoco_version": probe_summary.get("mujoco_version"),
            "include_meshes": include_meshes,
        },
        "telemetry_summary": telemetry_summary,
        "elevation": elevation_meta,
        "raw_log": raw_info,
        "sim_context": {
            "files": ctx_info["files"],
            "physics_only_scene": "sim_context/scene/scene_physics_only.xml",
            "physics_only_robot": "sim_context/scene/robot_physics_only.xml",
        },
        "files": {
            "raw_log": "raw_log/",
            "telemetry_npz": "telemetry_50hz.npz",
            "telemetry_csv": "telemetry_50hz.csv",
            "elevation_npz": "elevation_slice.npz",
            "nonfoot_contacts_jsonl": "nonfoot_contacts.jsonl",
            "sim_context": "sim_context/",
        },
    }

    # -----------------------------------------------------------------------
    # Step 5: Mandatory self-validation
    # -----------------------------------------------------------------------
    print("  [5/5] Self-validating scene_physics_only.xml, NPZ/JSONL arrays & metadata ...")
    validation = _validate_sim_clip(
        clip_dir=clip_dir,
        probe_bin=probe_bin,
        expected_n=n,
        expected_terrain_geoms=int(probe_summary["n_terrain_geoms"]),
        expect_truth_hm=run_truth_hm,
        mujoco_dir=mujoco_dir,
    )
    clip_meta["validation"] = validation

    (clip_dir / "clip_meta.json").write_text(
        json.dumps(clip_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (clip_dir / "README.md").write_text(_build_clip_readme(clip_meta), encoding="utf-8")
    clip_meta["total_size_bytes"] = _dir_size_bytes(clip_dir)
    (clip_dir / "clip_meta.json").write_text(
        json.dumps(clip_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Final JSON load check on clip_meta.json
    reloaded_meta = json.loads((clip_dir / "clip_meta.json").read_text(encoding="utf-8"))
    if int(reloaded_meta["telemetry_rows"]) != n:
        raise RuntimeError(f"[{clip_id}] clip_meta.json row count mismatch after write")

    print(
        f"  DONE {clip_id}: {clip_meta['total_size_bytes'] / 1048576:.2f} MiB, "
        f"rows={n}, phys_xml_ok={validation['scene_physics_only_compiled']}, "
        f"truth_hm={validation['elevation_has_truth_hm']}, nonfoot_events={nf_lines_written}"
    )
    return clip_meta


def write_top_level_index(
    out_root: Path, clips_meta: list[dict[str, Any]], spec_meta: dict[str, Any]
) -> None:
    index_payload = {
        "bundle_format": "go2_mujoco_sim_closed_loop_v1",
        "title": spec_meta.get("title", out_root.name),
        "description": spec_meta.get(
            "description",
            "Video-free high-precision MuJoCo Go2 closed-loop diagnostic bundles "
            "(lossless 50 Hz telemetry, offline MuJoCo foot FK/clearance/contact replay, "
            "policy & ground-truth heightmaps, and self-contained simulation context).",
        ),
        "num_clips": len(clips_meta),
        "total_size_bytes": sum(int(c.get("total_size_bytes", 0)) for c in clips_meta),
        "clips": [
            {
                "issue_number": c.get("issue_number"),
                "clip_id": c["clip_id"],
                "category": c.get("category", ""),
                "source_log_name": c["source_log_name"],
                "fsm_state": c.get("fsm_state"),
                "scene_xml_name": c["scene"]["scene_xml_name"],
                "scene_xml_source": c["scene"]["scene_xml_source"],
                "slice_window_run_s": c["slice_window_run_s"],
                "core_window_run_s": c["core_window_run_s"],
                "duration_s": c["duration_s"],
                "telemetry_rows": c["telemetry_rows"],
                "expert_names": c.get("expert_names", []),
                "sportmodestate_valid_ratio": c["telemetry_summary"]["sportmodestate_valid_ratio"],
                "nonfoot_contact_frames": c["telemetry_summary"]["nonfoot_contact_frames"],
                "truth_hm_present": c["elevation"]["truth_hm_present"],
                "total_size_bytes": c.get("total_size_bytes", 0),
                "validated": bool((c.get("validation") or {}).get("valid")),
                "notes": c.get("notes", ""),
            }
            for c in clips_meta
        ],
    }
    index_path = out_root / "INDEX.json"
    index_path.write_text(json.dumps(index_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Self-validate INDEX.json
    reloaded = json.loads(index_path.read_text(encoding="utf-8"))
    if int(reloaded["num_clips"]) != len(clips_meta):
        raise RuntimeError("INDEX.json validation failed: num_clips mismatch")

    table_lines = [
        "| # | Clip ID | Category | Scene | Slice (`t_run_s`) | Rows | WorldPose | TruthHM | NonFoot | Size (MiB) | Valid |",
        "|---|---|---|---|---|---:|---:|:---:|---:|---:|:---:|",
    ]
    for i, c in enumerate(clips_meta, 1):
        s0, s1 = c["slice_window_run_s"]
        mb = c.get("total_size_bytes", 0) / 1048576.0
        wp = f"{c['telemetry_summary']['sportmodestate_valid_ratio']*100:.0f}%"
        thm = "YES" if c["elevation"]["truth_hm_present"] else "NO"
        nf = c["telemetry_summary"]["nonfoot_contact_frames"]
        ok = "YES" if (c.get("validation") or {}).get("valid") else "NO"
        table_lines.append(
            f"| {c.get('issue_number') or i} | `{c['clip_id']}` | `{c.get('category', '')}` | "
            f"`{c['scene']['scene_xml_name']}` | `[{s0:.1f}, {s1:.1f}]` | {c['telemetry_rows']} | "
            f"{wp} | {thm} | {nf} | {mb:.2f} | {ok} |"
        )

    readme = "\n".join(
        [
            f"# {index_payload['title']}",
            "",
            index_payload["description"],
            "",
            "## Clips",
            *table_lines,
            "",
            "## Quick Decoding Reference",
            "- `telemetry_50hz.npz`: Lossless float64/int32 arrays. Both hardware SDK order (`q_hw`, `dq_hw`, `tau_hw`, `lowcmd_q_hw` = FR/FL/RR/RL) and policy order (`q_policy`, `dq_policy`, `tau_policy`, `action_raw`, `q_des_policy`, `lowcmd_q_policy`) are included (`arr_policy[:, i] == arr_hw[:, policy_joint_ids_map[i]]`).",
            "- `elevation_slice.npz`: `policy_hm` and offline MuJoCo `truth_hm` have shape `[N, 2, W, 11]` (`ch0`: relative elevation clipped to `[-2, 2] m`, `ch1`: missing mask `1.0=missing, 0.0=valid`).",
            "- `nonfoot_contacts.jsonl`: Frame-indexed non-foot robot@terrain collision events from offline MuJoCo replay.",
            "- `sim_context/scene/scene_physics_only.xml`: Standalone physics-identical MuJoCo scene XML (visual meshes stripped, verified to compile with zero external mesh dependencies).",
            "",
        ]
    )
    (out_root / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--spec", type=Path, help="Path to multi-clip JSON spec file.")
    src_group.add_argument(
        "--log",
        type=Path,
        help="Single simulation log CSV or run_data_* directory (quick mode).",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output bundle root directory.")
    parser.add_argument("--clip-id", type=str, default=None, help="Clip ID (--log mode).")
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="MuJoCo scene XML override (path or filename under unitree_robots/go2/; --log mode).",
    )
    parser.add_argument("--slice-start", type=float, default=None, help="Slice start t_run_s (--log mode).")
    parser.add_argument("--slice-end", type=float, default=None, help="Slice end t_run_s (--log mode).")
    parser.add_argument("--core-start", type=float, default=None, help="Core window start t_run_s (--log mode).")
    parser.add_argument("--core-end", type=float, default=None, help="Core window end t_run_s (--log mode).")
    parser.add_argument("--category", type=str, default="policy", help="Category tag (--log mode).")
    parser.add_argument("--notes", type=str, default="", help="Factual symptom notes (--log mode).")
    parser.add_argument(
        "--include-meshes",
        action="store_true",
        help="Also copy visual .obj/.stl meshes into sim_context/scene/assets/.",
    )
    parser.add_argument(
        "--no-truth-hm",
        action="store_true",
        help="Skip offline ground-truth heightmap raycasting in elevation_slice.npz.",
    )
    parser.add_argument(
        "--mujoco-dir",
        type=Path,
        default=DEFAULT_MUJOCO_DIR,
        help="Path to MuJoCo SDK directory containing include/ and lib/.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing clip directories.")
    args = parser.parse_args()

    if args.spec is not None:
        raw_spec = json.loads(args.spec.expanduser().read_text(encoding="utf-8"))
        clips = raw_spec["clips"] if isinstance(raw_spec, dict) else raw_spec
        spec_meta = raw_spec if isinstance(raw_spec, dict) else {}
    else:
        log_p = args.log.expanduser().resolve()
        paths = resolve_log_paths(log_p)
        cid = args.clip_id or paths["stem"]
        clips = [
            {
                "issue_number": 1,
                "clip_id": cid,
                "category": args.category,
                "log_path": str(log_p),
                "scene_xml": args.scene,
                "_scene_from_cli": bool(args.scene),
                "slice_start_s": args.slice_start,
                "slice_end_s": args.slice_end,
                "core_start_s": args.core_start,
                "core_end_s": args.core_end,
                "notes": args.notes,
            }
        ]
        spec_meta = {
            "title": cid,
            "description": f"MuJoCo simulation closed-loop diagnostic bundle extracted from {paths['csv_path'].name}",
        }

    out_root = args.out_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    probe_bin = ensure_replay_probe_binary(args.mujoco_dir)
    print(f"Using mujoco_replay_probe binary: {probe_bin}")

    results: list[dict[str, Any]] = []
    for clip_spec in clips:
        meta = extract_one_clip(
            clip_spec=clip_spec,
            out_root=out_root,
            probe_bin=probe_bin,
            mujoco_dir=args.mujoco_dir,
            include_meshes=args.include_meshes,
            no_truth_hm=args.no_truth_hm,
            overwrite=args.overwrite,
        )
        results.append(meta)

    write_top_level_index(out_root, results, spec_meta)
    total_mb = sum(int(c.get("total_size_bytes", 0)) for c in results) / 1048576.0
    print(f"\nBUNDLE_READY: {out_root} ({len(results)} clip(s), {total_mb:.2f} MiB total)")


if __name__ == "__main__":
    main()
