---
name: close-loop-analysis-mujoco
description: >-
  Scan Unitree Go2 MuJoCo simulation logs (unitree_cpp_deploy_go2 State_RLBase
  run_data_*.csv, .metadata.json, .events.jsonl), extract video-free lossless
  50 Hz diagnostic bundles with offline MuJoCo 4-foot FK, terrain clearance,
  3D signed distance, foot and non-foot collision events, policy vs ground-truth
  heightmaps, and self-contained physics-only MuJoCo scenes (sim_context/),
  package verified .tar.xz archives, upload to a remote training server with
  Docker bind-mount and SHA-256 checks, and dispatch an investigation prompt
  into a remote tmux AI session (agy/codex/claude). Use when the user asks to
  analyze, slice, package, upload, or hand off Go2 MuJoCo simulation logs or
  policy issues to a remote training AI (MuJoCo 仿真日志打包、仿真闭环分析、
  上传服务器分析、提取 run_data_*.csv 诊断包).
---

# Close-Loop Analysis MuJoCo (Go2)

End-to-end workflow to turn local `unitree_cpp_deploy_go2` `State_RLBase`
simulation logs recorded against `unitree_mujoco_go2` into validated, factual,
video-free diagnostic bundles for a remote training/policy AI, upload them to
the training server, and trigger investigation inside a remote `tmux` AI pane.

Compared to real-robot `close-loop-analysis-recording`, simulation bundles
deliberately omit `rgb_clip.mp4`, `keyframes/`, and `v2_recording/`. Instead,
they pair lossless 50 Hz controller telemetry with offline MuJoCo replay
(`mujoco_replay_probe.cpp`) for exact 4-foot kinematics, vertical sole
clearance, 3D signed distance, foot and non-foot terrain collisions, `[N, 2, W, 11]`
policy vs ground-truth heightmaps, and a self-contained `sim_context/`
(including a verified standalone `scene_physics_only.xml`).

Workspace directory conventions (both directories are git-ignored in
`.gitignore`):
- Place specs, handoff prompts, temporary scripts, and plots under
  `debug_ai/<YYYYMMDD_HHMMSS>_<name>/`.
- Place bulk extracted bundles and `.tar.xz` archives directly under
  `debug_data/<YYYYMMDD_HHMMSS>_<name>/` with no duplicate bulk copies in
  `debug_ai/`.

Runtime: uses system `/usr/bin/python3` (`numpy`, `PyYAML`, stdlib only) and
auto-compiles `mujoco_replay_probe.cpp` against the sibling
`../unitree_mujoco_go2/simulate/mujoco/{include,lib}` (override via
`UNITREE_MUJOCO_GO2_ROOT` or `--mujoco-dir`).

## Pipeline

### 1. Confirm Scope & Target
Confirm (or extract from the user's request):
- Source `State_RLBase` log path(s): either a `run_data_*.csv` file or its
  enclosing `run_data_*` directory (typically under
  `/home/yy/Coding/robotics/unitree_cpp_deploy_go2/logs/go2/.../logs/run_data_*/`).
- Target scene XML: automatically captured via DDS `rt/go2/sim_context` into
  `run_data_*.metadata.json["sim_context"]` on current simulator/deploy builds;
  confirm an explicit `--scene <xml>` override only for older logs lacking
  `sim_context` or when testing an alternate scene.
- Issue list with target time windows (`t_run_s`, seconds from log start) and
  factual symptom descriptions, or full-run extraction.
- Remote handoff target (when uploading/notifying): SSH host, host upload
  directory, Docker container name + in-container path (if containerized),
  `tmux` target pane (e.g. `go2:1.4`), and target report path (e.g.
  `mytest/todos/todo_sim_analysis.md`).

### 2. Scan Simulation Logs & Locate Exact Windows
Run [scan_sim_log.py](./scripts/scan_sim_log.py) with `/usr/bin/python3`:

```bash
python3 skills/close-loop-analysis-mujoco/scripts/scan_sim_log.py \
  --log /home/yy/Coding/robotics/unitree_cpp_deploy_go2/logs/go2/.../logs/run_data_<ts> \
  --window 10:35:stair_climb
```

Optional flags: `--scene <xml>` (override scene XML on older logs without
`sim_context`), `--step <sec>` (bin width for `--window` timeline, default
`1.0`, `0` to suppress), and `--json-out <path>` (save structured JSON report).

Verify:
- Log duration, sample count, unique `inference_seq`, FSM state, policy
  directory, and resolved SkillMoE `expert_names`.
- Captured `sim_context` (`scene_path` / `scene_name`, `camera_height_map.enabled`,
  `motor_torque_scale`, `joint_torque_scales`)—or note that `--scene` must be
  passed explicitly for legacy logs.
- `sportmodestate` valid ratio & world travel `(dx, dy, z_min..z_max)` (needed
  for world-frame foot clearance, non-foot contacts, and `truth_hm`),
  `foot_force` activity, and `obs_height_map` valid ratio.
- Peak body tilt, `|dq|`, `|tau|`, expert weight occupancy, and per-window
  metrics to choose exact `slice_start_s` / `slice_end_s` (leave 2–5 s margin
  around `core_start_s` / `core_end_s`).

### 3. Extract Lossless 50 Hz + MuJoCo Replay Bundle
Write a multi-clip spec under `debug_ai/<ts>_<name>/src/clips_spec.json` (see
[references/bundle-spec.md](./references/bundle-spec.md) and
[examples/clips_spec.example.json](./examples/clips_spec.example.json)) and
run [extract_sim_bundle.py](./scripts/extract_sim_bundle.py):

```bash
python3 skills/close-loop-analysis-mujoco/scripts/extract_sim_bundle.py \
  --spec debug_ai/<ts>_<name>/src/clips_spec.json \
  --out-dir debug_data/<ts>_<name>/<bundle_name>
```

For a single simulation log (full duration or one window) without writing a
JSON spec first:

```bash
python3 skills/close-loop-analysis-mujoco/scripts/extract_sim_bundle.py \
  --log /home/yy/Coding/robotics/unitree_cpp_deploy_go2/logs/go2/.../logs/run_data_<ts> \
  --clip-id <clip_id> \
  --slice-start 10.0 --slice-end 35.0 \
  --core-start 13.0 --core-end 32.0 \
  --category policy \
  --notes "<factual symptom description>" \
  --out-dir debug_data/<ts>_<name>/<bundle_name>
```

Useful optional flags:
- `--scene <xml>`: Override auto-detected scene XML in `--log` mode (required
  for accurate replay on older logs without `sim_context`; in `--spec` mode set
  per-clip `scene_xml`).
- `--include-meshes`: Also copy visual `.obj`/`.stl` mesh assets under
  `sim_context/scene/assets/` (omitted by default to keep archives compact).
- `--no-truth-hm`: Skip ground-truth raycast heightmap generation (`truth_hm`)
  when only kinematics/contacts are needed.
- `--mujoco-dir <dir>`: Path to MuJoCo SDK containing `include/` and `lib/`
  (default: `../unitree_mujoco_go2/simulate/mujoco`).
- `--overwrite`: Overwrite existing `<clip_id>` output directories.

Mandatory bundle guardrails:
- **Factual only**: `README.md`, `INDEX.json`, and `clip_meta.json` record
  quantitative telemetry, timestamps, policy provenance, contact/clearance
  facts, and user-observed symptoms only—never speculate on root causes inside
  the bundle.
- **Built-in validation**: `extract_sim_bundle.py` auto-compiles and runs
  `mujoco_replay_probe.cpp` (cached under `/tmp/go2_sim_bundle_build/`),
  verifies `sim_context/scene/scene_physics_only.xml` from an isolated `cwd`
  (`/tmp`) via both `mujoco_replay_probe --validate-only` (asserting 12
  actuators and exact `n_terrain_geoms` parity) and `simulate/mujoco/bin/compile`
  (when present), and validates `telemetry_50hz.npz` (89 keys),
  `elevation_slice.npz`, `nonfoot_contacts.jsonl`, `clip_meta.json`, and
  `INDEX.json` frame-count consistency. Do not hand-edit outputs after
  validation without re-verifying.
- **Legacy log awareness**: Older logs without `rt/sportmodestate` (`base_pos`
  absent/NaN) still export complete body/level-frame FK, joint/action/command
  arrays, and `policy_hm`, while world-frame clearance, non-foot contacts, and
  `truth_hm` are marked unavailable/NaN.

### 4. Pack, Upload & Dispatch to Remote Server AI
Prepare the handoff prompt file under
`debug_ai/<ts>_<name>/src/server_prompt.txt` (template in
[references/server-handoff.md](./references/server-handoff.md)), then run
[dispatch_to_server_ai.sh](./scripts/dispatch_to_server_ai.sh):

```bash
bash skills/close-loop-analysis-mujoco/scripts/dispatch_to_server_ai.sh \
  --bundle-dir debug_data/<ts>_<name>/<bundle_name> \
  --host <ssh_host> \
  --remote-host-dir <host_upload_dir> \
  --container <docker_container> \
  --container-dir <container_upload_dir> \
  --tmux-target <session:win.pane> \
  --prompt-file debug_ai/<ts>_<name>/src/server_prompt.txt
```

Supports staged execution via `--pack-only`, `--upload-only`, `--notify-only`,
`--skip-pack`, and `--dry-run`. Full execution performs:
1. Multi-threaded `tar -cf - | xz -T0 -6 -c`, `.sha256` generation, and local
   `tar -tJf` verification.
2. Remote `docker inspect` mount check (verifying `<host_upload_dir>` maps to
   `<container_upload_dir>`) and `tmux capture-pane` readiness check.
3. `rsync -ah --info=progress2` of `.tar.xz` + `.tar.xz.sha256` and remote
   `sha256sum -c`.
4. Safe multi-line prompt injection via `tmux load-buffer` +
   `tmux paste-buffer -p` (bracketed paste) + `sleep 0.5` +
   `tmux send-keys Enter`, followed by post-send `tmux capture-pane`.

### 5. Verify Delivery & Report Back
- Confirm post-send `capture-pane` shows the remote AI running (spinner /
  `Loading...` / incremented turn counter).
- **TUI scroll-lock caveat**: In `agy` TUI, if the viewport was scrolled up
  earlier, new turns accumulate below the fold (`↓ N lines · M turns`).
  Verify progress via the bottom status line and verify completion by checking
  the target markdown report's mtime and size on the server.
- Summarize local archive path + SHA-256, extracted clip table (scene, window,
  frame count, `sim_context` provenance, validation status), remote host and
  container paths, and dispatch status using clickable `file://` links.

## Local Interactive Rerun Replay (Optional)

To visually inspect raw `run_data_*` logs or extracted bundle clips locally in
an interactive Rerun UI modeled after `robot_automation` (3D Go2 V25 + MuJoCo
terrain + Follow/Free/Collision/Heightmap tabs + 2D heightmap error +
synchronized velocity / SkillMoE / foot clearance / joint curves), use the
convenience launcher [run.sh](./run.sh) (wrapping
[replay_sim_rerun.py](./scripts/replay_sim_rerun.py)):

```bash
# Replay newest log automatically (auto-discovers rerun-sdk python)
./skills/close-loop-analysis-mujoco/run.sh --replay

# List newest logs or replay a specific log window / extracted clip directory
./skills/close-loop-analysis-mujoco/run.sh --list
./skills/close-loop-analysis-mujoco/run.sh --replay \
  /path/to/run_data_<ts> --scene stairs.xml --slice-start 10 --slice-end 35
./skills/close-loop-analysis-mujoco/run.sh --replay \
  debug_data/<ts>_<name>/<bundle>/<clip_id>
```

Useful flags: `--web [--web-port 9092]` (browser web viewer), `--no-open --rrd <out.rrd>`
(export `.rrd` only), `--camera follow|free`, `--hm-hz 15`, `--no-truth-hm`.
Generated `.rrd` caches default to `debug_data/rerun_cache/` (git-ignored) and
are kept strictly local—never pack `.rrd` files into server upload archives.
