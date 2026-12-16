# Simulation Bundle Specification & Output Schema

Reference for [scan_sim_log.py](../scripts/scan_sim_log.py),
[extract_sim_bundle.py](../scripts/extract_sim_bundle.py), and
[mujoco_replay_probe.cpp](../scripts/mujoco_replay_probe.cpp).

## 1. Input Spec Schema (`clips_spec.json`)

```json
{
  "title": "Unitree Go2 MuJoCo Simulation Issue Slices",
  "description": "Factual video-free 50 Hz telemetry, MuJoCo offline replay, heightmaps, and self-contained sim_context bundles.",
  "clips": [
    {
      "issue_number": 1,
      "clip_id": "issue01_stairs_toe_catch",
      "category": "policy",
      "log_path": "/home/yy/Coding/robotics/unitree_cpp_deploy_go2/logs/go2/go2_rl_lab/skill_moe/<policy>/logs/run_data_<ts>",
      "scene_xml": null,
      "slice_start_s": 10.0,
      "slice_end_s": 35.0,
      "core_start_s": 13.0,
      "core_end_s": 32.0,
      "notes": "Factual symptom description only; no speculative root-cause claims."
    }
  ]
}
```

Field notes:
- `log_path` (aliases `log`, `log_dir`): Path to a `run_data_*.csv` file or its
  enclosing `run_data_*` directory containing
  `run_data_*.{csv,metadata.json,events.jsonl}`.
- `scene_xml` (alias `scene`): Optional explicit MuJoCo scene XML path
  (absolute or relative to `unitree_robots/go2/`, `.xml` suffix optional). Set
  `null` or omit to auto-resolve from
  `run_data_*.metadata.json["sim_context"]["scene_path"]`.
- `slice_start_s` / `slice_end_s`: Optional (`null` or omitted = full log
  duration `[t_min, t_max]` in `t_run_s`). When slicing an incident, pad 2–5 s
  before `core_start_s` and after `core_end_s`.
- `core_start_s` / `core_end_s`: Optional; default to `slice_start_s` /
  `slice_end_s`.
- `category`: Optional tag (default `"policy"`).
- `notes`: Purely factual symptom description and observation pointers.

## 2. Scene Resolution & Automatic `rt/go2/sim_context` Capture

### Scene XML Precedence
`scan_sim_log.py` and `extract_sim_bundle.py` resolve the exact MuJoCo scene
XML in order:
1. Explicit `--scene <xml>` CLI flag or clip spec `scene_xml`.
2. Captured `run_data_*.metadata.json["sim_context"]["scene_path"]` (then
   `scene_name`).
3. Fallback to `unitree_mujoco_go2/simulate/config.yaml["robot_scene"]`
   resolved under `unitree_robots/go2/`.

### Automatic `rt/go2/sim_context` Capture
`unitree_mujoco_go2` (`Go2Bridge` / `SimContextPublisher`) publishes a compact
JSON string on DDS topic `rt/go2/sim_context` (`std_msgs::msg::dds_::String_`)
immediately on the first tick, with a 200 ms startup retry and 1 Hz steady-state
refresh, in both GUI and `--headless` modes. `unitree_cpp_deploy_go2`
(`State_RLBase` / `Go2LoggingTelemetry`) passively subscribes to
`rt/go2/sim_context` and embeds the parsed object into `run_data_*.metadata.json`
(rewriting `.metadata.json` once if `rt/go2/sim_context` arrives after the
initial metadata write):

- `sim_context_topic`: `"rt/go2/sim_context"`
- `sim_context_received`: `true` when received (`false` on real hardware or
  omitted on legacy logs)
- `sim_context`: parsed JSON object (or `null` on real hardware):
  - `simulator`: `"unitree_mujoco_go2"`
  - `mujoco_version`: MuJoCo runtime version string (`mj_versionString()`)
  - `scene_path`: canonical/absolute path of loaded scene XML
  - `scene_name`: scene filename basename (e.g. `"stairs.xml"`)
  - `domain_id`, `interface`: DDS domain ID and network interface
  - `motor_torque_scale`: global motor torque scale
  - `joint_torque_scales`: `[hip, thigh, calf]` per-joint torque multipliers
  - `policy_height_map`, `forward_elevation`, `shift_elevation_forward`,
    `elevation_forward_offset`
  - `camera_height_map`: `{enabled, debug, training_augmentation, seed,
    camera_position, camera_mount_rpy, camera_pitch_deg, horizontal_fov_deg,
    vertical_fov_deg, near, far, camera_fps, cache_size, resolution,
    max_delay_steps}`

### Simulated 4-Foot Contact Forces (`foot_force`)
`Go2Bridge` populates `LowState.foot_force[0..3]` in SDK leg order
(`FR=0, FL=1, RR=2, RL=3`) by summing normal terrain contact forces
(`mj_contactForce` `f[0]`, clamped to `int16_t [0, 32767]`) between each foot
geom and world terrain geoms (`body_weldid == 0`). `State_RLBase` logs raw
`foot_force_0..3` and thresholded `foot_contact_0..3` (`foot_force > 10.0`).
For older logs recorded before this change, `foot_force_raw` is all zeros while
offline MuJoCo replay still reconstructs exact geometric contact flags and
penetration depths whenever `sportmodestate` world pose is present.

## 3. Output Bundle Layout (Video-Free)

```text
<bundle_name>/
├── INDEX.json
├── README.md
└── <clip_id>/
    ├── clip_meta.json
    ├── README.md                     # Factual quantitative telemetry summary ONLY
    ├── raw_log/                      # Verbatim run_data_*.{csv,metadata.json,events.jsonl} (+ <stem>.sliced.csv if windowed)
    ├── telemetry_50hz.npz            # Lossless float64/int32 synchronized 50 Hz arrays (89 keys)
    ├── telemetry_50hz.csv            # Human/script-readable 50 Hz table
    ├── elevation_slice.npz           # policy_hm [N,2,W,11] + truth_hm [N,2,W,11] + grid geometry
    ├── nonfoot_contacts.jsonl        # Frame-indexed non-foot robot@terrain collision events
    └── sim_context/
        ├── scene/                    # Verbatim scene XML + recursively included terrains/*.xml, robot XML, <hfield>/texture PNGs
        │   ├── <scene>.xml
        │   ├── <included_robot>.xml  # + terrains/*.xml when included
        │   ├── scene_physics_only.xml    # Standalone verified physics XML (visual meshes stripped)
        │   ├── robot_physics_only.xml    # Companion mesh-free robot collision/kinematics XML
        │   ├── hfields/                  # Rewritten <hfield> PNGs (when scene uses heightfields)
        │   ├── imgs/ or textures/        # Copied <texture file=...> PNGs (when present)
        │   └── assets/                   # Optional visual meshes (only when --include-meshes is passed)
        ├── simulate_config.yaml      # Snapshot of simulate/config.yaml
        ├── sim_context.json          # Live captured rt/go2/sim_context payload (when present)
        ├── deploy.yaml               # From metadata / policy_dir
        ├── fsm_config.yaml           # From metadata / deploy config.yaml
        ├── router.yaml               # If present in policy_dir/exported/
        ├── go2_joints.json           # Hardware & policy joint orders, MJCF position/ctrl limits, IMU offset, foot radii
        └── policy_provenance.json    # Policy dir, ONNX SHA-256, expert_names, git commits, XML SHA-256s
```

By design, `rgb_clip.mp4`, `keyframes/`, and `v2_recording/` are not generated
for MuJoCo simulation bundles.

## 4. Go2 Kinematics, Joint Order & `telemetry_50hz.npz` Schema

### Joint Order Conventions
- **Raw `State_RLBase` CSV**: `q_*`, `dq_*`, `tau_*`, `lowcmd_q_*` are logged
  in **policy order** (`joint_ids_map`).
- **Hardware LowState order (`*_hw`)**: `FR_{hip,thigh,calf}`,
  `FL_{hip,thigh,calf}`, `RR_{hip,thigh,calf}`, `RL_{hip,thigh,calf}` (matching
  Unitree SDK2 LowState and MuJoCo actuators).
- **SkillMoE policy order (`*_policy`)**: Read from `.metadata.json["joint_ids_map"]`
  (or `deploy.yaml`); standard Go2 SkillMoE mapping is
  `[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]` (`FL, FR, RL, RR`).
- In `telemetry_50hz.npz`, **both** orders are exported and satisfy
  `arr_policy[:, i] == arr_hw[:, policy_joint_ids_map[i]]`.

### World Pose & IMU-to-`base_link` Compensation
In `unitree_mujoco_go2`, `rt/sportmodestate` reports the world-frame position
and linear velocity of the `imu` site (`imu_pos_world`, `imu_vel_world`).
`mujoco_replay_probe.cpp` reads the exact `imu` site offset `imu_local` from
the compiled `mjModel` and reconstructs exact `base_link` pose and velocity:
- `base_pos_world = imu_pos_world - R * imu_local`
- `base_vel_world = imu_vel_world - R * (imu_gyro × imu_local)`
- `base_vel_body  = R^T * base_vel_world`

### `telemetry_50hz.npz` Arrays (89 Keys)
- **Timing & status**: `t_s` (slice-relative), `t_run_s` (log-relative),
  `unix_time`, `inference_seq`, `onnx_inference_ms`, `lowstate_tick`,
  `sportmodestate_valid`, `sportmodestate_age_ms`.
- **World/base kinematics**: `imu_pos_world`, `imu_vel_world`, `base_pos_world`,
  `base_vel_world`, `base_vel_body`, `terrain_z_under_base`.
- **Body IMU**: `body_quat_wxyz`, `body_rpy`, `body_gyro`, `body_acc`.
- **Commands**: `cmd_vel_policy` (decoded unscaled `[vx, vy, wz]` actually fed
  into the policy observation buffer, supporting both
  `observations_use_gym_history=false/true` and `obs_terms`),
  `cmd_joystick_raw`, `cmd_boost`.
- **SkillMoE routing**: `expert_names`, `expert_weights`, `selected_expert_id`.
- **Joints & actions**: `joint_names_hw`, `policy_joint_ids_map`, `q_hw`,
  `dq_hw`, `tau_hw`, `lowcmd_q_hw`, `q_policy`, `dq_policy`, `tau_policy`,
  `action_raw`, `q_des_policy`, `lowcmd_q_policy`.
- **Raw foot contact telemetry**: `foot_force_raw` (`[N, 4]` SDK order
  `FR, FL, RR, RL`), `foot_contact_raw` (`[N, 4]`).
- **Offline MuJoCo replay FK, clearance & contacts** (for each leg
  `L` in `{FR, FL, RR, RL}`):
  - `foot_{L}_pos_world`, `foot_{L}_pos_base`, `foot_{L}_pos_level`
  - `foot_{L}_vel_world`, `foot_{L}_vel_base`, `foot_{L}_vz_level`
  - `min_foot_z_level`, `front_mean_foot_z_level`, `rear_mean_foot_z_level`,
    `left_mean_foot_z_level`, `right_mean_foot_z_level`
  - `foot_{L}_terrain_z` (downward terrain-only `mj_ray` hit under foot XY)
  - `foot_{L}_clearance_z` (`foot_z_world - foot_radius - terrain_z`)
  - `foot_{L}_signed_dist` (exact 3D `mj_geomDistance` to nearest terrain geom,
    capped at `2.0 m`)
  - `foot_{L}_in_contact` (`1.0` when signed distance or active contact
    `<= 0.004 m`), `foot_{L}_penetration` (positive depth in metres)
  - `nonfoot_contact_count` (`int32`, `-1` when world pose is invalid),
    `nonfoot_min_dist` (`float64`, `NaN` when `nonfoot_contact_count <= 0`)

### Non-Foot Collision Log (`nonfoot_contacts.jsonl`)
Every frame where any non-foot robot collision geom (`body_weldid != 0`,
excluding `FR`/`FL`/`RR`/`RL` foot spheres) contacts a terrain geom
(`body_weldid == 0`, `geom_group != 4`) with `contact.dist <= 0.002 m` emits one
JSON line with deduplicated `pairs`:

```json
{"frame": 412, "t_s": 8.24, "t_run_s": 18.24, "inference_seq": 413, "nonfoot_count": 1, "min_dist_m": -0.0031, "pairs": ["FL_calf#g18@stair_step_04"]}
```

## 5. Policy vs Ground-Truth Heightmaps (`elevation_slice.npz`)
- `t_s`, `t_run_s`, `inference_seq`
- `policy_hm` (`float32 [N, 2, W, 11]`): Exact heightmap tensor observed by the
  policy from `obs_height_map_*` (`W = 17` full grid or `W = 9` forward grid):
  - Channel 0: relative terrain height (`clip(z_terrain - base_z, -2.0, 2.0)`),
    `0.0` where missing.
  - Channel 1: missing mask (`1.0` = unobserved/missing, `0.0` = valid).
- `policy_hm_present` (`bool` scalar), `origin_xy` (`float64 [2]`),
  `resolution` (`0.1`), `forward_offset_m` (`float64` scalar),
  `truth_hm_valid_mask` (`bool [N]`).
- `truth_hm` (`float32 [N, 2, W, 11]`): Offline MuJoCo ground-truth downward
  terrain raycast sampled at the identical `PolicyHeightMapPublisher` grid
  (`origin_xy`, `resolution = 0.1 m`, `forward_offset_m`, yaw-aligned to
  `base_link`; invalid-pose frames default channel 1 `missing_mask` to `1.0`).
  Present whenever at least one frame has valid world pose and `--no-truth-hm`
  is not set. Comparing `policy_hm` against `truth_hm` directly separates
  camera-based heightmap latency/occlusion/noise from policy control issues.

## 6. Self-Contained Physics Scene & Mandatory Self-Validation
- `sim_context/scene/scene_physics_only.xml` and `robot_physics_only.xml` strip
  visual-only mesh geoms while keeping all terrain primitives, heightfields
  (with bundled PNGs), robot collision geoms, inertial properties, joints, and
  actuators intact—allowing the remote training server to load or replay the
  exact MuJoCo scene immediately without visual `.stl`/`.obj` assets.
- At the end of every extraction, `extract_sim_bundle.py` automatically verifies:
  1. `sim_context/scene/scene_physics_only.xml` compiles cleanly from an
     isolated `cwd` (`/tmp`) via `mujoco_replay_probe --validate-only` (asserting
     12 actuators and exact `n_terrain_geoms` parity with the source scene) and
     via `simulate/mujoco/bin/compile` (when present).
  2. `telemetry_50hz.npz` (`allow_pickle=False`, all 89 keys),
     `elevation_slice.npz`, `nonfoot_contacts.jsonl`, `clip_meta.json`, and
     `INDEX.json` load cleanly with consistent frame counts.

## 7. Factual-Only Documentation Standard
When filling `notes`, `README.md`, or the handoff prompt:
- **Do include**: exact `t_run_s` / `t_s` intervals, scene XML & `sim_context`
  settings (`camera_height_map`, torque scales, heightmap offset), decoded
  `cmd_vel_policy`, measured `base_vel_body`, IMU peaks, foot clearance /
  signed-distance / `nonfoot_contacts.jsonl` counts & geom pairs, `policy_hm`
  vs `truth_hm` discrepancies, SkillMoE expert weights, policy path & ONNX
  SHA-256, and user-observed physical symptoms.
- **Do NOT include**: unverified root-cause guesses about training rewards,
  network architecture bugs, or domain randomization inside the bundle
  metadata—let the training AI form hypotheses directly from the raw data,
  physics scene, and training code.
