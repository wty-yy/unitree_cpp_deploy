# Changelog

## v0.1.1 - 2026-11-27

1. Add URDF joint torque request limiting (`JointTorqueLimit.h`, `hip: 23.7, thigh: 23.7, calf: 45.43 N·m`) using motor-side PD proportional scaling only (rejecting unsupported `direct_torque: true` configs)
2. Add two-level velocity boost (`boost1`/`boost2`) in `VelocityCommandDamper`, configurable `bad_orientation_check` for getup models, and TensorRT/CUDA ONNX Runtime execution provider selection with startup warmup (`OrtRunner` + `ort_runner` test)
3. Expose read-only policy-cycle command history, FSM events, loaded configuration/model identities, and resolved SkillMoE `expert_names`/`expert_weights`/`selected_id` via `MotionRecording` and `PolicySelectionPublisher`
4. Accept `0.3 m` forward-offset height maps alongside unshifted and `0.5 m` grids, and enable lightweight 50 Hz CSV logging (`logging_options`) on the Go2 4-skill `Velocity_Down` state
5. Add Go2 12-joint URDF `q_des` hard-limit clipping (`JointPositionLimit.h`, distinct front/rear thigh ranges matching `go2.xml`, `0.05 rad` default margin, global/per-state YAML overrides, non-finite fallback, and rate-limited warnings without mutating `_raw_actions`)
6. Fix `State_RLBase` re-entry stale `_processed_actions` hazard by clearing `_processed_actions` in `JointAction::reset()` and adding a thread-safe generation-guarded policy target buffer so `command.motor_cmd()[i].q()` tracks measured `lowstate->q()` until the first fresh inference completes
7. Add optional disabled-by-default per-state `height_map_tilt_mask` in `ManagerBasedRLEnv` (masks `height_map_image` to all-missing on large roll/tilt with hysteresis recovery without flipping `height_map_ready`, resetting `alg`, or zeroing velocity commands) and allow direct `Passive -> Velocity_Left` (`start + left`) entry with null-`policy_dir` fallback safety
8. Add pre-hardware Go2 getup regression gate suite (`scripts/getup_gate/`: open-loop log replay, 1 kHz MuJoCo closed-loop physics gate, and `run_getup_gate.sh`) and expand standalone C++ CTest coverage (`joint_position_limit`, `rl_safety_env`, `motion_recording`, `policy_height_map`, `policy_selection`, `velocity_command_damper`, `ort_runner`)

## v0.1 - 2026-11-09

1. Add Skill-MoE loading for `history` and `height_map` inputs, resolve dynamic batch to `1`, and validate tensor shapes and types
2. Expose initialized FSM key bindings and resolved policy directories through the read-only `policy_catalog` bridge query
3. Accept shifted height-map origins and require matching timestamps, widths, and origins for elevation and missing-mask pairing
4. Add standalone CMake bridge tests for Go2 four-direction bindings and read-only catalog queries
5. Set `Velocity_Down` to `skill_moe/mixed_climb_5k`, set `Velocity_Left` to `skill_moe/mixed_stairs_5k`, and disable `Velocity_Right`
6. Handle `policy_dir: null` in policy catalog queries across `yaml-cpp` versions
