<div align="center">
  <h1>Go2 RL CPP Deploy</h1>
  <p><strong>🌎 English</strong> | <a href="README_zh.md">🇨🇳 中文</a></p>
</div>

Deploy reinforcement learning policies on Unitree Go2 Edu, using an Orin NX or an external computer connected over Ethernet. Developed with reference to [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab). Supports real robot deployment of models from [go2_rl_lab](https://github.com/wty-yy/go2_rl_lab).

<table width="100%">
  <thead>
    <tr>
      <th width="33%" align="center"><div align="center">Stairs</div></th>
      <th width="33%" align="center"><div align="center">3.5 m/s Forward and 4.4 m/s Backward</div></th>
      <th width="33%" align="center"><div align="center">Running (Top View)</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="Real robot stair demo" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/forward_stairs_DJI_20261017144009_0111_D_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="Real robot forward and backward walking" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/forward_backward_1x_then_0.5x.gif" /></td>
      <td align="center"><img width="100%" alt="Real robot fast running" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/overlook_fastrun_DJI_20261017143527_0110_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center"><div align="center">Slope</div></th>
      <th width="50%" align="center"><div align="center">Stairwell</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="Real robot slope walking" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/slope_DJI_20261017142100_0108_D_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="Real robot stairwell walking" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/stairwell_DJI_20261017145051_0117_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

> All demonstrations above use a single model: [go2_mixed_moe_cts_v1.3.2resume_74k_0.687](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3.2resume_74k_0.687). Press `Start + Up` to select it.

## 📦 Setup and build

```bash
# Install dependencies and Git LFS
sudo apt install git-lfs libboost-program-options-dev libyaml-cpp-dev libeigen3-dev libfmt-dev libspdlog-dev
git lfs install

# Clone the go2 branch and download its five ONNX policies
git clone --branch go2 --single-branch https://github.com/wty-yy/unitree_cpp_deploy.git
cd unitree_cpp_deploy
git lfs pull
```

Install [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) and extract the ONNX Runtime package for your architecture into `deploy/thirdparty/`.

| Platform | ONNX Runtime | Path |
|---|---|---|
| Orin NX | [aarch64 1.16.0](https://github.com/csukuangfj/onnxruntime-libs/releases/download/v1.16.0/onnxruntime-linux-aarch64-gpu-1.16.0.tar.bz2) | deploy/thirdparty/onnxruntime-linux-aarch64-gpu-1.16.0 |
| x64 Linux | [x64 1.24.2](https://github.com/microsoft/onnxruntime/releases/download/v1.24.2/onnxruntime-linux-x64-gpu-1.24.2.tgz) | deploy/thirdparty/onnxruntime-linux-x64-gpu-1.24.2 |

CMake automatically selects the ONNX Runtime package for your architecture.

Build with the following commands:

```bash
cd deploy/robots/go2
cmake -B build && cmake --build build -j$(nproc)
```

### TensorRT on x86_64

The x64 GPU ONNX Runtime 1.24.2 package includes `libonnxruntime_providers_tensorrt.so`. Install the NVIDIA driver, CUDA 12.x, cuDNN 9 and compatible TensorRT 10.x runtime libraries; a separate ONNX Runtime build is unnecessary. See the [ONNX Runtime TensorRT requirements](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#requirements).

For Ubuntu 24.04, follow the same runtime installation method as G1: download `libnvinfer10`, `libnvinfer-plugin10` and `libnvonnxparsers10` from the [NVIDIA CUDA repository](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/). Choose the same TensorRT version and CUDA build for all three packages, matching your CUDA environment. Use the NVIDIA repository for your Ubuntu version on other releases.

```bash
# In the directory containing the three downloaded runtime packages
sudo dpkg -i ./libnvinfer10_*_amd64.deb ./libnvinfer-plugin10_*_amd64.deb ./libnvonnxparsers10_*_amd64.deb
sudo ldconfig

# From this repository root; resolve every dependency without "not found"
ldd deploy/thirdparty/onnxruntime-linux-x64-gpu-1.24.2/lib/libonnxruntime_providers_tensorrt.so
ldd deploy/thirdparty/onnxruntime-linux-x64-gpu-1.24.2/lib/libonnxruntime_providers_cuda.so

# Select the GPU package explicitly when an existing build caches another ORT path
cmake -S deploy/robots/go2 -B deploy/robots/go2/build \
  -DONNXRUNTIME_ROOT="$PWD/deploy/thirdparty/onnxruntime-linux-x64-gpu-1.24.2"
cmake --build deploy/robots/go2/build -j$(nproc)
```

The Skill4 policy `v0.3.1_mixed_stairs_climb_bound_skill4_5k_20261113`, bound to `Velocity_Right` in [config.yaml](deploy/robots/go2/config/config.yaml), enables TensorRT by default:

```yaml
onnx_tensorrt: true
onnx_warmup: true
```

Providers are registered in TensorRT → CUDA → CPU order. `onnx_cuda` defaults to `onnx_tensorrt`; other states use CPU unless configured. All policies run two warmup iterations before the control loop starts, then discard synthetic actions and recurrent state. The first TensorRT startup builds engines in `<policy_dir>/exported/trt_cache`; later starts reuse the cache. Generate caches on the target machine rather than copying them between x86 and Orin. Set `onnx_tensorrt: false` to return Skill4 to CPU.

## 🚀 Run

### 🤖 Real Hardware

For hardware deployment, use the official remote controller to make the robot lie down by pressing L2 + A twice. Then start this motion control program; it automatically stops the official motion controller and takes over control.

```bash
# Orin NX: select the interface connected to the robot
./build/go2_ctrl -n eth0
```

### 🖥️ MuJoco Simulator

For simulation deployment, follow the installation instructions in [unitree_mujoco (go2 branch)](https://github.com/wty-yy/unitree_mujoco/tree/go2). After installation, start the simulator, then start the controller in a separate terminal:

```bash
# From the unitree_mujoco repository root
./simulate/build/unitree_mujoco

# From this repository's deploy/robots/go2 directory in a separate terminal
./build/go2_ctrl -n lo
```

### 🎮 Button Controls

| Button | Action |
|---|---|
| L2 + A | Passive → stand; stand / policy → squat; squat → stand |
| Start + Up / Down / Left / Right | Select a policy from standing or another policy |
| L2 + B | Enter Passive damping mode |
| Hold RT | Use the boost command ranges defined by the current model |
| L2 + Y | Toggle a fixed command after enabling `fixed_command.enabled` |

The squat trajectory automatically finishes in Passive mode. Fixed commands are disabled by default. See [config.yaml](deploy/robots/go2/config/config.yaml) for transitions and state parameters.

![Go2 button controls and state transitions](asset/figures/go2_fsm.svg)

Button control demo:

https://github.com/user-attachments/assets/d27f4d4b-208e-4212-b829-ad835e53c162

## 🛠️ Usage

### 🧠 Policies

The five policies live in [logs/go2/](logs/go2/). Each contains `exported/policy.onnx` and `params/deploy.yaml`. ONNX files are managed with Git LFS.

| State | Policy directory (relative to logs/go2) |
|---|---|
| Velocity_Up | [go2_rl_lab/go2_mixed_moe_cts_v1.3.2resume_74k_0.687](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3.2resume_74k_0.687) |
| Velocity_Down | [go2_rl_gym/go2_moe_cts_164k_0.6715](logs/go2/go2_rl_gym/go2_moe_cts_164k_0.6715) |
| Velocity_Left | [go2_rl_lab/go2_mixed_moe_cts_v1.3_8192_89k_0.69](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3_8192_89k_0.69) |
| Velocity_Right | [go2_rl_lab/skill_moe/v0.3.1_mixed_stairs_climb_bound_skill4_5k_20261113](logs/go2/go2_rl_lab/skill_moe/v0.3.1_mixed_stairs_climb_bound_skill4_5k_20261113) |
| Unassigned | [go2_rl_robotlab/go2_moe_cts_v4.2_176k_0.6984](logs/go2/go2_rl_robotlab/go2_moe_cts_v4.2_176k_0.6984) |

`go2_rl_robotlab` is retained as an additional checkpoint. To use it, set the desired state's `policy_dir` to this directory.

#### ⚡ Boost Speed

Normal speed ranges come from `commands.base_velocity.ranges` in each model's `params/deploy.yaml`. For models with single-level `boost.ranges`:

| State | Longitudinal (m/s) | Lateral (m/s) | Yaw (rad/s) | YAML path |
|---|---|---|---|---|
| Velocity_Up | `[-4.5, 4.2]` | `[-0.5, 0.5]` | `[-1.0, 1.0]` | [deploy.yaml](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3.2resume_74k_0.687/params/deploy.yaml#L14) |
| Velocity_Left | `[-4.0, 4.0]` | `[-0.5, 0.5]` | `[-1.0, 1.0]` | [deploy.yaml](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3_8192_89k_0.69/params/deploy.yaml#L14) |

Boost uses `RT` by default. Configure the button with `boost_button` in [config.yaml](deploy/robots/go2/config/config.yaml). Currently, only `go2_rl_lab` models have boost configured.

Models may instead define `commands.base_velocity.boost1` and `boost2`, each with `enabled` and `ranges`. In that case `boost2` takes priority when both buttons are held. FSM `boost1_button` defaults to `RB`, and `boost2_button` to `RT`; both accept the same joystick expressions as transitions. The new four-skill package uses x upper limits 1 m/s normally, 2 m/s for boost1, and 4 m/s for boost2. Existing single-level `boost` / `boost_button` configurations retain their behavior.

Policy paths resolve relative to [deploy/robots/go2/](deploy/robots/go2/). Replace `policy.onnx` and `deploy.yaml` together when changing a model.

Set `bad_orientation_check: false` in a recovery model's `params/deploy.yaml` to allow its get-up policy to run while inverted. This option defaults to `true`, preserving the automatic transition to Passive above a 2 rad tilt for other models.

### ⚙️ Configuration and tools

[config.yaml](deploy/robots/go2/config/config.yaml) provides the following optional settings under `Velocity_Right`. Set `enabled: true` in each section to enable it; copy the section to another FSM state as needed.

| Configuration | Usage |
|---|---|
| `velocity_command_damping` | Smooth longitudinal commands with `vx.speed_points` and `vx.time_constants`; set `vx.max_acceleration` and `vx.max_deceleration` to limit acceleration and deceleration. |
| `logging` | Set `dt` to the sampling interval in seconds. CSV files are saved in the policy directory's `logs/` folder. |
| `fixed_command` | Set `lin_vel_x`, `lin_vel_y`, `ang_vel_z`, and `duration` (seconds), then press `L2 + Y` to start or stop the preset command. |
| `joint_pos_udp` | Set the receiver's `host` and `port`, and the sending interval `dt` (seconds), to stream the 12 measured joint positions. See [udp_test.py](scripts/udp_test.py) for a receiver example. |

See [robot_params.md](docs/robot_params.md) for FSM and button settings, and [obs_group.md](docs/obs_group.md) for observations. Additional resources: [visualization scripts](deploy/tools/) and [Go2 URDF](resources/go2.urdf).

Single-policy CNN-MLP exports use `single_obs`, `depth`, and `obs_history_in`, returning `actions` and `obs_history_out`. The loader keeps/reset the observation history without LSTM hidden/cell state; existing five-input CNN-LSTM exports remain supported.

### Policy router exports

A combined mixed/climb/stairs router uses `single_obs`, `height_map`, `obs_history_in`, `h_in`, and `c_in`. In its `params/deploy.yaml`, use a `height_map` observation group containing `policy_height_map` instead of the single-policy `depth` group. Retain `exported/router.yaml` alongside the model: it defines expert order (`mixed`, `climb`, `stairs`), integer `selected_id`, probabilities, and the four stacked LSTM states `[router, mixed, climb, stairs]` with shape `[4,2,1,256]` for LSTM actors. All-MLP router exports keep `[4,1,1,1]` placeholder h/c inputs/outputs for the same interface; these are not LSTM memory. `OrtRunner` handles their feedback/reset and reads `selected_id` as int64 before exposing it in its float result map. Existing `depth` single-policy exports remain supported. Choose the package through the intended FSM state's `policy_dir`.

Router states automatically publish the current expert on DDS topic `rt/go2/policy_selection` (`std_msgs::msg::dds_::String_`), independently of CSV logging. Names come from `exported/router.yaml` in `expert_order`; the current export maps `0=mixed`, `1=climb`, `2=stairs`. Payload example: `{"active":true,"selected_id":2,"selected_name":"stairs"}`. Leaving the state publishes `{"active":false}`. The matching Go2 MuJoCo viewer displays fresh selections at the top left and hides them after 0.5 seconds without updates. Both programs must use the same DDS domain and network interface.

### Policy logging

Enable logging on the FSM state you run, for example `Velocity_Left`:

```yaml
logging: true
logging_dt: 0.02
logging_options:
  obs: true
  action_raw: true
  robot_state: true
  commands: true
  inference_outputs: true
  lowcmd: true
  obs_terms: false
  action_q_des: false
```

The existing `logging: {enabled: true, dt: 0.02}` format remains supported. The default interval is the policy control period. Recordings start only when the state is entered and are reused on re-entry. Each recording has its own `{policy_dir}/logs/run_data_<timestamp>/` directory with CSV, `.metadata.json`, and `.events.jsonl` files; CSV rows are flushed immediately.

`onnx_inference_ms` measures only `Ort::Session::Run`, excluding observations, input preparation and output copying. `inference_seq` identifies the policy evaluation; faster logging may repeat a result and slower logging may skip results. Observation/action/timing fields come from one policy-thread snapshot. Motor fields use `joint_ids_map` order; foot forces retain SDK foot order. Temperature and LowCmd configuration changes are stored as events. `lowcmd_q` records the published `rt/lowcmd` message, with validity and reception age; missing data is NaN. `action_q_des` optionally records the processed policy target. These options do not enable logging on other FSM states.

### Simulation log replay & closed-loop analysis skill

[skills/close-loop-analysis-mujoco](skills/close-loop-analysis-mujoco/) provides an interactive Rerun replay viewer and a video-free 50 Hz closed-loop diagnostic bundle pipeline for MuJoCo simulation logs (`run_data_*`). It uses the sibling `../unitree_mujoco_go2` repo (override via `UNITREE_MUJOCO_GO2_ROOT`) and a Python environment with `rerun-sdk` (override via `RERUN_PYTHON`, auto-detected from `../robot_automation/.env/bin/python` by default).

![Go2 MuJoCo simulation log interactive Rerun replay](asset/figures/sim_replay_rerun.jpg)

Use the unified launcher [run.sh](skills/close-loop-analysis-mujoco/run.sh) for replay, log scanning, and bundle extraction:

```bash
# List recent simulation logs
./skills/close-loop-analysis-mujoco/run.sh --list

# Replay the latest simulation log (supports opening multiple independent Rerun windows)
./skills/close-loop-analysis-mujoco/run.sh --replay

# Replay a specific log slice, light 3D background, or browser web viewer
./skills/close-loop-analysis-mujoco/run.sh --replay logs/go2/.../run_data_<timestamp> --slice-start 10 --slice-end 35
./skills/close-loop-analysis-mujoco/run.sh --replay --bg light
./skills/close-loop-analysis-mujoco/run.sh --replay --web --web-port 9092

# Replay an extracted closed-loop bundle clip
./skills/close-loop-analysis-mujoco/run.sh --replay debug_data/<bundle>/<clip_id>

# Scan summary metrics or extract a video-free 50 Hz diagnostic bundle
./skills/close-loop-analysis-mujoco/run.sh --scan
./skills/close-loop-analysis-mujoco/run.sh --extract --log logs/go2/.../run_data_<timestamp> --out-dir debug_data/<bundle>
```

The viewer includes four 3D tabs (`3D Follow`, `3D Free`, `3D Collision & Contacts`, `3D Heightmap · Policy vs Truth`), 2D policy heightmap & error heatmaps, and synchronized velocity tracking, SkillMoE expert weights, 4-foot clearance/contact, non-foot collision, and joint torque plots. Generated `.rrd` caches are stored in git-ignored `debug_data/rerun_cache/` and reused automatically when inputs are unchanged (pass `--rebuild` to regenerate). See [SKILL.md](skills/close-loop-analysis-mujoco/SKILL.md) for the full closed-loop handoff workflow.

## 📄 License

Project-owned code uses the [MIT license](LICENSE). Apache 2.0 terms for Unitree-derived code are in the [Unitree RL Lab license](docs/licenses/unitree-rl-lab-license.txt).

## 📚 Citation

If you find the model policies useful, please cite:

```bibtex
@INPROCEEDINGS{WuT-RSS-26,
    AUTHOR    = {Tianyang Wu AND Hanwei Guo AND Yuhang Wang AND Junshu Yang AND Xinyang Sui AND Jiayi Xie AND Xingyu Chen AND Zeyang Liu AND Xuguang Lan},
    TITLE     = {{Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion}},
    BOOKTITLE = {Proceedings of Robotics: Science and Systems},
    YEAR      = {2026},
    ADDRESS   = {Sydney, Australia},
    MONTH     = {July},
    DOI       = {10.15607/RSS.2026.XXII.156}
}
```
