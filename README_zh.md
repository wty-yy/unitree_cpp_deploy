<div align="center">
  <h1>Go2 RL CPP Deploy</h1>
  <p><a href="README.md">🌎 English</a> | <strong>🇨🇳 中文</strong></p>
</div>

在 Unitree Go2 Edu 上部署强化学习策略，可在 Orin NX 上运行，也可通过以太网连接外部电脑。参考 [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)。适用于 [go2_rl_lab](https://github.com/wty-yy/go2_rl_lab) 仓库模型的真机部署。

<table width="100%">
  <thead>
    <tr>
      <th width="33%" align="center"><div align="center">台阶</div></th>
      <th width="33%" align="center"><div align="center">前进 3.5 m/s，后退 4.4 m/s</div></th>
      <th width="33%" align="center"><div align="center">奔跑（俯视）</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="真机台阶演示" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/forward_stairs_DJI_20261017144009_0111_D_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="真机前进与后退演示" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/forward_backward_1x_then_0.5x.gif" /></td>
      <td align="center"><img width="100%" alt="真机快速奔跑演示" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/overlook_fastrun_DJI_20261017143527_0110_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center"><div align="center">斜坡</div></th>
      <th width="50%" align="center"><div align="center">楼梯间</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="真机斜坡行走演示" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/slope_DJI_20261017142100_0108_D_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="真机楼梯间行走演示" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/stairwell_DJI_20261017145051_0117_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

> 上述所有演示均由 [go2_mixed_moe_cts_v1.3.2resume_74k_0.687](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3.2resume_74k_0.687) 单一模型实现，使用 `Start + Up` 切换。

## 📦 安装与编译

```bash
# 安装依赖和 Git LFS
sudo apt install git-lfs libboost-program-options-dev libyaml-cpp-dev libeigen3-dev libfmt-dev libspdlog-dev
git lfs install

# 拉取 go2 分支及五个 ONNX 策略
git clone --branch go2 --single-branch https://github.com/wty-yy/unitree_cpp_deploy.git
cd unitree_cpp_deploy
git lfs pull
```

安装 [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2)，将对应架构的 ONNX Runtime 解压到 `deploy/thirdparty/`。

| 部署平台 | ONNX Runtime | 解压路径 |
|---|---|---|
| Orin NX | [aarch64 1.16.0](https://github.com/csukuangfj/onnxruntime-libs/releases/download/v1.16.0/onnxruntime-linux-aarch64-gpu-1.16.0.tar.bz2) | deploy/thirdparty/onnxruntime-linux-aarch64-gpu-1.16.0 |
| x64 Linux | [x64 1.24.2](https://github.com/microsoft/onnxruntime/releases/download/v1.24.2/onnxruntime-linux-x64-gpu-1.24.2.tgz) | deploy/thirdparty/onnxruntime-linux-x64-gpu-1.24.2 |

CMake 会自动选择对应架构的 ONNX Runtime。

编译命令如下：

```bash
cd deploy/robots/go2
cmake -B build && cmake --build build -j$(nproc)
```

### x86_64 TensorRT

x64 GPU ONNX Runtime 1.24.2 已包含 `libonnxruntime_providers_tensorrt.so`。系统需安装 NVIDIA 驱动、CUDA 12.x、cuDNN 9 和兼容的 TensorRT 10.x 运行时，无需单独编译 ONNX Runtime。版本要求见 [ONNX Runtime TensorRT 文档](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#requirements)。

Ubuntu 24.04 沿用 G1 的运行时安装方式：从 [NVIDIA CUDA 仓库](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/) 下载 `libnvinfer10`、`libnvinfer-plugin10` 和 `libnvonnxparsers10`。三个包选择相同的 TensorRT 版本和 CUDA 构建，并与本机 CUDA 环境匹配。其他 Ubuntu 版本使用对应的 NVIDIA 仓库。

```bash
# 在下载了上述三个运行时包的目录执行
sudo dpkg -i ./libnvinfer10_*_amd64.deb ./libnvinfer-plugin10_*_amd64.deb ./libnvonnxparsers10_*_amd64.deb
sudo ldconfig

# 在本仓库根目录检查依赖，所有库均应找到，不能出现 not found
ldd deploy/thirdparty/onnxruntime-linux-x64-gpu-1.24.2/lib/libonnxruntime_providers_tensorrt.so
ldd deploy/thirdparty/onnxruntime-linux-x64-gpu-1.24.2/lib/libonnxruntime_providers_cuda.so

# 已有 build 缓存了其他 ORT 路径时，显式指定 GPU 包
cmake -S deploy/robots/go2 -B deploy/robots/go2/build \
  -DONNXRUNTIME_ROOT="$PWD/deploy/thirdparty/onnxruntime-linux-x64-gpu-1.24.2"
cmake --build deploy/robots/go2/build -j$(nproc)
```

[config.yaml](deploy/robots/go2/config/config.yaml) 中绑定到 `Velocity_Right` 的 Skill4 策略 `v0.3.1_mixed_stairs_climb_bound_skill4_5k_20261113` 默认开启 TensorRT：

```yaml
onnx_tensorrt: true
onnx_warmup: true
```

后端按 TensorRT → CUDA → CPU 顺序注册。`onnx_cuda` 默认跟随 `onnx_tensorrt`，其他状态未配置时使用 CPU。控制循环启动前，每个策略预热两次，随后清空合成动作和循环状态。TensorRT 首次启动时在 `<policy_dir>/exported/trt_cache` 构建引擎，后续启动复用缓存。缓存应在目标机器生成，不在 x86 与 Orin 之间复制。将 `onnx_tensorrt` 设为 `false` 可让 Skill4 恢复 CPU 推理。

## 🚀 运行

### 🤖 Real Hardware

真机部署时，先使用官方遥控器按两次 L2 + A，使机器人趴下。随后启动本运控程序，程序会自动停止官方运控并接管控制。

```bash
# Orin NX，网卡按实际连接修改
./build/go2_ctrl -n eth0
```

### 🖥️ MuJoco Simulator

参考 [unitree_mujoco（go2 分支）](https://github.com/wty-yy/unitree_mujoco/tree/go2) 中的安装方法。完成安装后，先启动仿真器，再在另一终端启动控制程序：

```bash
# 在 unitree_mujoco 仓库根目录运行
./simulate/build/unitree_mujoco

# 在另一终端中，进入本仓库的 deploy/robots/go2 目录运行
./build/go2_ctrl -n lo
```

### 🎮 按键操作

| 按键 | 功能 |
|---|---|
| L2 + A | Passive → 站立；站立 / 策略 → 蹲下；蹲下 → 站立 |
| Start + Up / Down / Left / Right | 从站立或其他策略切换到对应策略 |
| L2 + B | 切换到 Passive 阻尼模式 |
| 按住 RT | 使用当前模型定义的 boost 指令范围 |
| L2 + Y | 启停固定指令，需先启用 `fixed_command.enabled` |

蹲下轨迹完成后自动进入 Passive。固定指令默认关闭。按键与状态参数见 [config.yaml](deploy/robots/go2/config/config.yaml)。

![Go2 按键操作与状态转换](asset/figures/go2_fsm.svg)

按键操作演示：

https://github.com/user-attachments/assets/d27f4d4b-208e-4212-b829-ad835e53c162

## 🛠️ 使用

### 🧠 策略

五个策略位于 [logs/go2/](logs/go2/)，每个包含 `exported/policy.onnx` 和 `params/deploy.yaml`。ONNX 通过 Git LFS 管理。

| 状态 | 策略目录（相对于 logs/go2） |
|---|---|
| Velocity_Up | [go2_rl_lab/go2_mixed_moe_cts_v1.3.2resume_74k_0.687](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3.2resume_74k_0.687) |
| Velocity_Down | [go2_rl_gym/go2_moe_cts_164k_0.6715](logs/go2/go2_rl_gym/go2_moe_cts_164k_0.6715) |
| Velocity_Left | [go2_rl_lab/go2_mixed_moe_cts_v1.3_8192_89k_0.69](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3_8192_89k_0.69) |
| Velocity_Right | [go2_rl_lab/skill_moe/v0.3.1_mixed_stairs_climb_bound_skill4_5k_20261113](logs/go2/go2_rl_lab/skill_moe/v0.3.1_mixed_stairs_climb_bound_skill4_5k_20261113) |
| 未绑定按键 | [go2_rl_robotlab/go2_moe_cts_v4.2_176k_0.6984](logs/go2/go2_rl_robotlab/go2_moe_cts_v4.2_176k_0.6984) |

`go2_rl_robotlab` 作为额外 checkpoint 保留。使用时将对应状态的 `policy_dir` 指向该目录。

#### ⚡ 加速模式

普通速度范围由各模型 `params/deploy.yaml` 中的 `commands.base_velocity.ranges` 定义。使用单级 `boost.ranges` 的模型配置如下：

| 状态 | 纵向（m/s） | 横向（m/s） | 转向（rad/s） | YAML 路径 |
|---|---|---|---|---|
| Velocity_Up | `[-4.5, 4.2]` | `[-0.5, 0.5]` | `[-1.0, 1.0]` | [deploy.yaml](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3.2resume_74k_0.687/params/deploy.yaml#L14) |
| Velocity_Left | `[-4.0, 4.0]` | `[-0.5, 0.5]` | `[-1.0, 1.0]` | [deploy.yaml](logs/go2/go2_rl_lab/go2_mixed_moe_cts_v1.3_8192_89k_0.69/params/deploy.yaml#L14) |

默认通过 `RT` 启用 boost，可在 [config.yaml](deploy/robots/go2/config/config.yaml) 中通过 `boost_button` 配置按钮。目前仅 `go2_rl_lab` 模型配置了 boost。

模型也可改为定义 `commands.base_velocity.boost1` 和 `boost2`，各自包含 `enabled` 和 `ranges`。两键同时按下时优先 `boost2`。FSM 中 `boost1_button` 默认 `RB`，`boost2_button` 默认 `RT`；两者支持与状态切换相同的按键表达式。新的四技能模型包普通、boost1、boost2 的 x 前向上限分别为 1、2、4 m/s。已有单级 `boost` / `boost_button` 配置保持原有行为。

策略目录相对于 [deploy/robots/go2/](deploy/robots/go2/) 解析。替换模型时同步更新 `policy.onnx` 和 `deploy.yaml`。

在恢复模型的 `params/deploy.yaml` 中设置 `bad_orientation_check: false`，可允许起身策略在翻倒时继续运行。该选项默认为 `true`，其他模型仍在倾角超过 2 rad 时自动切换到 Passive。

### ⚙️ 配置与工具

[config.yaml](deploy/robots/go2/config/config.yaml) 的 `Velocity_Right` 下提供以下可选配置，将对应配置中的 `enabled` 设为 `true` 即可启用，可按需复制到其他 FSM 状态。

| 配置 | 使用方法 |
|---|---|
| `velocity_command_damping` | 通过 `vx.speed_points` 和 `vx.time_constants` 平滑纵向指令，通过 `vx.max_acceleration` 和 `vx.max_deceleration` 限制加减速。 |
| `logging` | 通过 `dt` 设置采样间隔（秒），CSV 文件保存到策略目录的 `logs/` 下。 |
| `fixed_command` | 设置 `lin_vel_x`、`lin_vel_y`、`ang_vel_z` 和 `duration`（秒），通过 `L2 + Y` 启停预设指令。 |
| `joint_pos_udp` | 设置接收端的 `host`、`port` 和发送间隔 `dt`（秒），发送 12 个关节的实测位置；接收示例见 [udp_test.py](scripts/udp_test.py)。 |

FSM 和按键配置见 [robot_params.md](docs/robot_params.md)，观测分组见 [obs_group.md](docs/obs_group.md)。其他资源：[可视化脚本](deploy/tools/) 和 [Go2 URDF](resources/go2.urdf)。

单策略 CNN-MLP 导出使用 `single_obs`、`depth`、`obs_history_in` 输入，返回 `actions` 和 `obs_history_out`。加载器保留并可重置观测历史，不使用 LSTM 隐藏态或细胞态；原有五输入 CNN-LSTM 导出仍受支持。

### 策略路由导出

合并 mixed/climb/stairs 的 router 使用 `single_obs`、`height_map`、`obs_history_in`、`h_in` 和 `c_in` 输入。配套 `params/deploy.yaml` 中，使用包含 `policy_height_map` 的 `height_map` 观测组替代单策略的 `depth` 组。模型旁保留 `exported/router.yaml`，其中定义专家顺序（`mixed`、`climb`、`stairs`）、整数 `selected_id`、选择概率，以及按 `[router, mixed, climb, stairs]` 堆叠的四组 LSTM 状态，LSTM 模型的形状为 `[4,2,1,256]`；全 MLP router 为统一接口保留 `[4,1,1,1]` 的 h/c 占位输入输出，这些不是 LSTM 记忆。`OrtRunner` 负责状态回传和重置，并按 int64 读取 `selected_id` 后转换到浮点结果表；原有 `depth` 单策略导出仍受支持。通过目标 FSM 状态的 `policy_dir` 选择模型包。

运行 router 状态时，会独立于 CSV 日志，通过 DDS 通道 `rt/go2/policy_selection`（`std_msgs::msg::dds_::String_`）自动发布当前专家。名称按 `exported/router.yaml` 中的 `expert_order` 读取，当前模型为 `0=mixed`、`1=climb`、`2=stairs`。消息示例：`{"active":true,"selected_id":2,"selected_name":"stairs"}`；退出状态时发送 `{"active":false}`。配套 Go2 MuJoCo 在左上角显示新鲜数据，0.5 秒没有更新后隐藏。两个程序需要使用相同的 DDS 域和网络接口。

### 策略日志

在实际运行的 FSM 状态下开启日志，例如 `Velocity_Left`：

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

兼容原有 `logging: {enabled: true, dt: 0.02}` 格式。默认采样间隔为策略控制周期，仅在进入该状态后创建日志，再次进入时沿用同一记录。每份记录位于独立的 `{policy_dir}/logs/run_data_<时间戳>/` 目录，包含 CSV、`.metadata.json` 和 `.events.jsonl` 文件；CSV 每行写入后立即刷新。

`onnx_inference_ms` 仅计量 `Ort::Session::Run`，不包含观测计算、输入准备和输出复制。`inference_seq` 标识策略推理次数；日志采样更快时可能重复记录一次推理，更慢时可能跳过部分推理。观测、动作和耗时来自同一策略线程快照。电机字段按 `joint_ids_map` 排序，足端力保持 SDK 足端顺序。温度和 LowCmd 配置仅在变化时写入事件文件。`lowcmd_q` 记录实际发布的 `rt/lowcmd` 消息，同时包含有效性和接收时间差，缺失值为 NaN。`action_q_des` 可额外记录处理后的策略目标。上述设置只作用于所在的 FSM 状态。

### 仿真日志回放与闭环分析 Skill

[skills/close-loop-analysis-mujoco](skills/close-loop-analysis-mujoco/) 提供面向 MuJoCo 仿真日志（`run_data_*`）的本地 Rerun 交互式回放与无视频 50 Hz 闭环诊断打包工具，依赖同级目录下的 `../unitree_mujoco_go2`（可通过 `UNITREE_MUJOCO_GO2_ROOT` 覆盖）与已安装 `rerun-sdk` 的 Python 环境（可通过 `RERUN_PYTHON` 指定，默认自动探测同级 `../robot_automation/.env/bin/python`）。

![Go2 MuJoCo 仿真日志 Rerun 交互回放界面](asset/figures/sim_replay_rerun.jpg)

通过统一入口脚本 [run.sh](skills/close-loop-analysis-mujoco/run.sh) 启动回放、扫描或闭环打包：

```bash
# 查看最近录制的仿真日志列表
./skills/close-loop-analysis-mujoco/run.sh --list

# 一键回放最新一条仿真日志（支持连续多次运行，同时打开多个独立 Rerun 窗口）
./skills/close-loop-analysis-mujoco/run.sh --replay

# 回放指定日志目录/切片/亮色 3D 背景，或使用浏览器网页回放
./skills/close-loop-analysis-mujoco/run.sh --replay logs/go2/.../run_data_<时间戳> --slice-start 10 --slice-end 35
./skills/close-loop-analysis-mujoco/run.sh --replay --bg light
./skills/close-loop-analysis-mujoco/run.sh --replay --web --web-port 9092

# 回放已提取的闭环诊断 clip 目录
./skills/close-loop-analysis-mujoco/run.sh --replay debug_data/<bundle>/<clip_id>

# 快速扫描日志指标，或提取无视频 50 Hz 闭环诊断包并上传训练服务器
./skills/close-loop-analysis-mujoco/run.sh --scan
./skills/close-loop-analysis-mujoco/run.sh --extract --log logs/go2/.../run_data_<时间戳> --out-dir debug_data/<bundle>
```

回放界面内置 `3D Follow`、`3D Free`、`3D Collision & Contacts`、`3D Heightmap · Policy vs Truth` 四个 3D 视口标签页，以及 2D 高度图/误差图和同步的速度跟踪、SkillMoE 专家权重、4 足离地间隙、非足端碰撞与关节力矩曲线。生成的 `.rrd` 缓存默认保存在已 git-ignored 的 `debug_data/rerun_cache/` 下，同参数二次打开自动秒开缓存（加 `--rebuild` 可强制重建）。完整工作流与打包规范见 [SKILL.md](skills/close-loop-analysis-mujoco/SKILL.md)。

## 📄 许可证

项目自有代码采用 [MIT 许可证](LICENSE)。Unitree 派生代码的 Apache 2.0 条款见 [Unitree RL Lab 许可证](docs/licenses/unitree-rl-lab-license.txt)。

## 📚 引用

如果您觉得模型策略有用，请引用：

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
