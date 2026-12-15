# CHANGELOG

## Unreleased

1. Expose read-only policy-cycle command history, FSM events and loaded configuration/model identities for 50 Hz Automation recording (`MotionRecording.h`)
2. Publish live multi-expert SkillMoE selection weights over the external velocity socket (`PolicySelectionPublisher.h`, `ExternalVelocity.h`, `policy_selection_test.cpp`)
3. Add configurable velocity command damping and two-tier boost support (`VelocityCommandDamper.h`, `velocity_command_damper_test.cpp`)
4. Add G1 4-skill SkillMoE `Velocity_B` state (`RB + B`) with TensorRT precompile/switch prewarm and lightweight 50 Hz CSV logging (`logging_options` excluding heavy `obs`/`lowcmd` vectors)
5. Record resolved SkillMoE `expert_names` in `MotionRecording::info()` and per-step 50 Hz `expert_weights`/`selected_id` in `MotionRecording::command()` with bounded datagram batching
6. Expose active ONNX Runtime execution providers and precision (`Algorithms`/`OrtRunner`), record policy runtime metadata in `MotionRecording::policy_runtime()`, and attach per-step `onnx_inference_ms`, `policy_step_ms`, and optional `height_map_ready` to `MotionRecording::command()` samples with standalone CTest coverage (`motion_recording_test.cpp`)
7. Handle YAML `policy_dir: null` safely in `make_policy_catalog()` (`PolicyCatalog.h`) so disabled states with null `policy_dir` do not throw `YAML::TypedBadConversion` on startup
8. Dispatch read-only `recording_info` and `recording_batch` queries outside `ExternalVelocity::mutex_`, skip redundant unchanged-state `MotionRecording::state()` locks in `ExternalVelocity::update()`, and enlarge the `MotionRecording` ring buffer from `512` to `2048` samples (`kMaxSamples`) with O(1) offset lookup and early 64-sample batch break (`ExternalVelocity.h`, `MotionRecording.h`, `motion_recording_test.cpp`)

## 20261113 v0.7.3

1. Add a TensorRT execution provider with a per-policy engine cache (`<policy_dir>/exported/trt_cache`) and CUDA fallback for RL, BFM, and mimic policies
2. Precompile every enabled policy during `g1_ctrl` startup, before the operator can switch, and add `onnx_warmup` to opt a state out
3. Defer switches into `Velocity_*` and `BFM_goal`: the target policy runs `FSM.switch_prewarm_frames` (default 5) control frames in the background while the previous state keeps publishing `LowCmd`, then hands over
4. Refactor `State_BFM` policy execution into shared `init_policy_state()` and `policy_step()` used by both the control thread and the deferred-switch prewarm
5. Log FSM switch duration plus RL state entry, reset, and first-step timings to diagnose switching latency
6. Document policy precompilation, deferred switching, and the `onnx_cuda` default (it follows `onnx_tensorrt`)

## 20261112 v0.7.2

1. Expose FSM bindings, resolved policy directories, disabled states, and motion-overlay keys through the read-only `policy_catalog` interface
2. Hold measured joints until the first complete RL action on state entry and hand off immutable action snapshots across policy and control threads
3. Keep FSM entry targets and gains within the complete `LowCmd` publication lock
4. Add `height_map` observations and configurable `height_map.offset_x` origin validation
5. Resolve symbolic ONNX batch dimensions to `1` and reject other unsupported dynamic dimensions
6. Join the keyboard input thread on destruction for clean process exit

## 20261101 v0.7.1

1. Default `obs_terms` and `action_q_des` to `false` while keeping other RL logging categories enabled
2. Start RL logging on first state entry and append to the existing log on state re-entry
3. Record `onnx_inference_ms` around `Ort::Session::Run` with matching `inference_seq` in RL logs
4. Extend regression tests for logging defaults, state entry/re-entry, and feedforward/recurrent inference timing

## 20261029 v0.7

1. Add `recurrent_height_map` policy inference with observation history, LSTM state, and reset support
2. Add paired DDS height-map and missing-mask inputs with validation, timeout handling, and zero velocity commands when unavailable
3. Add ONNX input-size validation and recurrent-policy, height-map, and logging tests
4. Extend RL logging with torso IMU, published `LowCmd`, telemetry validity, configuration events, and per-run metadata

## 20261026 v0.6.9

1. Add command-driven `step_frequency` and `step_phase` observations with smoothed frequency, standstill freezing, random reset phase, and one update per control step
2. Update `config.yaml` policies for `Velocity_Y`, `Velocity_X`, and `Velocity_A` to `v0.1.5.post2_15.5k`, `v0.1.5.post1_29k`, and `v0.1.5.post1_40k`
3. Add the three velocity ONNX models and matching deployment configurations; remove the replaced `stadium_control_38k` model

## 20261019 v0.6.8

1. 删除外部速度桥中的电机遥测采集与上报，电机故障码和温度改由上层程序直接订阅 DDS `LowState` 获取
2. 默认 `config.yaml` 注释 OmniXtreme 状态、切换按键及其配置
3. 更新外部速度桥测试，移除电机遥测相关用例
4. 更新 `38k` 的 `ang_vel_z` 范围：普通 `[-3.0, 3.0]`、boost `[-2.0, 2.0]` rad/s

## 20261009 v0.6.7

1. 新增`BeyondMimic`中`joint_vel_reference`和`z_axis_yaw_projection`的配置项
2. 删除默认的`joint_filters.q_target.enabled=true`
3. 修改默认的`Mimic`结束的状态为`Passive`

## 20261007 v0.6.6
1. 新增Boost支持`boost_button: RT`，`commands.base_velocity.boost.ranges`下做boost模型下的最大速度配置
2. 新增`enable_bad_orientation_check: false`开关，默认为true

## 20260609 v0.6.5
1. 新增state preflight机制，在创建状态前检查`policy_dir`、`deploy_yaml`、onnx模型、latent文件和motion文件是否存在，当Velocity/BFM/OmniXtreme/BeyondMimic等模型依赖缺失时，自动禁用对应state，不再导致程序启动失败，触发已禁用state时保持当前状态，并持续输出warning说明禁用原因
2. 重构overlay注册
3. `motion_files`统一放在`FSM.BeyondMimic.motion_files`下，overlay根据`target_state`读取目标状态的动作列表

## 20260522 v0.6.4
1. 新增filter类，支持LPF, Kalman滤波两种，可在配置文件中直接对Velocity, BFM, Omnixtreme配置
2. g1的Velocity中新增logger记录

## 20260429 v0.6.3
**新增BeyondMimic***
1. 默认是一个自己用kimodo生成的dailylife_back_2_3向后走的模型+轨迹，使用方法参考[config.yaml](deploy/robots/g1/config/config.yaml)中的BeyondMimic配置，通过`RT + A.on_pressed`切换到该模型

## 20260316
### v0.6
**新增OmniXtreme模型**
1. 新增 [State_OmniXtreme.h](deploy/robots/g1/include/State_OmniXtreme.h) / [State_OmniXtreme.cpp](deploy/robots/g1/src/State_OmniXtreme.cpp):
    - 接入 G1 OmniXtreme base policy + residual policy + FK ONNX 推理
    - 支持从 `motion npz` 读取参考轨迹，并在状态内完成 `PERM/INV_PERM` 顺序转换
    - 支持初始 yaw 对齐、anchor 6D 姿态构造、残差观测拼接、真机 PD/friction/envelope 控制输出
2. FSM 与配置集成:
    - 在 [config.yaml](deploy/robots/g1/config/config.yaml) 新增 `OmniXtreme` 状态
    - 新增 `RT + X.on_pressed` 进入 OmniXtreme
    - `Y.on_pressed` 切换轨迹, `X.on_pressed` 重置当前轨迹
3. 文档更新:
    - 在 [docs/g1_setup_zh.md](docs/g1_setup_zh.md) 增加 OmniXtreme 配置说明
4. 使用注意:
    - `params/deploy.yaml` 的 `joint_ids_map` 必须与训练时 G1 URDF 顺序一致
    - 轨迹 `body_quat_w` 与 FK `rot` 输出按 `wxyz` 解释
    - raw action 不做额外 `[-1, 1]` 裁剪，动作保护依赖关节限位与 envelope
    - 进入状态前机器人姿态应尽量接近目标轨迹首帧
### v0.5.1
**新增G1 Loco v0.0.5.1模型，降低踏地的声音**
1. 删除之前的v0.0.5运控模型，新增v0.0.5.1，并在配置中加入对BFM-Zero支持，在摔倒后可以通过BFM重新站立后进入运控
2. 切换运控RB+Y，切换BFM RT+Y

## 20260305 v0.5
**新增G1 BFM-Zero部署支持Onnxruntime CUDA加速**
1. 新增 [State_BFM.h](deploy/robots/g1/include/State_BFM.h) / [State_BFM.cpp](deploy/robots/g1/src/State_BFM.cpp):
    - 支持 G1 BFM-Zero 三种任务模式: `goal` / `reward` / `tracking`
    - 支持从 `npz` 读取潜变量 (`goal_inference` / `reward_inference` / `tracking_inference`)
    - ONNX Runtime 推理默认优先使用 CUDA，自动回退 CPU
    - 新增推理线程内统计并打印区间平均推理耗时 `avg_infer_ms`
2. FSM 集成:
    - 在 [main.cpp](deploy/robots/g1/main.cpp) 注册 `State_BFM`
    - 在 [config.yaml](deploy/robots/g1/config/config.yaml) 增加 `BFM_goal` / `BFM_reward` / `BFM_tracking` 配置项
    - 新增 `Velocity` 与 `BFM_*` 之间两两切换（与 `FixStand` 触发按键保持一致）
3. BFM 手柄控制逻辑与 Python 对齐:
    - 进入 BFM 状态后默认启用策略
    - 保留 `start` / `next` / `reset` 三类交互
4. BFM 观测构建重构:
    - 从“完全手写历史缓存”改为复用 FSM `ObservationManager`
    - BFM `deploy.yaml` 的 `observations` 改为 `obs_base` + `obs_hist` 双组，解决同名 key 冲突
    - `State_BFM` 中按固定顺序拼接 `obs_base + obs_hist`，并将历史帧顺序转换为与 Python 一致
5. 文档更新:
    - 完善 [docs/g1_setup_zh.md](docs/g1_setup_zh.md) 的 G1 BFM 使用方法与配置说明

## 20260301 v0.4
**重构 FSM 框架: 从硬编码转为 YAML 配置驱动，支持声明式状态注册和跳转**

1. [BaseState.h](deploy/include/FSM/BaseState.h):
    - 新增 `FsmFactory`/`FsmMap` 工厂类型定义和 `getFsmMap()` 全局工厂注册表
    - 新增 `REGISTER_FSM(Derived)` 宏，在头文件中自动注册 FSM 状态类到工厂
2. [CtrlFSM.h](deploy/include/FSM/CtrlFSM.h):
    - 新增 `CtrlFSM(YAML::Node cfg)` 构造函数，从配置文件 `FSM._` 节自动读取状态声明（id/type），通过工厂创建状态实例
    - 分离 `start()` 方法，支持先注册再启动
    - 状态管理从裸指针改为 `std::shared_ptr<BaseState>`
3. [FSMState.h](deploy/include/FSM/FSMState.h):
    - 移除硬编码的 `L2+B → Passive` 转换逻辑
    - 新增从 YAML `transitions` 节读取跳转条件，使用 DSL 解析器将字符串表达式编译为运行时谓词
4. 新增 [unitree_joystick_dsl.hpp](deploy/include/unitree_joystick_dsl.hpp):
    - 手柄按键组合 DSL 解析器，支持 `+`(AND)、`|`(OR)、`!`(NOT)、`()`分组、`.on_pressed`/`.on_released`/`.pressed` 状态检测、`LT(2s)` 长按检测
5. [State_FixStand.h](deploy/include/FSM/State_FixStand.h) / [State_Passive.h](deploy/include/FSM/State_Passive.h) / [State_RLBase.h](deploy/include/FSM/State_RLBase.h):
    - 构造函数统一为 `(int state, std::string state_string)` 签名
    - 添加 `REGISTER_FSM` 宏注册
    - `State_RLBase` 移除 `policy_key`/`config_name` 参数，改为从 `FSM.{state_string}.policy_dir` 读取
6. `robots/g1` 适配:
    - `Types.h` 移除 `FSMMode` 枚举，状态 ID 改由 config.yaml 定义
    - `main.cpp` 用 `CtrlFSM(param::config["FSM"])` + `fsm->start()` 替代手动创建和注册
    - `State_RLBase.cpp` 适配新构造函数，用 `FSMStringMap.right.at("Passive")` 替代枚举
    - `config.yaml` 新增 `_` 节声明状态和 `transitions` 节定义跳转条件
7. 详细配置使用方法见 [docs/robot_params.md](docs/robot_params.md)

## 20260216 v0.3
**加入g1人形机器人适配更新，后续上传稳定运控模型**
1. [manager_term_cfg.h](deploy/include/isaaclab/manager/manager_term_cfg.h):
    - 新增 `get(int n)` 方法返回单帧数据, 修复 gym-style history 叠帧 bug (原 `get()` 返回全帧拼接, 外层再循环导致 5×5 膨胀)
    - `ObsFunc` 签名增加 `YAML::Node params` 参数
    - scale/clip 处理从 `get()` 移到 `add()` 中, 新增 `scale_first` 选项
    - 新增 `params` 成员存储 term 配置, 新增 `size()` 方法
2. [observation_manager.h](deploy/include/isaaclab/manager/observation_manager.h):
    - 支持 observation group: 底层存储改为 `unordered_map<string, vector<ObservationTermCfg>>`, `compute()` 返回 `unordered_map<string, vector<float>>`
    - gym-history 分支改用 `term.get(h)` 取单帧, 修复维度膨胀
    - `REGISTER_OBSERVATION` 宏签名增加 `params` 参数
    - 新增 `_prepare_group_terms()`, 自动识别单 group (flat) / 多 group 配置格式
3. [algorithms.h](deploy/include/isaaclab/algorithms/algorithms.h):
    - `act()` / `forward()` 入参从 `vector<float>` 改为 `unordered_map<string, vector<float>>`
    - `OrtRunner` 动态检测所有模型 input 名称和 shape, 不再硬编码 `input_names={"obs"}`
    - 支持多 input tensor 推理
4. [observations.h](deploy/include/isaaclab/envs/mdp/observations/observations.h):
    - 所有 term 处理函数签名增加 `YAML::Node params` 参数, 对应 `item["params"]` 内容, 从中读取配置参数
    - `joint_pos`/`joint_pos_rel`/`joint_vel_rel` 改为从 `params["asset_cfg"]["joint_ids"]` 读取 `joint_ids`
    - `gait_phase` 改为从 `params["period"]` 读取周期
5. 新增[Observation Group](./docs/obs_group.md)使用说明

## 20260125 v0.2
1. 添加固定指令执行功能:
    - 在[config.yaml](deploy/robots/g1/config/config.yaml)的`fixed_command.enabled`字段打开该功能, 并设置固定指令值
    - 在真机上通过按键组合`L2 + Y`启动固定指令执行，并再次按下该组合键停止执行固定指令
    - `fixed_command`如果设置了默认执行时间`duration`，则在启动后会持续执行该指令一段时间后自动停止
## 20251208 v0.1
1. 新增 `DataLogger` 运行时 CSV 记录，通过 `logging` 和 `logging_dt` 配置，文件保存到 `{policy_dir}/logs`
2. ONNX推理逻辑修改: 修改 `OrtRunner` 类，新增 `forward()` 接口，支持多输出推理，解决隐藏状态提取问题
