# Remote Server Upload & Tmux AI Handoff Reference

Reference for [dispatch_to_server_ai.sh](../scripts/dispatch_to_server_ai.sh).

## 1. Typical Environment Convention (Example: Go2 RL Server)

Verify every parameter on the actual target before running; never assume
paths or pane IDs without inspecting them first.

| Item | Typical Value (2026-12 Go2 Example) | How to Verify |
|---|---|---|
| SSH host | `4090_133` | `ssh 4090_133 hostname` |
| Docker container | `wutianyang-go2-rl-lab-3-ea` | `ssh 4090_133 "docker ps --format '{{.Names}}'"` |
| Host upload dir | `/data/user/wutianyang/Coding/robotics/go2_rl_lab_dev/mytest/debug` | `docker inspect --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}' <container>` |
| In-container dir | `/home/user/Coding/robotics/go2_rl_lab_dev/mytest/debug` | `docker exec <container> ls -ld <container_dir>` |
| Target `tmux` pane | `go2:1.4` | `ssh 4090_133 "tmux list-panes -a -F '#{session_name}:#{window_index}.#{pane_index} #{pane_current_command} #{pane_current_path}'"` |
| Target report path | `mytest/todos/todo_sim_analysis.md` | Check existing `mytest/todos/` before overwriting or creating a new todo |

## 2. Pre-Flight Checklist Before Dispatch

1. **Archive integrity**:
   - Compress with `tar -cf - <bundle_dir> | xz -T0 -6 -c > <bundle_dir>.tar.xz`.
   - Write `<bundle_dir>.tar.xz.sha256` and verify locally with
     `tar -tJf <archive> > /dev/null`.
2. **Host ↔ container mount mapping**:
   - Run `docker inspect` to confirm `<remote_host_dir>` maps into
     `<container_dir>`.
   - Always upload via `rsync` to the **host** directory, and cite **both** the
     relative repo path (`mytest/debug/<archive>.tar.xz`) and the **in-container
     absolute path** in the prompt sent to the containerized AI.
3. **Remote checksum verification**:
   - After `rsync`, run
     `cd <remote_host_dir> && sha256sum -c <archive>.tar.xz.sha256`.
4. **Target `tmux` pane readiness**:
   - Run `tmux capture-pane -t <pane> -p -S -40` before pasting.
   - Ensure the AI TUI (`agy` / `codex` / `claude`) is sitting at an empty
     input prompt (`>`), not mid-generation or holding unsent draft text.
5. **SSH connection reuse & automatic reconnect**:
   - `dispatch_to_server_ai.sh` opens a single temporary SSH `ControlMaster`
     socket (reused across Docker checks, `rsync --partial`, `sha256sum -c`, and
     `tmux` handoff, and closed on exit) so bursty multi-step dispatches do not
     trigger remote SSH rate limits.
   - On transient SSH/rsync transport drops (exit `255` / rsync network errors),
     it resets the socket and retries with exponential backoff (`--ssh-retries`,
     `--ssh-retry-delay`), with at-most-once `tmux` paste protection via buffer
     existence check (`--no-ssh-mux` disables multiplexing if needed).

## 3. Safe Multi-Line Prompt Injection

Never send multi-line prompts via raw `tmux send-keys` (newlines trigger
premature Enter or shell quoting breakage). Always use bracketed paste via a
named buffer:

```bash
ssh "$HOST" "tmux load-buffer -b handoff_prompt -" < "$PROMPT_FILE"
ssh "$HOST" "
  tmux paste-buffer -p -b handoff_prompt -t '$TMUX_TARGET'
  tmux delete-buffer -b handoff_prompt 2>/dev/null || true
  sleep 0.5
  tmux send-keys -t '$TMUX_TARGET' Enter
  sleep 3
  tmux capture-pane -t '$TMUX_TARGET' -p -S -35
"
```

## 4. `agy` TUI Scroll-Lock Pitfall

If the user previously scrolled up inside an `agy` TUI pane, `agy` locks the
viewport position and does **not** auto-scroll down when a new prompt is
pasted or answered. Instead, it displays an unread counter at the bottom
right, e.g.:

```text
⣟  Loading...                                     ↓ 93 lines · 2 turns
```

Therefore:
- Seeing old output in the upper half of `capture-pane` does **not** mean
  injection failed.
- Confirm dispatch by checking the bottom status bar (`Loading...`,
  `esc to cancel`, or an increased `↓ N lines · M turns` count).
- Confirm task completion by checking the target report file's mtime/size on
  the server (`ls -lh <report_path>`), and remind the user to scroll down
  (`PageDown` / `End` / mouse wheel) in the `tmux` pane to view the new turn.

## 5. Prompt Template (`server_prompt.txt`)

```markdown
已将本次 <YYYY-MM-DD> Go2 MuJoCo 仿真测试提取的 <N> 个问题诊断包上传到 `<rel_archive_path>`（容器内路径 `<container_archive_path>`，已通过 sha256 校验）。该包为无视频高精度仿真数据包，解压后包含顶层 `README.md`、`INDEX.json` 和各 clip 目录；每个 clip 目录均包含：
- `telemetry_50hz.npz/.csv`：50 Hz 完整状态与控制遥测（硬件顺序 + `policy_joint_ids_map`、解码后的策略真实速度指令 `cmd_vel_policy`、MoE 专家权重、`foot_force_raw`）及 MuJoCo 离线重放精确四足 FK、足底垂向离地间隙 `foot_*_clearance_z`、3D 有符号距离 `foot_*_signed_dist`、接触标志与穿透深度；
- `nonfoot_contacts.jsonl`：逐帧非足端部位（小腿/大腿/机身等）与地形碰撞事件及 `robot_geom@terrain_geom` 接触对；
- `elevation_slice.npz`：策略实际观测高程图 `policy_hm` 与同网格 MuJoCo 地形真值高程图 `truth_hm`（`[N, 2, W, 11]`）；
- `sim_context/`：完整仿真场景 XML/地形 XML/高度场与可直接加载的纯物理场景 `scene/scene_physics_only.xml`、`simulate_config.yaml`、`sim_context.json`（含 `camera_height_map` 与力矩缩放配置）、`deploy.yaml`、`fsm_config.yaml`、`go2_joints.json`、`policy_provenance.json`；
- `raw_log/`：原始 `run_data_*.{csv,metadata.json,events.jsonl}`（及窗口切片 CSV）。

本次仿真主要运行策略为 `<FSM_State>`（`<policy_dir_name>`），场景为 `<scene_name>`。

请你解压数据包并结合训练代码与奖励/观测/地形配置完成系统性排查，在 `<target_todo_md>` 中输出量化根因分析（附具体时间戳与数据证据）以及可执行训练/配置改进方案与验证指标：
1. `#1 <clip_id>`（`<core_start>–<core_end>s`，场景 `<scene_name>`）：<纯事实现象描述与关注点>。
2. ...

说明：若现象涉及仿真器高程图/观测噪声（可通过对比 `policy_hm` 与 `truth_hm` 确认）或部署配置边界，请一并标明归属边界并重点给出策略侧可落地的改进与复测指标。
```
