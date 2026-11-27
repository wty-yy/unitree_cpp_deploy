#include "utils/ExternalVelocity.h"
#include "State_Mimic.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/commands/motion_command.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/terminations.h"
#include "FSM/state_preflight_utils.h"

static Eigen::Quaternionf init_quat = Eigen::Quaternionf::Identity();
std::shared_ptr<State_Mimic::MotionLoader_> State_Mimic::motion = nullptr;

namespace
{

Eigen::Quaternionf compose_torso_quat(
    const Eigen::Quaternionf& root_quat, float waist_yaw, float waist_roll, float waist_pitch)
{
    return root_quat
        * Eigen::AngleAxisf(waist_yaw, Eigen::Vector3f::UnitZ())
        * Eigen::AngleAxisf(waist_roll, Eigen::Vector3f::UnitX())
        * Eigen::AngleAxisf(waist_pitch, Eigen::Vector3f::UnitY());
}

Eigen::Quaternionf torso_quat_w(isaaclab::ManagerBasedRLEnv* env)
{
    const auto& data = env->robot->data;
    auto sdk_joint = [&](int sdk_id) {
        const auto it = std::find(data.joint_ids_map.begin(), data.joint_ids_map.end(), sdk_id);
        return data.joint_pos[std::distance(data.joint_ids_map.begin(), it)];
    };
    return compose_torso_quat(data.root_quat_w, sdk_joint(12), sdk_joint(13), sdk_joint(14));
}

Eigen::Quaternionf anchor_quat_w(std::shared_ptr<State_Mimic::MotionLoader_> loader)
{
    const auto root_quat = loader->root_quaternion();
    const auto joint_pos = loader->joint_pos();
    return compose_torso_quat(root_quat, joint_pos[12], joint_pos[13], joint_pos[14]);
}

Eigen::Quaternionf z_axis_yaw_alignment(const Eigen::Quaternionf& reference, const Eigen::Quaternionf& robot)
{
    // Compute heading from the torso +Z axis projected onto the world XY plane.
    const Eigen::Vector3f ref_z_axis = reference * Eigen::Vector3f::UnitZ();
    const Eigen::Vector3f robot_z_axis = robot * Eigen::Vector3f::UnitZ();
    const float angle = std::atan2(robot_z_axis.y(), robot_z_axis.x()) - std::atan2(ref_z_axis.y(), ref_z_axis.x());
    return Eigen::Quaternionf(Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitZ()));
}

} // namespace

namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(motion_joint_pos)
{
    auto& robot = env->robot;
    auto& loader = State_Mimic::motion;
    auto& ids = robot->data.joint_ids_map;

    auto data_dfs = loader->joint_pos();
    Eigen::VectorXf data_bfs = Eigen::VectorXf::Zero(data_dfs.size());
    for (int i = 0; i < data_dfs.size(); ++i)
    {
        data_bfs(i) = data_dfs[ids[i]];
    }
    return std::vector<float>(data_bfs.data(), data_bfs.data() + data_bfs.size());
}

REGISTER_OBSERVATION(motion_joint_vel)
{
    auto& robot = env->robot;
    auto& loader = State_Mimic::motion;
    auto& ids = robot->data.joint_ids_map;

    auto data_dfs = loader->joint_vel();
    Eigen::VectorXf data_bfs = Eigen::VectorXf::Zero(data_dfs.size());
    for (int i = 0; i < data_dfs.size(); ++i)
    {
        data_bfs(i) = data_dfs[ids[i]];
    }
    return std::vector<float>(data_bfs.data(), data_bfs.data() + data_bfs.size());
}

REGISTER_OBSERVATION(motion_command)
{
    auto& robot = env->robot;
    auto& loader = State_Mimic::motion;
    auto& ids = robot->data.joint_ids_map;

    auto pos_dfs = loader->joint_pos();
    Eigen::VectorXf pos_bfs = Eigen::VectorXf::Zero(pos_dfs.size());
    for (int i = 0; i < pos_dfs.size(); ++i)
    {
        pos_bfs(i) = pos_dfs[ids[i]];
    }

    auto vel_dfs = loader->joint_vel();
    Eigen::VectorXf vel_bfs = Eigen::VectorXf::Zero(vel_dfs.size());
    const float joint_vel_scale = params["joint_vel_scale"] ? params["joint_vel_scale"].as<float>() : 1.0f;
    for (int i = 0; i < vel_dfs.size(); ++i)
    {
        vel_bfs(i) = vel_dfs[ids[i]] * joint_vel_scale;
    }

    std::vector<float> data;
    data.insert(data.end(), pos_bfs.data(), pos_bfs.data() + pos_bfs.size());
    data.insert(data.end(), vel_bfs.data(), vel_bfs.data() + vel_bfs.size());
    return data;
}

REGISTER_OBSERVATION(motion_anchor_ori_b)
{
    auto real_quat_w = torso_quat_w(env);
    auto ref_quat_w = anchor_quat_w(State_Mimic::motion);

    auto rot_ = (init_quat * ref_quat_w).conjugate() * real_quat_w;
    auto rot = rot_.toRotationMatrix().transpose();

    Eigen::Matrix<float, 6, 1> data;
    data << rot(0, 0), rot(0, 1), rot(1, 0), rot(1, 1), rot(2, 0), rot(2, 1);
    return std::vector<float>(data.data(), data.data() + data.size());
}

} // namespace mdp
} // namespace isaaclab

FsmPreflightResult State_Mimic::preflight(const YAML::Node& cfg, const std::string& state_name)
{
    std::filesystem::path policy_dir;
    auto result = fsm_preflight::require_policy_dir(cfg, state_name, policy_dir);
    if (!result.enabled)
    {
        return result;
    }

    const auto deploy_rel = cfg["deploy_yaml"] ? cfg["deploy_yaml"].as<std::string>() : "params/deploy.yaml";
    const auto onnx_rel = cfg["onnx_model"] ? cfg["onnx_model"].as<std::string>() : "exported/policy.onnx";
    result = fsm_preflight::require_file(
        fsm_preflight::resolve_under_policy(policy_dir, deploy_rel),
        "deploy yaml for " + state_name);
    if (!result.enabled)
    {
        return result;
    }
    result = fsm_preflight::require_file(
        fsm_preflight::resolve_under_policy(policy_dir, onnx_rel),
        "policy model for " + state_name);
    if (!result.enabled)
    {
        return result;
    }
    return fsm_preflight::require_csv_motions(cfg, state_name);
}

State_Mimic::State_Mimic(int state_mode, std::string state_string)
    : FSMState(state_mode, std::move(state_string))
{
    auto cfg = param::config["FSM"][getStateString()];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());
    robot_automation::ExternalVelocity::instance().record_policy(
        getStateString(), policy_dir.lexically_normal().string());
    const auto deploy_rel = cfg["deploy_yaml"] ? cfg["deploy_yaml"].as<std::string>() : "params/deploy.yaml";
    const auto onnx_rel = cfg["onnx_model"] ? cfg["onnx_model"].as<std::string>() : "exported/policy.onnx";

    auto articulation = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate);

    joint_vel_reference_ = cfg["joint_vel_reference"] && cfg["joint_vel_reference"].as<bool>();
    z_axis_yaw_projection_ = cfg["z_axis_yaw_projection"] && cfg["z_axis_yaw_projection"].as<bool>();
    motion_fps_ = cfg["fps"] ? cfg["fps"].as<float>() : 30.0f;
    if (motion_fps_ <= 0.0f)
    {
        throw std::runtime_error("State_Mimic: fps must be > 0");
    }

    has_time_start_ = cfg["time_start"] && !cfg["time_start"].IsNull();
    has_time_end_ = cfg["time_end"] && !cfg["time_end"].IsNull();
    configured_time_start_ = has_time_start_ ? cfg["time_start"].as<float>() : 0.0f;
    configured_time_end_ = has_time_end_ ? cfg["time_end"].as<float>() : 0.0f;

    std::vector<std::filesystem::path> configured_paths;
    if (cfg["motion_files"] && cfg["motion_files"].IsSequence())
    {
        for (const auto& n : cfg["motion_files"])
        {
            configured_paths.emplace_back(n.as<std::string>());
        }
    }
    const auto bootstrap_files = PathFileManager::collect_csv_files(configured_paths, param::proj_dir);
    if (bootstrap_files.empty())
    {
        throw std::runtime_error("State_Mimic: no csv found in 'motion_files' for bootstrap initialization");
    }
    bootstrap_motion_file_ = bootstrap_files.front();
    load_motion(bootstrap_motion_file_, true);

    env_ = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile((policy_dir / deploy_rel).string()),
        articulation
    );
    env_->alg = std::make_unique<isaaclab::OrtRunner>((policy_dir / onnx_rel).string(), cfg);
    robot_automation::MotionRecording::instance().policy(
        getStateString(), policy_dir.string(), YAML::Dump(param::config), YAML::Dump(env_->cfg), (policy_dir / onnx_rel).string());

    const std::string finished_state = cfg["finished_transition"]
        ? cfg["finished_transition"].as<std::string>()
        : "Passive";
    if (!FSMStringMap.right.count(finished_state))
    {
        throw std::runtime_error("State_Mimic: unknown finished_transition target " + finished_state);
    }
    finished_state_id_ = FSMStringMap.right.at(finished_state);

    this->registered_checks.emplace_back(
        std::make_pair(
            [&]() -> bool { return motion_finished_.load(); },
            finished_state_id_
        )
    );
    // this->registered_checks.emplace_back(
    //     std::make_pair(
    //         [&]() -> bool { return isaaclab::mdp::bad_orientation(env_.get(), 1.0f); },
    //         FSMStringMap.right.at("Passive")
    //     )
    // );
}

void State_Mimic::warmup()
{
    if (!env_ || !env_->alg)
    {
        return;
    }
    const auto cfg = param::config["FSM"][getStateString()];
    if (!cfg["onnx_warmup"].as<bool>(true))
    {
        spdlog::info("State_{}: ONNX warmup disabled by config", getStateString());
        return;
    }
    env_->alg->warmup();
}

void State_Mimic::enter()
{
    if (!env_)
    {
        spdlog::warn("State_Mimic::enter: env is null.");
        return;
    }

    for (int i = 0; i < env_->robot->data.joint_stiffness.size(); ++i)
    {
        lowcmd->msg_.motor_cmd()[i].kp() = env_->robot->data.joint_stiffness[i];
        lowcmd->msg_.motor_cmd()[i].kd() = env_->robot->data.joint_damping[i];
        lowcmd->msg_.motor_cmd()[i].dq() = 0.0f;
        lowcmd->msg_.motor_cmd()[i].tau() = 0.0f;
    }

    if (!OverlayState_Mimic::has_confirmed_motion())
    {
        throw std::runtime_error("State_Mimic::enter: no confirmed motion from overlay");
    }

    load_motion(OverlayState_Mimic::confirmed_motion_file(), true);

    motion_finished_.store(false);
    reference_time_.store(time_range_[0]);

    env_->robot->update();
    reset_motion_state();
    start_policy_thread();
}

void State_Mimic::run()
{
    if (!env_)
    {
        return;
    }

    auto action = env_->action_manager->processed_actions();
    for (int i = 0; i < env_->robot->data.joint_ids_map.size(); ++i)
    {
        lowcmd->msg_.motor_cmd()[env_->robot->data.joint_ids_map[i]].q() = action[i];
    }
}

void State_Mimic::exit()
{
    stop_policy_thread();
}

void State_Mimic::reset_motion_state()
{
    execute_motion_ = true;
    reference_time_.store(time_range_[0]);
    motion_finished_.store(false);

    motion_->reset(env_->robot->data, time_range_[0]);
    if (z_axis_yaw_projection_)
    {
        init_quat = z_axis_yaw_alignment(anchor_quat_w(motion_), torso_quat_w(env_.get()));
    }
    else
    {
        auto ref_yaw = isaaclab::yawQuaternion(motion_->root_quaternion()).toRotationMatrix();
        auto robot_yaw = isaaclab::yawQuaternion(torso_quat_w(env_.get())).toRotationMatrix();
        init_quat = robot_yaw * ref_yaw.transpose();
    }
    env_->reset();
}

void State_Mimic::load_motion(const std::filesystem::path& motion_file, bool emit_log)
{
    std::filesystem::path resolved = motion_file;
    if (!resolved.is_absolute())
    {
        resolved = (param::proj_dir / resolved).lexically_normal();
    }

    motion_ = std::make_shared<MotionLoader_>(resolved.string(), motion_fps_, joint_vel_reference_);
    motion = motion_;

    time_range_[0] = has_time_start_
        ? std::clamp(configured_time_start_, 0.0f, motion_->duration)
        : 0.0f;
    time_range_[1] = has_time_end_
        ? std::clamp(configured_time_end_, 0.0f, motion_->duration)
        : motion_->duration;
    if (time_range_[1] < time_range_[0])
    {
        std::swap(time_range_[0], time_range_[1]);
    }
    reference_time_.store(time_range_[0]);

    if (emit_log)
    {
        spdlog::info("State_Mimic: loaded motion '{}' duration {:.2f}s",
                     resolved.stem().string(),
                     motion_->duration);
    }
}

void State_Mimic::start_policy_thread()
{
    if (policy_thread_running_.load())
    {
        return;
    }

    policy_thread_running_ = true;
    policy_thread_ = std::thread([this] {
        using clock = std::chrono::high_resolution_clock;
        const auto dt = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(env_->step_dt));
        auto sleep_till = clock::now() + dt;

        while (policy_thread_running_)
        {
            env_->robot->update();

            float time_to_sample = time_range_[0];
            if (execute_motion_.load())
            {
                time_to_sample = reference_time_.load();
            }
            motion_->update(time_to_sample);
            env_->step();

            if (execute_motion_.load())
            {
                const float next_time = std::min(reference_time_.load() + static_cast<float>(env_->step_dt), time_range_[1]);
                reference_time_.store(next_time);
                if (next_time >= time_range_[1])
                {
                    motion_finished_.store(true);
                }
            }

            std::this_thread::sleep_until(sleep_till);
            sleep_till += dt;
        }
    });
}

void State_Mimic::stop_policy_thread()
{
    policy_thread_running_ = false;
    if (policy_thread_.joinable())
    {
        policy_thread_.join();
    }
}

State_Mimic::MotionLoader_::MotionLoader_(std::string motion_file, float fps, bool joint_vel_reference)
    : dt(1.0f / fps), joint_vel_reference_(joint_vel_reference)
{
    auto loader = isaaclab::MotionLoader(motion_file, fps, joint_vel_reference);
    num_frames = loader.num_frames;
    duration = loader.duration;
    root_positions = std::move(loader.root_positions);
    root_quaternions = std::move(loader.root_quaternions);
    dof_positions = std::move(loader.dof_positions);
    dof_velocities = std::move(loader.dof_velocities);
    if (joint_vel_reference_)
    {
        duration = (num_frames - 1) * dt;
    }
    update(0.0f);
}

void State_Mimic::MotionLoader_::update(float time)
{
    if (joint_vel_reference_)
    {
        const float frame = std::clamp(time / dt, 0.0f, static_cast<float>(num_frames - 1));
        index_0_ = static_cast<int>(std::floor(frame));
        index_1_ = std::min(index_0_ + 1, num_frames - 1);
        blend_ = frame - index_0_;
        return;
    }
    float phase = std::clamp(time / duration, 0.0f, 1.0f);
    index_0_ = std::round(phase * (num_frames - 1));
    index_1_ = std::min(index_0_ + 1, num_frames - 1);
    blend_ = std::round((time - index_0_ * dt) / dt * 1e5f) / 1e5f;
}

void State_Mimic::MotionLoader_::reset(const isaaclab::ArticulationData&, float t)
{
    update(t);
}

Eigen::VectorXf State_Mimic::MotionLoader_::joint_pos()
{
    return dof_positions[index_0_] * (1 - blend_) + dof_positions[index_1_] * blend_;
}

Eigen::VectorXf State_Mimic::MotionLoader_::root_position()
{
    return root_positions[index_0_] * (1 - blend_) + root_positions[index_1_] * blend_;
}

Eigen::VectorXf State_Mimic::MotionLoader_::joint_vel()
{
    return dof_velocities[index_0_] * (1 - blend_) + dof_velocities[index_1_] * blend_;
}

Eigen::Quaternionf State_Mimic::MotionLoader_::root_quaternion()
{
    return root_quaternions[index_0_].slerp(blend_, root_quaternions[index_1_]);
}
