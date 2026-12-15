#include "utils/ExternalVelocity.h"
#include "isaaclab/algorithms/recurrent_height_map_runner.h"
#include "FSM/State_RLBase.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "FSM/state_preflight_utils.h"
#include <ctime>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace isaaclab
{
// keyboard velocity commands example
// change "velocity_commands" observation name in policy deploy.yaml to "keyboard_velocity_commands"
REGISTER_OBSERVATION(keyboard_velocity_commands)
{
    std::string key = FSMState::keyboard->key();
    static auto cfg = env->cfg["commands"]["base_velocity"]["ranges"];

    static std::unordered_map<std::string, std::vector<float>> key_commands = {
        {"w", {1.0f, 0.0f, 0.0f}},
        {"s", {-1.0f, 0.0f, 0.0f}},
        {"a", {0.0f, 1.0f, 0.0f}},
        {"d", {0.0f, -1.0f, 0.0f}},
        {"q", {0.0f, 0.0f, 1.0f}},
        {"e", {0.0f, 0.0f, -1.0f}}
    };
    std::vector<float> cmd = {0.0f, 0.0f, 0.0f};
    if (key_commands.find(key) != key_commands.end())
    {
        // TODO: smooth and limit the velocity commands
        cmd = key_commands[key];
    }
    return cmd;
}

}

namespace
{
bool logging_option_enabled(const YAML::Node& cfg, const std::string& key, bool default_value = true)
{
    if (cfg["logging_options"] && cfg["logging_options"][key])
    {
        return cfg["logging_options"][key].as<bool>();
    }
    return default_value;
}

std::string observation_group_log_key(const std::string& group_name)
{
    if (group_name == "obs")
    {
        return "obs";
    }
    return "obs_" + group_name;
}

std::string observation_term_log_key(const isaaclab::ObservationTermSnapshot& snapshot)
{
    if (snapshot.group_name == "obs")
    {
        return "obs_" + snapshot.term_name;
    }
    return "obs_" + snapshot.group_name + "_" + snapshot.term_name;
}
}

FsmPreflightResult State_RLBase::preflight(const YAML::Node& cfg, const std::string& state_name)
{
    std::filesystem::path policy_dir;
    auto result = fsm_preflight::require_policy_dir(cfg, state_name, policy_dir);
    if (!result.enabled)
    {
        return result;
    }

    result = fsm_preflight::require_file(policy_dir / "params" / "deploy.yaml", "deploy yaml for " + state_name);
    if (!result.enabled)
    {
        return result;
    }
    return fsm_preflight::require_file(policy_dir / "exported" / "policy.onnx", "policy model for " + state_name);
}

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string) 
{
    auto cfg = param::config["FSM"][state_string];

    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());
    robot_automation::ExternalVelocity::instance().record_policy(
        getStateString(), policy_dir.lexically_normal().string());

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate),
        cfg
    );
    env->recording_state = state_string;
    robot_automation::MotionRecording::instance().policy(
        state_string, policy_dir.string(), YAML::Dump(param::config), YAML::Dump(env->cfg));
    env->external_velocity_enabled = state_string == "Velocity_X" || state_string == "Velocity_A";
    const auto model_path = policy_dir / "exported" / "policy.onnx";
    if (env->cfg["policy_type"].as<std::string>("feedforward") == "recurrent_height_map") {
        if (!env->height_map) throw std::runtime_error("Recurrent height-map policy requires height_map config");
        env->alg = std::make_unique<isaaclab::RecurrentHeightMapRunner>(
            model_path.string(), [this] { return env->height_map_image; }, cfg);
        spdlog::info("State_{}: paired height-map DDS; unavailable maps stop velocity commands", state_string);
    } else {
        env->alg = std::make_unique<isaaclab::OrtRunner>(model_path, cfg);
    }
    robot_automation::MotionRecording::instance().policy_runtime(
        state_string,
        env->alg->active_execution_providers(),
        env->alg->precision(),
        static_cast<bool>(env->height_map));

    const auto router_config = model_path.parent_path() / "router.yaml";
    const auto onnx_expert_order = env->alg->model_metadata("expert_order");
    auto weights_dim = env->alg->output_size("expert_weights");
    if (!weights_dim) weights_dim = env->alg->output_size("router_weights");
    std::string expert_warning;
    auto expert_resolution = utils::resolve_expert_order(
        onnx_expert_order, router_config, weights_dim, &expert_warning);
    if (!expert_warning.empty()) {
        spdlog::warn("State_{}: {}", state_string, expert_warning);
    }
    if (!expert_resolution.names.empty()) {
        env->recording_expert_names = expert_resolution.names;
        robot_automation::MotionRecording::instance().policy_experts(
            state_string, expert_resolution.names, expert_resolution.source);
        policy_selection_ = std::make_unique<utils::PolicySelectionPublisher>(expert_resolution.names);
        spdlog::info("State_{}: expert display enabled ({}, {} experts)",
                     state_string, expert_resolution.source, expert_resolution.names.size());
    }

    const std::size_t dof = env->robot->data.joint_ids_map.size();
    const std::string filter_name = "State_RLBase(" + getStateString() + ") joint_filters.q_target";
    if (cfg["joint_filters"] && cfg["joint_filters"]["q_target"])
    {
        action_filter_.configure(
            cfg["joint_filters"]["q_target"],
            dof,
            filter_name,
            joint_filter::default_waist_joint_indices(dof));
    }
    else if (cfg["joint_filter"])
    {
        action_filter_.configure(
            cfg["joint_filter"],
            dof,
            filter_name,
            joint_filter::default_waist_joint_indices(dof));
    }
    else
    {
        action_filter_.configure(YAML::Node{}, dof, filter_name);
    }

    const bool enable_bad_orientation_check = cfg["enable_bad_orientation_check"]
        ? cfg["enable_bad_orientation_check"].as<bool>()
        : true;
    if (enable_bad_orientation_check)
    {
        this->registered_checks.emplace_back(
            std::make_pair(
                [this]()->bool{ return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
                FSMStringMap.right.at("Passive")
            )
        );
    }
    else
    {
        spdlog::info("State_{}: bad orientation check disabled", state_string);
    }

    enable_logging = cfg["logging"] ? cfg["logging"].as<bool>() : false;
    log_obs_terms_ = logging_option_enabled(cfg, "obs_terms", false);
    log_obs_ = logging_option_enabled(cfg, "obs");
    log_action_raw_ = logging_option_enabled(cfg, "action_raw");
    log_action_q_des_ = logging_option_enabled(cfg, "action_q_des", false);
    log_robot_state_ = logging_option_enabled(cfg, "robot_state");
    log_commands_ = logging_option_enabled(cfg, "commands");
    log_inference_outputs_ = logging_option_enabled(cfg, "inference_outputs");
    log_torso_imu_ = logging_option_enabled(cfg, "torso_imu");
    log_lowcmd_ = logging_option_enabled(cfg, "lowcmd");

    if (enable_logging)
    {
        logging_dt = std::chrono::duration<double>(env->step_dt);
        if (cfg["logging_dt"] && !cfg["logging_dt"].IsNull())
        {
            logging_dt = std::chrono::duration<double>(cfg["logging_dt"].as<double>());
        }
        if (logging_dt.count() <= 0.0)
        {
            logging_dt = std::chrono::duration<double>(env->step_dt);
        }

        logging_metadata_ = {
            {"format_version", 2},
            {"state", state_string},
            {"policy_dir", std::filesystem::weakly_canonical(policy_dir).string()},
            {"joint_ids_map", env->cfg["joint_ids_map"].as<std::vector<int>>()},
            {"fsm_config_yaml", YAML::Dump(cfg)},
            {"deploy_config_yaml", YAML::Dump(env->cfg)},
            {"telemetry_timeout_ms", 100},
            {"onnx_inference_ms", "Wall-clock milliseconds for Ort::Session::Run only; excludes observation computation, tensor preparation and output copying"},
            {"inference_seq", "Inference counter across state re-entry; sampled log rows may repeat or skip inference results"},
            {"torso_imu_topic", "rt/secondary_imu"},
            {"lowcmd_topic", "rt/lowcmd"},
            {"quaternion_order", "wxyz"},
            {"angle_units", "rad"},
            {"lowcmd_config_id", "References kind=lowcmd in events_file; kp/kd/dq/tau/mode are recorded initially and on change"},
            {"temperature_id", "References kind=temperature in events_file; two sensor values per motor, in joint_ids_map order"},
            {"lowcmd_q", "Latest received published LowCmd, in joint_ids_map order; not the pending policy target"},
            {"telemetry_age_ms", "Elapsed steady-clock time since message reception; not a hardware timestamp"}
        };
    }

    if (cfg["fixed_command"] && cfg["fixed_command"]["enabled"])
    {
        env->fixed_command_enabled = cfg["fixed_command"]["enabled"].as<bool>();
        if (env->fixed_command_enabled)
        {
            env->fixed_lin_vel_x = cfg["fixed_command"]["lin_vel_x"].as<float>();
            env->fixed_lin_vel_y = cfg["fixed_command"]["lin_vel_y"].as<float>();
            env->fixed_ang_vel_z = cfg["fixed_command"]["ang_vel_z"].as<float>();
            if (cfg["fixed_command"]["duration"])
            {
                env->fixed_command_duration = cfg["fixed_command"]["duration"].as<float>();
            }
            spdlog::info(
                "Fixed command enabled: lin_vel_x={:.2f}, lin_vel_y={:.2f}, ang_vel_z={:.2f}, duration={:.1f}s",
                env->fixed_lin_vel_x,
                env->fixed_lin_vel_y,
                env->fixed_ang_vel_z,
                env->fixed_command_duration);
            spdlog::info("Press [L2 + Y] to toggle fixed command execution");
        }
    }
}

void State_RLBase::warmup()
{
    if (!env || !env->alg)
    {
        return;
    }
    const auto cfg = param::config["FSM"][getStateString()];
    if (!cfg["onnx_warmup"].as<bool>(true))
    {
        spdlog::info("State_{}: ONNX warmup disabled by config", getStateString());
        return;
    }
    env->alg->warmup();
}

bool State_RLBase::start_policy_prewarm(int frames)
{
    if (!env || frames <= 0 || prewarm_started_.exchange(true))
    {
        return false;
    }
    prewarm_done_ = false;
    prewarm_thread_ = std::thread([this, frames] {
        using clock = std::chrono::steady_clock;
        try
        {
            // Same reset as a normal entry, but no lowcmd writes: the previous
            // state keeps driving the robot until these frames are produced.
            env->reset();
            const auto dt = std::chrono::duration_cast<clock::duration>(
                std::chrono::duration<double>(env->step_dt));
            auto next = clock::now() + dt;
            for (int i = 0; i < frames; ++i)
            {
                env->step();
                std::this_thread::sleep_until(next);
                next += dt;
            }
            prewarmed_ = true;
        }
        catch (const std::exception& error)
        {
            // Keep the controller alive in the current state.
            spdlog::error("State_{}: policy prewarm failed: {}", getStateString(), error.what());
        }
        prewarm_done_ = true;
    });
    return true;
}

void State_RLBase::finish_policy_prewarm()
{
    if (prewarm_thread_.joinable())
    {
        prewarm_thread_.join();
    }
    prewarm_started_ = false;
}

void State_RLBase::start_logging()
{
    if (!enable_logging || logger)
    {
        return;
    }

    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&in_time_t), "%Y-%m-%d_%H-%M-%S");
    const std::string run_name = "run_data_" + ss.str();
    const std::string filename = run_name + ".csv";
    const auto logs_dir = std::filesystem::path(logging_metadata_["policy_dir"].get<std::string>()) / "logs" / run_name;
    if (!std::filesystem::exists(logs_dir))
    {
        std::filesystem::create_directories(logs_dir);
    }

    const auto file_path = (logs_dir / filename).string();
    logger = std::make_unique<DataLogger>(file_path);
    if (log_torso_imu_ || log_lowcmd_)
    {
        logging_telemetry_ = std::make_unique<G1LoggingTelemetry>(log_torso_imu_, log_lowcmd_);
    }
    spdlog::info("State_{} logging enabled. Saving to {} at {:.4f}s", logging_metadata_["state"].get<std::string>(), file_path, logging_dt.count());

    start_time = std::chrono::steady_clock::now();
    last_log_time = start_time - std::chrono::duration_cast<std::chrono::steady_clock::duration>(logging_dt);
}

void State_RLBase::run()
{
    if (!env)
    {
        return;
    }

    if (env->fixed_command_enabled)
    {
        auto& joy = FSMState::effective_joystick();
        if (joy.LT.pressed && joy.Y.on_pressed)
        {
            env->fixed_command_active = !env->fixed_command_active;
            if (env->fixed_command_active)
            {
                env->fixed_command_start_time = std::chrono::steady_clock::now();
                if (env->fixed_command_duration > 0.0f)
                {
                    spdlog::info(
                        "Fixed command ACTIVATED for {:.1f}s: lin_vel_x={:.2f}, lin_vel_y={:.2f}, ang_vel_z={:.2f}",
                        env->fixed_command_duration,
                        env->fixed_lin_vel_x,
                        env->fixed_lin_vel_y,
                        env->fixed_ang_vel_z);
                }
                else
                {
                    spdlog::info(
                        "Fixed command ACTIVATED (indefinite): lin_vel_x={:.2f}, lin_vel_y={:.2f}, ang_vel_z={:.2f}",
                        env->fixed_lin_vel_x,
                        env->fixed_lin_vel_y,
                        env->fixed_ang_vel_z);
                }
            }
            else
            {
                spdlog::info("Fixed command DEACTIVATED, returning to joystick control");
            }
        }

        if (env->fixed_command_active && env->fixed_command_duration > 0.0f)
        {
            const auto elapsed = std::chrono::steady_clock::now() - env->fixed_command_start_time;
            const float elapsed_sec = std::chrono::duration<float>(elapsed).count();
            if (elapsed_sec >= env->fixed_command_duration)
            {
                env->fixed_command_active = false;
                spdlog::info(
                    "Fixed command COMPLETED after {:.1f}s, returning to joystick control",
                    elapsed_sec);
            }
        }
    }

    // Keep the measured entry pose until this activation has a complete action.
    // Read the committed snapshot, never the policy thread's mutable action buffer.
    auto action = env->get_policy_action_after(entry_inference_seq_);
    if (!action.empty())
    {
        action_filter_.apply(action);
        filtered_action_ = std::move(action);
    }
    for (int i = 0; i < env->robot->data.joint_ids_map.size(); ++i)
    {
        lowcmd->msg_.motor_cmd()[env->robot->data.joint_ids_map[i]].q() = filtered_action_[i];
    }

    if (!enable_logging || !logger)
    {
        return;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now - last_log_time < logging_dt)
    {
        return;
    }

    const auto snapshot = env->get_policy_logging_snapshot();
    const bool snapshot_required = log_obs_terms_ || log_obs_ || log_action_raw_ || log_inference_outputs_;
    const bool snapshot_ready =
        !snapshot.observation_groups.empty() ||
        !snapshot.observation_terms.empty() ||
        !snapshot.raw_action.empty() ||
        !snapshot.inference_results.empty();
    if (snapshot.inference_seq <= entry_inference_seq_ || (snapshot_required && !snapshot_ready))
    {
        return;
    }

    if (!logging_metadata_written_)
    {
        logging_metadata_["observation_terms"] = nlohmann::json::array();
        for (const auto& term : snapshot.observation_terms)
        {
            logging_metadata_["observation_terms"].push_back({
                {"group", term.group_name}, {"term", term.term_name}, {"flattened_size", term.values.size()}
            });
        }
        logging_metadata_["observations_use_gym_history"] = env->cfg["observations"]["use_gym_history"].as<bool>(false);
        logging_metadata_["observation_history_order"] = "oldest first";
        logger->write_metadata(logging_metadata_);
        logging_metadata_written_ = true;
    }

    last_log_time = now;

    const std::chrono::duration<double> time_since_start = now - start_time;
    logger->add("time", time_since_start.count());
    logger->add("onnx_inference_ms", snapshot.onnx_inference_ms);
    logger->add("inference_seq", std::to_string(snapshot.inference_seq));

    const auto system_now = std::chrono::system_clock::now();
    const auto epoch_duration = system_now.time_since_epoch();
    const double unix_time =
        std::chrono::duration_cast<std::chrono::duration<double>>(epoch_duration).count();
    std::stringstream ss_unix;
    ss_unix << std::fixed << std::setprecision(2) << unix_time;
    logger->add("unix_time", ss_unix.str());

    const std::time_t now_c = std::chrono::system_clock::to_time_t(system_now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(epoch_duration).count() % 1000;
    std::stringstream ss_wall;
    ss_wall << std::put_time(std::localtime(&now_c), "%H:%M:%S")
            << '.'
            << std::setw(2)
            << std::setfill('0')
            << (ms / 10);
    logger->add("wall_time", ss_wall.str());

    if (log_obs_terms_)
    {
        for (const auto& term_snapshot : snapshot.observation_terms)
        {
            logger->add(observation_term_log_key(term_snapshot), term_snapshot.values);
        }
    }

    if (log_obs_)
    {
        for (const auto& group_snapshot : snapshot.observation_groups)
        {
            logger->add(observation_group_log_key(group_snapshot.first), group_snapshot.second);
        }
    }

    if (log_action_raw_ && !snapshot.raw_action.empty())
    {
        logger->add("action_raw", snapshot.raw_action);
    }

    if (log_action_q_des_)
    {
        logger->add("q_des", filtered_action_);
    }

    if (log_robot_state_)
    {
        // Keep all recorded motor/IMU fields from the same LowState message.
        const auto state = [this] {
            std::lock_guard<std::mutex> lock(lowstate->mutex_);
            return lowstate->msg_;
        }();
        const auto& joint_ids = env->robot->data.joint_ids_map;
        std::vector<float> q;
        std::vector<float> dq;
        std::vector<float> tau;
        std::vector<int> temp;
        q.reserve(joint_ids.size());
        dq.reserve(joint_ids.size());
        tau.reserve(joint_ids.size());
        temp.reserve(joint_ids.size() * 2);
        for (int i = 0; i < joint_ids.size(); ++i)
        {
            const int joint_id = static_cast<int>(joint_ids[i]);
            const auto& motor = state.motor_state()[joint_id];
            q.push_back(motor.q());
            dq.push_back(motor.dq());
            tau.push_back(motor.tau_est());

            const auto& motor_temp = motor.temperature();
            temp.push_back(static_cast<int>(motor_temp[0]));
            temp.push_back(static_cast<int>(motor_temp[1]));
        }
        logger->add("q", q);
        logger->add("dq", dq);
        logger->add("tau", tau);
        logger->add("temperature_id", std::to_string(logger->record_configuration(
            "temperature", temp, time_since_start.count(), unix_time)));
        logger->add("lowstate_tick", std::to_string(state.tick()));

        std::vector<float> imu_rpy(3);
        std::vector<float> imu_acc(3);
        std::vector<float> ang_vel(3);
        for (int i = 0; i < 3; ++i)
        {
            imu_rpy[i] = state.imu_state().rpy()[i];
            imu_acc[i] = state.imu_state().accelerometer()[i];
            ang_vel[i] = state.imu_state().gyroscope()[i];
        }
        logger->add("imu_rpy", imu_rpy);
        logger->add("imu_acc", imu_acc);
        logger->add("ang_vel", ang_vel);

        std::vector<float> imu_quat(4);
        for (int i = 0; i < 4; ++i)
        {
            imu_quat[i] = state.imu_state().quaternion()[i];
        }
        logger->add("imu_quat", imu_quat);
    }

    if (logging_telemetry_)
    {
        const auto telemetry = logging_telemetry_->snapshot();
        const auto received_now = std::chrono::steady_clock::now();
        const float missing = std::numeric_limits<float>::quiet_NaN();
        if (log_torso_imu_)
        {
            const float age = telemetry.torso_sequence
                ? std::chrono::duration<float, std::milli>(received_now - telemetry.torso_received).count() : missing;
            logger->add("torso_imu_valid", telemetry.torso_sequence && age <= 100.0f ? "1" : "0");
            logger->add("torso_imu_age_ms", age);
            logger->add("torso_imu_seq", std::to_string(telemetry.torso_sequence));
            std::vector<float> rpy(3, missing), acc(3, missing), gyro(3, missing), quat(4, missing);
            if (telemetry.torso_sequence)
            {
                rpy.assign(telemetry.torso.rpy().begin(), telemetry.torso.rpy().end());
                acc.assign(telemetry.torso.accelerometer().begin(), telemetry.torso.accelerometer().end());
                gyro.assign(telemetry.torso.gyroscope().begin(), telemetry.torso.gyroscope().end());
                quat.assign(telemetry.torso.quaternion().begin(), telemetry.torso.quaternion().end());
            }
            logger->add("torso_imu_rpy", rpy);
            logger->add("torso_imu_quat", quat);
            logger->add("torso_imu_acc", acc);
            logger->add("torso_imu_gyro", gyro);
        }
        if (log_lowcmd_)
        {
            const float age = telemetry.lowcmd_sequence
                ? std::chrono::duration<float, std::milli>(received_now - telemetry.lowcmd_received).count() : missing;
            logger->add("lowcmd_valid", telemetry.lowcmd_sequence && age <= 100.0f ? "1" : "0");
            logger->add("lowcmd_age_ms", age);
            logger->add("lowcmd_seq", std::to_string(telemetry.lowcmd_sequence));
            std::vector<float> q(env->robot->data.joint_ids_map.size(), missing);
            std::string configuration_id = "-1";
            if (telemetry.lowcmd_sequence)
            {
                std::vector<float> kp, kd, dq, tau;
                std::vector<int> mode;
                for (std::size_t i = 0; i < q.size(); ++i)
                {
                    const auto& motor = telemetry.lowcmd.motor_cmd()[static_cast<int>(env->robot->data.joint_ids_map[i])];
                    q[i] = motor.q();
                    kp.push_back(motor.kp());
                    kd.push_back(motor.kd());
                    dq.push_back(motor.dq());
                    tau.push_back(motor.tau());
                    mode.push_back(motor.mode());
                }
                configuration_id = std::to_string(logger->record_configuration("lowcmd", {
                    {"kp", kp}, {"kd", kd}, {"dq", dq}, {"tau", tau}, {"motor_mode", mode},
                    {"mode_pr", telemetry.lowcmd.mode_pr()}, {"mode_machine", telemetry.lowcmd.mode_machine()}
                }, time_since_start.count(), unix_time));
            }
            logger->add("lowcmd_q", q);
            logger->add("lowcmd_config_id", configuration_id);
        }
    }

    if (log_inference_outputs_)
    {
        auto weights_it = snapshot.inference_results.find("expert_weights");
        if (weights_it == snapshot.inference_results.end())
        {
            weights_it = snapshot.inference_results.find("router_weights");
        }
        if (weights_it == snapshot.inference_results.end())
        {
            weights_it = snapshot.inference_results.find("weights");
        }
        if (weights_it != snapshot.inference_results.end())
        {
            logger->add("weight", weights_it->second);
        }

        const auto latent_it = snapshot.inference_results.find("latent");
        if (latent_it != snapshot.inference_results.end())
        {
            logger->add("latent", latent_it->second);
        }
    }

    if (log_commands_)
    {
        logger->add("cmd_boost", std::to_string(env->boost_level()));
        logger->add("cmd_ns_0", lowstate->joystick.ly());
        logger->add("cmd_ns_1", -lowstate->joystick.lx());
        logger->add("cmd_ns_2", -lowstate->joystick.rx());

        if (env->fixed_command_enabled)
        {
            const bool active = env->fixed_command_active;
            logger->add("cmd_fixed_active", active ? "1" : "0");
            logger->add("cmd_fixed_0", active ? env->fixed_lin_vel_x : 0.0f);
            logger->add("cmd_fixed_1", active ? env->fixed_lin_vel_y : 0.0f);
            logger->add("cmd_fixed_2", active ? env->fixed_ang_vel_z : 0.0f);
        }
    }

    logger->write();
}
