#include "utils/ExternalVelocity.h"
#include "FSM/State_RLBase.h"
#include "UdpSocket.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

#include <cstdint>
#include <ctime>
#include <iomanip>
#include <limits>
#include <sstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>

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

struct JointPosPacket
{
    uint32_t magic = 0x4a504f53; // "JPOS"
    uint32_t seq = 0;
    uint64_t time_ns = 0;
    float q[12]{};
};

static_assert(sizeof(JointPosPacket) == 64, "Unexpected joint position UDP packet size");

struct JointPosUdpState
{
    std::unique_ptr<UdpSocket> socket;
    std::chrono::duration<double> dt{0.01};
    std::chrono::steady_clock::time_point last_send_time;
    uint32_t seq = 0;
};

std::unordered_map<int, JointPosUdpState> joint_pos_udp_states;
std::unordered_map<int, std::uint64_t> last_sim_context_sequences;

bool apply_sim_context_metadata(nlohmann::json& metadata, const std::string& sim_context_json)
{
    if (sim_context_json.empty())
    {
        return false;
    }
    try
    {
        auto parsed = nlohmann::json::parse(sim_context_json);
        if (!parsed.is_object())
        {
            return false;
        }
        metadata["sim_context"] = std::move(parsed);
        metadata["sim_context_received"] = true;
        return true;
    }
    catch (const std::exception& e)
    {
        spdlog::warn("State_RLBase: failed to parse rt/go2/sim_context JSON: {}", e.what());
        return false;
    }
}

} // namespace

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string) 
{
    auto cfg = param::config["FSM"][state_string];
    
    // Check if policy_dir exists and is not null
    if (!cfg["policy_dir"] || cfg["policy_dir"].IsNull()) {
        spdlog::warn("State_{}: Policy key 'policy_dir' is null or undefined. This state will be disabled.", state_string);
        if (FSMStringMap.right.count("Passive")) {
            this->registered_checks.emplace_back(
                std::make_pair(
                    []() -> bool { return true; },
                    FSMStringMap.right.at("Passive")
                )
            );
        }
        return;
    }

    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());
    robot_automation::ExternalVelocity::instance().record_policy(
        getStateString(), policy_dir.lexically_normal().string());

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate),
        cfg
    );
    (void)go2::policy_order_position_limits(joint_position_limits_, env->robot->data.joint_ids_map);
    spdlog::info(
        "State_{}: joint_position_limits enabled={} margin={:.4f} rad warn_interval={:.2f}s",
        state_string, joint_position_limits_.enabled,
        joint_position_limits_.margin, joint_position_limits_.warn_interval_s);
    env->recording_state = state_string;
    robot_automation::MotionRecording::instance().policy(
        state_string, policy_dir.string(), YAML::Dump(param::config), YAML::Dump(env->policy_cfg));
    env->external_velocity_enabled = state_string.rfind("Velocity_", 0) == 0;
    const auto model_path = policy_dir / "exported" / "policy.onnx";
    env->alg = std::make_unique<isaaclab::OrtRunner>(model_path, cfg);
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


    if (env->policy_cfg["bad_orientation_check"].as<bool>(true))
    {
        this->registered_checks.emplace_back(
            std::make_pair(
                [&]()->bool{ return isaaclab::mdp::bad_orientation(env.get(), 2.0); },
                FSMStringMap.right.at("Passive")
            )
        );
    }

    const auto logging_cfg = cfg["logging"];
    enable_logging = logging_cfg && (logging_cfg.IsMap()
        ? logging_cfg["enabled"].as<bool>(false) : logging_cfg.as<bool>());
    env->policy_logging_enabled = enable_logging;
    env->observation_manager->logging_enabled = enable_logging;
    log_obs_terms_ = logging_option_enabled(cfg, "obs_terms", false);
    log_obs_ = logging_option_enabled(cfg, "obs");
    log_action_raw_ = logging_option_enabled(cfg, "action_raw");
    log_action_q_des_ = logging_option_enabled(cfg, "action_q_des", false);
    log_robot_state_ = logging_option_enabled(cfg, "robot_state");
    log_commands_ = logging_option_enabled(cfg, "commands");
    log_inference_outputs_ = logging_option_enabled(cfg, "inference_outputs");
    log_lowcmd_ = logging_option_enabled(cfg, "lowcmd");
    log_sportmodestate_ = logging_option_enabled(cfg, "sportmodestate");

    if (enable_logging)
    {
        logging_dt = std::chrono::duration<double>(env->step_dt);
        if (cfg["logging_dt"] && !cfg["logging_dt"].IsNull())
        {
            logging_dt = std::chrono::duration<double>(cfg["logging_dt"].as<double>());
        }
        if (logging_cfg.IsMap() && logging_cfg["dt"])
        {
            logging_dt = std::chrono::duration<double>(logging_cfg["dt"].as<double>());
        }
        if (logging_dt.count() <= 0.0)
        {
            logging_dt = std::chrono::duration<double>(env->step_dt);
        }

        logging_metadata_ = {
            {"format_version", 2},
            {"state", state_string},
            {"policy_dir", std::filesystem::weakly_canonical(policy_dir).string()},
            {"joint_ids_map", env->policy_cfg["joint_ids_map"].as<std::vector<int>>()},
            {"fsm_config_yaml", YAML::Dump(cfg)},
            {"deploy_config_yaml", YAML::Dump(env->policy_cfg)},
            {"telemetry_timeout_ms", 100},
            {"onnx_inference_ms", "Wall-clock milliseconds for Ort::Session::Run only; excludes observation computation, tensor preparation and output copying"},
            {"inference_seq", "Inference counter across state re-entry; sampled log rows may repeat or skip inference results"},
            {"lowcmd_topic", "rt/lowcmd"},
            {"sportmodestate_topic", "rt/sportmodestate"},
            {"sim_context_topic", "rt/go2/sim_context"},
            {"sim_context_received", false},
            {"sim_context", nullptr},
            {"quaternion_order", "wxyz"},
            {"angle_units", "rad"},
            {"lowcmd_config_id", "References kind=lowcmd in events_file; kp/kd/dq/tau/mode are recorded initially and on change"},
            {"temperature_id", "References kind=temperature in events_file; one sensor value per motor, in joint_ids_map order"},
            {"lowcmd_q", "Latest received published LowCmd, in joint_ids_map order; not the pending policy target"},
            {"base_pos", "Latest received SportModeState position [x, y, z] in metres (world-frame imu site in MuJoCo; NaN when unavailable)"},
            {"base_vel", "Latest received SportModeState linear velocity [vx, vy, vz] in m/s (world-frame imu site in MuJoCo; NaN when unavailable)"},
            {"telemetry_age_ms", "Elapsed steady-clock time since message reception; not a hardware timestamp"}
        };
    }


    if (cfg["joint_pos_udp"] && cfg["joint_pos_udp"]["enabled"].as<bool>(false)) {
        const auto udp_cfg = cfg["joint_pos_udp"];
        const auto host = udp_cfg["host"] ? udp_cfg["host"].as<std::string>() : "127.0.0.1";
        const auto port = udp_cfg["port"] ? udp_cfg["port"].as<uint16_t>() : 15000;
        std::chrono::duration<double> udp_dt{0.01};
        if (udp_cfg["dt"]) {
            udp_dt = std::chrono::duration<double>(udp_cfg["dt"].as<double>());
        }

        try {
            if (udp_dt.count() <= 0.0) {
                throw std::runtime_error("joint_pos_udp.dt must be positive");
            }

            JointPosUdpState udp_state;
            udp_state.socket = std::make_unique<UdpSocket>(host, port);
            udp_state.dt = udp_dt;
            udp_state.last_send_time = std::chrono::steady_clock::now()
                - std::chrono::duration_cast<std::chrono::steady_clock::duration>(udp_state.dt);
            joint_pos_udp_states[state_mode] = std::move(udp_state);
            spdlog::info("Joint position UDP enabled. Sending to {}:{} at {:.1f} Hz",
                host, port, 1.0 / udp_state.dt.count());
        } catch (const std::exception& e) {
            spdlog::warn("Joint position UDP disabled: {}", e.what());
        }
    }

    // Initialize fixed command settings
    if (cfg["fixed_command"] && cfg["fixed_command"]["enabled"]) {
        env->fixed_command_enabled = cfg["fixed_command"]["enabled"].as<bool>();
        if (env->fixed_command_enabled) {
            env->fixed_lin_vel_x = cfg["fixed_command"]["lin_vel_x"].as<float>();
            env->fixed_lin_vel_y = cfg["fixed_command"]["lin_vel_y"].as<float>();
            env->fixed_ang_vel_z = cfg["fixed_command"]["ang_vel_z"].as<float>();
            if (cfg["fixed_command"]["duration"]) {
                env->fixed_command_duration = cfg["fixed_command"]["duration"].as<float>();
            }
            spdlog::info("Fixed command enabled: lin_vel_x={:.2f}, lin_vel_y={:.2f}, ang_vel_z={:.2f}, duration={:.1f}s",
                env->fixed_lin_vel_x, env->fixed_lin_vel_y, env->fixed_ang_vel_z, env->fixed_command_duration);
            spdlog::info("Press [L2 + Y] to toggle fixed command execution");
        }
    }
}

void State_RLBase::warmup()
{
    if (!env || !env->alg) return;
    const auto cfg = param::config["FSM"][getStateString()];
    if (!cfg["onnx_warmup"].as<bool>(true))
    {
        spdlog::info("State_{}: ONNX warmup disabled by config", getStateString());
        return;
    }
    env->alg->warmup();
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
    logging_telemetry_ = std::make_unique<Go2LoggingTelemetry>(log_lowcmd_, log_sportmodestate_);
    spdlog::info("State_{} logging enabled. Saving to {} at {:.4f}s", logging_metadata_["state"].get<std::string>(), file_path, logging_dt.count());

    start_time = std::chrono::steady_clock::now();
    last_log_time = start_time - std::chrono::duration_cast<std::chrono::steady_clock::duration>(logging_dt);
}

void State_RLBase::run()
{
    if (!env) {
        track_measured_joint_positions();
        return;
    }

    // Check for L2 + Y to toggle fixed command execution
    if (env->fixed_command_enabled) {
        auto & joy = FSMState::effective_joystick();
        if (joy.LT.pressed && joy.Y.on_pressed) {
            env->fixed_command_active = !env->fixed_command_active;
            if (env->fixed_command_active) {
                env->fixed_command_start_time = std::chrono::steady_clock::now();
                if (env->fixed_command_duration > 0) {
                    spdlog::info("Fixed command ACTIVATED for {:.1f}s: lin_vel_x={:.2f}, lin_vel_y={:.2f}, ang_vel_z={:.2f}",
                        env->fixed_command_duration, env->fixed_lin_vel_x, env->fixed_lin_vel_y, env->fixed_ang_vel_z);
                } else {
                    spdlog::info("Fixed command ACTIVATED (indefinite): lin_vel_x={:.2f}, lin_vel_y={:.2f}, ang_vel_z={:.2f}",
                        env->fixed_lin_vel_x, env->fixed_lin_vel_y, env->fixed_ang_vel_z);
                }
            } else {
                spdlog::info("Fixed command DEACTIVATED, returning to joystick control");
            }
        }

        // Check duration timeout
        if (env->fixed_command_active && env->fixed_command_duration > 0) {
            auto elapsed = std::chrono::steady_clock::now() - env->fixed_command_start_time;
            float elapsed_sec = std::chrono::duration<float>(elapsed).count();
            if (elapsed_sec >= env->fixed_command_duration) {
                env->fixed_command_active = false;
                spdlog::info("Fixed command COMPLETED after {:.1f}s, returning to joystick control", elapsed_sec);
            }
        }
    }

    go2::apply_policy_target_or_hold(
        policy_target_,
        pending_target_,
        env->robot->data.joint_ids_map,
        command.motor_cmd(),
        [this]() { return read_measured_sdk_q(); });

    auto udp_it = joint_pos_udp_states.find(getState());
    if (udp_it != joint_pos_udp_states.end()) {
        auto& udp_state = udp_it->second;
        auto now = std::chrono::steady_clock::now();
        if (now - udp_state.last_send_time >= udp_state.dt) {
            udp_state.last_send_time = now;

            JointPosPacket packet;
            packet.seq = udp_state.seq++;
            packet.time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            for (int i(0); i < 12; ++i) {
                packet.q[i] = lowstate->msg_.motor_state()[i].q();
            }
            udp_state.socket->send(&packet, sizeof(packet));
        }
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
    if (snapshot.inference_seq == 0 || (snapshot_required && !snapshot_ready))
    {
        return;
    }

    std::optional<Go2LoggingTelemetry::Snapshot> telemetry;
    Go2LoggingTelemetry::Clock::time_point telemetry_now;
    if (logging_telemetry_)
    {
        telemetry = logging_telemetry_->snapshot();
        telemetry_now = Go2LoggingTelemetry::Clock::now();
    }

    bool sim_context_updated = false;
    if (telemetry && telemetry->sim_context_sequence > 0 &&
        !logging_metadata_.value("sim_context_received", false))
    {
        auto& last_seq = last_sim_context_sequences[getState()];
        if (telemetry->sim_context_sequence != last_seq)
        {
            last_seq = telemetry->sim_context_sequence;
            sim_context_updated = apply_sim_context_metadata(logging_metadata_, telemetry->sim_context_json);
        }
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
        logging_metadata_["observations_use_gym_history"] = env->policy_cfg["observations"]["use_gym_history"].as<bool>(false);
        logging_metadata_["observation_history_order"] = "oldest first";
        logger->write_metadata(logging_metadata_);
        logging_metadata_written_ = true;
    }
    else if (sim_context_updated)
    {
        logger->write_metadata(logging_metadata_);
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
        logger->add("q_des", snapshot.processed_action);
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
        temp.reserve(joint_ids.size());
        for (int i = 0; i < joint_ids.size(); ++i)
        {
            const int joint_id = static_cast<int>(joint_ids[i]);
            const auto& motor = state.motor_state()[joint_id];
            q.push_back(motor.q());
            dq.push_back(motor.dq());
            tau.push_back(motor.tau_est());

            temp.push_back(static_cast<int>(motor.temperature()));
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
        std::vector<float> foot_force(4), foot_contact(4);
        for (int i = 0; i < 4; ++i)
        {
            foot_force[i] = state.foot_force()[i];
            foot_contact[i] = foot_force[i] > 10.0f ? 1.0f : 0.0f;
        }
        logger->add("foot_force", foot_force);
        logger->add("foot_contact", foot_contact);
    }

    if (telemetry)
    {
        const auto& received_now = telemetry_now;
        const float missing = std::numeric_limits<float>::quiet_NaN();
        if (log_lowcmd_)
        {
            const float age = telemetry->lowcmd_sequence
                ? std::chrono::duration<float, std::milli>(received_now - telemetry->lowcmd_received).count() : missing;
            logger->add("lowcmd_valid", telemetry->lowcmd_sequence && age <= 100.0f ? "1" : "0");
            logger->add("lowcmd_age_ms", age);
            logger->add("lowcmd_seq", std::to_string(telemetry->lowcmd_sequence));
            std::vector<float> q(env->robot->data.joint_ids_map.size(), missing);
            std::string configuration_id = "-1";
            if (telemetry->lowcmd_sequence)
            {
                std::vector<float> kp, kd, dq, tau;
                std::vector<int> mode;
                for (std::size_t i = 0; i < q.size(); ++i)
                {
                    const auto& motor = telemetry->lowcmd.motor_cmd()[static_cast<int>(env->robot->data.joint_ids_map[i])];
                    q[i] = motor.q();
                    kp.push_back(motor.kp());
                    kd.push_back(motor.kd());
                    dq.push_back(motor.dq());
                    tau.push_back(motor.tau());
                    mode.push_back(motor.mode());
                }
                configuration_id = std::to_string(logger->record_configuration("lowcmd", {
                    {"kp", kp}, {"kd", kd}, {"dq", dq}, {"tau", tau}, {"motor_mode", mode},
                    {"level_flag", telemetry->lowcmd.level_flag()}
                }, time_since_start.count(), unix_time));
            }
            logger->add("lowcmd_q", q);
            logger->add("lowcmd_config_id", configuration_id);
        }
        if (log_sportmodestate_)
        {
            const float age = telemetry->sportmodestate_sequence
                ? std::chrono::duration<float, std::milli>(received_now - telemetry->sportmodestate_received).count() : missing;
            logger->add("sportmodestate_valid", telemetry->sportmodestate_sequence && age <= 100.0f ? "1" : "0");
            logger->add("sportmodestate_age_ms", age);
            logger->add("sportmodestate_seq", std::to_string(telemetry->sportmodestate_sequence));
            std::vector<float> base_pos(3, missing);
            std::vector<float> base_vel(3, missing);
            if (telemetry->sportmodestate_sequence)
            {
                for (std::size_t i = 0; i < 3; ++i)
                {
                    base_pos[i] = telemetry->sportmodestate.position()[i];
                    base_vel[i] = telemetry->sportmodestate.velocity()[i];
                }
            }
            logger->add("base_pos", base_pos);
            logger->add("base_vel", base_vel);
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
        logger->add("cmd_boost", env->boost_active() ? "1" : "0");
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
