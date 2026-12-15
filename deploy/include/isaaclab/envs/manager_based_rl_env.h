// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "utils/MotionRecording.h"

#include <eigen3/Eigen/Dense>
#include <yaml-cpp/yaml.h>
#include "isaaclab/manager/observation_manager.h"
#include "isaaclab/manager/action_manager.h"
#include "isaaclab/envs/mdp/commands/motion_command.h"
#include "isaaclab/assets/articulation/articulation.h"
#include "isaaclab/algorithms/algorithms.h"
#include "utils/ExternalVelocity.h"
#include "utils/VelocityCommandDamper.h"
#include "utils/PolicyHeightMap.h"
#include <chrono>
#include <iostream>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <string>

namespace isaaclab
{

class ObservationManager;
class ActionManager;

struct PolicyLoggingSnapshot
{
    std::vector<std::pair<std::string, std::vector<float>>> observation_groups;
    std::vector<ObservationTermSnapshot> observation_terms;
    std::map<std::string, std::vector<float>> inference_results;
    std::vector<float> raw_action;
    std::vector<float> processed_action;
    double onnx_inference_ms = std::numeric_limits<double>::quiet_NaN();
    std::uint64_t inference_seq = 0;
};

class ManagerBasedRLEnv
{
public:
    // Constructor
    ManagerBasedRLEnv(
        YAML::Node cfg,
        std::shared_ptr<Articulation> robot_,
        const YAML::Node& fsm_cfg = YAML::Node())
    :cfg(cfg), robot(std::move(robot_))
    {
        // Parse configuration
        this->step_dt = cfg["step_dt"].as<float>();
        robot->data.joint_ids_map = cfg["joint_ids_map"].as<std::vector<float>>();
        robot->data.joint_pos.resize(robot->data.joint_ids_map.size());
        robot->data.joint_vel.resize(robot->data.joint_ids_map.size());

        { // default joint positions
            std::vector<float> default_joint_pos(robot->data.joint_ids_map.size(), 0.0f);
            if (cfg["default_joint_pos"])
            {
                default_joint_pos = cfg["default_joint_pos"].as<std::vector<float>>();
            }
            robot->data.default_joint_pos = Eigen::VectorXf::Map(default_joint_pos.data(), default_joint_pos.size());
        }
        { // joint stiffness and damping
            robot->data.joint_stiffness.assign(robot->data.joint_ids_map.size(), 0.0f);
            robot->data.joint_damping.assign(robot->data.joint_ids_map.size(), 0.0f);
            if (cfg["stiffness"])
            {
                robot->data.joint_stiffness = cfg["stiffness"].as<std::vector<float>>();
            }
            if (cfg["damping"])
            {
                robot->data.joint_damping = cfg["damping"].as<std::vector<float>>();
            }
        }

        robot->update();

        velocity_command_damper_.configure(this->cfg, fsm_cfg, robot->data.joystick);

        if (cfg["height_map"]) {
            const auto map = cfg["height_map"];
            height_map = std::make_unique<utils::PolicyHeightMap>(false, map["offset_x"].as<float>(0.0f));
            height_map->start(map["topic"].as<std::string>(), map["timeout_s"].as<double>(0.5));
            height_map_ready = height_map->sample(height_map_image);
        }

        // load managers
        if (cfg["actions"])
        {
            action_manager = std::make_unique<ActionManager>(cfg["actions"], this);
        }
        if (cfg["observations"])
        {
            observation_manager = std::make_unique<ObservationManager>(cfg["observations"], this);
        }
    }

    void reset()
    {
        global_phase = 0;
        episode_length = 0;
        static thread_local std::mt19937 phase_generator(std::random_device{}());
        step_phase = std::uniform_real_distribution<float>(0.0f, 2.0f * M_PI)(phase_generator);
        step_frequency = 0.0f;
        step_phase_update_step = 0;
        robot->update();
        velocity_command_damper_.reset();
        velocity_command_damper_.update(
            step_dt,
            fixed_command_enabled && fixed_command_active,
            {fixed_lin_vel_x, fixed_lin_vel_y, fixed_ang_vel_z});
        update_external_velocity();
        if(robot->data.motion_loader) {
            robot->data.motion_loader->reset(robot->data);
        }
        if (height_map) height_map_ready = height_map->sample(height_map_image);
        if (alg) alg->reset();
        if (action_manager) action_manager->reset();
        if (observation_manager) observation_manager->reset();
    }

    void step()
    {
        const auto step_start = std::chrono::steady_clock::now();
        episode_length += 1;
        robot->update();
        velocity_command_damper_.update(
            step_dt,
            fixed_command_enabled && fixed_command_active,
            {fixed_lin_vel_x, fixed_lin_vel_y, fixed_ang_vel_z});
        update_external_velocity();
        if(robot->data.motion_loader) {
            robot->data.motion_loader->update(episode_length * step_dt);
        }
        if (!observation_manager || !action_manager || !alg)
        {
            throw std::runtime_error("ManagerBasedRLEnv::step requires observation_manager, action_manager and alg");
        }
        if (height_map) {
            const bool ready = height_map->sample(height_map_image);
            if (ready != height_map_ready) alg->reset();
            height_map_ready = ready;
        }
        recording_command_valid = false;
        auto obs = observation_manager->compute();
        auto inference_results = alg->forward(obs);

        std::vector<float> action;
        if (inference_results.count("actions")) {
            action = inference_results["actions"];
        } else if (!inference_results.empty()) {
            action = inference_results.begin()->second;
        }

        action_manager->process_action(action);
        const double policy_step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - step_start).count();
        if (recording_active && recording_command_valid) {
            auto experts = robot_automation::MotionRecording::extract_expert_weights(
                inference_results, recording_expert_names.size());
            robot_automation::MotionRecording::instance().command(
                recording_state, episode_length, recording_velocity, recording_source,
                velocity_command_damper_.boost_level(), step_dt,
                std::move(experts.weights), experts.selected_id,
                alg->last_onnx_inference_ms(), policy_step_ms,
                height_map ? std::optional<bool>(height_map_ready) : std::nullopt);
        }
        const auto processed_action = action_manager->processed_actions();

        {
            std::lock_guard<std::mutex> lock(policy_snapshot_mutex_);
            last_policy_snapshot_.observation_groups = observation_manager->last_group_observations();
            last_policy_snapshot_.observation_terms = observation_manager->last_term_observations();
            last_policy_snapshot_.inference_results = inference_results;
            last_policy_snapshot_.raw_action = action;
            last_policy_snapshot_.processed_action = processed_action;
            last_policy_snapshot_.onnx_inference_ms = alg->last_onnx_inference_ms();
            ++last_policy_snapshot_.inference_seq;
            last_inference_results = inference_results;
        }
    }

    PolicyLoggingSnapshot get_policy_logging_snapshot() const
    {
        std::lock_guard<std::mutex> lock(policy_snapshot_mutex_);
        return last_policy_snapshot_;
    }

    std::vector<float> get_policy_action_after(std::uint64_t inference_seq) const
    {
        std::lock_guard<std::mutex> lock(policy_snapshot_mutex_);
        if (last_policy_snapshot_.inference_seq <= inference_seq) return {};
        return last_policy_snapshot_.processed_action;
    }

    std::vector<float> record_velocity(std::vector<float> velocity, const std::string& source)
    {
        if (!recording_command_valid && velocity.size() == 3) {
            std::copy(velocity.begin(), velocity.end(), recording_velocity.begin());
            recording_source = source;
            recording_command_valid = true;
        }
        return velocity;
    }

    bool recording_active = false;
    std::string recording_state;
    std::vector<std::string> recording_expert_names;
    bool recording_command_valid = false;
    std::array<float, 3> recording_velocity{};
    std::string recording_source;

    const std::vector<float>& velocity_command() const
    {
        static const std::vector<float> stopped(3, 0.0f);
        if (height_map && !height_map_ready) return stopped;
        return velocity_command_damper_.command();
    }

    std::string velocity_command_source() const
    {
        if (height_map && !height_map_ready) return "unavailable";
        return velocity_command_damper_.command_source();
    }

    int boost_level() const
    {
        return velocity_command_damper_.boost_level();
    }

    bool boost_active() const
    {
        return velocity_command_damper_.boost_active();
    }

    void update_external_velocity()
    {
        auto& bridge = robot_automation::ExternalVelocity::instance();
        if (!external_velocity_enabled)
        {
            velocity_command_damper_.clear_external_command();
            return;
        }
        if (!velocity_command_damper_.has_command_ranges())
        {
            bridge.invalidate_ranges();
            velocity_command_damper_.clear_external_command();
            return;
        }
        const auto& active = velocity_command_damper_.active_ranges();
        robot_automation::ExternalVelocity::Ranges ranges;
        for (std::size_t i = 0; i < ranges.size(); ++i)
            ranges[i] = {active[i][0], active[i][1]};
        if (!bridge.set_ranges(ranges, velocity_command_damper_.boost_active()))
        {
            velocity_command_damper_.clear_external_command();
            return;
        }
        std::array<float, 3> command{};
        if (bridge.sample(command)) velocity_command_damper_.set_external_command(command);
        else velocity_command_damper_.clear_external_command();
    }

    std::unique_ptr<utils::PolicyHeightMap> height_map;
    std::vector<float> height_map_image;
    bool height_map_ready = false;

    float step_dt;
    
    YAML::Node cfg;

    std::unique_ptr<ObservationManager> observation_manager;
    std::unique_ptr<ActionManager> action_manager;
    std::shared_ptr<Articulation> robot;
    std::unique_ptr<Algorithms> alg;
    long episode_length = 0;
    float global_phase = 0.0f;
    float step_phase = 0.0f;
    float step_frequency = 0.0f;
    long step_phase_update_step = 0;
    
    std::map<std::string, std::vector<float>> last_inference_results;

    // Set only by the G1 Velocity_X state.
    bool external_velocity_enabled = false;

    // Fixed command control
    bool fixed_command_enabled = false;
    bool fixed_command_active = false;
    float fixed_lin_vel_x = 0.0f;
    float fixed_lin_vel_y = 0.0f;
    float fixed_ang_vel_z = 0.0f;
    float fixed_command_duration = 0.0f;  // 0 means indefinite
    std::chrono::steady_clock::time_point fixed_command_start_time;

private:
    utils::VelocityCommandDamper velocity_command_damper_;
    mutable std::mutex policy_snapshot_mutex_;
    PolicyLoggingSnapshot last_policy_snapshot_;
};

};
