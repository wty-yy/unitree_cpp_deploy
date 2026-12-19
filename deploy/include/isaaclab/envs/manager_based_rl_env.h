// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "utils/MotionRecording.h"

#include <eigen3/Eigen/Dense>
#include <yaml-cpp/yaml.h>
#include "isaaclab/manager/observation_manager.h"
#include "isaaclab/manager/action_manager.h"
#include "isaaclab/assets/articulation/articulation.h"
#include "isaaclab/algorithms/algorithms.h"
#include "utils/VelocityCommandDamper.h"
#include "utils/ExternalVelocity.h"
#include "utils/PolicyHeightMap.h"
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <spdlog/spdlog.h>

namespace isaaclab
{

class ObservationManager;
class ActionManager;

struct HeightMapTiltMaskConfig
{
    bool enabled = false;
    double roll_deg = 55.0;
    double tilt_deg = 65.0;
    double recover_tilt_deg = 25.0;
    double recover_hold_s = 0.5;
};

class HeightMapTiltMask
{
public:
    void configure(const YAML::Node& fsm_cfg)
    {
        cfg_ = HeightMapTiltMaskConfig{};
        reset();
        if (!fsm_cfg || !fsm_cfg.IsMap() || !fsm_cfg["height_map_tilt_mask"] ||
            fsm_cfg["height_map_tilt_mask"].IsNull()) {
            return;
        }
        const auto node = fsm_cfg["height_map_tilt_mask"];
        if (!node.IsMap()) {
            throw std::invalid_argument("height_map_tilt_mask must be a YAML map");
        }
        if (node["enabled"]) cfg_.enabled = node["enabled"].as<bool>();
        if (node["roll_deg"]) cfg_.roll_deg = node["roll_deg"].as<double>();
        if (node["tilt_deg"]) cfg_.tilt_deg = node["tilt_deg"].as<double>();
        if (node["recover_tilt_deg"]) cfg_.recover_tilt_deg = node["recover_tilt_deg"].as<double>();
        if (node["recover_hold_s"]) cfg_.recover_hold_s = node["recover_hold_s"].as<double>();

        if (!std::isfinite(cfg_.roll_deg) || cfg_.roll_deg <= 0.0 || cfg_.roll_deg > 180.0) {
            throw std::invalid_argument("height_map_tilt_mask.roll_deg must be finite in (0, 180]");
        }
        if (!std::isfinite(cfg_.tilt_deg) || cfg_.tilt_deg <= 0.0 || cfg_.tilt_deg > 180.0) {
            throw std::invalid_argument("height_map_tilt_mask.tilt_deg must be finite in (0, 180]");
        }
        if (!std::isfinite(cfg_.recover_tilt_deg) || cfg_.recover_tilt_deg < 0.0 ||
            cfg_.recover_tilt_deg > std::min(cfg_.roll_deg, cfg_.tilt_deg)) {
            throw std::invalid_argument(
                "height_map_tilt_mask.recover_tilt_deg must be finite in [0, min(roll_deg, tilt_deg)]");
        }
        if (!std::isfinite(cfg_.recover_hold_s) || cfg_.recover_hold_s < 0.0) {
            throw std::invalid_argument("height_map_tilt_mask.recover_hold_s must be finite and non-negative");
        }
        if (cfg_.enabled) {
            spdlog::info(
                "Height-map tilt mask enabled: roll_deg={:.1f}, tilt_deg={:.1f}, "
                "recover_tilt_deg={:.1f}, recover_hold_s={:.2f}",
                cfg_.roll_deg, cfg_.tilt_deg, cfg_.recover_tilt_deg, cfg_.recover_hold_s);
        }
    }

    void reset()
    {
        active_ = false;
        recover_elapsed_s_ = 0.0;
        last_roll_deg_ = 0.0;
        last_tilt_deg_ = 0.0;
    }

    static bool compute_angles_deg(
        const Eigen::Vector3f& projected_gravity_b,
        double& abs_roll_deg,
        double& tilt_deg)
    {
        const double gx = static_cast<double>(projected_gravity_b[0]);
        const double gy = static_cast<double>(projected_gravity_b[1]);
        const double gz = static_cast<double>(projected_gravity_b[2]);
        if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz)) {
            return false;
        }
        const double norm = std::sqrt(gx * gx + gy * gy + gz * gz);
        if (!std::isfinite(norm) || norm < 1e-6) {
            return false;
        }
        const double ny = gy / norm;
        const double nz = gz / norm;
        constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
        tilt_deg = std::acos(std::clamp(-nz, -1.0, 1.0)) * kRadToDeg;
        abs_roll_deg = std::abs(std::atan2(-ny, -nz)) * kRadToDeg;
        return true;
    }

    bool update(const Eigen::Vector3f& projected_gravity_b, double dt_s)
    {
        if (!cfg_.enabled) {
            active_ = false;
            recover_elapsed_s_ = 0.0;
            return false;
        }
        double abs_roll_deg = 0.0;
        double tilt_deg = 0.0;
        if (!compute_angles_deg(projected_gravity_b, abs_roll_deg, tilt_deg)) {
            recover_elapsed_s_ = 0.0;
            return active_;
        }
        last_roll_deg_ = abs_roll_deg;
        last_tilt_deg_ = tilt_deg;

        const bool trigger = (abs_roll_deg > cfg_.roll_deg) || (tilt_deg > cfg_.tilt_deg);
        if (!active_) {
            if (trigger) {
                active_ = true;
                recover_elapsed_s_ = 0.0;
                spdlog::warn(
                    "Height-map tilt mask ACTIVATED (|roll|={:.1f} deg, tilt={:.1f} deg); "
                    "masking height_map_image to all-missing without resetting policy",
                    abs_roll_deg, tilt_deg);
            }
        } else {
            if (trigger || tilt_deg >= cfg_.recover_tilt_deg) {
                recover_elapsed_s_ = 0.0;
            } else {
                if (std::isfinite(dt_s) && dt_s > 0.0) {
                    recover_elapsed_s_ += dt_s;
                }
                if (recover_elapsed_s_ + 1e-6 >= cfg_.recover_hold_s) {
                    active_ = false;
                    recover_elapsed_s_ = 0.0;
                    spdlog::info(
                        "Height-map tilt mask RECOVERED (|roll|={:.1f} deg, tilt={:.1f} deg)",
                        abs_roll_deg, tilt_deg);
                }
            }
        }
        return active_;
    }

    static void mask_height_map_image(std::vector<float>& image)
    {
        if (image.size() < 2 || (image.size() % 2) != 0) {
            return;
        }
        const std::size_t cells = image.size() / 2;
        std::fill(image.begin(), image.begin() + static_cast<std::ptrdiff_t>(cells), 0.0f);
        std::fill(image.begin() + static_cast<std::ptrdiff_t>(cells), image.end(), 1.0f);
    }

    bool enabled() const { return cfg_.enabled; }
    bool active() const { return active_; }
    double recover_elapsed_s() const { return recover_elapsed_s_; }
    double last_roll_deg() const { return last_roll_deg_; }
    double last_tilt_deg() const { return last_tilt_deg_; }
    const HeightMapTiltMaskConfig& config() const { return cfg_; }

private:
    HeightMapTiltMaskConfig cfg_{};
    bool active_ = false;
    double recover_elapsed_s_ = 0.0;
    double last_roll_deg_ = 0.0;
    double last_tilt_deg_ = 0.0;
};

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
        YAML::Node policy_cfg,
        std::shared_ptr<Articulation> robot_,
        const YAML::Node& fsm_cfg = YAML::Node())
    :policy_cfg(policy_cfg), robot(std::move(robot_))
    {
        // Parse configuration
        this->step_dt = policy_cfg["step_dt"].as<float>();
        robot->data.joint_ids_map = policy_cfg["joint_ids_map"].as<std::vector<float>>();
        robot->data.joint_pos.resize(robot->data.joint_ids_map.size());
        robot->data.joint_vel.resize(robot->data.joint_ids_map.size());

        { // default joint positions
            std::vector<float> default_joint_pos(robot->data.joint_ids_map.size(), 0.0f);
            if (policy_cfg["default_joint_pos"])
            {
                default_joint_pos = policy_cfg["default_joint_pos"].as<std::vector<float>>();
            }
            robot->data.default_joint_pos = Eigen::VectorXf::Map(default_joint_pos.data(), default_joint_pos.size());
        }
        { // joint stiffness and damping
            robot->data.joint_stiffness.assign(robot->data.joint_ids_map.size(), 0.0f);
            robot->data.joint_damping.assign(robot->data.joint_ids_map.size(), 0.0f);
            if (policy_cfg["stiffness"])
            {
                robot->data.joint_stiffness = policy_cfg["stiffness"].as<std::vector<float>>();
            }
            if (policy_cfg["damping"])
            {
                robot->data.joint_damping = policy_cfg["damping"].as<std::vector<float>>();
            }
        }

        robot->update();
        velocity_command_damper_.configure(this->policy_cfg, fsm_cfg, robot->data.joystick);
        height_map_tilt_mask_.configure(fsm_cfg);
        if (policy_cfg["height_map"]) {
            const auto map = policy_cfg["height_map"];
            const auto shape = map["image_shape"].as<std::vector<int>>(std::vector<int>{2, 17, 11});
            if (shape != std::vector<int>{2, 17, 11} && shape != std::vector<int>{2, 9, 11})
                throw std::runtime_error("Height-map image_shape must be [2,17,11] or [2,9,11].");
            height_map = std::make_unique<utils::PolicyHeightMap>(shape[1] == 9, map["forward_offset"].as<float>(std::numeric_limits<float>::quiet_NaN()));
            height_map->start(map["topic"].as<std::string>("rt/go2/policy_height_map"), map["timeout_s"].as<double>(0.5));
            height_map_ready = height_map->sample(height_map_image);
        }

        // load managers
        if (policy_cfg["actions"])
        {
            action_manager = std::make_unique<ActionManager>(policy_cfg["actions"], this);
        }
        if (policy_cfg["observations"])
        {
            observation_manager = std::make_unique<ObservationManager>(policy_cfg["observations"], this);
        }
    }

    void reset()
    {
        global_phase = 0;
        episode_length = 0;
        robot->update();
        velocity_command_damper_.reset();
        velocity_command_damper_.update(
            step_dt,
            fixed_command_enabled && fixed_command_active,
            {fixed_lin_vel_x, fixed_lin_vel_y, fixed_ang_vel_z});
        update_external_velocity();
        height_map_tilt_mask_.reset();
        if (height_map) height_map_ready = height_map->sample(height_map_image);
        apply_height_map_tilt_mask(0.0);
        if (action_manager) action_manager->reset();
        if (observation_manager) observation_manager->reset();
        if (alg) alg->reset();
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
        if (height_map) {
            const bool ready = height_map->sample(height_map_image);
            if (ready != height_map_ready) {
                if (alg) alg->reset();
                if (ready) spdlog::info("Height map ready; recurrent policy state reset");
                else spdlog::warn("Height map unavailable or stale; stopping velocity commands and resetting policy state");
            }
            height_map_ready = ready;
        }
        apply_height_map_tilt_mask(static_cast<double>(step_dt));
        if (!observation_manager || !action_manager || !alg)
        {
            throw std::runtime_error("ManagerBasedRLEnv::step requires observation_manager, action_manager and alg");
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
        if (policy_logging_enabled)
        {
            std::lock_guard<std::mutex> lock(policy_snapshot_mutex_);
            last_policy_snapshot_.observation_groups = observation_manager->last_group_observations();
            last_policy_snapshot_.observation_terms = observation_manager->last_term_observations();
            last_policy_snapshot_.inference_results = inference_results;
            last_policy_snapshot_.raw_action = action;
            last_policy_snapshot_.processed_action = action_manager->processed_actions();
            last_policy_snapshot_.onnx_inference_ms = alg->last_onnx_inference_ms();
            ++last_policy_snapshot_.inference_seq;
        }
        last_inference_results = std::move(inference_results);
    }

    PolicyLoggingSnapshot get_policy_logging_snapshot() const
    {
        std::lock_guard<std::mutex> lock(policy_snapshot_mutex_);
        return last_policy_snapshot_;
    }

    const std::vector<float>& velocity_command() const
    {
        static const std::vector<float> stopped(3, 0.0f);
        if (height_map && !height_map_ready) return stopped;
        return velocity_command_damper_.command();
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

    std::string velocity_command_source() const
    {
        if (height_map && !height_map_ready) return "height_map_unavailable";
        return velocity_command_damper_.command_source();
    }

    bool boost_active() const
    {
        return velocity_command_damper_.boost_active();
    }

    bool height_map_tilt_masked() const
    {
        return height_map_tilt_mask_.active();
    }

    const HeightMapTiltMask& height_map_tilt_mask() const
    {
        return height_map_tilt_mask_;
    }

    // Replace the joystick-derived command with the acknowledged external lease.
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

    bool policy_logging_enabled = false;

    float step_dt;
    
    YAML::Node policy_cfg;

    std::unique_ptr<ObservationManager> observation_manager;
    std::unique_ptr<ActionManager> action_manager;
    std::shared_ptr<Articulation> robot;
    std::unique_ptr<Algorithms> alg;
    std::unique_ptr<utils::PolicyHeightMap> height_map;
    std::vector<float> height_map_image;
    bool height_map_ready = false;
    long episode_length = 0;
    float global_phase = 0.0f;
    
    std::map<std::string, std::vector<float>> last_inference_results;

    // Set only by a Go2 Velocity_* state; the lease then replaces joystick commands.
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
    void apply_height_map_tilt_mask(double dt_s)
    {
        if (!height_map_tilt_mask_.enabled()) {
            return;
        }
        // Only overwrite the observation channels when masked; never flip height_map_ready,
        // call alg->reset(), or zero velocity commands.
        if (height_map_tilt_mask_.update(robot->data.projected_gravity_b, dt_s)) {
            HeightMapTiltMask::mask_height_map_image(height_map_image);
        }
    }

    mutable std::mutex policy_snapshot_mutex_;
    PolicyLoggingSnapshot last_policy_snapshot_;
    utils::VelocityCommandDamper velocity_command_damper_;
    HeightMapTiltMask height_map_tilt_mask_;
};

};
