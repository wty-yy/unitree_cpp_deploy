// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

// Builds velocity commands from joystick, external, or fixed-command inputs and
// applies thresholded asymmetric slew-rate limits to vx. Lateral and yaw
// commands remain unfiltered.
//
// By default, vx damping is enabled with max_acceleration=2.0 m/s^2 (when
// target > 1.5 m/s) and max_deceleration=2.7 m/s^2 (while vx > 1.8 m/s). Any
// FSM state may override vx limits or disable damping via
// velocity_command_damping: false / {enabled: false}.
//
// Model commands.base_velocity may define boost1 and boost2 ranges; boost1
// takes priority. FSM boost1_button/boost2_button accept joystick DSL expressions
// (defaults RB/RT). Legacy boost/boost_button retains its existing behavior.

#pragma once

#include <unitree/dds_wrapper/common/unitree_joystick.hpp>
#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

#include "unitree_joystick_dsl.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace utils
{

class VelocityCommandDamper
{
public:
    using Range = std::array<float, 2>;

    static constexpr bool kDefaultDampingEnabled = true;
    static constexpr float kDefaultMaxAcceleration = 2.0f;
    static constexpr float kDefaultAccelerationMinTargetSpeed = 1.5f;
    static constexpr float kDefaultMaxDeceleration = 2.7f;
    static constexpr float kDefaultDecelerationMinSpeed = 1.8f;

    void configure(
        const YAML::Node& policy_cfg,
        const YAML::Node& fsm_cfg,
        unitree::common::UnitreeJoystick* joystick)
    {
        joystick_ = joystick;
        configure_command_ranges(policy_cfg);
        configure_boost(policy_cfg, fsm_cfg);
        configure_damping(fsm_cfg);
    }

    void update(
        float dt,
        bool use_fixed_command,
        const std::array<float, 3>& fixed_command)
    {
        if (!has_command_ranges_) {
            command_.assign(3, 0.0f);
            command_source_ = "unavailable";
            return;
        }

        if (use_fixed_command) {
            command_source_ = "fixed";
            boost_active_ = false;
            boost2_active_ = false;
            std::copy(fixed_command.begin(), fixed_command.end(), command_.begin());
        } else {
            const bool boost1_active = boost_condition_ && boost_condition_(*joystick_);
            boost2_active_ = !boost1_active && boost2_condition_ && boost2_condition_(*joystick_);
            boost_active_ = boost1_active || boost2_active_;
            if (external_active_) {
                command_source_ = "external";
                std::copy(external_command_.begin(), external_command_.end(), command_.begin());
            } else {
                if (joystick_ == nullptr) {
                    throw std::runtime_error("VelocityCommandDamper joystick is not configured");
                }

                command_source_ = "joystick";
                const auto& ranges = active_ranges();
                command_[0] = scale_command(joystick_->ly(), ranges[0]);
                command_[1] = scale_command(-joystick_->lx(), ranges[1]);
                command_[2] = scale_command(-joystick_->rx(), ranges[2]);
            }
        }

        command_[0] = update_vx(command_[0], dt);
    }

    void reset()
    {
        vx_ = 0.0f;
        boost_active_ = false;
        boost2_active_ = false;
        command_.assign(3, 0.0f);
    }

    const std::vector<float>& command() const
    {
        return command_;
    }

    bool has_command_ranges() const
    {
        return has_command_ranges_;
    }

    const std::array<Range, 3>& active_ranges() const
    {
        return boost2_active_ ? boost2_command_ranges_ : (boost_active_ ? boost_command_ranges_ : command_ranges_);
    }

    // The external lease supplies physical velocities instead of scaled joystick axes.
    void set_external_command(const std::array<float, 3>& command)
    {
        external_command_ = command;
        external_active_ = true;
    }

    void clear_external_command()
    {
        external_active_ = false;
    }

    const char* command_source() const { return command_source_; }
    int boost_level() const { return boost2_active_ ? 2 : (boost_active_ ? 1 : 0); }

    bool boost_active() const
    {
        return boost_active_;
    }

private:
    void configure_command_ranges(const YAML::Node& policy_cfg)
    {
        has_command_ranges_ = false;

        const auto commands_cfg = policy_cfg["commands"];
        if (!commands_cfg || !commands_cfg["base_velocity"]) {
            return;
        }

        const auto base_velocity_cfg = commands_cfg["base_velocity"];
        if (!base_velocity_cfg["ranges"]) {
            return;
        }

        const auto ranges_cfg = base_velocity_cfg["ranges"];
        command_ranges_[0] = parse_range(ranges_cfg, "lin_vel_x");
        command_ranges_[1] = parse_range(ranges_cfg, "lin_vel_y");
        command_ranges_[2] = parse_range(ranges_cfg, "ang_vel_z");
        has_command_ranges_ = true;
    }

    void configure_boost(const YAML::Node& policy_cfg, const YAML::Node& fsm_cfg)
    {
        boost_active_ = false;
        boost2_active_ = false;
        boost_condition_ = {};
        boost2_condition_ = {};
        boost_command_ranges_ = {};
        boost2_command_ranges_ = {};
        const auto base = policy_cfg["commands"] ? policy_cfg["commands"]["base_velocity"] : YAML::Node();
        if (!base) return;
        const bool two_levels = base["boost1"].IsDefined() || base["boost2"].IsDefined();
        for (int level = 1; level <= 2; ++level) {
            const auto cfg = base[two_levels ? (level == 1 ? "boost1" : "boost2") : "boost"];
            if ((!two_levels && level == 2) || !cfg || !cfg["enabled"].as<bool>(true)) continue;
            if (!joystick_) throw std::invalid_argument("VelocityCommandDamper boost requires a joystick");
            const char* key = two_levels ? (level == 1 ? "boost1_button" : "boost2_button") : "boost_button";
            const auto button = fsm_cfg ? fsm_cfg[key] : YAML::Node();
            const auto expression = button.as<std::string>(two_levels ? (level == 1 ? "RB" : "RT") : "RT");
            unitree::common::dsl::Parser parser(expression);
            const auto ast = parser.Parse();
            auto& condition = level == 1 ? boost_condition_ : boost2_condition_;
            condition = unitree::common::dsl::Compile(*ast);
            const auto ranges = cfg["ranges"] ? cfg["ranges"] : cfg;
            auto& target = level == 1 ? boost_command_ranges_ : boost2_command_ranges_;
            target = {parse_range(ranges, "lin_vel_x"), parse_range(ranges, "lin_vel_y"), parse_range(ranges, "ang_vel_z")};
            spdlog::info("Velocity boost{}: hold [{}], vx=[{},{}], vy=[{},{}], yaw=[{},{}]",
                level, expression, target[0][0], target[0][1], target[1][0], target[1][1], target[2][0], target[2][1]);
        }
    }

    void configure_damping(const YAML::Node& fsm_cfg)
    {
        auto disable_damping = [&]() {
            enabled_ = false;
            max_acceleration_ = std::numeric_limits<float>::infinity();
            max_deceleration_ = std::numeric_limits<float>::infinity();
            acceleration_min_target_speed_ = 0.0f;
            deceleration_min_speed_ = 0.0f;
        };

        enabled_ = kDefaultDampingEnabled;
        max_acceleration_ = kDefaultMaxAcceleration;
        max_deceleration_ = kDefaultMaxDeceleration;
        acceleration_min_target_speed_ = kDefaultAccelerationMinTargetSpeed;
        deceleration_min_speed_ = kDefaultDecelerationMinSpeed;

        const auto damping_cfg = fsm_cfg ? fsm_cfg["velocity_command_damping"] : YAML::Node();
        if (damping_cfg && !damping_cfg.IsNull()) {
            if (damping_cfg.IsScalar()) {
                if (!damping_cfg.as<bool>()) {
                    disable_damping();
                    return;
                }
            } else if (damping_cfg.IsMap()) {
                enabled_ = damping_cfg["enabled"]
                    ? damping_cfg["enabled"].as<bool>()
                    : kDefaultDampingEnabled;
                if (!enabled_) {
                    disable_damping();
                    return;
                }

                const auto vx_cfg = damping_cfg["vx"];
                if (vx_cfg && !vx_cfg.IsNull()) {
                    if (!vx_cfg.IsMap()) {
                        throw std::invalid_argument(
                            "velocity_command_damping.vx must be a YAML map when specified");
                    }
                    if (vx_cfg["speed_points"] || vx_cfg["time_constants"]) {
                        throw std::invalid_argument(
                            "velocity_command_damping.vx no longer supports speed_points/time_constants; "
                            "use max_acceleration/max_deceleration with optional acceleration_min_target_speed/deceleration_min_speed");
                    }

                    max_acceleration_ = parse_rate_limit(vx_cfg, "max_acceleration");
                    max_deceleration_ = parse_rate_limit(vx_cfg, "max_deceleration");
                    acceleration_min_target_speed_ = parse_speed_threshold(vx_cfg, "acceleration_min_target_speed");
                    deceleration_min_speed_ = parse_speed_threshold(vx_cfg, "deceleration_min_speed");

                    if (!std::isfinite(max_acceleration_) && !std::isfinite(max_deceleration_)) {
                        throw std::invalid_argument(
                            "velocity_command_damping.vx requires max_acceleration and/or max_deceleration");
                    }
                }
            } else {
                throw std::invalid_argument(
                    "velocity_command_damping must be a boolean or YAML map");
            }
        }

        spdlog::info(
            "VelocityCommandDamper enabled: max_accel={} m/s^2 (target>{} m/s), "
            "max_decel={} m/s^2 (vx>{} m/s)",
            max_acceleration_, acceleration_min_target_speed_,
            max_deceleration_, deceleration_min_speed_);
    }

    static Range parse_range(const YAML::Node& ranges_cfg, const char* key)
    {
        if (!ranges_cfg[key]) {
            throw std::invalid_argument(std::string("Missing velocity command range: ") + key);
        }

        const auto values = ranges_cfg[key].as<std::vector<float>>();
        if (values.size() != 2) {
            throw std::invalid_argument(std::string("Velocity command range must contain two values: ") + key);
        }
        if (!std::isfinite(values[0]) || !std::isfinite(values[1])) {
            throw std::invalid_argument(std::string("Velocity command range must be finite: ") + key);
        }
        const bool disabled = values[0] == 0.0f && values[1] == 0.0f;
        if (!disabled && (values[0] >= values[1] || values[0] > 0.0f || values[1] < 0.0f)) {
            throw std::invalid_argument(
                std::string("Velocity command range must span zero or be [0, 0]: ") + key);
        }
        return {values[0], values[1]};
    }

    static float parse_rate_limit(const YAML::Node& vx_cfg, const char* key)
    {
        if (!vx_cfg[key]) {
            return std::numeric_limits<float>::infinity();
        }

        const float value = vx_cfg[key].as<float>();
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::invalid_argument(std::string(key) + " must be finite and positive");
        }
        return value;
    }

    static float parse_speed_threshold(const YAML::Node& vx_cfg, const char* key)
    {
        if (!vx_cfg[key]) {
            return 0.0f;
        }

        const float value = vx_cfg[key].as<float>();
        if (!std::isfinite(value) || value < 0.0f) {
            throw std::invalid_argument(std::string(key) + " must be finite and non-negative");
        }
        return value;
    }

    static float scale_command(float command, const Range& range)
    {
        return command > 0.0f
            ? command * range[1]
            : command * -range[0];
    }

    float update_vx(float target, float dt)
    {
        if (!std::isfinite(target)) {
            throw std::invalid_argument("VelocityCommandDamper target must be finite");
        }

        if (!enabled_) {
            vx_ = target;
            return vx_;
        }
        if (!std::isfinite(dt) || dt <= 0.0f) {
            throw std::invalid_argument("VelocityCommandDamper dt must be finite and positive");
        }

        float limited_target = target;
        if (vx_ * limited_target < 0.0f) {
            limited_target = 0.0f;
        }

        const float delta = limited_target - vx_;
        const bool decelerating = vx_ * delta < 0.0f;
        const bool apply_limit = decelerating
            ? (std::isfinite(max_deceleration_) &&
               (deceleration_min_speed_ <= 0.0f || vx_ > deceleration_min_speed_))
            : (std::isfinite(max_acceleration_) &&
               (acceleration_min_target_speed_ <= 0.0f ||
                (delta > 0.0f && target > acceleration_min_target_speed_)));
        if (apply_limit) {
            const float rate_limit = decelerating ? max_deceleration_ : max_acceleration_;
            const float max_delta = rate_limit * dt;
            vx_ += std::clamp(delta, -max_delta, max_delta);
        } else {
            vx_ = limited_target;
        }
        return vx_;
    }

    const char* command_source_ = "unavailable";
    bool enabled_ = kDefaultDampingEnabled;
    bool has_command_ranges_ = false;
    bool boost2_active_ = false;
    bool boost_active_ = false;
    float vx_ = 0.0f;
    float max_acceleration_ = kDefaultMaxAcceleration;
    float max_deceleration_ = kDefaultMaxDeceleration;
    float acceleration_min_target_speed_ = kDefaultAccelerationMinTargetSpeed;
    float deceleration_min_speed_ = kDefaultDecelerationMinSpeed;
    unitree::common::UnitreeJoystick* joystick_ = nullptr;
    std::function<bool(const unitree::common::UnitreeJoystick&)> boost_condition_, boost2_condition_;
    std::array<Range, 3> command_ranges_{};
    std::array<Range, 3> boost_command_ranges_{};
    std::array<Range, 3> boost2_command_ranges_{};
    std::vector<float> command_{0.0f, 0.0f, 0.0f};
    std::array<float, 3> external_command_{0.0f, 0.0f, 0.0f};
    bool external_active_ = false;
};

} // namespace utils
