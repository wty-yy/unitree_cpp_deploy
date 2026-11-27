#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace go2
{
inline constexpr std::size_t leg_count = 4;
inline constexpr std::array<double, 3> default_joint_torque_limits{23.7, 23.7, 45.43};

inline void reject_direct_torque_config(const YAML::Node& node)
{
    if (!node || !node.IsMap()) return;
    if (node["direct_torque"] && !node["direct_torque"].IsNull() &&
        node["direct_torque"].as<bool>()) {
        throw std::invalid_argument(
            "direct_torque mode is unsupported for safety; use motor-side PD with joint_torque_limits");
    }
    if (node["FSM"] && node["FSM"].IsMap()) {
        for (auto it = node["FSM"].begin(); it != node["FSM"].end(); ++it) {
            if (it->second && it->second.IsMap() &&
                it->second["direct_torque"] && !it->second["direct_torque"].IsNull() &&
                it->second["direct_torque"].as<bool>()) {
                throw std::invalid_argument(
                    "direct_torque mode is unsupported for safety; use motor-side PD with joint_torque_limits");
            }
        }
    }
}

inline std::array<double, 3> load_joint_torque_limits(const YAML::Node& config)
{
    reject_direct_torque_config(config);
    const auto limits = config["joint_torque_limits"];
    if (!limits) return default_joint_torque_limits;

    const std::array<double, 3> values{
        limits["hip"].as<double>(), limits["thigh"].as<double>(), limits["calf"].as<double>()};
    for (const double limit : values) {
        if (!std::isfinite(limit) || limit <= 0.0) {
            throw std::invalid_argument("joint_torque_limits must be positive and finite (N*m)");
        }
    }
    return values;
}

template<typename MotorCommand, typename MotorState>
double motor_torque_request(const MotorCommand& motor, const MotorState& state)
{
    const double position_error = static_cast<double>(motor.q()) - state.q();
    const double velocity_error = static_cast<double>(motor.dq()) - state.dq();
    return motor.kp() * position_error + motor.kd() * velocity_error + motor.tau();
}

template<typename MotorCommand, typename MotorState>
void limit_motor_torque(MotorCommand& motor, const MotorState& state, double limit)
{
    const double request = motor_torque_request(motor, state);
    if (!std::isfinite(request)) {
        motor.q() = motor.dq() = motor.kp() = motor.kd() = motor.tau() = 0.0f;
        return;
    }

    if (std::abs(request) > limit) {
        // Scale all terms together to reproduce saturation at the sampled joint state.
        // In Passive this retains a zero velocity target and reduces only damping.
        const double scale = limit / std::abs(request);
        motor.kp() *= scale;
        motor.kd() *= scale;
        motor.tau() *= scale;
    }
}
}
