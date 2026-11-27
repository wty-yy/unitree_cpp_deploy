#include "utils/VelocityCommandDamper.h"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void near(float actual, float expected, const std::string& label, float tol = 1e-5f) {
    require(std::abs(actual - expected) < tol,
        label + ": expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}

void feed(unitree::common::UnitreeJoystick& joystick, bool rb, bool rt, float forward = 1.0f) {
    unitree::common::REMOTE_DATA_RX packet{};
    packet.RF_RX.btn.components.R1 = rb;
    packet.RF_RX.btn.components.R2 = rt;
    packet.RF_RX.ly = forward;
    packet.RF_RX.lx = -0.5f;
    packet.RF_RX.rx = -0.5f;
    joystick.extract(packet);
}
}

int main(int argc, char** argv) {
    try {
        auto policy_cfg = YAML::Load(R"(
commands:
  base_velocity:
    ranges: {lin_vel_x: [-1.0, 1.0], lin_vel_y: [-0.5, 0.5], ang_vel_z: [-1.5, 1.5]}
    boost1:
      enabled: true
      ranges: {lin_vel_x: [-1.0, 2.0], lin_vel_y: [-0.6, 0.6], ang_vel_z: [-1.0, 1.0]}
    boost2:
      enabled: true
      ranges: {lin_vel_x: [-1.0, 4.0], lin_vel_y: [-0.5, 0.5], ang_vel_z: [-1.0, 1.0]}
)");
        if (argc == 2) {
            policy_cfg = YAML::LoadFile(argv[1]);
        }
        auto legacy = YAML::Load(R"(
commands:
  base_velocity:
    ranges: {lin_vel_x: [-1.0, 1.0], lin_vel_y: [-0.5, 0.5], ang_vel_z: [-1.5, 1.5]}
    boost:
      ranges: {lin_vel_x: [-1.0, 2.0], lin_vel_y: [-0.6, 0.6], ang_vel_z: [-1.0, 1.0]}
)");

        unitree::common::UnitreeJoystick joystick;
        joystick.lx.smooth = joystick.ly.smooth = joystick.rx.smooth = joystick.RT.smooth = 1.0f;
        utils::VelocityCommandDamper damper;
        // Default FSM config (no explicit buttons) must default to RB (boost1) / RT (boost2)
        damper.configure(policy_cfg, YAML::Node(), &joystick);

        auto check = [&](bool rb, bool rt, float vx, float vy, float yaw, int level) {
            feed(joystick, rb, rt);
            damper.update(0.02f, false, {});
            near(damper.command()[0], vx, "forward command");
            near(damper.command()[1], vy, "lateral command");
            near(damper.command()[2], yaw, "yaw command");
            require(damper.boost_level() == level, "Wrong boost level");
            require(damper.boost_active() == (level > 0), "Wrong boost active flag");
        };
        check(false, false, 1.0f, 0.25f, 0.75f, 0);
        check(true,  false, 2.0f, 0.30f, 0.50f, 1);
        check(false, true,  4.0f, 0.25f, 0.50f, 2);
        // Simultaneous RB + RT must give boost1 priority
        check(true,  true,  2.0f, 0.30f, 0.50f, 1);
        check(false, true,  4.0f, 0.25f, 0.50f, 2);
        check(true,  true,  2.0f, 0.30f, 0.50f, 1);
        check(false, false, 1.0f, 0.25f, 0.75f, 0);

        feed(joystick, false, true, -1.0f);
        damper.update(0.02f, false, {});
        near(damper.command()[0], -1.0f, "Reverse limit in boost2");

        damper.update(0.02f, true, {0.2f, 0.3f, 0.4f});
        near(damper.command()[0], 0.2f, "Fixed command");
        require(damper.boost_level() == 0, "Fixed command should bypass boost");

        damper.reset();
        require(damper.boost_level() == 0, "Reset should clear boost");
        near(damper.command()[0], 0.0f, "Reset command");

        // Legacy single-level boost remains on RT only
        damper.configure(legacy, YAML::Node(), &joystick);
        feed(joystick, true, false);
        damper.update(0.02f, false, {});
        near(damper.command()[0], 1.0f, "Legacy normal range with RB");
        require(damper.boost_level() == 0, "Legacy boost should not activate on RB");
        feed(joystick, false, true);
        damper.update(0.02f, false, {});
        near(damper.command()[0], 2.0f, "Legacy RT boost");
        require(damper.boost_level() == 1, "Legacy RT boost level");

        // Velocity damping (first-order filter + accel/decel rate limits)
        auto damped_fsm = YAML::Load(R"(
boost1_button: RB
boost2_button: RT
velocity_command_damping:
  enabled: true
  vx:
    speed_points: [0.0, 1.0, 2.0, 4.0]
    time_constants: [0.0, 0.0, 0.4, 0.6]
    max_acceleration: 4.0
    max_deceleration: 3.0
)");
        damper.configure(policy_cfg, damped_fsm, &joystick);
        damper.reset();
        feed(joystick, false, true, 1.0f); // target vx = 4.0
        damper.update(0.02f, false, {});
        // First-order step: (1 - exp(-0.02/0.6)) * 4.0 = 0.13114, clamped by max_acceleration*dt = 0.08
        near(damper.command()[0], 0.08f, "Damped accel rate limit", 1e-4f);
        near(damper.command()[1], 0.25f, "Lateral remains unfiltered");
        near(damper.command()[2], 0.50f, "Yaw remains unfiltered");

        // Reverse from positive vx must clamp at 0 before crossing sign
        feed(joystick, false, true, -1.0f);
        damper.update(0.02f, false, {});
        // Decel limit = 3.0 * 0.02 = 0.06 -> 0.08 - 0.06 = 0.02
        near(damper.command()[0], 0.02f, "Damped decel rate limit", 1e-4f);

        std::cout << "PASS: G1 boost1/boost2 (RB/RT, RB+RT->boost1), legacy boost, and vx damping\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
