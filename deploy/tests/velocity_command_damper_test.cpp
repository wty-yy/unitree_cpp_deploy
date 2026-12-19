#include "utils/VelocityCommandDamper.h"
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void near(float actual, float expected, const std::string& label) {
    require(std::abs(actual - expected) < 1e-5f,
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

YAML::Node policy(const std::filesystem::path& config, const YAML::Node& state) {
    const auto directory = config.parent_path().parent_path() / state["policy_dir"].as<std::string>();
    return YAML::LoadFile((directory / "params/deploy.yaml").string());
}
}

int main(int argc, char** argv) {
    try {
        require(argc <= 2, "Expected optional Go2 config.yaml path");
        auto fsm = YAML::Load("{Velocity_Right: {boost1_button: RB, boost2_button: RT}, Velocity_Up: {boost_button: RT}}");
        auto right = YAML::Load(R"(
commands:
  base_velocity:
    ranges: {lin_vel_x: [-1, 1], lin_vel_y: [-1, 1], ang_vel_z: [-3, 3]}
    boost1:
      ranges: {lin_vel_x: [-1, 2], lin_vel_y: [-1, 1], ang_vel_z: [-3, 3]}
    boost2:
      ranges: {lin_vel_x: [-1, 4], lin_vel_y: [0, 0], ang_vel_z: [0, 0]}
)");
        auto legacy = YAML::Load(R"(
commands:
  base_velocity:
    ranges: {lin_vel_x: [-1, 1], lin_vel_y: [-1, 1], ang_vel_z: [-3, 3]}
    boost:
      ranges: {lin_vel_x: [-1, 2], lin_vel_y: [-1, 1], ang_vel_z: [-3, 3]}
)");
        if (argc == 2) {
            const std::filesystem::path config = argv[1];
            fsm = YAML::LoadFile(config.string())["FSM"];
            right = policy(config, fsm["Velocity_Right"]);
            legacy = policy(config, fsm["Velocity_Up"]);
        }
        unitree::common::UnitreeJoystick joystick;
        joystick.lx.smooth = joystick.ly.smooth = joystick.rx.smooth = joystick.RT.smooth = 1.0f;
        utils::VelocityCommandDamper damper;

        // Raw boost range & priority checks with damping explicitly disabled.
        const auto right_vel = right["commands"]["base_velocity"];
        const float normal_max = right_vel["ranges"]["lin_vel_x"][1].as<float>();
        const float boost1_max = right_vel["boost1"]["ranges"]["lin_vel_x"][1].as<float>();
        const float boost2_max = right_vel["boost2"]["ranges"]["lin_vel_x"][1].as<float>();

        auto right_raw_fsm = YAML::Clone(fsm["Velocity_Right"]);
        right_raw_fsm["velocity_command_damping"] = YAML::Load("{enabled: false}");
        damper.configure(right, right_raw_fsm, &joystick);

        auto check = [&](bool rb, bool rt, float vx, float vy, float yaw, bool boost) {
            feed(joystick, rb, rt);
            damper.update(0.02f, false, {});
            near(damper.command()[0], vx, "forward command");
            near(damper.command()[1], vy, "lateral command");
            near(damper.command()[2], yaw, "yaw command");
            require(damper.boost_active() == boost, "Wrong boost state");
        };
        check(false, false, normal_max, 0.5f, 1.5f, false);
        check(true, false, boost1_max, 0.5f, 1.5f, true);
        check(false, true, boost2_max, 0.0f, 0.0f, true);
        check(true, true, boost1_max, 0.5f, 1.5f, true);
        check(false, true, boost2_max, 0.0f, 0.0f, true);
        check(true, true, boost1_max, 0.5f, 1.5f, true);
        check(true, false, boost1_max, 0.5f, 1.5f, true);
        check(false, false, normal_max, 0.5f, 1.5f, false);
        feed(joystick, false, true, -1.0f);
        damper.update(0.02f, false, {});
        near(damper.command()[0], -1.0f, "Reverse limit in boost2");
        feed(joystick, false, true, 0.0f);
        damper.update(0.02f, false, {});
        near(damper.command()[0], 0.0f, "Boost with centered forward stick");
        damper.update(0.02f, true, {0.2f, 0.3f, 0.4f});
        near(damper.command()[0], 0.2f, "Fixed command");
        require(!damper.boost_active(), "Fixed command should bypass boost");
        damper.reset();
        require(!damper.boost_active(), "Reset should clear boost");
        near(damper.command()[0], 0.0f, "Reset command");

        // Scalar false shorthand also disables damping.
        auto right_scalar_off = YAML::Clone(fsm["Velocity_Right"]);
        right_scalar_off["velocity_command_damping"] = false;
        damper.configure(right, right_scalar_off, &joystick);
        damper.reset();
        feed(joystick, false, true, 1.0f);
        damper.update(0.02f, false, {});
        near(damper.command()[0], boost2_max, "Scalar false disables damping");

        auto legacy_raw_fsm = YAML::Clone(fsm["Velocity_Up"]);
        legacy_raw_fsm["velocity_command_damping"] = false;
        damper.configure(legacy, legacy_raw_fsm, &joystick);
        damper.reset();
        const auto velocity = legacy["commands"]["base_velocity"];
        feed(joystick, true, false);
        damper.update(0.02f, false, {});
        near(damper.command()[0], velocity["ranges"]["lin_vel_x"][1].as<float>(), "Legacy normal range");
        require(!damper.boost_active(), "Legacy boost should not use RB");
        feed(joystick, false, true);
        damper.update(0.02f, false, {});
        near(damper.command()[0], velocity["boost"]["ranges"]["lin_vel_x"][1].as<float>(), "Legacy RT boost");
        require(damper.boost_active(), "Legacy RT boost did not activate");

        // Default thresholded asymmetric slew-rate limiter is enabled automatically without YAML config:
        // max_acceleration=2.0 m/s^2 (target > 1.5 m/s), max_deceleration=2.7 m/s^2 (vx > 1.8 m/s).
        auto verify_default_ramp = [&](const YAML::Node& state_cfg, const std::string& label) {
            damper.configure(right, state_cfg, &joystick);
            damper.reset();

            // Low-speed forward (<= 1.5 m/s) and release (<= 1.8 m/s) stay unfiltered.
            feed(joystick, false, false, 1.0f); // target = 1.0
            damper.update(0.02f, false, {});
            near(damper.command()[0], normal_max, label + " low-speed forward passthrough");
            feed(joystick, false, false, 0.0f); // target = 0.0
            damper.update(0.02f, false, {});
            near(damper.command()[0], 0.0f, label + " low-speed release passthrough");

            // Reverse stays unfiltered when thresholded to forward high-speed ramps.
            feed(joystick, false, false, -0.8f); // target = -0.8
            damper.update(0.02f, false, {});
            near(damper.command()[0], -0.8f, label + " reverse passthrough");

            // Zero-crossing from reverse into high-speed target stops at 0.0 first, then ramps at 2.0 m/s^2 (+0.04 m/s).
            feed(joystick, false, true, 1.0f); // boost2 target > 1.5
            damper.update(0.02f, false, {});
            near(damper.command()[0], 0.0f, label + " zero-crossing stop before high-speed accel");
            damper.update(0.02f, false, {});
            near(damper.command()[0], 0.04f, label + " default accel first step (+0.04 m/s)");
            damper.update(0.02f, false, {});
            near(damper.command()[0], 0.08f, label + " default accel second step (+0.04 m/s)");

            // Ramp all the way up to boost2_max at +0.04 m/s per 20 ms.
            const int remaining_accel_steps = static_cast<int>(std::ceil(boost2_max / 0.04f)) - 2;
            for (int i = 0; i < remaining_accel_steps; ++i) {
                damper.update(0.02f, false, {});
            }
            near(damper.command()[0], boost2_max, label + " default accel reaches boost2 target");

            // Releasing stick from boost2_max ramps down at -2.7 m/s^2 (-0.054 m/s per 20 ms) while vx > 1.8 m/s.
            feed(joystick, false, false, 0.0f); // target = 0.0
            damper.update(0.02f, false, {});
            near(damper.command()[0], boost2_max - 0.054f, label + " default decel first step (-0.054 m/s)");
            int decel_steps = 1;
            const int expected_decel_steps = static_cast<int>(std::ceil((boost2_max - 1.8f) / 0.054f));
            while (damper.command()[0] > 1.8f && decel_steps < 200) {
                const float prev = damper.command()[0];
                damper.update(0.02f, false, {});
                near(damper.command()[0], prev - 0.054f, label + " default decel slope");
                ++decel_steps;
            }
            require(decel_steps == expected_decel_steps, label + " unexpected decel step count to cross 1.8 m/s");
            require(damper.command()[0] <= 1.8f && damper.command()[0] > 1.74f,
                label + " decel should cross just below 1.8 m/s");
            // Once <= 1.8 m/s, hands off to target without further high-speed ramp delay.
            damper.update(0.02f, false, {});
            near(damper.command()[0], 0.0f, label + " handoff to target once vx <= 1.8 m/s");
        };

        verify_default_ramp(fsm["Velocity_Right"], "omitted config");
        verify_default_ramp(YAML::Load("{boost1_button: RB, boost2_button: RT, velocity_command_damping: true}"), "scalar true");
        verify_default_ramp(YAML::Load("{boost1_button: RB, boost2_button: RT, velocity_command_damping: {enabled: true}}"), "enabled without vx");
        if (argc == 2) {
            verify_default_ramp(fsm["Velocity_Down"], "config.yaml Velocity_Down");
            verify_default_ramp(fsm["Velocity_Left"], "config.yaml Velocity_Left");
        }

        // Explicit per-state thresholded override still works.
        auto custom_ramp_fsm = YAML::Load(R"(
boost1_button: RB
boost2_button: RT
velocity_command_damping:
  enabled: true
  vx:
    max_acceleration: 2.6
    acceleration_min_target_speed: 1.5
    max_deceleration: 2.7
    deceleration_min_speed: 1.8
)");
        damper.configure(right, custom_ramp_fsm, &joystick);
        damper.reset();
        feed(joystick, false, true, 1.0f); // boost2 target = 4.0 > 1.5
        damper.update(0.02f, false, {});
        near(damper.command()[0], 0.052f, "Custom accel override (+0.052 m/s)");

        // Global rate limits (thresholds omitted / 0) apply across all speeds.
        auto global_ramp = YAML::Load(R"(
velocity_command_damping:
  enabled: true
  vx:
    max_acceleration: 4.0
    max_deceleration: 3.0
)");
        damper.configure(right, global_ramp, &joystick);
        damper.reset();
        feed(joystick, false, false, 1.0f); // target = 1.0
        damper.update(0.02f, false, {});
        near(damper.command()[0], 0.08f, "Global max_acceleration");
        feed(joystick, false, false, 0.0f);
        damper.update(0.02f, false, {});
        near(damper.command()[0], 0.02f, "Global max_deceleration");

        // Invalid type, threshold, empty vx map, or removed legacy keys must be rejected.
        auto expect_invalid = [&](const char* yaml_str, const char* label) {
            bool threw = false;
            try {
                damper.configure(right, YAML::Load(yaml_str), &joystick);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            require(threw, std::string("Expected invalid_argument for ") + label);
        };
        expect_invalid("velocity_command_damping: [1, 2]", "sequence velocity_command_damping");
        expect_invalid("velocity_command_damping: {enabled: true, vx: 2.0}", "non-map vx");
        expect_invalid("velocity_command_damping: {enabled: true, vx: {}}", "empty vx map");
        expect_invalid("velocity_command_damping: {enabled: true, vx: {max_acceleration: 2.6, acceleration_min_target_speed: -0.1}}", "negative accel threshold");
        expect_invalid("velocity_command_damping: {enabled: true, vx: {max_deceleration: 2.7, deceleration_min_speed: -0.5}}", "negative decel threshold");
        expect_invalid("velocity_command_damping: {enabled: true, vx: {speed_points: [0.0, 2.0], time_constants: [0.0, 0.4], max_acceleration: 2.6}}", "removed legacy speed_points/time_constants");

        std::cout << "PASS: Right RB/RT ranges, priority, release, reverse, fixed/reset, legacy boost, default/custom asymmetric slew-rate limiter\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
