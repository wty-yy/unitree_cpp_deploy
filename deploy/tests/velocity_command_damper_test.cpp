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
        damper.configure(right, fsm["Velocity_Right"], &joystick);

        auto check = [&](bool rb, bool rt, float vx, float vy, float yaw, bool boost) {
            feed(joystick, rb, rt);
            damper.update(0.02f, false, {});
            near(damper.command()[0], vx, "forward command");
            near(damper.command()[1], vy, "lateral command");
            near(damper.command()[2], yaw, "yaw command");
            require(damper.boost_active() == boost, "Wrong boost state");
        };
        check(false, false, 1.0f, 0.5f, 1.5f, false);
        check(true, false, 2.0f, 0.5f, 1.5f, true);
        check(false, true, 4.0f, 0.0f, 0.0f, true);
        check(true, true, 2.0f, 0.5f, 1.5f, true);
        check(false, true, 4.0f, 0.0f, 0.0f, true);
        check(true, true, 2.0f, 0.5f, 1.5f, true);
        check(true, false, 2.0f, 0.5f, 1.5f, true);
        check(false, false, 1.0f, 0.5f, 1.5f, false);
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

        damper.configure(legacy, fsm["Velocity_Up"], &joystick);
        const auto velocity = legacy["commands"]["base_velocity"];
        feed(joystick, true, false);
        damper.update(0.02f, false, {});
        near(damper.command()[0], velocity["ranges"]["lin_vel_x"][1].as<float>(), "Legacy normal range");
        require(!damper.boost_active(), "Legacy boost should not use RB");
        feed(joystick, false, true);
        damper.update(0.02f, false, {});
        near(damper.command()[0], velocity["boost"]["ranges"]["lin_vel_x"][1].as<float>(), "Legacy RT boost");
        require(damper.boost_active(), "Legacy RT boost did not activate");
        std::cout << "PASS: Right RB/RT ranges, priority, release, reverse, fixed/reset and legacy boost\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
