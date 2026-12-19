#include "JointPositionLimit.h"
#include "isaaclab/envs/manager_based_rl_env.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/observations/observations.h"

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
constexpr double kDegToRad = 3.14159265358979323846 / 180.0;

void require(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tol, const std::string& label)
{
    if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
        throw std::runtime_error(
            label + ": expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }
}

struct FakeMotorCmd
{
    float q_val = 0.0f;
    float& q() { return q_val; }
    float q() const { return q_val; }
};

class MockArticulation : public isaaclab::Articulation
{
public:
    MockArticulation()
    {
        joystick.lx.smooth = joystick.ly.smooth = joystick.rx.smooth = joystick.RT.smooth = 1.0f;
        data.joystick = &joystick;
        data.projected_gravity_b = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
        data.root_ang_vel_b = Eigen::Vector3f::Zero();
    }

    void set_attitude_deg(double roll_deg, double pitch_deg)
    {
        const double r = roll_deg * kDegToRad;
        const double p = pitch_deg * kDegToRad;
        // R_wb = R_y(pitch) * R_x(roll) -> g_b = R_wb^T * [0, 0, -1]^T
        // = [sin(pitch), -cos(pitch)*sin(roll), -cos(pitch)*cos(roll)]^T
        gravity_ = Eigen::Vector3f(
            static_cast<float>(std::sin(p)),
            static_cast<float>(-std::cos(p) * std::sin(r)),
            static_cast<float>(-std::cos(p) * std::cos(r)));
        data.projected_gravity_b = gravity_;
    }

    void set_forward_joystick(float ly)
    {
        unitree::common::REMOTE_DATA_RX packet{};
        packet.RF_RX.ly = ly;
        joystick.extract(packet);
    }

    void update() override
    {
        data.projected_gravity_b = gravity_;
        if (data.joint_pos.size() == 12) {
            for (int i = 0; i < 12; ++i) {
                data.joint_pos[i] = 0.0f;
                data.joint_vel[i] = 0.0f;
            }
        }
    }

    unitree::common::UnitreeJoystick joystick;

private:
    Eigen::Vector3f gravity_{0.0f, 0.0f, -1.0f};
};

class MockAlgorithm : public isaaclab::Algorithms
{
public:
    void reset() override { ++reset_count; }

    std::vector<float> act(std::unordered_map<std::string, std::vector<float>> obs) override
    {
        return forward(std::move(obs)).at("actions");
    }

    std::map<std::string, std::vector<float>> forward(
        std::unordered_map<std::string, std::vector<float>> obs) override
    {
        last_obs = std::move(obs);
        ++forward_count;
        last_onnx_inference_ms_ = next_inference_ms;
        return {{"actions", next_action}};
    }

    int reset_count = 0;
    int forward_count = 0;
    double next_inference_ms = 1.2345;
    std::vector<float> next_action = std::vector<float>(12, 0.0f);
    std::unordered_map<std::string, std::vector<float>> last_obs;
};

YAML::Node make_test_policy_cfg()
{
    return YAML::Load(R"(
joint_ids_map: [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
step_dt: 0.02
stiffness: [25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25]
damping: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
default_joint_pos: [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5]
commands:
  base_velocity:
    ranges:
      lin_vel_x: [-1.0, 1.0]
      lin_vel_y: [-1.0, 1.0]
      ang_vel_z: [-3.0, 3.0]
actions:
  JointPositionAction:
    clip:
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
      - [-100.0, 100.0]
    scale: [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]
    offset: [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5]
    joint_ids: null
observations:
  use_gym_history: false
  history:
    last_action:
      params: {}
      clip: [-100, 100]
      scale: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
      history_length: 1
    velocity_commands:
      params: {}
      clip: [-100, 100]
      scale: [1, 1, 1]
      history_length: 1
  height_map:
    policy_height_map:
      params: {}
      history_length: 1
)");
}

std::vector<float> make_valid_height_map(std::size_t cells = 187, float elev = 0.35f)
{
    std::vector<float> img(2 * cells, 0.0f);
    std::fill(img.begin(), img.begin() + static_cast<std::ptrdiff_t>(cells), elev);
    std::fill(img.begin() + static_cast<std::ptrdiff_t>(cells), img.end(), 0.0f);
    return img;
}

bool is_all_missing(const std::vector<float>& img)
{
    if (img.size() < 2 || (img.size() % 2) != 0) return false;
    const std::size_t cells = img.size() / 2;
    for (std::size_t i = 0; i < cells; ++i) {
        if (img[i] != 0.0f) return false;
        if (img[cells + i] != 1.0f) return false;
    }
    return true;
}

bool is_unmasked_valid(const std::vector<float>& img, float elev = 0.35f)
{
    if (img.size() < 2 || (img.size() % 2) != 0) return false;
    const std::size_t cells = img.size() / 2;
    for (std::size_t i = 0; i < cells; ++i) {
        if (std::abs(img[i] - elev) > 1e-6f) return false;
        if (img[cells + i] != 0.0f) return false;
    }
    return true;
}

void test_joint_action_reset_raw_action_preservation_and_reentry()
{
    auto robot = std::make_shared<MockArticulation>();
    auto policy_cfg = make_test_policy_cfg();
    isaaclab::ManagerBasedRLEnv env(policy_cfg, robot, YAML::Node());
    auto* alg = new MockAlgorithm();
    env.alg.reset(alg);
    env.height_map_image = make_valid_height_map();
    env.height_map_ready = true;
    env.reset();

    // Step 1 with extreme raw actions (would produce out-of-range q_des).
    auto& recorder = robot_automation::MotionRecording::instance();
    std::uint64_t rec_cursor = 0;
    while (true) {
        const auto drain = recorder.batch(rec_cursor);
        rec_cursor = drain["cursor"].get<std::uint64_t>();
        if (!drain["more"].get<bool>()) break;
    }
    env.recording_state = "Velocity_Test";
    env.recording_active = true;
    alg->next_action = std::vector<float>{
        10.0f, -12.0f, -8.0f,   // FL: hip=2.6 (clip), thigh=-2.2 (clip), calf=-3.5 (clip)
        -10.0f, 16.0f, 6.0f,    // FR: hip=-2.6 (clip), thigh=4.8 (clip), calf=0.0 (clip)
        0.0f, -8.0f, -2.0f,     // RL: thigh=-1.0 (rear clip), calf=-2.0 (ok)
        0.0f, 12.0f, -2.0f      // RR: thigh=4.0 (rear ok), calf=-2.0 (ok)
    };
    env.step();
    const auto rec_batch = recorder.batch(rec_cursor);
    require(rec_batch["samples"].size() == 1, "Expected 1 MotionRecording command sample from env.step()");
    const auto& rec_sample = rec_batch["samples"][0];
    near(rec_sample["onnx_inference_ms"].get<double>(), 1.235, 1e-6, "MotionRecording onnx_inference_ms");
    require(rec_sample.contains("policy_step_ms") && rec_sample["policy_step_ms"].get<double>() >= 0.0,
            "MotionRecording policy_step_ms must be recorded as non-negative ms");
    require(!rec_sample.contains("height_map_ready"),
            "MotionRecording must omit height_map_ready when height_map is not configured");
    env.recording_active = false;

    // Clip a copy of processed_actions just like State_RLBase does.
    auto published_target = env.action_manager->processed_actions();
    const go2::JointPositionLimitConfig pos_cfg{};
    std::array<float, 12> measured_sdk_q{
        0.0f, 0.8f, -1.5f, 0.0f, 0.8f, -1.5f,
        0.0f, 1.0f, -1.5f, 0.0f, 1.0f, -1.5f
    };
    const auto clip_res = go2::clip_policy_targets(
        published_target, env.robot->data.joint_ids_map, measured_sdk_q, pos_cfg);
    require(clip_res.clipped_count == 7, "Expected 7 clipped joints for extreme raw actions");
    require(clip_res.non_finite_count == 0, "Expected 0 non-finite joints");

    // Verify _raw_actions / ActionManager::action() was NOT mutated by clipping!
    const auto raw_after_clip = env.action_manager->action();
    for (std::size_t i = 0; i < 12; ++i) {
        near(raw_after_clip[i], alg->next_action[i], 1e-6, "raw action unmutated");
    }

    // Run another step and confirm last_action observation still sees the exact unmutated raw action.
    const auto expected_last_action = alg->next_action;
    alg->next_action = std::vector<float>(12, 0.5f);
    env.step();
    const auto& hist_obs = alg->last_obs.at("history");
    for (std::size_t i = 0; i < 12; ++i) {
        near(hist_obs[i], expected_last_action[i], 1e-6, "last_action obs matches unclipped raw action");
    }

    // Verify re-entry readiness guard prevents stale _processed_actions BEFORE env.reset() AND
    // zeroed _processed_actions AFTER env.reset() from being published.
    go2::PolicyTargetBuffer buffer;
    const auto gen1 = buffer.begin_entry();
    require(buffer.publish(gen1, published_target), "Entry 1 publish");

    // Re-enter State_RLBase: begin_entry() runs BEFORE policy_thread calls env.reset().
    const auto gen2 = buffer.begin_entry();
    const auto stale_before_reset = env.action_manager->processed_actions();
    require(std::abs(stale_before_reset[2] - (-1.375f)) < 1e-5f, "ActionManager still holds Entry 1 prior to reset()");

    std::array<FakeMotorCmd, 12> motor_cmd{};
    std::vector<float> scratch;
    std::array<float, 12> lying_pose{
        0.05f, 1.30f, -2.50f, -0.05f, 1.31f, -2.51f,
        0.04f, 1.32f, -2.52f, -0.04f, 1.33f, -2.53f
    };

    const bool used = go2::apply_policy_target_or_hold(
        buffer, scratch, env.robot->data.joint_ids_map, motor_cmd,
        [&] { return lying_pose; });
    require(!used, "Before Entry 2 first step, must hold lying_pose");
    for (std::size_t i = 0; i < 12; ++i) {
        near(motor_cmd[i].q(), lying_pose[i], 1e-6, "Hold lying_pose before env.reset()");
    }

    // Now policy_thread calls env.reset(): verify JointAction::reset() clears BOTH raw AND processed actions.
    env.reset();
    const auto reset_raw = env.action_manager->action();
    const auto reset_proc = env.action_manager->processed_actions();
    for (std::size_t i = 0; i < 12; ++i) {
        near(reset_raw[i], 0.0, 1e-6, "JointAction::reset clears raw_actions");
        near(reset_proc[i], 0.0, 1e-6, "JointAction::reset clears processed_actions");
    }

    // Still before Entry 2 first step completes: readiness guard STILL holds lying_pose (not 0.0!).
    require(!go2::apply_policy_target_or_hold(
        buffer, scratch, env.robot->data.joint_ids_map, motor_cmd,
        [&] { return lying_pose; }),
        "Still holds lying_pose between env.reset() and first env.step()");
    for (std::size_t i = 0; i < 12; ++i) {
        near(motor_cmd[i].q(), lying_pose[i], 1e-6, "Hold lying_pose after env.reset()");
    }

    // Entry 2 first fresh step completes -> clip & publish -> motor_cmd receives fresh target.
    alg->next_action = std::vector<float>(12, 0.0f);
    env.step();
    auto entry2_target = env.action_manager->processed_actions();
    (void)go2::clip_policy_targets(entry2_target, env.robot->data.joint_ids_map, lying_pose, pos_cfg);
    require(buffer.publish(gen2, entry2_target), "Entry 2 fresh publish");
    require(go2::apply_policy_target_or_hold(
        buffer, scratch, env.robot->data.joint_ids_map, motor_cmd,
        [&] { return lying_pose; }),
        "Entry 2 consumes fresh target");
    for (std::size_t p = 0; p < 12; ++p) {
        near(motor_cmd[static_cast<std::size_t>(env.robot->data.joint_ids_map[p])].q(),
             entry2_target[p], 1e-6, "Entry 2 fresh q_des");
    }
}

void test_height_map_tilt_mask_disabled_by_default(const std::string& go2_config_path)
{
    auto robot = std::make_shared<MockArticulation>();
    isaaclab::ManagerBasedRLEnv env(make_test_policy_cfg(), robot, YAML::Node());
    auto* alg = new MockAlgorithm();
    env.alg.reset(alg);

    require(!env.height_map_tilt_mask().enabled(), "height_map_tilt_mask must default to disabled");
    env.height_map_image = make_valid_height_map();
    env.height_map_ready = true;
    env.reset();

    robot->set_attitude_deg(90.0, 0.0);
    env.height_map_image = make_valid_height_map();
    env.step();
    require(!env.height_map_tilt_masked(), "Disabled tilt mask must stay inactive at 90 deg roll");
    require(is_unmasked_valid(alg->last_obs.at("height_map")), "Disabled tilt mask must not alter height_map");

    if (!go2_config_path.empty()) {
        const auto cfg = YAML::LoadFile(go2_config_path);
        const auto left_cfg = cfg["FSM"]["Velocity_Left"];
        isaaclab::HeightMapTiltMask left_mask;
        left_mask.configure(left_cfg);
        require(!left_mask.enabled(), "Go2 config Velocity_Left.height_map_tilt_mask.enabled must be false");
        near(left_mask.config().roll_deg, 55.0, 1e-9, "config roll_deg");
        near(left_mask.config().tilt_deg, 65.0, 1e-9, "config tilt_deg");
        near(left_mask.config().recover_tilt_deg, 25.0, 1e-9, "config recover_tilt_deg");
        near(left_mask.config().recover_hold_s, 0.5, 1e-9, "config recover_hold_s");
    }
}

void test_height_map_tilt_mask_trigger_hysteresis_and_invariants()
{
    auto robot = std::make_shared<MockArticulation>();
    const auto fsm_cfg = YAML::Load(R"(
height_map_tilt_mask:
  enabled: true
  roll_deg: 55.0
  tilt_deg: 65.0
  recover_tilt_deg: 25.0
  recover_hold_s: 0.5
)");
    isaaclab::ManagerBasedRLEnv env(make_test_policy_cfg(), robot, fsm_cfg);
    auto* alg = new MockAlgorithm();
    env.alg.reset(alg);

    robot->set_attitude_deg(0.0, 0.0);
    robot->set_forward_joystick(1.0f);
    env.height_map_image = make_valid_height_map();
    env.height_map_ready = true;
    env.reset();
    const int resets_after_init = alg->reset_count;

    auto step_with_fresh_map = [&](double roll_deg, double pitch_deg) {
        robot->set_attitude_deg(roll_deg, pitch_deg);
        robot->set_forward_joystick(1.0f);
        env.height_map_image = make_valid_height_map();
        env.step();
        // CRITICAL invariants: NEVER flip height_map_ready, NEVER call alg->reset(), NEVER zero velocity_command.
        require(env.height_map_ready == true, "height_map_tilt_mask must NEVER flip height_map_ready");
        require(alg->reset_count == resets_after_init, "height_map_tilt_mask must NEVER call alg->reset()");
        near(env.velocity_command()[0], 1.0, 1e-5, "height_map_tilt_mask must NEVER zero velocity command");
    };

    // 1. Upright: unmasked.
    step_with_fresh_map(5.0, 5.0);
    require(!env.height_map_tilt_masked(), "Upright must be unmasked");
    require(is_unmasked_valid(alg->last_obs.at("height_map")), "Upright height_map unmasked");

    // 2. Pure pitch 60 deg (climb/stairs): |roll|=0 <= 55, tilt=60 <= 65 -> MUST remain unmasked.
    step_with_fresh_map(0.0, 60.0);
    require(!env.height_map_tilt_masked(), "Pure pitch 60 deg must NOT trigger tilt mask");
    require(is_unmasked_valid(alg->last_obs.at("height_map")), "Pure pitch 60 deg height_map unmasked");

    // 3. Roll 58 deg: |roll|=58 > 55 (even though tilt=58 <= 65) -> TRIGGERS mask.
    step_with_fresh_map(58.0, 0.0);
    require(env.height_map_tilt_masked(), "Roll 58 deg must activate tilt mask");
    require(is_all_missing(alg->last_obs.at("height_map")), "Masked height_map must be ch0=0.0, ch1=1.0");

    // 4. Hysteresis band: tilt=30 deg (>= 25 deg) stays masked indefinitely.
    for (int i = 0; i < 40; ++i) {
        step_with_fresh_map(30.0, 0.0);
        require(env.height_map_tilt_masked(), "Must stay masked at tilt=30 deg >= recover_tilt_deg");
        require(is_all_missing(alg->last_obs.at("height_map")), "Still all-missing at tilt=30 deg");
    }

    // 5. Below recover_tilt_deg (20 deg) for 20 steps (0.40 s < 0.50 s) -> STILL masked.
    for (int i = 0; i < 20; ++i) {
        step_with_fresh_map(20.0, 0.0);
        require(env.height_map_tilt_masked(), "Must stay masked before 0.5s hold completes");
    }

    // 6. Brief tilt spike to 28 deg resets hold timer!
    step_with_fresh_map(28.0, 0.0);
    require(env.height_map_tilt_masked(), "Spike to 28 deg keeps mask active");
    near(env.height_map_tilt_mask().recover_elapsed_s(), 0.0, 1e-9, "Spike resets recover timer");

    // 7. Hold tilt=15 deg (< 25 deg) for 24 steps (0.48 s) -> STILL masked; step 25 (0.50 s) -> RECOVERS.
    for (int i = 0; i < 24; ++i) {
        step_with_fresh_map(15.0, 0.0);
        require(env.height_map_tilt_masked(), "Must stay masked at 0.48s");
        require(is_all_missing(alg->last_obs.at("height_map")), "All-missing at 0.48s");
    }
    step_with_fresh_map(15.0, 0.0);
    require(!env.height_map_tilt_masked(), "Must recover at 0.50s (25 steps @ 0.02s)");
    require(is_unmasked_valid(alg->last_obs.at("height_map")), "Recovered frame passes unmasked height_map");

    // 8. Pure pitch 70 deg: |roll|=0, tilt=70 > 65 -> TRIGGERS mask.
    step_with_fresh_map(0.0, 70.0);
    require(env.height_map_tilt_masked(), "Pure pitch 70 deg must activate tilt mask");
    require(is_all_missing(alg->last_obs.at("height_map")), "Pitch-triggered frame is all-missing");

    // Recover from pitch trigger.
    for (int i = 0; i < 24; ++i) {
        step_with_fresh_map(0.0, 10.0);
        require(env.height_map_tilt_masked(), "Still masked during pitch recovery hold");
    }
    step_with_fresh_map(0.0, 10.0);
    require(!env.height_map_tilt_masked(), "Recovered from pitch trigger after 0.5s");
    require(is_unmasked_valid(alg->last_obs.at("height_map")), "Unmasked after pitch recovery");

    // 9. Entering while already lying on side (roll = -90 deg): reset() immediately masks initial image.
    robot->set_attitude_deg(-90.0, 0.0);
    env.height_map_image = make_valid_height_map();
    env.reset();
    require(env.height_map_tilt_masked(), "reset() must activate tilt mask when starting on side");
    require(is_all_missing(env.height_map_image), "reset() must mask initial height_map_image");

    // 10. Invalid YAML configurations must throw std::invalid_argument.
    for (const char* bad_yaml : {
             "height_map_tilt_mask: {enabled: true, roll_deg: 0.0}",
             "height_map_tilt_mask: {enabled: true, tilt_deg: 200.0}",
             "height_map_tilt_mask: {enabled: true, roll_deg: 55.0, recover_tilt_deg: 60.0}",
             "height_map_tilt_mask: {enabled: true, recover_hold_s: -0.1}",
         }) {
        bool threw = false;
        try {
            isaaclab::HeightMapTiltMask m;
            m.configure(YAML::Load(bad_yaml));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, std::string("Invalid height_map_tilt_mask config must throw: ") + bad_yaml);
    }
}
} // namespace

int main(int argc, char** argv)
{
    try {
        std::string go2_config_path;
        if (argc == 3 && std::string(argv[1]) == "--go2-config") {
            go2_config_path = argv[2];
        } else if (argc != 1) {
            throw std::runtime_error("Usage: rl_safety_env_test [--go2-config <path>]");
        }

        test_joint_action_reset_raw_action_preservation_and_reentry();
        test_height_map_tilt_mask_disabled_by_default(go2_config_path);
        test_height_map_tilt_mask_trigger_hysteresis_and_invariants();

        std::cout << "PASS: JointAction reset, unmutated last_action, re-entry safety, and "
                     "height_map_tilt_mask trigger/hysteresis/invariants\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
