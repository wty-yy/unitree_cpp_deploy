#include "JointPositionLimit.h"
#include "JointTorqueLimit.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
struct FakeMotorCmd
{
    float q_val = 0.0f;
    float& q() { return q_val; }
    float q() const { return q_val; }
};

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

template <typename Fn>
void require_throws_invalid_arg(Fn&& fn, const std::string& label)
{
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, label + ": expected std::invalid_argument");
}

void test_urdf_defaults_and_margin()
{
    const go2::JointPositionLimitConfig cfg{};
    require(cfg.enabled, "Default joint_position_limits must be enabled");
    near(cfg.margin, 0.05, 1e-12, "default margin");
    near(cfg.warn_interval_s, 1.0, 1e-12, "default warn_interval_s");

    // Verify exact go2.xml URDF bounds in SDK order: FR(0..2), FL(3..5), RR(6..8), RL(9..11).
    for (std::size_t hip : {std::size_t{0}, std::size_t{3}, std::size_t{6}, std::size_t{9}}) {
        near(cfg.raw_limits[hip].lower, -1.0472, 1e-12, "hip raw lower");
        near(cfg.raw_limits[hip].upper, 1.0472, 1e-12, "hip raw upper");
        near(cfg.limits[hip].lower, -0.9972, 1e-12, "hip eff lower");
        near(cfg.limits[hip].upper, 0.9972, 1e-12, "hip eff upper");
    }
    for (std::size_t ft : {std::size_t{1}, std::size_t{4}}) {
        near(cfg.raw_limits[ft].lower, -1.5708, 1e-12, "front thigh raw lower");
        near(cfg.raw_limits[ft].upper, 3.4907, 1e-12, "front thigh raw upper");
        near(cfg.limits[ft].lower, -1.5208, 1e-12, "front thigh eff lower");
        near(cfg.limits[ft].upper, 3.4407, 1e-12, "front thigh eff upper");
    }
    for (std::size_t rt : {std::size_t{7}, std::size_t{10}}) {
        near(cfg.raw_limits[rt].lower, -0.5236, 1e-12, "rear thigh raw lower");
        near(cfg.raw_limits[rt].upper, 4.5379, 1e-12, "rear thigh raw upper");
        near(cfg.limits[rt].lower, -0.4736, 1e-12, "rear thigh eff lower");
        near(cfg.limits[rt].upper, 4.4879, 1e-12, "rear thigh eff upper");
    }
    for (std::size_t calf : {std::size_t{2}, std::size_t{5}, std::size_t{8}, std::size_t{11}}) {
        near(cfg.raw_limits[calf].lower, -2.7227, 1e-12, "calf raw lower");
        near(cfg.raw_limits[calf].upper, -0.83776, 1e-12, "calf raw upper");
        near(cfg.limits[calf].lower, -2.6727, 1e-12, "calf eff lower");
        near(cfg.limits[calf].upper, -0.88776, 1e-12, "calf eff upper");
    }

    // Verify FixStand/FixSquat (-2.65) and folded (-2.45) poses pass through unclipped.
    std::array<float, go2::joint_count> fallback{};
    fallback.fill(-1.5f);
    std::array<float, go2::joint_count> fixstand_prep{
        0.0f, 1.36f, -2.65f,
        0.0f, 1.36f, -2.65f,
        0.0f, 1.36f, -2.65f,
        0.0f, 1.36f, -2.65f
    };
    const auto prep_res = go2::clip_sdk_targets(fixstand_prep, fallback, cfg);
    require(!prep_res.any_modified(), "FixStand/FixSquat -2.65 calf must not be clipped with margin=0.05");

    std::array<float, go2::joint_count> folded_pose{
        0.0f, 1.25f, -2.45f,
        0.0f, 1.25f, -2.45f,
        0.0f, 1.25f, -2.45f,
        0.0f, 1.25f, -2.45f
    };
    const auto folded_res = go2::clip_sdk_targets(folded_pose, fallback, cfg);
    require(!folded_res.any_modified(), "Folded -2.45 calf must not be clipped with margin=0.05");
}

void test_front_vs_rear_thigh_and_policy_mapping()
{
    const go2::JointPositionLimitConfig cfg{};
    const std::vector<float> standard_policy_map{3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};

    const auto policy_limits = go2::policy_order_position_limits(cfg, standard_policy_map);
    require(policy_limits.size() == 12, "policy_order_position_limits size");
    // Policy idx 1 = FL_thigh (SDK 4, front), idx 4 = FR_thigh (SDK 1, front).
    near(policy_limits[1].lower, -1.5208, 1e-12, "FL_thigh lower");
    near(policy_limits[1].upper, 3.4407, 1e-12, "FL_thigh upper");
    near(policy_limits[4].lower, -1.5208, 1e-12, "FR_thigh lower");
    near(policy_limits[4].upper, 3.4407, 1e-12, "FR_thigh upper");
    // Policy idx 7 = RL_thigh (SDK 10, rear), idx 10 = RR_thigh (SDK 7, rear).
    near(policy_limits[7].lower, -0.4736, 1e-12, "RL_thigh lower");
    near(policy_limits[7].upper, 4.4879, 1e-12, "RL_thigh upper");
    near(policy_limits[10].lower, -0.4736, 1e-12, "RR_thigh lower");
    near(policy_limits[10].upper, 4.4879, 1e-12, "RR_thigh upper");

    // Test distinguishing values:
    // -1.0 is valid for front thigh (FL/FR) but violates rear thigh (RL/RR >= -0.4736).
    // +4.0 is valid for rear thigh (RL/RR) but violates front thigh (FL/FR <= 3.4407).
    std::array<float, go2::joint_count> fallback{
        0.0f, 0.8f, -1.5f,
        0.0f, 0.8f, -1.5f,
        0.0f, 1.0f, -1.5f,
        0.0f, 1.0f, -1.5f
    };
    std::vector<float> targets{
        0.0f, -1.0f, -1.5f,   // FL: thigh=-1.0 OK
        0.0f,  4.0f, -1.5f,   // FR: thigh=+4.0 clips to 3.4407
        0.0f, -1.0f, -1.5f,   // RL: thigh=-1.0 clips to -0.4736
        0.0f,  4.0f, -1.5f    // RR: thigh=+4.0 OK
    };
    const auto res = go2::clip_policy_targets(targets, standard_policy_map, fallback, cfg);
    require(res.clipped_count == 2, "Expected exactly 2 clipped thighs (FR upper + RL lower)");
    require(res.non_finite_count == 0, "Expected 0 non-finite joints");
    near(targets[1], -1.0, 1e-6, "FL_thigh -1.0 unclipped");
    require(targets[4] <= cfg.limits[1].upper && targets[4] >= cfg.limits[1].upper - 1e-5, "FR_thigh clipped to front upper");
    require(targets[7] >= cfg.limits[10].lower && targets[7] <= cfg.limits[10].lower + 1e-5, "RL_thigh clipped to rear lower");
    near(targets[10], 4.0, 1e-6, "RR_thigh +4.0 unclipped");

    // Re-clipping already-clipped float targets must be strictly idempotent.
    const auto second_res = go2::clip_policy_targets(targets, standard_policy_map, fallback, cfg);
    require(!second_res.any_modified(), "Re-clipping already clipped float targets must be a no-op");

    // Custom non-standard joint_ids_map (e.g. hip-first ordering).
    const std::vector<int> hip_first_map{3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8};
    std::vector<float> hip_first_targets{
        1.5f, -1.5f, 0.0f, 0.0f,     // hips: FL +1.5 clipped, FR -1.5 clipped
        4.0f, -1.0f, -1.0f, 4.0f,    // thighs: FL +4.0 clipped, FR -1.0 OK, RL -1.0 clipped, RR +4.0 OK
        -2.70f, -0.85f, -2.65f, -1.5f // calves: FL -2.70 clipped, FR -0.85 clipped, RL -2.65 OK, RR -1.5 OK
    };
    const auto hf_res = go2::clip_policy_targets(hip_first_targets, hip_first_map, fallback, cfg);
    require(hf_res.clipped_count == 6, "Expected 6 clipped joints in hip-first permutation");
    require(hip_first_targets[0] <= cfg.limits[3].upper, "FL_hip upper bound");
    require(hip_first_targets[1] >= cfg.limits[0].lower, "FR_hip lower bound");
    require(hip_first_targets[4] <= cfg.limits[4].upper, "FL_thigh front upper bound");
    near(hip_first_targets[5], -1.0, 1e-6, "FR_thigh front lower ok");
    require(hip_first_targets[6] >= cfg.limits[10].lower, "RL_thigh rear lower bound");
    near(hip_first_targets[7], 4.0, 1e-6, "RR_thigh rear upper ok");
    require(hip_first_targets[8] >= cfg.limits[5].lower, "FL_calf lower bound");
    require(hip_first_targets[9] <= cfg.limits[2].upper, "FR_calf upper bound");
    near(hip_first_targets[10], -2.65, 1e-6, "RL_calf -2.65 ok");

    // Invalid joint_ids_map index must throw out_of_range.
    bool threw_oor = false;
    try {
        (void)go2::policy_order_position_limits(cfg, std::vector<float>{0, 12});
    } catch (const std::out_of_range&) {
        threw_oor = true;
    }
    require(threw_oor, "Out-of-range joint_ids_map index should throw std::out_of_range");
}

void test_non_finite_handling()
{
    const go2::JointPositionLimitConfig enabled_cfg{};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    bool clipped = false;
    bool non_finite = false;

    // NaN with finite in-range fallback -> uses fallback.
    float out = go2::clip_sdk_joint_position(2, nan, -1.8f, enabled_cfg, &clipped, &non_finite);
    require(non_finite && !clipped, "NaN sets non_finite flag");
    near(out, -1.8, 1e-6, "NaN finite fallback");

    // +inf with finite out-of-range fallback -> uses clamped fallback inside effective limits.
    out = go2::clip_sdk_joint_position(2, inf, -3.5f, enabled_cfg, &clipped, &non_finite);
    require(non_finite, "+inf sets non_finite");
    require(std::isfinite(out) && out >= enabled_cfg.limits[2].lower && out <= enabled_cfg.limits[2].upper,
            "+inf clamped fallback must lie within effective limits");

    // -inf with non-finite fallback -> uses finite midpoint of limits.
    out = go2::clip_sdk_joint_position(7, -inf, nan, enabled_cfg, &clipped, &non_finite);
    require(non_finite, "-inf sets non_finite");
    const double expected_mid = 0.5 * (enabled_cfg.limits[7].lower + enabled_cfg.limits[7].upper);
    near(out, expected_mid, 1e-5, "non-finite fallback midpoint");

    // Disabled config: finite out-of-range passes untouched, non-finite STILL falls back safely.
    go2::JointPositionLimitConfig disabled_cfg{};
    disabled_cfg.enabled = false;
    out = go2::clip_sdk_joint_position(2, -5.0f, -1.5f, disabled_cfg, &clipped, &non_finite);
    require(!clipped && !non_finite, "disabled passes finite value");
    near(out, -5.0, 1e-6, "disabled finite passthrough");

    out = go2::clip_sdk_joint_position(2, nan, -1.5f, disabled_cfg, &clipped, &non_finite);
    require(non_finite && std::isfinite(out), "disabled still protects against NaN");
    near(out, -1.5, 1e-6, "disabled NaN fallback");
}

void test_yaml_loading_and_overrides(const std::string& go2_config_path)
{
    const auto global_yaml = YAML::Load(R"(
joint_position_limits:
  enabled: true
  margin: 0.04
  warn_interval_s: 0.5
  front_thigh: [-1.5, 3.4]
  joints:
    RR_calf: [-2.6, -0.9]
)");
    const auto state_yaml = YAML::Load(R"(
joint_position_limits:
  margin: 0.02
  joints:
    FL_hip: [-0.8, 0.8]
)");
    const auto merged = go2::load_joint_position_limits(global_yaml, state_yaml);
    require(merged.enabled, "Inherited enabled=true");
    near(merged.margin, 0.02, 1e-12, "Per-state margin overrides global");
    near(merged.warn_interval_s, 0.5, 1e-12, "Inherited warn_interval_s");
    // Global front_thigh override combined with per-state margin=0.02.
    near(merged.limits[1].lower, -1.48, 1e-12, "FR_thigh merged lower");
    near(merged.limits[1].upper, 3.38, 1e-12, "FR_thigh merged upper");
    near(merged.limits[4].lower, -1.48, 1e-12, "FL_thigh merged lower");
    // Global RR_calf override (SDK 8) combined with per-state margin=0.02.
    near(merged.limits[8].lower, -2.58, 1e-12, "RR_calf merged lower");
    near(merged.limits[8].upper, -0.92, 1e-12, "RR_calf merged upper");
    // Per-state FL_hip override (SDK 3).
    near(merged.limits[3].lower, -0.78, 1e-12, "FL_hip per-state lower");
    near(merged.limits[3].upper, 0.78, 1e-12, "FL_hip per-state upper");
    // Unoverridden RL_thigh (SDK 10) keeps URDF bounds + per-state margin=0.02.
    near(merged.limits[10].lower, -0.5036, 1e-12, "RL_thigh default raw + per-state margin");
    near(merged.limits[10].upper, 4.5179, 1e-12, "RL_thigh default raw + per-state margin");

    // Per-state disable override.
    const auto disabled_state = YAML::Load("joint_position_limits: {enabled: false}");
    const auto disabled = go2::load_joint_position_limits(global_yaml, disabled_state);
    require(!disabled.enabled, "Per-state enabled: false overrides global");

    // Validation errors.
    require_throws_invalid_arg(
        [] { go2::load_joint_position_limits(YAML::Load("joint_position_limits: {margin: -0.01}")); },
        "negative margin");
    require_throws_invalid_arg(
        [] { go2::load_joint_position_limits(YAML::Load("joint_position_limits: {margin: 1.0}")); },
        "margin exceeding half calf span");
    require_throws_invalid_arg(
        [] { go2::load_joint_position_limits(YAML::Load("joint_position_limits: {hip: [1.0, -1.0]}")); },
        "inverted group range");
    require_throws_invalid_arg(
        [] { go2::load_joint_position_limits(YAML::Load("joint_position_limits: {joints: {NO_SUCH: [0.0, 1.0]}}")); },
        "unknown joint name");

    // Reject unsupported direct_torque: true in top-level or per-state configs.
    require_throws_invalid_arg(
        [] { go2::load_joint_torque_limits(YAML::Load("direct_torque: true")); },
        "top-level direct_torque: true");
    require_throws_invalid_arg(
        [] { go2::load_joint_torque_limits(YAML::Load("FSM:\n  Velocity_Left:\n    direct_torque: true\n")); },
        "per-state direct_torque: true");
    require_throws_invalid_arg(
        [] { go2::reject_direct_torque_config(YAML::Load("direct_torque: true")); },
        "direct_torque state node true");
    // Absent or false direct_torque is accepted cleanly.
    go2::reject_direct_torque_config(YAML::Load("{}"));
    go2::reject_direct_torque_config(YAML::Load("direct_torque: false"));

    if (!go2_config_path.empty()) {
        const auto cfg = YAML::LoadFile(go2_config_path);
        require(!cfg["direct_torque"], "Go2 config must not declare direct_torque");
        const auto torque_limits = go2::load_joint_torque_limits(cfg);
        near(torque_limits[0], 23.7, 1e-9, "Go2 hip torque limit");
        near(torque_limits[1], 23.7, 1e-9, "Go2 thigh torque limit");
        near(torque_limits[2], 45.43, 1e-9, "Go2 calf torque limit");

        const auto pos_limits = go2::load_joint_position_limits(cfg, cfg["FSM"]["Velocity_Left"]);
        require(pos_limits.enabled, "Go2 Velocity_Left joint_position_limits enabled");
        near(pos_limits.margin, 0.05, 1e-12, "Go2 Velocity_Left joint_position_limits margin");
    }
}

void test_rate_limiter()
{
    go2::ClipWarningRateLimiter limiter;
    using Clock = go2::ClipWarningRateLimiter::Clock;
    const auto t0 = Clock::now();
    std::size_t suppressed = 99;

    require(limiter.should_warn(t0, 1.0, &suppressed), "First warning must fire");
    require(suppressed == 0, "First warning suppressed count must be 0");

    require(!limiter.should_warn(t0 + std::chrono::milliseconds(200), 1.0, &suppressed), "Throttled at 200ms");
    require(!limiter.should_warn(t0 + std::chrono::milliseconds(900), 1.0, &suppressed), "Throttled at 900ms");

    require(limiter.should_warn(t0 + std::chrono::milliseconds(1000), 1.0, &suppressed), "Fires at 1000ms");
    require(suppressed == 2, "Suppressed count must equal 2");

    limiter.reset();
    require(limiter.should_warn(t0 + std::chrono::milliseconds(1050), 1.0, &suppressed), "Reset allows immediate warn");
    require(suppressed == 0, "Reset clears suppressed count");
}

void test_readiness_guard_reentry_and_concurrency()
{
    go2::PolicyTargetBuffer buffer;
    const std::vector<float> policy_map{3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};

    std::array<FakeMotorCmd, 12> motor_cmd{};
    std::vector<float> scratch;

    std::array<float, 12> measured_a{
        0.10f, 1.10f, -2.10f, 0.11f, 1.11f, -2.11f,
        0.12f, 1.12f, -2.12f, 0.13f, 1.13f, -2.13f
    };
    std::array<float, 12> measured_b{
        -0.05f, 1.25f, -2.40f, 0.05f, 1.26f, -2.41f,
        -0.06f, 1.27f, -2.42f, 0.06f, 1.28f, -2.43f
    };

    // Entry 1: before first inference completes, motor_cmd tracks measured_a.
    const auto gen1 = buffer.begin_entry();
    bool used_policy = go2::apply_policy_target_or_hold(
        buffer, scratch, policy_map, motor_cmd,
        [&] { return measured_a; });
    require(!used_policy, "Entry 1 must hold measured q before first inference");
    for (std::size_t i = 0; i < 12; ++i) near(motor_cmd[i].q(), measured_a[i], 1e-6, "hold measured_a");

    // Publish Entry 1 fresh target.
    const std::vector<float> target1{
        0.2f, 0.7f, -1.4f, -0.2f, 0.7f, -1.4f,
        0.2f, 0.9f, -1.4f, -0.2f, 0.9f, -1.4f
    };
    require(buffer.publish(gen1, target1), "Publish gen1 succeeds");
    used_policy = go2::apply_policy_target_or_hold(
        buffer, scratch, policy_map, motor_cmd,
        [&] { return measured_a; });
    require(used_policy, "Entry 1 consumes fresh target");
    for (std::size_t p = 0; p < 12; ++p) {
        near(motor_cmd[static_cast<std::size_t>(policy_map[p])].q(), target1[p], 1e-6, "Entry 1 mapped target");
    }

    // Re-entry (Entry 2): simulates exit() -> enter() where stale Entry 1 target must NEVER leak.
    buffer.reset();
    const auto gen2 = buffer.begin_entry();
    require(!buffer.publish(gen1, target1), "Stale generation publish must be rejected");
    used_policy = go2::apply_policy_target_or_hold(
        buffer, scratch, policy_map, motor_cmd,
        [&] { return measured_b; });
    require(!used_policy, "Re-entry must hold measured_b before Entry 2 fresh inference");
    for (std::size_t i = 0; i < 12; ++i) near(motor_cmd[i].q(), measured_b[i], 1e-6, "re-entry hold measured_b");

    // Publish Entry 2 fresh target.
    const std::vector<float> target2{
        0.0f, 0.85f, -1.6f, 0.0f, 0.85f, -1.6f,
        0.0f, 1.05f, -1.6f, 0.0f, 1.05f, -1.6f
    };
    require(buffer.publish(gen2, target2), "Publish gen2 succeeds");
    used_policy = go2::apply_policy_target_or_hold(
        buffer, scratch, policy_map, motor_cmd,
        [&] { return measured_b; });
    require(used_policy, "Entry 2 consumes fresh target2");
    for (std::size_t p = 0; p < 12; ++p) {
        near(motor_cmd[static_cast<std::size_t>(policy_map[p])].q(), target2[p], 1e-6, "Entry 2 mapped target");
    }

    // Multithreaded producer/consumer check across 20 rapid re-entries.
    for (int cycle = 0; cycle < 20; ++cycle) {
        const auto gen = buffer.begin_entry();
        const float expected_marker = static_cast<float>(cycle + 1) * 0.05f;
        std::atomic<bool> published{false};
        std::thread producer([&] {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            std::vector<float> fresh(12, expected_marker);
            require(buffer.publish(gen, std::move(fresh)), "Concurrent publish");
            published.store(true);
        });
        std::vector<float> out;
        bool saw_ready = false;
        for (int spin = 0; spin < 5000 && !saw_ready; ++spin) {
            if (buffer.try_consume(out)) {
                require(out.size() == 12, "Concurrent target size");
                for (float v : out) {
                    near(v, expected_marker, 1e-6, "No stale target from previous cycle");
                }
                saw_ready = true;
            } else {
                std::this_thread::yield();
            }
        }
        producer.join();
        require(published.load(), "Producer finished");
        require(buffer.try_consume(out) && std::abs(out[0] - expected_marker) < 1e-6f, "Final target matches cycle");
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
            throw std::runtime_error("Usage: joint_position_limit_test [--go2-config <path>]");
        }

        test_urdf_defaults_and_margin();
        test_front_vs_rear_thigh_and_policy_mapping();
        test_non_finite_handling();
        test_yaml_loading_and_overrides(go2_config_path);
        test_rate_limiter();
        test_readiness_guard_reentry_and_concurrency();

        std::cout << "PASS: 12-joint URDF position limits, SDK/policy mapping, non-finite fallback, "
                     "YAML overrides, rate limiter, and re-entry readiness guard\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
