#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

namespace go2
{
inline constexpr std::size_t joint_count = 12;

struct JointPositionRange
{
    double lower = 0.0;
    double upper = 0.0;
};

// Go2 SDK motor order: FR (0..2), FL (3..5), RR (6..8), RL (9..11).
inline constexpr std::array<const char*, joint_count> sdk_joint_names{
    "FR_hip", "FR_thigh", "FR_calf",
    "FL_hip", "FL_thigh", "FL_calf",
    "RR_hip", "RR_thigh", "RR_calf",
    "RL_hip", "RL_thigh", "RL_calf"
};

// Exact URDF / MuJoCo joint position limits (rad) from deploy/robots/go2/go2.xml.
// Front thighs (FR/FL) and rear thighs (RR/RL) have distinct ranges.
inline constexpr JointPositionRange default_hip_position_limit{-1.0472, 1.0472};
inline constexpr JointPositionRange default_front_thigh_position_limit{-1.5708, 3.4907};
inline constexpr JointPositionRange default_rear_thigh_position_limit{-0.5236, 4.5379};
inline constexpr JointPositionRange default_calf_position_limit{-2.7227, -0.83776};

inline constexpr double default_joint_position_margin = 0.05;
inline constexpr double default_joint_position_warn_interval_s = 1.0;

// Canonical 12-joint URDF limits in SDK motor order (FR, FL, RR, RL).
inline constexpr std::array<JointPositionRange, joint_count> default_joint_position_limits_sdk{{
    default_hip_position_limit,          // 0: FR_hip
    default_front_thigh_position_limit,  // 1: FR_thigh
    default_calf_position_limit,         // 2: FR_calf
    default_hip_position_limit,          // 3: FL_hip
    default_front_thigh_position_limit,  // 4: FL_thigh
    default_calf_position_limit,         // 5: FL_calf
    default_hip_position_limit,          // 6: RR_hip
    default_rear_thigh_position_limit,   // 7: RR_thigh
    default_calf_position_limit,         // 8: RR_calf
    default_hip_position_limit,          // 9: RL_hip
    default_rear_thigh_position_limit,   // 10: RL_thigh
    default_calf_position_limit          // 11: RL_calf
}};

inline std::array<JointPositionRange, joint_count> compute_effective_position_limits(
    const std::array<JointPositionRange, joint_count>& raw_limits,
    double margin)
{
    if (!std::isfinite(margin) || margin < 0.0) {
        throw std::invalid_argument("joint_position_limits.margin must be finite and non-negative (rad)");
    }
    std::array<JointPositionRange, joint_count> effective{};
    for (std::size_t i = 0; i < joint_count; ++i) {
        const auto& raw = raw_limits[i];
        if (!std::isfinite(raw.lower) || !std::isfinite(raw.upper) || raw.lower >= raw.upper) {
            throw std::invalid_argument(
                std::string("joint_position_limits invalid raw range for ") + sdk_joint_names[i]);
        }
        const double lower = raw.lower + margin;
        const double upper = raw.upper - margin;
        if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper) {
            throw std::invalid_argument(
                std::string("joint_position_limits margin leaves empty range for ") + sdk_joint_names[i]);
        }
        effective[i] = {lower, upper};
    }
    return effective;
}

struct JointPositionLimitConfig
{
    bool enabled = true;
    double margin = default_joint_position_margin;
    double warn_interval_s = default_joint_position_warn_interval_s;
    std::array<JointPositionRange, joint_count> raw_limits = default_joint_position_limits_sdk;
    std::array<JointPositionRange, joint_count> limits = compute_effective_position_limits(
        default_joint_position_limits_sdk, default_joint_position_margin);

    void recompute_effective_limits()
    {
        if (!std::isfinite(warn_interval_s) || warn_interval_s < 0.0) {
            throw std::invalid_argument(
                "joint_position_limits.warn_interval_s must be finite and non-negative");
        }
        limits = compute_effective_position_limits(raw_limits, margin);
    }
};

namespace detail
{
inline JointPositionRange parse_position_range_node(const YAML::Node& node, const std::string& label)
{
    if (!node || !node.IsSequence() || node.size() != 2) {
        throw std::invalid_argument("joint_position_limits." + label + " must be a [lower, upper] pair");
    }
    const double lower = node[0].as<double>();
    const double upper = node[1].as<double>();
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper) {
        throw std::invalid_argument("joint_position_limits." + label + " must be finite with lower < upper");
    }
    return {lower, upper};
}

inline int find_sdk_joint_index_by_name(const std::string& name)
{
    for (std::size_t i = 0; i < joint_count; ++i) {
        if (name == sdk_joint_names[i]) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

inline std::pair<float, float> float_inward_bounds(const JointPositionRange& range)
{
    float lo = static_cast<float>(range.lower);
    if (static_cast<double>(lo) < range.lower) {
        lo = std::nextafter(lo, std::numeric_limits<float>::infinity());
    }
    float hi = static_cast<float>(range.upper);
    if (static_cast<double>(hi) > range.upper) {
        hi = std::nextafter(hi, -std::numeric_limits<float>::infinity());
    }
    if (lo > hi) {
        const float mid = static_cast<float>(0.5 * (range.lower + range.upper));
        return {mid, mid};
    }
    return {lo, hi};
}
} // namespace detail

inline void apply_joint_position_limit_yaml(JointPositionLimitConfig& config, const YAML::Node& node)
{
    if (!node || node.IsNull()) {
        return;
    }
    if (!node.IsMap()) {
        throw std::invalid_argument("joint_position_limits must be a YAML map");
    }

    if (node["enabled"]) {
        config.enabled = node["enabled"].as<bool>();
    }
    if (node["margin"]) {
        config.margin = node["margin"].as<double>();
    }
    if (node["warn_interval_s"]) {
        config.warn_interval_s = node["warn_interval_s"].as<double>();
    }

    // Group overrides (applied before per-joint overrides).
    if (node["hip"]) {
        const auto range = detail::parse_position_range_node(node["hip"], "hip");
        for (const std::size_t idx : {std::size_t{0}, std::size_t{3}, std::size_t{6}, std::size_t{9}}) {
            config.raw_limits[idx] = range;
        }
    }
    if (node["front_thigh"]) {
        const auto range = detail::parse_position_range_node(node["front_thigh"], "front_thigh");
        for (const std::size_t idx : {std::size_t{1}, std::size_t{4}}) {
            config.raw_limits[idx] = range;
        }
    }
    if (node["rear_thigh"]) {
        const auto range = detail::parse_position_range_node(node["rear_thigh"], "rear_thigh");
        for (const std::size_t idx : {std::size_t{7}, std::size_t{10}}) {
            config.raw_limits[idx] = range;
        }
    }
    if (node["calf"]) {
        const auto range = detail::parse_position_range_node(node["calf"], "calf");
        for (const std::size_t idx : {std::size_t{2}, std::size_t{5}, std::size_t{8}, std::size_t{11}}) {
            config.raw_limits[idx] = range;
        }
    }

    // Optional 12-joint SDK-order lower/upper arrays.
    if (node["lower"]) {
        const auto lower = node["lower"].as<std::vector<double>>();
        if (lower.size() != joint_count) {
            throw std::invalid_argument("joint_position_limits.lower must contain 12 values in SDK order");
        }
        for (std::size_t i = 0; i < joint_count; ++i) {
            config.raw_limits[i].lower = lower[i];
        }
    }
    if (node["upper"]) {
        const auto upper = node["upper"].as<std::vector<double>>();
        if (upper.size() != joint_count) {
            throw std::invalid_argument("joint_position_limits.upper must contain 12 values in SDK order");
        }
        for (std::size_t i = 0; i < joint_count; ++i) {
            config.raw_limits[i].upper = upper[i];
        }
    }

    // Optional per-joint overrides keyed by SDK joint name (e.g. FL_thigh, RR_calf).
    if (node["joints"] && !node["joints"].IsNull()) {
        const auto joints = node["joints"];
        if (!joints.IsMap()) {
            throw std::invalid_argument("joint_position_limits.joints must be a YAML map");
        }
        for (auto it = joints.begin(); it != joints.end(); ++it) {
            const std::string name = it->first.as<std::string>();
            const int sdk_idx = detail::find_sdk_joint_index_by_name(name);
            if (sdk_idx < 0) {
                throw std::invalid_argument("joint_position_limits.joints unknown joint name: " + name);
            }
            config.raw_limits[static_cast<std::size_t>(sdk_idx)] =
                detail::parse_position_range_node(it->second, "joints." + name);
        }
    }
}

inline JointPositionLimitConfig load_joint_position_limits(
    const YAML::Node& global_config,
    const YAML::Node& state_config = YAML::Node())
{
    JointPositionLimitConfig config;
    if (global_config && global_config.IsMap() && global_config["joint_position_limits"]) {
        apply_joint_position_limit_yaml(config, global_config["joint_position_limits"]);
    }
    if (state_config && state_config.IsMap() && state_config["joint_position_limits"]) {
        apply_joint_position_limit_yaml(config, state_config["joint_position_limits"]);
    }
    config.recompute_effective_limits();
    return config;
}

template <typename IndexT>
inline std::size_t validate_sdk_joint_index(IndexT raw_index)
{
    const double as_double = static_cast<double>(raw_index);
    if (!std::isfinite(as_double) || std::floor(as_double) != as_double ||
        as_double < 0.0 || as_double >= static_cast<double>(joint_count)) {
        throw std::out_of_range("joint_ids_map index out of [0, 11] SDK range");
    }
    return static_cast<std::size_t>(as_double);
}

template <typename IndexT>
inline std::vector<JointPositionRange> policy_order_position_limits(
    const JointPositionLimitConfig& config,
    const std::vector<IndexT>& joint_ids_map)
{
    std::vector<JointPositionRange> mapped;
    mapped.reserve(joint_ids_map.size());
    for (const auto raw_index : joint_ids_map) {
        mapped.push_back(config.limits[validate_sdk_joint_index(raw_index)]);
    }
    return mapped;
}

struct JointPositionClipResult
{
    std::size_t clipped_count = 0;
    std::size_t non_finite_count = 0;
    std::size_t worst_sdk_index = 0;
    double worst_raw_value = 0.0;
    double worst_clipped_value = 0.0;
    double worst_violation = 0.0;

    bool any_modified() const { return clipped_count > 0 || non_finite_count > 0; }
};

inline float clip_sdk_joint_position(
    std::size_t sdk_index,
    float q_des,
    float fallback_q,
    const JointPositionLimitConfig& config,
    bool* was_clipped = nullptr,
    bool* was_non_finite = nullptr)
{
    if (was_clipped) *was_clipped = false;
    if (was_non_finite) *was_non_finite = false;
    if (sdk_index >= joint_count) {
        throw std::out_of_range("SDK joint index out of [0, 11] range");
    }

    const auto& lim = config.limits[sdk_index];
    const auto& raw_lim = config.raw_limits[sdk_index];
    const auto [lo, hi] = detail::float_inward_bounds(lim);

    if (!std::isfinite(q_des)) {
        if (was_non_finite) *was_non_finite = true;
        if (std::isfinite(fallback_q)) {
            return config.enabled ? std::clamp(fallback_q, lo, hi) : fallback_q;
        }
        const auto& mid_ref = config.enabled ? lim : raw_lim;
        return static_cast<float>(0.5 * (mid_ref.lower + mid_ref.upper));
    }

    if (!config.enabled) {
        return q_des;
    }

    const float clipped = std::clamp(q_des, lo, hi);
    if (clipped != q_des) {
        if (was_clipped) *was_clipped = true;
    }
    return clipped;
}

template <typename IndexT>
inline JointPositionClipResult clip_policy_targets(
    std::vector<float>& policy_targets,
    const std::vector<IndexT>& joint_ids_map,
    const std::array<float, joint_count>& fallback_sdk_q,
    const JointPositionLimitConfig& config)
{
    if (policy_targets.size() != joint_ids_map.size()) {
        throw std::invalid_argument("policy_targets size must match joint_ids_map size");
    }

    JointPositionClipResult result{};
    for (std::size_t p = 0; p < policy_targets.size(); ++p) {
        const std::size_t sdk_idx = validate_sdk_joint_index(joint_ids_map[p]);
        const float raw = policy_targets[p];
        bool clipped = false;
        bool non_finite = false;
        const float safe = clip_sdk_joint_position(
            sdk_idx, raw, fallback_sdk_q[sdk_idx], config, &clipped, &non_finite);
        policy_targets[p] = safe;

        if (non_finite) {
            if (result.non_finite_count == 0) {
                result.worst_sdk_index = sdk_idx;
                result.worst_raw_value = static_cast<double>(raw);
                result.worst_clipped_value = static_cast<double>(safe);
                result.worst_violation = std::numeric_limits<double>::infinity();
            }
            ++result.non_finite_count;
        } else if (clipped) {
            const double violation = std::abs(static_cast<double>(raw) - static_cast<double>(safe));
            if (result.non_finite_count == 0 && (result.clipped_count == 0 || violation > result.worst_violation)) {
                result.worst_sdk_index = sdk_idx;
                result.worst_raw_value = static_cast<double>(raw);
                result.worst_clipped_value = static_cast<double>(safe);
                result.worst_violation = violation;
            }
            ++result.clipped_count;
        }
    }
    return result;
}

inline JointPositionClipResult clip_sdk_targets(
    std::array<float, joint_count>& sdk_targets,
    const std::array<float, joint_count>& fallback_sdk_q,
    const JointPositionLimitConfig& config)
{
    static const std::vector<std::size_t> identity_map{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    std::vector<float> buf(sdk_targets.begin(), sdk_targets.end());
    const auto result = clip_policy_targets(buf, identity_map, fallback_sdk_q, config);
    std::copy(buf.begin(), buf.end(), sdk_targets.begin());
    return result;
}

class ClipWarningRateLimiter
{
public:
    using Clock = std::chrono::steady_clock;

    void reset()
    {
        has_warned_ = false;
        suppressed_events_ = 0;
    }

    bool should_warn(Clock::time_point now, double interval_s, std::size_t* suppressed_out = nullptr)
    {
        const auto interval = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(std::max(0.0, interval_s)));
        if (!has_warned_ || now - last_warn_ >= interval) {
            if (suppressed_out) *suppressed_out = suppressed_events_;
            suppressed_events_ = 0;
            has_warned_ = true;
            last_warn_ = now;
            return true;
        }
        ++suppressed_events_;
        return false;
    }

    void warn_if_needed(
        const std::string& state_name,
        const JointPositionClipResult& result,
        const JointPositionLimitConfig& config,
        Clock::time_point now = Clock::now())
    {
        if (!result.any_modified()) {
            return;
        }
        std::size_t suppressed = 0;
        if (!should_warn(now, config.warn_interval_s, &suppressed)) {
            return;
        }
        const auto& lim = config.limits[result.worst_sdk_index];
        spdlog::warn(
            "State_{}: q_des clipped={} non_finite={} (worst={} raw={:.4f} -> {:.4f} rad, "
            "limit=[{:.4f}, {:.4f}], suppressed={})",
            state_name, result.clipped_count, result.non_finite_count,
            sdk_joint_names[result.worst_sdk_index],
            result.worst_raw_value, result.worst_clipped_value,
            lim.lower, lim.upper, suppressed);
    }

private:
    bool has_warned_ = false;
    Clock::time_point last_warn_{};
    std::size_t suppressed_events_ = 0;
};

// Thread-safe policy target handoff between the 50 Hz policy thread and the 1 kHz FSM thread.
// Prevents re-entry stale _processed_actions publication before the first fresh inference completes.
class PolicyTargetBuffer
{
public:
    std::uint64_t begin_entry()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++generation_;
        ready_ = false;
        target_.clear();
        return generation_;
    }

    void reset()
    {
        (void)begin_entry();
    }

    bool publish(std::uint64_t generation, std::vector<float> target)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (generation != generation_ || target.empty()) {
            return false;
        }
        target_ = std::move(target);
        ready_ = true;
        return true;
    }

    bool try_consume(std::vector<float>& out_target) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!ready_ || target_.empty()) {
            return false;
        }
        out_target = target_;
        return true;
    }

    bool ready() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return ready_ && !target_.empty();
    }

    std::uint64_t generation() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return generation_;
    }

private:
    mutable std::mutex mutex_;
    std::uint64_t generation_ = 0;
    bool ready_ = false;
    std::vector<float> target_;
};

// Applies a ready policy target (mapped from policy order to SDK order via joint_ids_map)
// or holds current measured SDK joint positions while waiting for the first fresh inference.
template <typename IndexT, typename MotorCommandArray, typename ReadMeasuredFn>
inline bool apply_policy_target_or_hold(
    const PolicyTargetBuffer& buffer,
    std::vector<float>& scratch_target,
    const std::vector<IndexT>& joint_ids_map,
    MotorCommandArray& motor_cmd,
    ReadMeasuredFn&& read_measured_sdk_q)
{
    if (buffer.try_consume(scratch_target)) {
        const std::size_t n = std::min(scratch_target.size(), joint_ids_map.size());
        for (std::size_t i = 0; i < n; ++i) {
            motor_cmd[static_cast<std::size_t>(joint_ids_map[i])].q() = scratch_target[i];
        }
        return true;
    }

    const auto measured_sdk_q = read_measured_sdk_q();
    const std::size_t n = std::min<std::size_t>(joint_count, motor_cmd.size());
    for (std::size_t i = 0; i < n; ++i) {
        motor_cmd[i].q() = measured_sdk_q[i];
    }
    return false;
}

} // namespace go2
