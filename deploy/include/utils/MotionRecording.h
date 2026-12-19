#pragma once

#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace robot_automation
{

// A bounded read-only history, independent of control leases and disk recording.
class MotionRecording
{
public:
    using Json = nlohmann::json;
    static constexpr std::size_t kMaxSamples = 2048;
    struct ExpertWeightsSample {
        std::vector<float> weights;
        int selected_id = -1;
    };

    static MotionRecording& instance() { static MotionRecording value; return value; }

    static ExpertWeightsSample extract_expert_weights(
        const std::map<std::string, std::vector<float>>& results,
        std::size_t expected_dim = 0)
    {
        auto entry = results.find("expert_weights");
        if (entry == results.end()) entry = results.find("router_weights");
        if (entry == results.end()) return {};
        const auto& raw = entry->second;
        if (expected_dim > 0 ? raw.size() != expected_dim : raw.size() < 2) return {};

        ExpertWeightsSample out;
        out.weights.reserve(raw.size());
        for (float weight : raw) {
            if (!std::isfinite(weight) || weight < -1e-4f || weight > 1.0f + 1e-4f) return {};
            out.weights.push_back(std::clamp(weight, 0.0f, 1.0f));
        }

        const auto selected = results.find("selected_id");
        if (selected != results.end() && selected->second.size() == 1) {
            const float value = selected->second[0];
            if (std::isfinite(value) && value >= 0.0f &&
                value < static_cast<float>(out.weights.size()) && std::floor(value) == value) {
                out.selected_id = static_cast<int>(value);
                return out;
            }
        }
        out.selected_id = static_cast<int>(
            std::distance(out.weights.begin(), std::max_element(out.weights.begin(), out.weights.end())));
        return out;
    }

    void policy(const std::string& state, const std::string& directory,
                const std::string& fsm_yaml, const std::string& deploy_yaml,
                const std::string& model_path = "", const std::vector<std::string>& auxiliary = {})
    {
        const auto model = model_path.empty() ? std::filesystem::absolute(directory) / "exported/policy.onnx"
                                              : std::filesystem::absolute(model_path);
        Json extra = Json::array();
        for (const auto& path : auxiliary)
            extra.push_back({{"model_path", std::filesystem::absolute(path).string()}, {"loaded_file", file_identity(path)}});
        std::lock_guard<std::mutex> lock(mutex_);
        policies_[state] = {{"policy_dir", std::filesystem::absolute(directory).string()},
                           {"model_path", model.string()}, {"loaded_file", file_identity(model.string())}, {"auxiliary_models", extra},
                           {"fsm_config_yaml", fsm_yaml}, {"deploy_config_yaml", deploy_yaml}};
        ++policy_revision_;
    }

    void policy_experts(const std::string& state, const std::vector<std::string>& expert_names,
                        const std::string& source = "")
    {
        if (expert_names.size() < 2) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = policies_.find(state);
        if (it == policies_.end()) return;
        (*it)["expert_names"] = expert_names;
        if (!source.empty()) (*it)["expert_order_source"] = source;
        ++policy_revision_;
    }

    void policy_runtime(const std::string& state, const std::vector<std::string>& providers,
                        const std::string& precision, bool has_height_map)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = policies_.find(state);
        if (it == policies_.end()) return;
        (*it)["execution_providers"] = providers;
        if (!precision.empty()) (*it)["precision"] = precision;
        (*it)["has_height_map"] = has_height_map;
        ++policy_revision_;
    }

    void state(const std::string& state)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state == state_) return;
        state_ = state;
        Sample sample;
        sample.kind = "state";
        sample.state = state;
        append(std::move(sample));
    }

    void command(const std::string& state, std::uint64_t step, const std::array<float, 3>& velocity,
                 const std::string& source, int boost, float step_dt = .02f,
                 std::vector<float> expert_weights = {}, int selected_expert = -1,
                 double onnx_inference_ms = std::numeric_limits<double>::quiet_NaN(),
                 double policy_step_ms = std::numeric_limits<double>::quiet_NaN(),
                 std::optional<bool> height_map_ready = std::nullopt)
    {
        Sample sample;
        sample.kind = "command";
        sample.state = state;
        sample.step = step;
        sample.velocity = velocity;
        sample.source = source;
        sample.boost = boost;
        sample.step_dt = step_dt;
        sample.expert_weights = std::move(expert_weights);
        sample.selected_expert = selected_expert;
        sample.onnx_inference_ms = onnx_inference_ms;
        sample.policy_step_ms = policy_step_ms;
        sample.height_map_ready = height_map_ready;
        std::lock_guard<std::mutex> lock(mutex_);
        append(std::move(sample));
    }

    Json info(const std::string& state = "")
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Json policies = Json::object();
        for (auto it = policies_.begin(); it != policies_.end(); ++it) {
            if (!state.empty() && it.key() != state) continue;
            policies[it.key()] = it.value();
            if (state.empty()) {
                policies[it.key()].erase("fsm_config_yaml");
                policies[it.key()].erase("deploy_config_yaml");
            }
        }
        return {{"schema_version", 1}, {"stream_id", stream_id_}, {"pid", getpid()},
                {"policies", policies}, {"state", state_}, {"policy_revision", policy_revision_}, {"command_stage", "velocity_commands before observation clip/scale/history"},
                {"units", {"m/s", "m/s", "rad/s"}}};
    }

    Json batch(std::uint64_t after)
    {
        std::deque<Sample> samples;
        std::uint64_t oldest, latest, revision;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            oldest = samples_.empty() ? sequence_ + 1 : samples_.front().sequence;
            latest = sequence_;
            revision = policy_revision_;
            auto it = samples_.begin();
            if (!samples_.empty() && after >= oldest) {
                const std::uint64_t diff = after - oldest;
                const std::size_t offset = diff >= samples_.size()
                    ? samples_.size()
                    : static_cast<std::size_t>(diff + 1);
                it += static_cast<std::ptrdiff_t>(offset);
                while (it != samples_.begin() && (it - 1)->sequence > after) --it;
            }
            for (; it != samples_.end() && samples.size() < 64; ++it) {
                if (it->sequence > after) samples.push_back(*it);
            }
        }
        Json rows = Json::array();
        std::uint64_t cursor = after;
        std::size_t approx_bytes = 256;
        for (const auto& sample : samples)
        {
            Json row{{"kind", sample.kind}, {"state", sample.state}, {"sequence", sample.sequence},
                     {"timestamp_ns", sample.timestamp}, {"monotonic_ns", sample.monotonic}};
            if (sample.kind == "command") {
                row.update({{"policy_step", sample.step}, {"velocity", sample.velocity},
                            {"source", sample.source}, {"boost", sample.boost}, {"step_dt", sample.step_dt}});
                if (!sample.expert_weights.empty()) {
                    Json weights = Json::array();
                    for (float w : sample.expert_weights)
                        weights.push_back(std::round(static_cast<double>(w) * 10000.0) / 10000.0);
                    row["expert_weights"] = std::move(weights);
                    if (sample.selected_expert >= 0 &&
                        static_cast<std::size_t>(sample.selected_expert) < sample.expert_weights.size())
                        row["selected_id"] = sample.selected_expert;
                }
                if (std::isfinite(sample.onnx_inference_ms) && sample.onnx_inference_ms >= 0.0) {
                    const double rounded = std::round(sample.onnx_inference_ms * 1000.0) / 1000.0;
                    if (std::isfinite(rounded))
                        row["onnx_inference_ms"] = rounded == 0.0 ? 0.0 : rounded;
                }
                if (std::isfinite(sample.policy_step_ms) && sample.policy_step_ms >= 0.0) {
                    const double rounded = std::round(sample.policy_step_ms * 1000.0) / 1000.0;
                    if (std::isfinite(rounded))
                        row["policy_step_ms"] = rounded == 0.0 ? 0.0 : rounded;
                }
                if (sample.height_map_ready.has_value()) {
                    row["height_map_ready"] = *sample.height_map_ready;
                }
            }
            const auto row_bytes = row.dump().size() + 1;
            if (!rows.empty() && approx_bytes + row_bytes > 56000) break;
            approx_bytes += row_bytes;
            cursor = sample.sequence;
            rows.push_back(std::move(row));
        }
        return {{"schema_version", 1}, {"stream_id", stream_id_}, {"policy_revision", revision}, {"samples", rows}, {"cursor", cursor},
                {"missed", after && after < oldest - 1 ? oldest - 1 - after : 0}, {"more", cursor < latest}};
    }

private:
    struct Sample {
        std::string kind, state, source;
        std::array<float, 3> velocity{};
        std::vector<float> expert_weights;
        std::uint64_t sequence = 0, step = 0;
        std::int64_t timestamp = 0, monotonic = 0;
        int boost = 0;
        int selected_expert = -1;
        float step_dt = .02f;
        double onnx_inference_ms = std::numeric_limits<double>::quiet_NaN();
        double policy_step_ms = std::numeric_limits<double>::quiet_NaN();
        std::optional<bool> height_map_ready;
    };
    static Json file_identity(const std::string& path)
    {
        struct stat file{};
        if (::stat(path.c_str(), &file) != 0) return nullptr;
        return {{"inode", file.st_ino}, {"size", file.st_size},
                {"mtime_ns", std::int64_t(file.st_mtim.tv_sec) * 1000000000 + file.st_mtim.tv_nsec}};
    }
    static std::int64_t steady_ns()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void append(Sample sample)
    {
        sample.sequence = ++sequence_;
        sample.monotonic = steady_ns();
        sample.timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        samples_.push_back(std::move(sample));
        if (samples_.size() > kMaxSamples) samples_.pop_front();
    }
    std::mutex mutex_;
    std::deque<Sample> samples_;
    Json policies_ = Json::object();
    std::string state_;
    std::uint64_t sequence_ = 0, policy_revision_ = 0;
    const std::string stream_id_ = std::to_string(getpid()) + ":" + std::to_string(steady_ns());
};

} // namespace robot_automation
