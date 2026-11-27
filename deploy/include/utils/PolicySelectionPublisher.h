#pragma once

#include "utils/ExternalVelocity.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#include <yaml-cpp/yaml.h>
#include <unitree/idl/ros2/String_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>

namespace utils
{
struct ExpertOrderResolution
{
    std::vector<std::string> names;
    std::string source;
};

inline bool valid_expert_names(const std::vector<std::string>& names)
{
    return names.size() >= 2 && std::none_of(names.begin(), names.end(), [](const std::string& name) {
        return name.empty() || name.size() > 128 || name.find_first_of("\r\n\t") != std::string::npos;
    });
}

inline std::optional<std::vector<std::string>> parse_expert_order_metadata(const std::string& raw)
{
    try {
        const auto parsed = nlohmann::json::parse(raw);
        if (!parsed.is_array()) return std::nullopt;
        std::vector<std::string> names;
        names.reserve(parsed.size());
        for (const auto& item : parsed) {
            if (!item.is_string()) return std::nullopt;
            names.push_back(item.get<std::string>());
        }
        if (!valid_expert_names(names)) return std::nullopt;
        return names;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

inline ExpertOrderResolution resolve_expert_order(
    const std::optional<std::string>& onnx_metadata,
    const std::filesystem::path& router_yaml_path,
    std::optional<std::size_t> weights_dim,
    std::string* warning = nullptr)
{
    auto append_warning = [&](const std::string& msg) {
        if (!warning) return;
        if (!warning->empty()) *warning += "; ";
        *warning += msg;
    };
    auto matches_dim = [&](const std::vector<std::string>& names) {
        return !weights_dim || names.size() == *weights_dim;
    };

    if (onnx_metadata) {
        const auto parsed = parse_expert_order_metadata(*onnx_metadata);
        if (parsed && matches_dim(*parsed)) {
            return {*parsed, "onnx_metadata"};
        }
        append_warning("invalid or mismatched ONNX metadata expert_order");
    }

    if (!router_yaml_path.empty() && std::filesystem::is_regular_file(router_yaml_path)) {
        try {
            const auto node = YAML::LoadFile(router_yaml_path.string())["expert_order"];
            if (node && node.IsSequence()) {
                auto names = node.as<std::vector<std::string>>();
                if (valid_expert_names(names) && matches_dim(names)) {
                    return {std::move(names), "router_yaml"};
                }
            }
            append_warning("invalid or mismatched expert_order in " + router_yaml_path.string());
        } catch (const std::exception& e) {
            append_warning("failed to read " + router_yaml_path.string() + ": " + e.what());
        }
    }

    if (weights_dim && *weights_dim >= 2) {
        std::vector<std::string> fallback;
        fallback.reserve(*weights_dim);
        for (std::size_t i = 0; i < *weights_dim; ++i) {
            fallback.push_back("expert_" + std::to_string(i));
        }
        return {std::move(fallback), "fallback_indices"};
    }

    return {};
}

inline std::optional<nlohmann::json> build_policy_selection_payload(
    const std::vector<std::string>& expert_names,
    const std::map<std::string, std::vector<float>>& results)
{
    if (expert_names.empty()) return std::nullopt;
    auto entry = results.find("expert_weights");
    if (entry == results.end()) entry = results.find("router_weights");
    if (entry == results.end() || entry->second.size() != expert_names.size()) return std::nullopt;

    std::vector<float> weights;
    weights.reserve(entry->second.size());
    for (float weight : entry->second) {
        if (!std::isfinite(weight) || weight < -1e-4f || weight > 1.0f + 1e-4f) return std::nullopt;
        weights.push_back(std::clamp(weight, 0.0f, 1.0f));
    }

    const auto id = static_cast<std::size_t>(
        std::distance(weights.begin(), std::max_element(weights.begin(), weights.end())));
    return nlohmann::json{
        {"active", true},
        {"selected_id", id},
        {"selected_name", expert_names[id]},
        {"expert_names", expert_names},
        {"expert_weights", weights}
    };
}

class PolicySelectionPublisher
{
public:
    explicit PolicySelectionPublisher(std::vector<std::string> expert_names)
        : expert_names_(std::move(expert_names)), publisher_("rt/g1/policy_selection")
    {
        publisher_.InitChannel();
    }

    void publish(const std::map<std::string, std::vector<float>>& results)
    {
        const auto now = std::chrono::steady_clock::now();
        if (now < next_publish_) return;
        next_publish_ = now + std::chrono::milliseconds(100);

        const auto payload = build_policy_selection_payload(expert_names_, results);
        if (!payload) {
            if (active_) clear();
            return;
        }
        send(*payload);
        robot_automation::ExternalVelocity::instance().update_policy_selection(*payload);
        active_ = true;
    }

    void clear()
    {
        if (active_) send({{"active", false}});
        robot_automation::ExternalVelocity::instance().clear_policy_selection();
        active_ = false;
        next_publish_ = {};
    }

private:
    void send(const nlohmann::json& data)
    {
        std_msgs::msg::dds_::String_ message;
        message.data(data.dump());
        publisher_.Write(message, 0);
    }

    std::vector<std::string> expert_names_;
    unitree::robot::ChannelPublisher<std_msgs::msg::dds_::String_> publisher_;
    std::chrono::steady_clock::time_point next_publish_{};
    bool active_{false};
};
}
