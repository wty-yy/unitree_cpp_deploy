#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/ros2/String_.hpp>

// Passive subscribers: this recorder never publishes motor commands.
class Go2LoggingTelemetry
{
public:
    using Clock = std::chrono::steady_clock;
    struct Snapshot {
        unitree_go::msg::dds_::LowCmd_ lowcmd;
        std::uint64_t lowcmd_sequence = 0;
        Clock::time_point lowcmd_received;
        unitree_go::msg::dds_::SportModeState_ sportmodestate;
        std::uint64_t sportmodestate_sequence = 0;
        Clock::time_point sportmodestate_received;
        std::string sim_context_json;
        std::uint64_t sim_context_sequence = 0;
        Clock::time_point sim_context_received;
    };

    explicit Go2LoggingTelemetry(
        bool subscribe_lowcmd = true,
        bool subscribe_sportmodestate = true,
        const std::string& lowcmd_topic = "rt/lowcmd",
        const std::string& sportmodestate_topic = "rt/sportmodestate",
        bool subscribe_sim_context = true,
        const std::string& sim_context_topic = "rt/go2/sim_context")
    {
        if (subscribe_lowcmd)
        {
            lowcmd_ = std::make_unique<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowCmd_>>(lowcmd_topic);
            lowcmd_->InitChannel([this](const void* message) {
                std::lock_guard<std::mutex> lock(mutex_);
                latest_.lowcmd = *static_cast<const unitree_go::msg::dds_::LowCmd_*>(message);
                latest_.lowcmd_received = Clock::now();
                ++latest_.lowcmd_sequence;
            }, 1);
        }
        if (subscribe_sportmodestate)
        {
            sportmodestate_ = std::make_unique<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::SportModeState_>>(sportmodestate_topic);
            sportmodestate_->InitChannel([this](const void* message) {
                std::lock_guard<std::mutex> lock(mutex_);
                latest_.sportmodestate = *static_cast<const unitree_go::msg::dds_::SportModeState_*>(message);
                latest_.sportmodestate_received = Clock::now();
                ++latest_.sportmodestate_sequence;
            }, 1);
        }
        if (subscribe_sim_context)
        {
            sim_context_ = std::make_unique<unitree::robot::ChannelSubscriber<std_msgs::msg::dds_::String_>>(sim_context_topic);
            sim_context_->InitChannel([this](const void* message) {
                std::lock_guard<std::mutex> lock(mutex_);
                latest_.sim_context_json = static_cast<const std_msgs::msg::dds_::String_*>(message)->data();
                latest_.sim_context_received = Clock::now();
                ++latest_.sim_context_sequence;
            }, 1);
        }
    }

    ~Go2LoggingTelemetry()
    {
        if (lowcmd_) lowcmd_->CloseChannel();
        if (sportmodestate_) sportmodestate_->CloseChannel();
        if (sim_context_) sim_context_->CloseChannel();
    }

    Snapshot snapshot()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return latest_;
    }

private:
    std::mutex mutex_;
    Snapshot latest_;
    std::unique_ptr<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowCmd_>> lowcmd_;
    std::unique_ptr<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::SportModeState_>> sportmodestate_;
    std::unique_ptr<unitree::robot::ChannelSubscriber<std_msgs::msg::dds_::String_>> sim_context_;
};
