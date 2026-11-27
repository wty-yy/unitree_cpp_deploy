#pragma once

#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>

#include "unitree/dds_wrapper/robots/go2/go2.h"

using LowCmd_t = unitree::robot::go2::publisher::LowCmd;

class LowState_t
{
public:
    using MsgType = unitree_go::msg::dds_::LowState_;
    using SharedPtr = std::shared_ptr<LowState_t>;
    using Clock = std::chrono::steady_clock;

    LowState_t()
    {
        subscriber_.InitChannel([this](const void* sample) {
            const auto received = Clock::now();
            std::lock_guard<std::mutex> lock(mutex_);
            msg_ = *static_cast<const MsgType*>(sample);
            received_ = received;
        }, 1);
    }

    ~LowState_t() { subscriber_.CloseChannel(); }

    void update()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        unitree::common::REMOTE_DATA_RX keys;
        std::memcpy(&keys, msg_.wireless_remote().data(), sizeof(keys));
        joystick.extract(keys);
    }

    // The receipt time and joint feedback refer to the same sample. Hold mutex_.
    bool is_fresh_locked(Clock::time_point now, Clock::duration max_age) const
    {
        return received_ != Clock::time_point{} && now - received_ <= max_age;
    }

    bool isTimeout()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return !is_fresh_locked(Clock::now(), std::chrono::seconds(1));
    }

    void wait_for_connection()
    {
        while (isTimeout()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    MsgType msg_;
    std::mutex mutex_;
    unitree::common::UnitreeJoystick joystick;

private:
    Clock::time_point received_{};
    unitree::robot::ChannelSubscriber<MsgType> subscriber_{"rt/lowstate"};
};
