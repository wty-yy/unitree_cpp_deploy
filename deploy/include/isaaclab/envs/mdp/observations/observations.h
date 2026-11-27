// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once
#include "utils/ExternalVelocity.h"

#include "isaaclab/envs/manager_based_rl_env.h"

namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(base_ang_vel)
{
    auto & asset = env->robot;
    auto & data = asset->data.root_ang_vel_b;
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(projected_gravity)
{
    auto & asset = env->robot;
    auto & data = asset->data.projected_gravity_b;
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(height_map)
{
    if (!env->height_map) throw std::runtime_error("Height-map observation requires height_map config");
    return env->height_map_image;
}

REGISTER_OBSERVATION(joint_pos)
{
    auto & asset = env->robot;
    std::vector<float> data;

    if(params["asset_cfg"]["joint_ids"])
    {
        auto joint_ids = params["asset_cfg"]["joint_ids"].as<std::vector<int>>();
        data.resize(joint_ids.size());
        for(size_t i = 0; i < joint_ids.size(); ++i)
        {
            data[i] = asset->data.joint_pos[joint_ids[i]];
        }
    }
    else
    {
        data.resize(asset->data.joint_pos.size());
        for(size_t i = 0; i < asset->data.joint_pos.size(); ++i)
        {
            data[i] = asset->data.joint_pos[i];
        }
    }

    return data;
}

REGISTER_OBSERVATION(joint_pos_rel)
{
    auto & asset = env->robot;
    std::vector<float> data;

    if(params["asset_cfg"]["joint_ids"])
    {
        auto joint_ids = params["asset_cfg"]["joint_ids"].as<std::vector<int>>();
        data.resize(joint_ids.size());
        for(size_t i = 0; i < joint_ids.size(); ++i) {
            data[i] = asset->data.joint_pos[joint_ids[i]] - asset->data.default_joint_pos[joint_ids[i]];
        }
    }
    else
    {
        data.resize(asset->data.joint_pos.size());
        for(size_t i = 0; i < asset->data.joint_pos.size(); ++i) {
            data[i] = asset->data.joint_pos[i] - asset->data.default_joint_pos[i];
        }
    }

    return data;
}

REGISTER_OBSERVATION(joint_vel_rel)
{
    auto & asset = env->robot;

    if(params["asset_cfg"]["joint_ids"])
    {
        auto joint_ids = params["asset_cfg"]["joint_ids"].as<std::vector<int>>();
        std::vector<float> data(joint_ids.size());
        for(size_t i = 0; i < joint_ids.size(); ++i) {
            data[i] = asset->data.joint_vel[joint_ids[i]];
        }
        return data;
    }

    auto & data = asset->data.joint_vel;
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(last_action)
{
    auto data = env->action_manager->action();
    return std::vector<float>(data.data(), data.data() + data.size());
};

REGISTER_OBSERVATION(velocity_commands)
{
    return env->record_velocity(env->velocity_command(), env->velocity_command_source());
}

REGISTER_OBSERVATION(step_phase)
{
    // Observation initialization and repeated group reads must not advance the oscillator.
    if (env->step_phase_update_step != env->episode_length)
    {
        const auto cfg = env->cfg["commands"][params["command_name"].as<std::string>()];
        const auto velocity = velocity_commands(env, YAML::Node());
        const float turn_speed = cfg["turn_radius"].as<float>() * velocity[2];
        const float effective_speed = std::sqrt(
            velocity[0] * velocity[0] + velocity[1] * velocity[1] + turn_speed * turn_speed);
        const auto frequency_range = cfg["frequency_range"].as<std::vector<float>>();
        const float target = std::clamp(
            frequency_range[0] + cfg["linear_scale"].as<float>() * effective_speed
                + cfg["backward_scale"].as<float>() * std::max(-velocity[0], 0.0f),
            frequency_range[0], frequency_range[1]);
        const float alpha = -std::expm1(-env->step_dt / cfg["smoothing_time"].as<float>());
        env->step_frequency += alpha * (target - env->step_frequency);
        if (std::max({std::abs(velocity[0]), std::abs(velocity[1]), std::abs(velocity[2])}) < 0.05f)
        {
            env->step_frequency = 0.0f;
        }
        env->step_phase = std::fmod(
            env->step_phase + 2.0f * M_PI * env->step_frequency * env->step_dt, 2.0f * M_PI);
        env->step_phase_update_step = env->episode_length;
    }
    return {std::sin(env->step_phase), std::cos(env->step_phase)};
}

REGISTER_OBSERVATION(gait_phase)
{
    float period = params["period"].as<float>();
    float delta_phase = env->step_dt * (1.0f / period);

    env->global_phase += delta_phase;
    env->global_phase = std::fmod(env->global_phase, 1.0f);

    std::vector<float> obs(2);
    obs[0] = std::sin(env->global_phase * 2 * M_PI);
    obs[1] = std::cos(env->global_phase * 2 * M_PI);
    return obs;
}

}
}
