// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "FSMState.h"

class State_Passive : public FSMState
{
public:
    State_Passive(int state, std::string state_string = "Passive") 
    : FSMState(state, state_string) 
    {
        auto motor_mode = param::config["FSM"]["Passive"]["mode"];
        if(motor_mode.IsDefined())
        {
            auto values = motor_mode.as<std::vector<int>>();
            for(int i(0); i<values.size(); ++i)
            {
                command.motor_cmd()[i].mode() = values[i];
            }
        }
    } 

    void enter() override
    {
        FSMState::enter();
        // set gain
        static auto kd = param::config["FSM"]["Passive"]["kd"].as<std::vector<float>>();
        for(int i(0); i < kd.size(); ++i)
        {
            auto & motor = command.motor_cmd()[i];
            motor.kp() = 0;
            motor.kd() = kd[i];
            motor.dq() = 0;
            motor.tau() = 0;
        }
    }

    void run()
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        for(int i(0); i < command.motor_cmd().size(); ++i)
        {
            command.motor_cmd()[i].q() = lowstate->msg_.motor_state()[i].q();
        }
    }
};

REGISTER_FSM(State_Passive)
