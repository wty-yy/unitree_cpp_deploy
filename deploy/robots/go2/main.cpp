#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_Fix.h"
#include "FSM/State_RLBase.h"
#include "utils/ExternalVelocity.h"

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

void init_fsm_state()
{
    auto lowcmd_sub = std::make_shared<unitree::robot::go2::subscription::LowCmd>();
    usleep(0.2 * 1e6);
    if(!lowcmd_sub->isTimeout())
    {
        spdlog::critical("The other process is using the lowcmd channel, please close it first.");
        unitree::robot::go2::shutdown();
        // exit(0);
    }
    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    FSMState::command = FSMState::lowcmd->msg_;
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for connection to robot...");
    FSMState::lowstate->wait_for_connection();
    spdlog::info("Connected to robot.");
}

int main(int argc, char** argv)
{
    // Load parameters
    auto vm = param::helper(argc, argv);
    try {
        FSMState::joint_torque_limits = go2::load_joint_torque_limits(param::config);
    } catch (const std::exception& error) {
        spdlog::error("Invalid Go2 joint torque limits: {}", error.what());
        return 1;
    }
    const auto& limits = FSMState::joint_torque_limits;
    spdlog::info("Joint torque request limits (N*m): hip={}, thigh={}, calf={}",
        limits[0], limits[1], limits[2]);

    std::cout << " --- Unitree Robotics --- \n";
    std::cout << "     Go2 Controller \n";

    // Unitree DDS Config
    unitree::robot::ChannelFactory::Instance()->Init(vm["domain_id"].as<int>(), vm["network"].as<std::string>());

    robot_automation::ExternalVelocity::instance().start();
    spdlog::info("External Velocity_* bridge enabled; manual controller has priority");

    init_fsm_state();

    // Initialize FSM from config
    auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);
    fsm->start();

    std::cout << "State transitions:\n";
    std::cout << "  [L2 + A]: Passive -> FixStand, Velocity_* -> FixSquat, FixSquat -> FixStand\n";
    std::cout << "  [Start + Up/Down/Left/Right]: FixStand -> Velocity_*\n";
    std::cout << "  [L2 + B]: FixStand / FixSquat / Velocity_* -> Passive\n";
    std::cout << "  [Hold RT]: Use boost ranges when configured by the policy\n";
    std::cout << "  [Auto]: FixSquat -> Passive after the squat trajectory finishes\n";

    while (true)
    {
        sleep(1);
    }
    
    return 0;
}
