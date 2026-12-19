#include "DataLogger.h"
#include "utils/Go2LoggingTelemetry.h"
#include <unitree/robot/channel/channel_publisher.hpp>
#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

template <typename Pred>
bool wait_until(Pred pred, int max_iters = 100) {
    for (int i = 0; i < max_iters; ++i) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return pred();
}

} // namespace

int main() {
    unitree::robot::ChannelFactory::Instance()->Init(95, "lo");

    const std::string lowcmd_topic = "rt/go2/test_logging_lowcmd";
    const std::string sport_topic = "rt/go2/test_logging_sportmodestate";
    const std::string sim_context_topic = "rt/go2/test_logging_sim_context";

    Go2LoggingTelemetry both(true, true, lowcmd_topic, sport_topic, true, sim_context_topic);
    Go2LoggingTelemetry sport_only(false, true, lowcmd_topic, sport_topic, false, sim_context_topic);
    Go2LoggingTelemetry lowcmd_only(true, false, lowcmd_topic, sport_topic, false, sim_context_topic);

    {
        const auto s0 = both.snapshot();
        assert(s0.lowcmd_sequence == 0);
        assert(s0.sportmodestate_sequence == 0);
        assert(s0.sim_context_sequence == 0);
        assert(s0.sim_context_json.empty());
    }

    unitree::robot::ChannelPublisher<unitree_go::msg::dds_::LowCmd_> lowcmd_pub(lowcmd_topic);
    unitree::robot::ChannelPublisher<unitree_go::msg::dds_::SportModeState_> sport_pub(sport_topic);
    unitree::robot::ChannelPublisher<std_msgs::msg::dds_::String_> sim_context_pub(sim_context_topic);
    lowcmd_pub.InitChannel();
    sport_pub.InitChannel();
    sim_context_pub.InitChannel();

    unitree_go::msg::dds_::SportModeState_ sport_msg{};
    sport_msg.position({1.25f, -0.75f, 0.345f});
    sport_msg.velocity({0.82f, -0.15f, 0.03f});

    const bool got_sport = wait_until([&]() {
        sport_pub.Write(sport_msg);
        const auto s_both = both.snapshot();
        const auto s_only = sport_only.snapshot();
        return s_both.sportmodestate_sequence > 0 && s_only.sportmodestate_sequence > 0;
    });
    assert(got_sport);

    {
        const auto s_both = both.snapshot();
        const auto s_low = lowcmd_only.snapshot();
        assert(s_both.lowcmd_sequence == 0);
        assert(s_low.sportmodestate_sequence == 0);
        assert(near(s_both.sportmodestate.position()[0], 1.25f));
        assert(near(s_both.sportmodestate.position()[1], -0.75f));
        assert(near(s_both.sportmodestate.position()[2], 0.345f));
        assert(near(s_both.sportmodestate.velocity()[0], 0.82f));
        assert(near(s_both.sportmodestate.velocity()[1], -0.15f));
        assert(near(s_both.sportmodestate.velocity()[2], 0.03f));
        const float age_ms = std::chrono::duration<float, std::milli>(
            Go2LoggingTelemetry::Clock::now() - s_both.sportmodestate_received).count();
        assert(age_ms >= 0.0f && age_ms <= 100.0f);
    }

    unitree_go::msg::dds_::LowCmd_ lowcmd_msg{};
    lowcmd_msg.motor_cmd()[0].q(0.42f);

    const bool got_lowcmd = wait_until([&]() {
        lowcmd_pub.Write(lowcmd_msg);
        const auto s_both = both.snapshot();
        const auto s_low = lowcmd_only.snapshot();
        return s_both.lowcmd_sequence > 0 && s_low.lowcmd_sequence > 0;
    });
    assert(got_lowcmd);

    {
        const auto s_both = both.snapshot();
        const auto s_sport = sport_only.snapshot();
        assert(near(s_both.lowcmd.motor_cmd()[0].q(), 0.42f));
        assert(s_sport.lowcmd_sequence == 0);
    }

    // Verify rt/go2/sim_context subscription and JSON parsing
    const std::string sim_ctx_payload =
        R"({"simulator":"unitree_mujoco_go2","scene_name":"flat.xml","scene_path":"/tmp/flat.xml","motor_torque_scale":1})";
    std_msgs::msg::dds_::String_ sim_ctx_msg{};
    sim_ctx_msg.data(sim_ctx_payload);

    const bool got_sim_ctx = wait_until([&]() {
        sim_context_pub.Write(sim_ctx_msg);
        return both.snapshot().sim_context_sequence > 0;
    });
    assert(got_sim_ctx);

    {
        const auto s_both = both.snapshot();
        const auto s_sport = sport_only.snapshot();
        assert(s_both.sim_context_sequence > 0);
        assert(s_both.sim_context_json == sim_ctx_payload);
        const float age_ms = std::chrono::duration<float, std::milli>(
            Go2LoggingTelemetry::Clock::now() - s_both.sim_context_received).count();
        assert(age_ms >= 0.0f && age_ms <= 200.0f);
        const auto parsed = nlohmann::json::parse(s_both.sim_context_json);
        assert(parsed["simulator"] == "unitree_mujoco_go2");
        assert(parsed["scene_name"] == "flat.xml");
        assert(s_sport.sim_context_sequence == 0);
        assert(s_sport.sim_context_json.empty());
    }

    // Verify CSV layout for missing row (e.g. real robot) followed by valid MuJoCo row
    const auto tmp_csv = std::filesystem::temp_directory_path() / "go2_logging_telemetry_test.csv";
    std::error_code ec;
    std::filesystem::remove(tmp_csv, ec);
    {
        DataLogger logger(tmp_csv.string());
        const float missing = std::numeric_limits<float>::quiet_NaN();
        logger.add("sportmodestate_valid", "0");
        logger.add("sportmodestate_age_ms", missing);
        logger.add("sportmodestate_seq", "0");
        logger.add("base_pos", std::vector<float>(3, missing));
        logger.add("base_vel", std::vector<float>(3, missing));
        logger.write();

        const auto snap = both.snapshot();
        const float age_ms = std::chrono::duration<float, std::milli>(
            Go2LoggingTelemetry::Clock::now() - snap.sportmodestate_received).count();
        logger.add("sportmodestate_valid", age_ms <= 100.0f ? "1" : "0");
        logger.add("sportmodestate_age_ms", age_ms);
        logger.add("sportmodestate_seq", std::to_string(snap.sportmodestate_sequence));
        logger.add("base_pos", std::vector<float>{
            snap.sportmodestate.position()[0],
            snap.sportmodestate.position()[1],
            snap.sportmodestate.position()[2]});
        logger.add("base_vel", std::vector<float>{
            snap.sportmodestate.velocity()[0],
            snap.sportmodestate.velocity()[1],
            snap.sportmodestate.velocity()[2]});
        logger.write();
    }

    std::ifstream ifs(tmp_csv);
    std::string header, row0, row1;
    assert(std::getline(ifs, header));
    assert(std::getline(ifs, row0));
    assert(std::getline(ifs, row1));
    assert(header == "sportmodestate_valid,sportmodestate_age_ms,sportmodestate_seq,base_pos_0,base_pos_1,base_pos_2,base_vel_0,base_vel_1,base_vel_2");
    assert(row0.rfind("0,", 0) == 0);
    assert(row0.find("nan") != std::string::npos);
    assert(row1.rfind("1,", 0) == 0);
    assert(row1.find("1.2500,-0.7500,0.3450,0.8200,-0.1500,0.0300") != std::string::npos);

    // Verify metadata initial write (sim_context null) and rewrite upon sim_context receipt
    const auto tmp_meta = std::filesystem::path(tmp_csv).replace_extension(".metadata.json");
    std::filesystem::remove(tmp_meta, ec);
    {
        DataLogger meta_logger(tmp_csv.string());
        nlohmann::json meta = {
            {"format_version", 2},
            {"sim_context_topic", sim_context_topic},
            {"sim_context_received", false},
            {"sim_context", nullptr}
        };
        meta_logger.write_metadata(meta);
        {
            std::ifstream mfs(tmp_meta);
            const auto initial_meta = nlohmann::json::parse(mfs);
            assert(initial_meta["sim_context_received"] == false);
            assert(initial_meta["sim_context"].is_null());
        }
        const auto snap = both.snapshot();
        meta["sim_context"] = nlohmann::json::parse(snap.sim_context_json);
        meta["sim_context_received"] = true;
        meta_logger.write_metadata(meta);
        {
            std::ifstream mfs(tmp_meta);
            const auto updated_meta = nlohmann::json::parse(mfs);
            assert(updated_meta["sim_context_received"] == true);
            assert(updated_meta["sim_context"]["scene_name"] == "flat.xml");
            assert(updated_meta["sim_context"]["simulator"] == "unitree_mujoco_go2");
        }
    }
    std::filesystem::remove(tmp_meta, ec);
    std::filesystem::remove(tmp_csv, ec);

    std::cout << "Go2LoggingTelemetry SportModeState/LowCmd/sim_context subscription and CSV layout passed\n";
    return 0;
}
