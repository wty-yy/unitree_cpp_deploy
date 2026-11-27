#include "utils/PolicySelectionPublisher.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

int main()
{
    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         ("g1_policy_selection_test_" + std::to_string(getpid()));
    std::filesystem::create_directories(tmp_dir);
    const auto router_yaml = tmp_dir / "router.yaml";
    {
        std::ofstream out(router_yaml);
        out << "expert_order:\n  - mixed\n  - stairs\n";
    }

    // 1. Priority 1: ONNX metadata overrides router.yaml.
    {
        std::string warn;
        const auto res = utils::resolve_expert_order(
            std::string(R"(["mixed","stairs","climb","fast"])"), router_yaml, 4, &warn);
        assert(warn.empty());
        assert(res.source == "onnx_metadata");
        assert((res.names == std::vector<std::string>{"mixed", "stairs", "climb", "fast"}));
    }

    // 2. Priority 2: fallback to legacy router.yaml when ONNX metadata absent.
    {
        std::string warn;
        const auto res = utils::resolve_expert_order(std::nullopt, router_yaml, 2, &warn);
        assert(warn.empty());
        assert(res.source == "router_yaml");
        assert((res.names == std::vector<std::string>{"mixed", "stairs"}));
    }

    // 3. Priority 3: fallback to generic indices when only expert_weights dim exists.
    {
        std::string warn;
        const auto res = utils::resolve_expert_order(std::nullopt, tmp_dir / "missing.yaml", 3, &warn);
        assert(warn.empty());
        assert(res.source == "fallback_indices");
        assert((res.names == std::vector<std::string>{"expert_0", "expert_1", "expert_2"}));
    }

    // 4. Dimension mismatch in ONNX metadata warns and falls back cleanly.
    {
        std::string warn;
        const auto res = utils::resolve_expert_order(
            std::string(R"(["mixed","stairs"])"), tmp_dir / "missing.yaml", 4, &warn);
        assert(!warn.empty());
        assert(res.source == "fallback_indices");
        assert(res.names.size() == 4);
    }

    // 5. Payload builder accepts expert_weights (preferred) and legacy router_weights.
    {
        const std::vector<std::string> names{"mixed", "stairs", "climb", "fast"};
        const auto p1 = utils::build_policy_selection_payload(
            names, {{"actions", {0.0f}}, {"expert_weights", {0.1f, 0.6f, 0.2f, 0.1f}}});
        assert(p1.has_value());
        assert(p1->at("active") == true);
        assert(p1->at("selected_id") == 1);
        assert(p1->at("selected_name") == "stairs");
        assert(p1->at("expert_weights").size() == 4);

        const auto p2 = utils::build_policy_selection_payload(
            names, {{"router_weights", {0.05f, 0.05f, 0.8f, 0.1f}}});
        assert(p2.has_value());
        assert(p2->at("selected_id") == 2);
        assert(p2->at("selected_name") == "climb");
    }

    // 6. MotionRecording captures policy_experts and per-step expert_weights cleanly under 64 KiB.
    {
        auto& rec = robot_automation::MotionRecording::instance();
        rec.policy("Velocity_B", tmp_dir.string(), "fsm: 1\n", "deploy: 1\n");
        rec.policy_experts("Velocity_B", {"mixed", "stairs", "climb", "fast"}, "onnx_metadata");
        const auto info = rec.info("Velocity_B");
        assert((info["policies"]["Velocity_B"]["expert_names"] ==
                nlohmann::json::array({"mixed", "stairs", "climb", "fast"})));
        assert(info["policies"]["Velocity_B"]["expert_order_source"] == "onnx_metadata");

        const auto sample_weights = robot_automation::MotionRecording::extract_expert_weights(
            {{"expert_weights", {0.1f, 0.2f, 0.654321f, 0.045679f}}}, 4);
        assert(sample_weights.weights.size() == 4 && sample_weights.selected_id == 2);
        assert(robot_automation::MotionRecording::extract_expert_weights(
            {{"expert_weights", {0.5f, 0.5f}}}, 4).weights.empty());

        rec.command("Velocity_B", 1, {0.4f, 0.0f, -0.1f}, "joystick", 0, 0.02f,
                    sample_weights.weights, sample_weights.selected_id);
        rec.command("Velocity_X", 2, {0.4f, 0.0f, 0.0f}, "joystick", 0, 0.02f);
        const auto batch = rec.batch(0);
        assert(batch["samples"].size() == 2);
        assert(batch["samples"][0]["selected_id"] == 2);
        assert(batch["samples"][0]["expert_weights"][2] == 0.6543);
        assert(!batch["samples"][1].contains("expert_weights"));
        assert(batch.dump().size() < 65536);
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "PASS: G1 policy_selection_test (ONNX metadata, router.yaml, fallback, payload, MotionRecording)" << std::endl;
    return 0;
}
