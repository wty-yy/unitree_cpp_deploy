#include "utils/PolicySelectionPublisher.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

int main()
{
    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         ("go2_policy_selection_test_" + std::to_string(getpid()));
    std::filesystem::create_directories(tmp_dir);
    const auto router_yaml = tmp_dir / "router.yaml";
    {
        std::ofstream out(router_yaml);
        out << "expert_order: [mixed, stairs]\n";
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

    // 3. Priority 3: fallback to generic indices when only weights dim exists.
    {
        std::string warn;
        const auto res = utils::resolve_expert_order(std::nullopt, tmp_dir / "missing.yaml", 4, &warn);
        assert(warn.empty());
        assert(res.source == "fallback_indices");
        assert((res.names == std::vector<std::string>{"expert_0", "expert_1", "expert_2", "expert_3"}));
    }

    // 4. Payload builder accepts expert_weights and emits both expert_weights & router_weights.
    {
        const std::vector<std::string> names{"mixed", "stairs", "climb", "fast"};
        const auto p1 = utils::build_policy_selection_payload(
            names, {{"actions", {0.0f}}, {"expert_weights", {0.1f, 0.2f, 0.5f, 0.2f}}});
        assert(p1.has_value());
        assert(p1->at("active") == true);
        assert(p1->at("selected_id") == 2);
        assert(p1->at("selected_name") == "climb");
        assert(p1->at("expert_weights").size() == 4);
        assert(p1->at("router_weights").size() == 4);

        const auto p2 = utils::build_policy_selection_payload(
            names, {{"router_weights", {0.1f, 0.1f, 0.1f, 0.7f}}});
        assert(p2.has_value());
        assert(p2->at("selected_id") == 3);
        assert(p2->at("selected_name") == "fast");
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "PASS: Go2 policy_selection_test (ONNX metadata, router.yaml, fallback, payload)" << std::endl;
    return 0;
}
