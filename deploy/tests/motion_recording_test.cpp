#include "utils/ExternalVelocity.h"
#include <cassert>
#include <iostream>

int main()
{
    using namespace robot_automation;
    auto& recorder = MotionRecording::instance();
    recorder.state("Passive");
    recorder.state("Passive");
    assert(recorder.batch(0)["samples"].size() == 1);
    for (int i = 0; i < 600; ++i)
        recorder.command("Velocity_Up", i + 1, {1.f, -.2f, .3f}, "external", 2);
    const auto batch = recorder.batch(1);
    assert(batch["schema_version"] == 1);
    assert(batch["samples"].size() == 64);
    assert(batch["missed"].get<int>() > 0 && batch["more"] == true);
    const auto sample = batch["samples"][0];
    assert(sample["velocity"] == nlohmann::json::array({1.f, -.2f, .3f}));
    assert(sample["source"] == "external" && sample["boost"] == 2);
    assert(sample["timestamp_ns"].get<std::int64_t>() > 0);
    assert(sample["monotonic_ns"].get<std::int64_t>() > 0);
    assert(recorder.batch(batch["cursor"])["samples"][0]["sequence"] == batch["cursor"].get<int>() + 1);
    assert(batch.dump().size() < 65536);

    auto& bridge = ExternalVelocity::instance();
    bridge.update("Velocity_Up", false, true);
    assert(bridge.set_ranges({{{-2,2},{-1,1},{-3,3}}}, false));
    const std::string owner(32, 'a');
    assert(bridge.handle({{"type","arm"},{"session",owner},{"sent_mono_s",ExternalVelocity::now()}})["ok"] == true);
    const auto before = bridge.handle({{"type","status"},{"session",owner}});
    const auto read = bridge.handle({{"type","recording_batch"},{"after",0},{"request_id","read-only"}});
    assert(read["ok"] == true && read["request_id"] == "read-only");
    const auto info = bridge.handle({{"type","recording_info"}});
    assert(info["motion"]["pid"] == getpid());
    assert(info["motion"]["stream_id"] == read["motion"]["stream_id"]);
    const auto after = bridge.handle({{"type","status"},{"session",owner}});
    for (const auto* key : {"armed", "owns_lease", "generation", "velocity", "state"})
        assert(before[key] == after[key]);

    // Expert weights metadata & per-step recording
    recorder.policy("Velocity_Down", "/tmp/skill_moe", "fsm: 1\n", "deploy: 1\n");
    const auto rev_before = recorder.info()["policy_revision"].get<std::uint64_t>();
    recorder.policy_experts("Velocity_Down", {"mixed", "stairs", "climb", "fast"}, "onnx_metadata");
    const auto info_experts = recorder.info("Velocity_Down");
    assert(info_experts["policy_revision"].get<std::uint64_t>() == rev_before + 1);
    assert((info_experts["policies"]["Velocity_Down"]["expert_names"] ==
            nlohmann::json::array({"mixed", "stairs", "climb", "fast"})));
    assert(info_experts["policies"]["Velocity_Down"]["expert_order_source"] == "onnx_metadata");

    const auto extracted = MotionRecording::extract_expert_weights(
        {{"actions", {0.0f}}, {"expert_weights", {0.05f, 0.751234f, 0.15f, 0.048766f}}}, 4);
    assert(extracted.weights.size() == 4 && extracted.selected_id == 1);
    const auto extracted_router = MotionRecording::extract_expert_weights(
        {{"router_weights", {0.2f, 0.8f}}, {"selected_id", {0.0f}}}, 2);
    assert(extracted_router.weights.size() == 2 && extracted_router.selected_id == 0);
    assert(MotionRecording::extract_expert_weights({{"expert_weights", {0.5f, 1.5f}}}, 2).weights.empty());
    assert(MotionRecording::extract_expert_weights({{"expert_weights", {0.5f, 0.5f}}}, 4).weights.empty());

    const auto cursor_before = recorder.batch(0)["cursor"].get<std::uint64_t>();
    std::uint64_t tail_cursor = cursor_before;
    while (true) {
        const auto drain = recorder.batch(tail_cursor);
        tail_cursor = drain["cursor"].get<std::uint64_t>();
        if (!drain["more"].get<bool>()) break;
    }
    recorder.command("Velocity_Down", 10, {0.5f, 0.0f, 0.1f}, "joystick", 0, 0.02f,
                     extracted.weights, extracted.selected_id);
    recorder.command("Velocity_Up", 11, {0.2f, 0.0f, 0.0f}, "joystick", 0, 0.02f);
    const auto expert_batch = recorder.batch(tail_cursor);
    assert(expert_batch["samples"].size() == 2);
    assert(expert_batch["samples"][0]["selected_id"] == 1);
    assert(expert_batch["samples"][0]["expert_weights"].size() == 4);
    assert(expert_batch["samples"][0]["expert_weights"][1] == 0.7512);
    assert(!expert_batch["samples"][1].contains("expert_weights"));
    assert(!expert_batch["samples"][1].contains("selected_id"));

    // Datagram size budget holds even with large expert vectors.
    const std::vector<float> many_weights(32, 0.03125f);
    for (int i = 0; i < 80; ++i)
        recorder.command("Velocity_Down", 100 + i, {0.1f, 0.0f, 0.0f}, "joystick", 0, 0.02f, many_weights, 0);
    const auto large_batch = recorder.batch(expert_batch["cursor"].get<std::uint64_t>());
    assert(large_batch.dump().size() < 65536);
    assert(!large_batch["samples"].empty());

    std::cout << "bounded command history, expert weights recording, and read-only lease isolation passed\n";
}
