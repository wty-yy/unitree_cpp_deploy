#include "utils/ExternalVelocity.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>

int main()
{
    using namespace robot_automation;
    static_assert(MotionRecording::kMaxSamples == 2048);
    auto& recorder = MotionRecording::instance();
    recorder.state("Passive");
    recorder.state("Passive");
    assert(recorder.batch(0)["samples"].size() == 1);
    // Up to kMaxSamples (2048) must be retained without eviction.
    for (int i = 0; i < 1000; ++i)
        recorder.command("Velocity_Up", i + 1, {1.f, -.2f, .3f}, "external", 2);
    const auto mid_batch = recorder.batch(1);
    assert(mid_batch["schema_version"] == 1);
    assert(mid_batch["samples"].size() == 64);
    assert(mid_batch["missed"].get<int>() == 0 && mid_batch["more"] == true);
    assert(mid_batch["samples"][0]["sequence"].get<std::uint64_t>() == 2);

    // Exceeding kMaxSamples (1 state + 2200 commands = 2201 > 2048) evicts the oldest 153 samples.
    for (int i = 1000; i < 2200; ++i)
        recorder.command("Velocity_Up", i + 1, {1.f, -.2f, .3f}, "external", 2);
    const auto batch = recorder.batch(1);
    assert(batch["schema_version"] == 1);
    assert(batch["samples"].size() == 64);
    assert(batch["missed"].get<int>() == 152 && batch["more"] == true);
    const auto sample = batch["samples"][0];
    assert(sample["sequence"].get<std::uint64_t>() == 154);
    assert(sample["velocity"] == nlohmann::json::array({1.f, -.2f, .3f}));
    assert(sample["source"] == "external" && sample["boost"] == 2);
    assert(sample["timestamp_ns"].get<std::int64_t>() > 0);
    assert(sample["monotonic_ns"].get<std::int64_t>() > 0);
    assert(!sample.contains("onnx_inference_ms"));
    assert(!sample.contains("policy_step_ms"));
    assert(!sample.contains("height_map_ready"));
    assert(recorder.batch(batch["cursor"])["samples"][0]["sequence"] == batch["cursor"].get<int>() + 1);
    assert(recorder.batch(2201)["samples"].empty());
    assert(recorder.batch(2201)["more"] == false);
    assert(batch.dump().size() < 65536);

    auto& bridge = ExternalVelocity::instance();
    bridge.update("Velocity_Up", false, true);
    const auto seq_after_state = recorder.batch(2201)["cursor"].get<std::uint64_t>();
    assert(seq_after_state == 2202);
    // Repeated update() with unchanged state must not emit duplicate state samples.
    bridge.update("Velocity_Up", false, true);
    bridge.update("Velocity_Up", false, true);
    assert(recorder.batch(seq_after_state)["samples"].empty());
    assert(bridge.set_ranges({{{-2,2},{-1,1},{-3,3}}}, false));
    const std::string owner(32, 'a');
    assert(bridge.handle({{"type","arm"},{"session",owner},{"sent_mono_s",ExternalVelocity::now()}})["ok"] == true);
    const auto before = bridge.handle({{"type","status"},{"session",owner}});
    const auto read = bridge.handle({{"type","recording_batch"},{"after",0},{"request_id","read-only"}});
    assert(read["ok"] == true && read["request_id"] == "read-only" && read["owns_lease"] == false);
    assert(read["motion"]["missed"].get<int>() == 0);
    const auto info = bridge.handle({{"type","recording_info"},{"request_id","info-1"}});
    assert(info["ok"] == true && info["request_id"] == "info-1" && info["owns_lease"] == false);
    assert(info["motion"]["pid"] == getpid());
    assert(info["motion"]["stream_id"] == read["motion"]["stream_id"]);
    const auto bad_read = bridge.handle({{"type","recording_batch"},{"after","invalid"},{"request_id","bad"}});
    assert(bad_read["ok"] == false && bad_read["request_id"] == "bad");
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

    // Policy runtime metadata (execution_providers, precision, has_height_map)
    const auto rev_before_unknown = recorder.info()["policy_revision"].get<std::uint64_t>();
    recorder.policy_runtime("Unknown_State", {"CPU"}, "fp32", false);
    assert(recorder.info()["policy_revision"].get<std::uint64_t>() == rev_before_unknown);
    assert(!recorder.info()["policies"].contains("Unknown_State"));

    recorder.policy_runtime("Velocity_Down", {"TensorRT", "CUDA", "CPU"}, "fp32", true);
    const auto info_runtime = recorder.info("Velocity_Down");
    assert(info_runtime["schema_version"] == 1);
    assert(info_runtime["policy_revision"].get<std::uint64_t>() == rev_before_unknown + 1);
    assert((info_runtime["policies"]["Velocity_Down"]["execution_providers"] ==
            nlohmann::json::array({"TensorRT", "CUDA", "CPU"})));
    assert(info_runtime["policies"]["Velocity_Down"]["precision"] == "fp32");
    assert(info_runtime["policies"]["Velocity_Down"]["has_height_map"] == true);
    const auto summary_runtime = bridge.handle({{"type", "recording_info"}});
    assert(summary_runtime["ok"] == true);
    assert((summary_runtime["motion"]["policies"]["Velocity_Down"]["execution_providers"] ==
            nlohmann::json::array({"TensorRT", "CUDA", "CPU"})));
    assert(summary_runtime["motion"]["policies"]["Velocity_Down"]["precision"] == "fp32");
    assert(summary_runtime["motion"]["policies"]["Velocity_Down"]["has_height_map"] == true);

    recorder.policy("Velocity_Up", "/tmp/blind_policy", "fsm: 1\n", "deploy: 1\n");
    recorder.policy_runtime("Velocity_Up", {"CPU"}, "fp32", false);
    const auto info_blind = recorder.info("Velocity_Up");
    assert((info_blind["policies"]["Velocity_Up"]["execution_providers"] ==
            nlohmann::json::array({"CPU"})));
    assert(info_blind["policies"]["Velocity_Up"]["precision"] == "fp32");
    assert(info_blind["policies"]["Velocity_Up"]["has_height_map"] == false);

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
                     extracted.weights, extracted.selected_id,
                     3.2414, 3.8126, std::optional<bool>(true));
    recorder.command("Velocity_Up", 11, {0.2f, 0.0f, 0.0f}, "joystick", 0, 0.02f);
    recorder.command("Velocity_Down", 12, {0.1f, 0.0f, 0.0f}, "joystick", 0, 0.02f,
                     {}, -1, -0.0, 0.0, std::optional<bool>(false));
    recorder.command("Velocity_Down", 13, {0.0f, 0.0f, 0.0f}, "joystick", 0, 0.02f,
                     {}, -1, std::numeric_limits<double>::quiet_NaN(), -0.001, std::nullopt);
    recorder.command("Velocity_Down", 14, {0.0f, 0.0f, 0.0f}, "joystick", 0, 0.02f,
                     {}, -1, std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity(), std::nullopt);
    const auto expert_batch = recorder.batch(tail_cursor);
    assert(expert_batch["schema_version"] == 1);
    assert(expert_batch["samples"].size() == 5);
    assert(expert_batch["samples"][0]["selected_id"] == 1);
    assert(expert_batch["samples"][0]["expert_weights"].size() == 4);
    assert(expert_batch["samples"][0]["expert_weights"][1] == 0.7512);
    assert(expert_batch["samples"][0]["onnx_inference_ms"] == 3.241);
    assert(expert_batch["samples"][0]["policy_step_ms"] == 3.813);
    assert(expert_batch["samples"][0]["height_map_ready"] == true);

    assert(!expert_batch["samples"][1].contains("expert_weights"));
    assert(!expert_batch["samples"][1].contains("selected_id"));
    assert(!expert_batch["samples"][1].contains("onnx_inference_ms"));
    assert(!expert_batch["samples"][1].contains("policy_step_ms"));
    assert(!expert_batch["samples"][1].contains("height_map_ready"));

    assert(expert_batch["samples"][2]["onnx_inference_ms"] == 0.0);
    assert(!std::signbit(expert_batch["samples"][2]["onnx_inference_ms"].get<double>()));
    assert(expert_batch["samples"][2]["policy_step_ms"] == 0.0);
    assert(expert_batch["samples"][2]["height_map_ready"] == false);

    assert(!expert_batch["samples"][3].contains("onnx_inference_ms"));
    assert(!expert_batch["samples"][3].contains("policy_step_ms"));
    assert(!expert_batch["samples"][3].contains("height_map_ready"));

    assert(!expert_batch["samples"][4].contains("onnx_inference_ms"));
    assert(!expert_batch["samples"][4].contains("policy_step_ms"));
    assert(!expert_batch["samples"][4].contains("height_map_ready"));

    // Realistic 64-frame batch with 4 expert weights + timing stays well under 56000 B.
    std::uint64_t realistic_cursor = expert_batch["cursor"].get<std::uint64_t>();
    for (int i = 0; i < 64; ++i)
        recorder.command("Velocity_Down", 50 + i, {1.2f, 0.0f, -0.15f}, "joystick", 1, 0.02f,
                         extracted.weights, extracted.selected_id, 3.241, 3.812, true);
    const auto realistic_batch = recorder.batch(realistic_cursor);
    assert(realistic_batch["samples"].size() == 64);
    assert(realistic_batch["more"] == false);
    assert(realistic_batch.dump().size() < 56000);

    // Datagram size budget (56000 B guard) splits oversized batches cleanly without losing samples.
    const std::vector<float> many_weights(256, 0.00390625f);
    for (int i = 0; i < 80; ++i)
        recorder.command("Velocity_Down", 200 + i, {0.1f, 0.0f, 0.0f}, "joystick", 0, 0.02f,
                         many_weights, 0, 4.1234, 5.6789, true);
    std::uint64_t large_cursor = realistic_batch["cursor"].get<std::uint64_t>();
    const auto first_large = recorder.batch(large_cursor);
    assert(first_large["schema_version"] == 1);
    assert(!first_large["samples"].empty() && first_large["samples"].size() < 64);
    assert(first_large["more"] == true);
    assert(first_large.dump().size() <= 56000);
    std::size_t recovered = first_large["samples"].size();
    large_cursor = first_large["cursor"].get<std::uint64_t>();
    while (true) {
        const auto next = recorder.batch(large_cursor);
        assert(next.dump().size() <= 56000);
        assert(!next["samples"].empty());
        recovered += next["samples"].size();
        large_cursor = next["cursor"].get<std::uint64_t>();
        if (!next["more"].get<bool>()) break;
    }
    assert(recovered == 80);

    std::cout << "bounded command history, expert weights, timing/runtime metadata, and read-only lease isolation passed\n";
}
