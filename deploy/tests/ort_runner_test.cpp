#include "isaaclab/algorithms/algorithms.h"
#include <cassert>

int main(int argc, char** argv)
{
    assert(argc == 3);
    const auto dir = std::filesystem::path(argv[1]);
    YAML::Node cfg;
    cfg["onnx_tensorrt"] = std::string(argv[2]) == "tensorrt";
    if (std::string(argv[2]) == "cuda") cfg["onnx_cuda"] = true;
    isaaclab::OrtRunner runner((dir / "recurrent.onnx").string(), cfg);
    const std::unordered_map<std::string, std::vector<float>> obs{{"obs", std::vector<float>(12, 0.0f)}};
    auto check_action = [](const std::vector<float>& action, float expected) {
        assert(action.size() == 12);
        for (float value : action) assert(std::abs(value - expected) < 1e-5f);
    };
    check_action(runner.act(obs), 1.0f);
    check_action(runner.act(obs), 2.0f);
    // Startup and repeated warmup must not leak actions or hidden state into control.
    for (int i = 0; i < 2; ++i)
    {
        runner.warmup();
        check_action(runner.get_action(), 0.0f);
        assert(std::isnan(runner.last_onnx_inference_ms()));
        check_action(runner.act(obs), 1.0f);
    }
    auto invalid = obs;
    invalid.at("obs").pop_back();
    bool rejected = false;
    try { runner.act(invalid); } catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);

    isaaclab::OrtRunner skill((dir / "skill.onnx").string(), cfg);
    assert(skill.model_metadata("expert_order").value_or("") == R"(["mixed","stairs","climb","fast"])");
    assert(skill.output_size("expert_weights").value_or(0) == 4);
    skill.warmup();
    auto history = std::vector<float>(450, 0.0f);
    for (size_t i = 32; i < 60; i += 3) history[i] = -1.0f;
    const auto outputs = skill.forward({{"history", history},
                                        {"height_map", std::vector<float>(374, 0.0f)}});
    check_action(outputs.at("actions"), 0.0f);
    assert(outputs.at("expert_weights").size() == 4);
    for (float w : outputs.at("expert_weights")) assert(std::abs(w - 0.25f) < 1e-4f);
    const auto providers = Ort::GetAvailableProviders();
    if (cfg["onnx_tensorrt"].as<bool>() &&
        std::find(providers.begin(), providers.end(), "TensorrtExecutionProvider") != providers.end())
    {
        bool cached = false;
        for (const auto& entry : std::filesystem::directory_iterator(dir / "trt_cache"))
            cached |= entry.path().extension() == ".engine";
        assert(cached);
    }

    // A bad warmup must propagate to startup instead of permitting an uncompiled policy switch.
    isaaclab::OrtRunner bad((dir / "nonfinite.onnx").string());
    rejected = false;
    try { bad.warmup(); } catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
    check_action(bad.get_action(), 0.0f);
    assert(std::isnan(bad.last_onnx_inference_ms()));
}
