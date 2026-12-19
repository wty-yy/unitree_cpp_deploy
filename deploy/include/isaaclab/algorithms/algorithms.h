// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "onnxruntime_cxx_api.h"
#include <yaml-cpp/yaml.h>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <map>
#include <optional>
#include <unordered_map>
#include <string>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace isaaclab
{

class Algorithms
{
public:
    virtual ~Algorithms() = default;
    virtual void reset() {}
    virtual void warmup(int /*iterations*/ = 2) {}
    virtual std::vector<float> act(std::unordered_map<std::string, std::vector<float>> obs) = 0;
    virtual std::map<std::string, std::vector<float>> forward(std::unordered_map<std::string, std::vector<float>> obs) { return {}; }
    virtual std::optional<std::string> model_metadata(const std::string& /*key*/) const { return std::nullopt; }
    virtual std::optional<std::size_t> output_size(const std::string& /*name*/) const { return std::nullopt; }
    virtual std::vector<std::string> active_execution_providers() const { return {}; }
    virtual std::string precision() const { return "fp32"; }
    
    std::vector<float> get_action()
    {
        std::lock_guard<std::mutex> lock(act_mtx_);
        return action;
    }
    
    // Read on the policy thread and published through its logging snapshot.
    double last_onnx_inference_ms() const { return last_onnx_inference_ms_; }

    std::vector<float> action;
protected:
    std::mutex act_mtx_;
    double last_onnx_inference_ms_ = std::numeric_limits<double>::quiet_NaN();
};

class OrtRunner : public Algorithms
{
public:
    OrtRunner(std::string model_path, const YAML::Node& cfg = YAML::Node())
        : model_path_(std::move(model_path))
    {
        // Init Model
        env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "onnx_model");
        session_options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
        session_options.SetIntraOpNumThreads(1);
        session_options.SetInterOpNumThreads(1);
        configure_providers(cfg);

        session = std::make_unique<Ort::Session>(env, model_path_.c_str(), session_options);

        // Dynamic input detection
        size_t num_inputs = session->GetInputCount();
        for (size_t i = 0; i < num_inputs; ++i) {
            Ort::TypeInfo input_type = session->GetInputTypeInfo(i);
            input_shapes.push_back(input_type.GetTensorTypeAndShapeInfo().GetShape());
            auto input_name = session->GetInputNameAllocated(i, allocator);
            input_names_strings.push_back(input_name.get());
        }
        for (const auto& name : input_names_strings) {
            input_names.push_back(name.c_str());
        }
        const bool is_skill_moe = input_names_strings.size() == 2 &&
            std::find(input_names_strings.begin(), input_names_strings.end(), "history") != input_names_strings.end() &&
            std::find(input_names_strings.begin(), input_names_strings.end(), "height_map") != input_names_strings.end();
        // Native Skill-MoE exports allow a symbolic batch; deployment runs one robot.
        for (auto& shape : input_shapes) {
            if (is_skill_moe && !shape.empty() && shape[0] == -1) shape[0] = 1;
            size_t size = 1;
            for (const auto& dim : shape) {
                if (dim <= 0) throw std::runtime_error("Deployment requires fixed positive ONNX dimensions.");
                size *= dim;
            }
            input_sizes.push_back(size);
        }
        auto image_input = std::find(input_names_strings.begin(), input_names_strings.end(), "depth");
        if (image_input == input_names_strings.end())
            image_input = std::find(input_names_strings.begin(), input_names_strings.end(), "height_map");
        if (image_input != input_names_strings.end()) {
            const bool is_router = *image_input == "height_map" && !is_skill_moe;
            const auto channels = session->GetModelMetadata().LookupCustomMetadataMapAllocated("image_channel_names", allocator);
            // Native Skill-MoE exports describe channel semantics in config.yaml.
            if ((!channels && !is_skill_moe) ||
                (channels && std::string(channels.get()) != "relative_elevation,missing_mask"))
                throw std::runtime_error("Height-map policy requires relative_elevation,missing_mask metadata.");
            const auto& image_shape = input_shapes[std::distance(input_names_strings.begin(), image_input)];
            if (image_shape != std::vector<int64_t>{1, 2, 17, 11} && image_shape != std::vector<int64_t>{1, 2, 9, 11})
                throw std::runtime_error("Height-map ONNX depth must have shape [1,2,17,11] or [1,2,9,11].");
            // Router state stacks [router, mixed, climb, stairs] before the LSTM axes.
            std::vector<int64_t> state_shape = is_router
                ? std::vector<int64_t>{4, 2, 1, 256} : std::vector<int64_t>{2, 1, 256};
            if (is_router) {
                const auto hidden = std::find(input_names_strings.begin(), input_names_strings.end(), "h_in");
                // All-MLP routers retain one dummy state value per actor for a stable interface.
                if (hidden != input_names_strings.end() &&
                    input_shapes[std::distance(input_names_strings.begin(), hidden)] == std::vector<int64_t>{4, 1, 1, 1})
                    state_shape = {4, 1, 1, 1};
            }
            std::map<std::string, std::vector<int64_t>> expected{
                {"single_obs", {1, 45}}, {*image_input, image_shape}, {"obs_history_in", {1, 450}}
            };
            if (is_skill_moe) expected = {{"history", {1, 450}}, {"height_map", image_shape}};
            // MLP fusion retains observation history without LSTM hidden/cell inputs.
            if (is_router || std::find(input_names_strings.begin(), input_names_strings.end(), "h_in") != input_names_strings.end() ||
                std::find(input_names_strings.begin(), input_names_strings.end(), "c_in") != input_names_strings.end()) {
                expected.emplace("h_in", state_shape);
                expected.emplace("c_in", state_shape);
            }
            if (input_names_strings.size() != expected.size())
                throw std::runtime_error("Unexpected height-map policy inputs.");
            for (size_t i = 0; i < input_names_strings.size(); ++i) {
                const auto shape = expected.find(input_names_strings[i]);
                if (shape == expected.end() || shape->second != input_shapes[i])
                    throw std::runtime_error("Unexpected height-map input shape: " + input_names_strings[i]);
            }
        }

        // Dynamic output detection
        size_t num_outputs = session->GetOutputCount();
        output_names_strings.reserve(num_outputs);
        output_names.reserve(num_outputs);

        for(size_t i = 0; i < num_outputs; i++) {
            auto name = session->GetOutputNameAllocated(i, allocator);
            output_names_strings.push_back(name.get());
            const auto out_type = session->GetOutputTypeInfo(i);
            const auto out_shape = out_type.GetTensorTypeAndShapeInfo().GetShape();
            if (out_shape.size() == 2 && out_shape[1] > 0) {
                output_sizes_[output_names_strings.back()] = static_cast<std::size_t>(out_shape[1]);
            } else if (out_shape.size() == 1 && out_shape[0] > 0) {
                output_sizes_[output_names_strings.back()] = static_cast<std::size_t>(out_shape[0]);
            }
        }
        
        for(size_t i = 0; i < num_outputs; i++) {
            output_names.push_back(output_names_strings[i].c_str());
        }

        if (is_skill_moe) {
            if (output_names_strings != std::vector<std::string>{"actions"} &&
                output_names_strings != std::vector<std::string>{"actions", "expert_weights"} &&
                output_names_strings != std::vector<std::string>{"actions", "router_weights"})
                throw std::runtime_error("Skill-MoE requires actions and optional expert_weights/router_weights outputs.");
            const auto type = session->GetOutputTypeInfo(0);
            const auto tensor = type.GetTensorTypeAndShapeInfo();
            const auto shape = tensor.GetShape();
            if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape.size() != 2 ||
                (shape[0] != 1 && shape[0] != -1) || shape[1] != 12)
                throw std::runtime_error("Skill-MoE actions must have shape [batch,12] and float type.");
            if (num_outputs == 2) {
                const auto weights_type = session->GetOutputTypeInfo(1);
                const auto weights_tensor = weights_type.GetTensorTypeAndShapeInfo();
                const auto weights_shape = weights_tensor.GetShape();
                if (weights_tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                    weights_shape.size() != 2 || weights_shape[0] != shape[0] || weights_shape[1] <= 0)
                    throw std::runtime_error("Skill-MoE " + output_names_strings[1] + " must have shape [batch,experts] and float type.");
            }
            for (size_t i = 0; i < num_inputs; ++i) {
                const auto input_type = session->GetInputTypeInfo(i);
                if (input_type.GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                    throw std::runtime_error("Skill-MoE inputs must have float type.");
            }
        }

        // Find "actions" output shape for compatibility
        bool action_found = false;
        for(size_t i=0; i<num_outputs; i++) {
             if(output_names_strings[i] == "actions") {
                 auto output_type = session->GetOutputTypeInfo(i);
                 output_shape = output_type.GetTensorTypeAndShapeInfo().GetShape();
                 action.resize(output_shape[1]);
                 action_found = true;
                 break;
             }
        }
        if (!action_found && num_outputs > 0) {
             auto output_type = session->GetOutputTypeInfo(0);
             output_shape = output_type.GetTensorTypeAndShapeInfo().GetShape();
             action.resize(output_shape[1]);
        }
        for (size_t i = 0; i < input_names_strings.size(); ++i) {
            const auto& name = input_names_strings[i];
            if (name == "obs_history_in" || name == "h_in" || name == "c_in") {
                auto output = name.substr(0, name.size() - 3) + "_out";
                if (std::find(output_names_strings.begin(), output_names_strings.end(), output) == output_names_strings.end())
                    throw std::runtime_error("Missing recurrent output: " + output);
                recurrent_state_[name].resize(input_sizes[i], 0.0f);
            }
        }
    }

    void reset() override
    {
        for (auto& state : recurrent_state_) std::fill(state.second.begin(), state.second.end(), 0.0f);
        last_onnx_inference_ms_ = std::numeric_limits<double>::quiet_NaN();
        std::lock_guard<std::mutex> lock(act_mtx_);
        std::fill(action.begin(), action.end(), 0.0f);
    }

    // TensorRT can build dynamic-shape engines on the first Run, not at session creation.
    // Warm up without sensors, then discard all synthetic actions and recurrent state.
    void warmup(int iterations = 2) override
    {
        std::unordered_map<std::string, std::vector<float>> obs;
        for (size_t i = 0; i < input_names_strings.size(); ++i)
            obs.emplace(input_names_strings[i], std::vector<float>(input_sizes[i], 0.0f));
        // Skill-MoE's gravity history contains ten consecutive xyz frames in
        // [30,60). Seed upright gravity to keep its foot transform well defined.
        if (obs.count("history") && obs.count("height_map"))
        {
            for (size_t i = 32; i < 60; i += 3) obs.at("history")[i] = -1.0f;
        }

        const auto start = std::chrono::steady_clock::now();
        reset();
        try {
            for (int i = 0; i < iterations; ++i) OrtRunner::forward(obs);
        } catch (...) {
            reset();
            throw;
        }
        reset();
        std::cout << "OrtRunner: warmup " << model_path_ << " iterations=" << iterations
                  << " total_ms=" << std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start).count() << std::endl;
    }

    std::optional<std::string> model_metadata(const std::string& key) const override
    {
        if (!session) return std::nullopt;
        Ort::AllocatorWithDefaultOptions local_allocator;
        const auto value = session->GetModelMetadata().LookupCustomMetadataMapAllocated(key.c_str(), local_allocator);
        if (!value) return std::nullopt;
        return std::string(value.get());
    }

    std::optional<std::size_t> output_size(const std::string& name) const override
    {
        const auto it = output_sizes_.find(name);
        if (it == output_sizes_.end()) return std::nullopt;
        return it->second;
    }

    std::vector<std::string> active_execution_providers() const override
    {
        return active_execution_providers_;
    }

    std::string precision() const override
    {
        return precision_;
    }

    std::vector<float> act(std::unordered_map<std::string, std::vector<float>> obs) override
    {
        auto results = forward(obs);
        if (results.count("actions")) {
            return results["actions"];
        } else if (!results.empty()) {
            return results.begin()->second;
        }
        return {};
    }

    std::map<std::string, std::vector<float>> forward(std::unordered_map<std::string, std::vector<float>> obs) override
    {
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
        for (const auto& state : recurrent_state_) obs[state.first] = state.second;

        // Make sure all model input names exist in obs
        for (const auto& name : input_names_strings) {
            if (obs.find(name) == obs.end()) {
                throw std::runtime_error("Input name '" + name + "' not found in observations.");
            }
        }

        // Create input tensors in model input order
        std::vector<Ort::Value> input_tensors;
        for(size_t i = 0; i < input_names.size(); ++i)
        {
            auto& input_data = obs.at(input_names_strings[i]);
            if (input_data.size() != static_cast<size_t>(input_sizes[i]) ||
                !std::all_of(input_data.begin(), input_data.end(), [](float value) { return std::isfinite(value); }))
                throw std::runtime_error("Invalid ONNX input: " + input_names_strings[i]);
            auto input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_sizes[i], input_shapes[i].data(), input_shapes[i].size());
            input_tensors.push_back(std::move(input_tensor));
        }

        const auto inference_start = std::chrono::steady_clock::now();
        auto output_tensors = session->Run(Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(), input_tensors.size(), output_names.data(), output_names.size());
        last_onnx_inference_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - inference_start).count();
        
        std::map<std::string, std::vector<float>> results;
        for(size_t i=0; i<output_tensors.size(); i++) {
            auto type_info = output_tensors[i].GetTensorTypeAndShapeInfo();
            auto shape = type_info.GetShape();
            size_t count = 1;
            for(auto s : shape) count *= s;
            
            std::vector<float> val;
            if (type_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                const auto data = output_tensors[i].GetTensorData<float>();
                val.assign(data, data + count);
            } else if (output_names_strings[i] == "selected_id" &&
                       type_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
                const auto data = output_tensors[i].GetTensorData<int64_t>();
                val.assign(data, data + count);
            } else {
                throw std::runtime_error("Unsupported ONNX output type: " + output_names_strings[i]);
            }
            if (!std::all_of(val.begin(), val.end(), [](float value) { return std::isfinite(value); }))
                throw std::runtime_error("Non-finite ONNX output: " + output_names_strings[i]);
            results[output_names_strings[i]] = val;
        }
        for (auto& state : recurrent_state_) {
            const auto& next = results.at(state.first.substr(0, state.first.size() - 3) + "_out");
            if (next.size() != state.second.size()) throw std::runtime_error("Recurrent state shape mismatch.");
            state.second = next;
        }
        
        if(results.count("actions")) {
             std::lock_guard<std::mutex> lock(act_mtx_);
             action = results["actions"];
        }
        
        return results;
    }

private:
    void configure_providers(const YAML::Node& cfg)
    {
        active_execution_providers_.clear();
        const bool enable_tensorrt = cfg["onnx_tensorrt"].as<bool>(true);
        const bool enable_cuda = cfg["onnx_cuda"].as<bool>(enable_tensorrt);
        const int device_id = cfg["onnx_cuda_device"].as<int>(0);
        const auto providers = Ort::GetAvailableProviders();
        auto available = [&](const char* name) {
            return std::find(providers.begin(), providers.end(), name) != providers.end();
        };
        auto append = [&](OrtStatus* status, const char* provider) {
            if (!status) return true;
            std::cerr << "OrtRunner: " << provider << " unavailable: "
                      << Ort::GetApi().GetErrorMessage(status) << std::endl;
            Ort::GetApi().ReleaseStatus(status);
            return false;
        };

        bool tensorrt = false;
        if (enable_tensorrt && available("TensorrtExecutionProvider"))
        {
            const auto cache = (std::filesystem::absolute(model_path_).parent_path() / "trt_cache").string();
            std::filesystem::create_directories(cache);
            OrtTensorRTProviderOptions options{};
            options.device_id = device_id;
            options.trt_max_partition_iterations = 1000;
            options.trt_min_subgraph_size = 1;
            options.trt_max_workspace_size = 1ULL << 30;
            options.trt_fp16_enable = 0;
            options.trt_int8_enable = 0;
            options.trt_engine_cache_enable = 1;
            options.trt_engine_cache_path = cache.c_str();
            tensorrt = append(Ort::GetApi().SessionOptionsAppendExecutionProvider_TensorRT(
                session_options, &options), "TensorRT");
        }
        if (enable_tensorrt && !tensorrt)
            std::cerr << "OrtRunner: requested TensorRT could not be enabled for " << model_path_ << std::endl;

        // TensorRT handles supported subgraphs, followed by CUDA and the default CPU provider.
        bool cuda = false;
        if (enable_cuda && available("CUDAExecutionProvider"))
        {
            OrtCUDAProviderOptions options{};
            options.device_id = device_id;
            cuda = append(Ort::GetApi().SessionOptionsAppendExecutionProvider_CUDA(
                session_options, &options), "CUDA");
        }
        if (enable_cuda && !cuda)
            std::cerr << "OrtRunner: requested CUDA could not be enabled for " << model_path_ << std::endl;
        if (tensorrt) active_execution_providers_.push_back("TensorRT");
        if (cuda) active_execution_providers_.push_back("CUDA");
        active_execution_providers_.push_back("CPU");
        std::cout << "OrtRunner: " << model_path_ << " registered execution providers: "
                  << (tensorrt ? "TensorRT > " : "") << (cuda ? "CUDA > " : "") << "CPU" << std::endl;
    }

    std::string model_path_;
    std::vector<std::string> active_execution_providers_;
    std::string precision_ = "fp32";
    std::unordered_map<std::string, std::vector<float>> recurrent_state_;
    Ort::Env env;
    Ort::SessionOptions session_options;
    std::unique_ptr<Ort::Session> session;
    Ort::AllocatorWithDefaultOptions allocator;

    std::vector<const char*> input_names;
    std::vector<std::string> input_names_strings;
    std::vector<const char*> output_names;
    std::vector<std::string> output_names_strings;
    std::unordered_map<std::string, std::size_t> output_sizes_;

    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<int64_t> input_sizes;
    std::vector<int64_t> output_shape;
};

};
