#include <onnxruntime/core/session/onnxruntime_cxx_api.h>
#include <vector>
#include <iostream>
#include <numeric>
#include <cmath>

// Function to normalize input
std::vector<float> normalize_input(const std::vector<float>& input, const std::vector<float>& mean, const std::vector<float>& std) {
    std::vector<float> normalized(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        normalized[i] = (input[i] - mean[i]) / std[i];
    }
    return normalized;
}

int main() {
    // Initialize ONNX Runtime
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ANNModel");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);

    // Load the ONNX model
    const char* model_path = "ann_model.onnx";
    Ort::Session session(env, model_path, session_options);

    // Define the input shape and data
    std::vector<int64_t> input_shape = {1, 10}; // Batch size = 1, input features = 10
    std::vector<float> input_data = { /* Your unnormalized input data here */ };
    std::vector<float> input_mean = { /* Retrieve from Python */ };
    std::vector<float> input_std = { /* Retrieve from Python */ };

    // Normalize input data
    input_data = normalize_input(input_data, input_mean, input_std);

    // Create input tensor
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        allocator, input_data.data(), input_data.size(), input_shape.data(), input_shape.size());

    // Prepare output tensor
    auto output_shape = session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    std::vector<float> output_data(output_shape[1]); // Adjust based on output size
    Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
        allocator, output_data.data(), output_data.size(), output_shape.data(), output_shape.size());

    // Run the model
    const char* input_names[] = {"input"};
    const char* output_names[] = {"output"};
    session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, &output_tensor, 1);

    // Print the output
    std::cout << "Model output: ";
    for (const auto& value : output_data) {
        std::cout << value << " ";
    }
    std::cout << std::endl;

    return 0;
}
