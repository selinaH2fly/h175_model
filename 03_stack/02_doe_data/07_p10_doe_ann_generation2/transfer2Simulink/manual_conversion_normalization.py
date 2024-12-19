import torch
import numpy as np
from class_ann_model import ANN_Stack_Model
def export_model_to_c(model, input_size, input_mean, input_std, target_mean, target_std, output_file):
    """
    Converts a PyTorch ANN model to a standalone C implementation with input/output normalization.

    Args:
        model (torch.nn.Module): The PyTorch model to convert.
        input_size (int): The size of the input vector.
        input_mean (numpy.ndarray): Mean of input data.
        input_std (numpy.ndarray): Standard deviation of input data.
        target_mean (float): Mean of target data.
        target_std (float): Standard deviation of target data.
        output_file (str): File name for the generated C file.
    """
    # Open the output file for writing
    with open(output_file, "w") as f:
        # Write the header for the C file
        f.write("#include <math.h>\n\n")
        f.write("// Forward function for ANN model with normalization\n")
        f.write(f"void forward(float input[{input_size}], float output[{model.fc3.out_features}]) {{\n")
        
        # Declare normalization constants
        f.write("\n    // Normalization parameters\n")
        f.write(f"    float input_mean[{input_size}] = {{")
        f.write(", ".join([f"{mean:.6f}" for mean in input_mean]))
        f.write("};\n")

        f.write(f"    float input_std[{input_size}] = {{")
        f.write(", ".join([f"{std:.6f}" for std in input_std]))
        f.write("};\n")

        f.write(f"    float target_mean = {target_mean:.6f};\n")
        f.write(f"    float target_std = {target_std:.6f};\n")
        
        # Normalize the inputs
        f.write("\n    // Normalize input\n")
        f.write(f"    float normalized_input[{input_size}];\n")
        for i in range(input_size):
            f.write(f"    normalized_input[{i}] = (input[{i}] - input_mean[{i}]) / input_std[{i}];\n")

        # Initialize intermediate arrays for hidden layers
        f.write(f"\n    float hidden1[{model.fc1.out_features}];\n")
        f.write(f"    float hidden2[{model.fc2.out_features}];\n")
        
        # Write the forward pass computation for each layer
        # Layer 1: fc1 + ReLU
        f.write("\n    // Layer 1: Fully Connected + ReLU\n")
        fc1_weights = model.fc1.weight.detach().numpy()
        fc1_biases = model.fc1.bias.detach().numpy()
        for i in range(fc1_weights.shape[0]):
            f.write(f"    hidden1[{i}] = {fc1_biases[i]:.6f}")
            for j in range(fc1_weights.shape[1]):
                f.write(f" + normalized_input[{j}] * {fc1_weights[i, j]:.6f}")
            f.write(";\n")
            f.write(f"    hidden1[{i}] = fmax(0, hidden1[{i}]); // ReLU\n")
        
        # Layer 2: fc2 + ReLU
        f.write("\n    // Layer 2: Fully Connected + ReLU\n")
        fc2_weights = model.fc2.weight.detach().numpy()
        fc2_biases = model.fc2.bias.detach().numpy()
        for i in range(fc2_weights.shape[0]):
            f.write(f"    hidden2[{i}] = {fc2_biases[i]:.6f}")
            for j in range(fc2_weights.shape[1]):
                f.write(f" + hidden1[{j}] * {fc2_weights[i, j]:.6f}")
            f.write(";\n")
            f.write(f"    hidden2[{i}] = fmax(0, hidden2[{i}]); // ReLU\n")
        
        # Layer 3: fc3 (Output layer, no activation)
        f.write("\n    // Layer 3: Fully Connected\n")
        fc3_weights = model.fc3.weight.detach().numpy()
        fc3_biases = model.fc3.bias.detach().numpy()
        for i in range(fc3_weights.shape[0]):
            f.write(f"    output[{i}] = {fc3_biases[i]:.6f}")
            for j in range(fc3_weights.shape[1]):
                f.write(f" + hidden2[{j}] * {fc3_weights[i, j]:.6f}")
            f.write(";\n")

        # Denormalize the output
        f.write("\n    // Denormalize output\n")
        for i in range(fc3_weights.shape[0]):
            f.write(f"    output[{i}] = output[{i}] * target_std + target_mean;\n")

        # Close the function
        f.write("}\n")
    print(f"C code has been written to {output_file}")

# Load the saved model
loaded_dict = torch.load("ann_model_cell_voltage.pt")
model = ANN_Stack_Model(num_inputs=8, num_outputs=1, hidden_layer_sizes=[64, 64], dropout_prob=0.3)
model.load_state_dict(loaded_dict["model_state_dict"])

# Extract normalization parameters
input_data_mean = loaded_dict['input_data_mean'].numpy()
input_data_std = loaded_dict['input_data_std'].numpy()
target_data_mean = loaded_dict['target_data_mean'].item()
target_data_std = loaded_dict['target_data_std'].item()

# Export the model to C with normalization
export_model_to_c(model, input_size=10, input_mean=input_data_mean, 
                  input_std=input_data_std, target_mean=target_data_mean, 
                  target_std=target_data_std, output_file="ann_model_normalization.c")
