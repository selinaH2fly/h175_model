import torch
import numpy as np

def export_model_to_c(model, input_size, output_file):
    """
    Converts a PyTorch ANN model to a standalone C implementation.

    Args:
        model (torch.nn.Module): The PyTorch model to convert.
        input_size (int): The size of the input vector.
        output_file (str): File name for the generated C file.
    """
    # Open the output file for writing
    with open(output_file, "w") as f:
        # Write the header for the C file
        f.write("#include <math.h>\n\n")
        f.write("// Forward function for ANN model\n")
        f.write(f"void forward(float input[{input_size}], float output[{model.fc3.out_features}]) {{\n")
        
        # Initialize intermediate arrays for hidden layers
        f.write(f"    float hidden1[{model.fc1.out_features}];\n")
        f.write(f"    float hidden2[{model.fc2.out_features}];\n")
        
        # Write the forward pass computation for each layer
        # Layer 1: fc1 + ReLU
        f.write("    // Layer 1: Fully Connected + ReLU\n")
        fc1_weights = model.fc1.weight.detach().numpy()
        fc1_biases = model.fc1.bias.detach().numpy()
        for i in range(fc1_weights.shape[0]):
            f.write(f"    hidden1[{i}] = {fc1_biases[i]:.6f}")
            for j in range(fc1_weights.shape[1]):
                f.write(f" + input[{j}] * {fc1_weights[i, j]:.6f}")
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
        
        # Close the function
        f.write("}\n")
    print(f"C code has been written to {output_file}")


# Define and load your model
class ANN_Stack_Model(torch.nn.Module):
    def __init__(self, num_inputs=10, num_outputs=10, hidden_layer_sizes=[64, 64], dropout_prob=0.3):
        super(ANN_Stack_Model, self).__init__()
        self.fc1 = torch.nn.Linear(num_inputs, hidden_layer_sizes[0])
        self.fc2 = torch.nn.Linear(hidden_layer_sizes[0], hidden_layer_sizes[1])
        self.fc3 = torch.nn.Linear(hidden_layer_sizes[1], num_outputs)

    def forward(self, x):
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        x = torch.relu(x)
        x = self.fc3(x)
        return x


# Load the saved model state
loaded_dict = torch.load("ann_model_cell_voltage.pt")

# Recreate and load the model
model = ANN_Stack_Model(num_inputs=8, num_outputs=1, hidden_layer_sizes=[64, 64], dropout_prob=0.3)
model.load_state_dict(loaded_dict["model_state_dict"])

# Export the model to a C file
export_model_to_c(model, input_size=8, output_file="ann_model.c")
