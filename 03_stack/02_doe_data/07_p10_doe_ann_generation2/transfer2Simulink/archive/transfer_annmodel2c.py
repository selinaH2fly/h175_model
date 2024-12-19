import torch
import torch.nn as nn
import torch.nn.functional as F

from ann_model_class import ANN_Stack_Model

# Load the trained model state
model = ANN_Stack_Model(num_inputs=8, num_outputs=1)
loaded_dict = torch.load('ann_model_cell_voltage.pt')
model.load_state_dict(loaded_dict['model_state_dict'])

# Put the model in evaluation mode (to disable dropout during inference)
model.eval()

# Prepare dummy input and export to ONNX
dummy_input = torch.randn(1, 8)  # Match your input size
torch.onnx.export(
    model,
    dummy_input,
    "ann_model.onnx",
    export_params=True,        # Store the trained parameter weights
    opset_version=11,          # Ensure ONNX opset compatibility
    input_names=["input"],     # Name of the input tensor
    output_names=["output"],   # Name of the output tensor
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}  # Dynamic batch size
)
print("Model successfully exported to ann_model.onnx")