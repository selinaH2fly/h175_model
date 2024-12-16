import torch 
import torch.nn as nn
import torch.nn.functional as F
from ann_model import ANN_Stack_Model

# Load model
loaded_dict = torch.load('ann_model.pth')

# Reinitialize model and optimizer
model = ANN_Stack_Model(nn.Module)
model.load_state_dict(loaded_dict['model_state_dict'])

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])

# Retrieve normalization parameters and metadata
input_data_mean = loaded_dict['input_data_mean']
input_data_std = loaded_dict['input_data_std']
target_data_mean = loaded_dict['target_data_mean']
target_data_std = loaded_dict['target_data_std']
feature_names = loaded_dict['feature_names']
