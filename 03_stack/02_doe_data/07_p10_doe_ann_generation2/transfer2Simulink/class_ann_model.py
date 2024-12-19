import torch 
import numpy as np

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

