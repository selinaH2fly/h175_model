import torch.nn as nn
import torch.nn.functional as F

# Define a neural network class
class ANN_Stack_Model(nn.Module):

    # Define the layers of the network
    def __init__(self, num_inputs=10, num_outputs=10, hidden_layer_sizes=[64, 64], dropout_prob=0.3):
        super(ANN_Stack_Model, self).__init__()
        self.fc1 = nn.Linear(num_inputs, hidden_layer_sizes[0])
        self.drop1 = nn.Dropout(p=dropout_prob)
        self.fc2 = nn.Linear(hidden_layer_sizes[0], hidden_layer_sizes[1])
        self.drop2 = nn.Dropout(p=dropout_prob)
        self.fc3 = nn.Linear(hidden_layer_sizes[1], num_outputs)

    # Define the forward pass using relu activation functions
    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.drop2(x)
        x = self.fc3(x)
        return x