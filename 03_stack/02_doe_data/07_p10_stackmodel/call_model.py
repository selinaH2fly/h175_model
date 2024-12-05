# Import libraries
import os
import numpy as np
import torch
import argparse
import random
# Import custom classes and functions
from file_handling import create_experiment_folder, load_gpr_model
from optimization_functions import optimize_inputs_evolutionary
from data_export_csv import export_to_csv

def normalize_input(input_values, input_data_mean, input_data_std):
    return (input_values - input_data_mean) / input_data_std

def predict_with_gpr_model(gpr_model_container, input_values):
    # Normalize input values
    normalized_input = normalize_input(input_values, gpr_model_container.input_data_mean, gpr_model_container.input_data_std)
    
    # Convert to tensor
    input_tensor = torch.tensor(normalized_input, dtype=torch.float32)
    
    # Ensure model is in evaluation mode
    gpr_model_container.model.eval()
    gpr_model_container.likelihood.eval()
    
    # Perform prediction
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred_dist = gpr_model_container.likelihood(gpr_model_container.model(input_tensor))
    
    # Reverse normalization for the output
    mean_prediction = pred_dist.mean.numpy() * gpr_model_container.target_data_std + gpr_model_container.target_data_mean
    lower, upper = pred_dist.confidence_region()
    lower = lower.numpy() * gpr_model_container.target_data_std + gpr_model_container.target_data_mean
    upper = upper.numpy() * gpr_model_container.target_data_std + gpr_model_container.target_data_mean
    
    return mean_prediction, lower, upper

def load_gpr_model(file_path):
    # Load the saved dictionary
    save_dict = torch.load(file_path)
    
    # Extract components
    model_state_dict = save_dict['model_state_dict']
    likelihood_state_dict = save_dict['likelihood_state_dict']
    input_data_mean = save_dict['input_data_mean']
    input_data_std = save_dict['input_data_std']
    target_data_mean = save_dict['target_data_mean']
    target_data_std = save_dict['target_data_std']
    feature_names = save_dict['feature_names']
    train_input_tensor = save_dict['train_input_tensor']
    train_target_tensor = save_dict['train_target_tensor']

    # Initialize the model and likelihood
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = ExactGPModel(train_input_tensor, train_target_tensor, likelihood)
    
    # Load the state dictionaries into the model and likelihood
    model.load_state_dict(model_state_dict)
    likelihood.load_state_dict(likelihood_state_dict)

    # Set the model and likelihood in evaluation mode
    model.eval()
    likelihood.eval()

    # Return a single encapsulated object
    return GPRModelContainer(model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names)

# Load the model
gpr_model = load_gpr_model("path_to_saved_model.pth")

# Define new input values (must match feature dimensions)
new_input_values = [[1.2, 3.4, 5.6]]  # Example input

# Make predictions
mean, lower, upper = predict_with_gpr_model(gpr_model, new_input_values)

print("Mean prediction:", mean)
print("Lower bound of confidence interval:", lower)
print("Upper bound of confidence interval:", upper)
