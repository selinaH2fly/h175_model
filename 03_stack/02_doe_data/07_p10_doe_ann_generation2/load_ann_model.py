# Import libraries
import os
import numpy as np
import torch
import gpytorch
# Import custom classes and functions
from Trained_Models.gpr_model import ExactGPModel, GPRModelContainer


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