# Import libraries
import os
import numpy as np
import torch
import gpytorch
# import argparse
# import random
# Import custom classes and functions
from file_handling import create_experiment_folder, load_gpr_model
# from optimization_functions import optimize_inputs_evolutionary
# from data_export_csv import export_to_csv

def normalize_input(input_values, input_data_mean, input_data_std):
    return (input_values - input_data_mean) / input_data_std

   # On the return type:
   # We choose to return `Any` in the `__getattr__` type signature instead of a more strict `Union[Tensor, Module]`.
    # This is done for better interop with various type checkers for the end users.
    # Having a stricter return type doesn't play nicely with `register_buffer()` and forces
    # people to excessively use type-ignores, asserts, casts, etc.
    # See full discussion on the problems with returning `Union` here
    # https://github.com/microsoft/pyright/issues/4213
def __getattr__(self, name: str) -> Any:
    if '_parameters' in self.__dict__:
        _parameters = self.__dict__['_parameters']
        if name in _parameters:
            return _parameters[name]
    if '_buffers' in self.__dict__:
        _buffers = self.__dict__['_buffers']
        if name in _buffers:
            return _buffers[name]
    if '_modules' in self.__dict__:
        modules = self.__dict__['_modules']
        if name in modules:
            return modules[name]
    raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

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

# Define a GP model
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood=gpytorch.likelihoods.GaussianLikelihood())
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
    
class GPRModelContainer:
    def __init__(self, model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names):
        self.model = model
        self.likelihood = likelihood
        self.input_data_mean = input_data_mean
        self.input_data_std = input_data_std
        self.target_data_mean = target_data_mean
        self.target_data_std = target_data_std
        self.feature_names = feature_names



### entry into script
# Load the model
gpr_model = load_gpr_model("path_to_saved_model.pth")

# Define new input values (must match feature dimensions)
input_values = [[1.2, 3.4, 5.6]]  # Example input
    # 'I_Stack_A'
    # 'RH_an_in_percent'
    # 'RH_cat_in_percent'    
    # 'stoich_an_1'          
    # 'stoich_cat_1'         
    # 'p_cool_in_bara'       
    # 'p_an_in_bara'        
    # 'p_cat_in_bara'        
    # 'T_cat_in_K'           
    # 'T_an_in_K'            
    # 'T_cool_in_K'          
    # 'xH2_an_in_frac_gas'       
    # 'xN2_an_in_frac_gas'       
    # 'xH2Ovap_an_in_frac_gas'   
   
    # 'xO2_cat_in_frac_gas'      
    # 'xN2_cat_in_frac_gas'      
    # 'xH2Ovap_cat_in_frac_gas'  



# Make predictions
mean, lower, upper = predict_with_gpr_model(gpr_model, input_values)

print("Mean prediction:", mean)
print("Lower bound of confidence interval:", lower)
print("Upper bound of confidence interval:", upper)
