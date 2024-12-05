# Import libraries
import os
import numpy as np
import torch
import gpytorch
# import argparse
# import random
# Import custom classes and functions
#from file_handling import create_experiment_folder, load_gpr_model
from file_handling import create_experiment_folder
from load_gpr_model import load_gpr_model
from predict_with_gpr_model import predict_with_gpr_model

# # Define a GP model
# class ExactGPModel(gpytorch.models.ExactGP):
#     def __init__(self, train_x, train_y, likelihood):
#         super(ExactGPModel, self).__init__(train_x, train_y, likelihood=gpytorch.likelihoods.GaussianLikelihood())
#         self.mean_module = gpytorch.means.ConstantMean()
#         self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

#     def forward(self, x):
#         mean_x = self.mean_module(x)
#         covar_x = self.covar_module(x)
#         return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
    
# class GPRModelContainer:
#     def __init__(self, model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names):
#         self.model = model
#         self.likelihood = likelihood
#         self.input_data_mean = input_data_mean
#         self.input_data_std = input_data_std
#         self.target_data_mean = target_data_mean
#         self.target_data_std = target_data_std
#         self.feature_names = feature_names



### entry into script
# Load the model
gpr_model = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_U_Stack.pth"))

# Define new input values (must match feature dimensions)
I_Stack_A = 10     
p_cool_in_bara=3       
p_an_in_bara=3     
p_cat_in_bara=2.5        
T_cat_in_K=343       
T_an_in_K=343        
T_cool_in_K=343  
xH2_an_in_frac_gas=0.8           
xN2_an_in_frac_gas=0.1
xH2Ovap_an_in_frac_gas=0.1            
xO2_cat_in_frac_gas=0.2
xN2_cat_in_frac_gas=0.7
xH2Ovap_cat_in_frac_gas=0.1
m_dot_cool_in_g_s=200
m_dot_an_in_gas_g_s=4
m_dot_an_in_liq_g_s=0
m_dot_cat_in_gas_g_s=40
m_dot_cat_in_liq_g_s=0

input_values = [[I_Stack_A,p_cool_in_bara ,p_an_in_bara,p_cat_in_bara,T_cat_in_K,T_an_in_K,T_cool_in_K,xH2_an_in_frac_gas,xN2_an_in_frac_gas,xH2Ovap_an_in_frac_gas,xO2_cat_in_frac_gas,xN2_cat_in_frac_gas,xH2Ovap_cat_in_frac_gas,m_dot_cool_in_g_s,m_dot_an_in_gas_g_s,m_dot_an_in_liq_g_s,m_dot_cat_in_gas_g_s,m_dot_cat_in_liq_g_s]]

# Make predictions
# mean, lower, upper = predict_with_gpr_model(gpr_model, input_values)
mean = predict_with_gpr_model(gpr_model, input_values)
print("Mean prediction:", mean)
#print("Lower bound of confidence interval:", lower)
#print("Upper bound of confidence interval:", upper)
