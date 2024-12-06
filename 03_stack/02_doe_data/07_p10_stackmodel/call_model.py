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

# Define input values (must match feature dimensions)
I_Stack_A               = 100   
p_cool_in_bara          = 3       
p_an_in_bara            = 3     
p_cat_in_bara           = 2.5        
T_cat_in_K              = 343       
T_an_in_K               = 343        
T_cool_in_K             = 343  
xH2_an_in_frac_gas      = 0.8           
xN2_an_in_frac_gas      = 0.1
xH2Ovap_an_in_frac_gas  = 0.1            
xO2_cat_in_frac_gas     = 0.2
xN2_cat_in_frac_gas     = 0.7
xH2Ovap_cat_in_frac_gas = 0.1
m_dot_cool_in_g_s       = 2000
m_dot_an_in_gas_g_s     = 4
m_dot_an_in_liq_g_s     = 0
m_dot_cat_in_gas_g_s    = 40
m_dot_cat_in_liq_g_s    = 0


RH_an_in_percent        = 70
RH_cat_in_percent       = 70
stoich_an_1             = 1.6
stoich_cat_1            = 1.6
print('Please select if you want to use the embedded stack model or standalone version')
version = input("Enter embedded or standalone: ")
if version != "embedded" and version != "standalone":
    raise ValueError ("Invalid model selection")
if version == "embedded":
    # embedded model
    # Load the model
    gpr_model = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_U_Stack_embedded.pth"))
    I_Stack_norm            = I_Stack_A / gpr_model.input_data_mean[0]
    p_cool_in_norm          = p_cool_in_bara / gpr_model.input_data_mean[1]    
    p_an_in_norm            = p_an_in_bara / gpr_model.input_data_mean[2]
    p_cat_in_norm           = p_cat_in_bara / gpr_model.input_data_mean[3]    
    T_cat_in_norm           = T_cat_in_K / gpr_model.input_data_mean[4] 
    T_an_in_norm            = T_an_in_K / gpr_model.input_data_mean[5]
    T_cool_in_norm          = T_cool_in_K / gpr_model.input_data_mean[6]
    xH2_an_in_gas_norm      = xH2_an_in_frac_gas / gpr_model.input_data_mean[7]
    xN2_an_in_gas_norm      = xN2_an_in_frac_gas / gpr_model.input_data_mean[8]
    xH2Ovap_an_in_gas_norm  = xH2Ovap_an_in_frac_gas / gpr_model.input_data_mean[9]
    xO2_cat_in_gas_norm     = xO2_cat_in_frac_gas / gpr_model.input_data_mean[10]
    xN2_cat_in_gas_norm     = xN2_cat_in_frac_gas / gpr_model.input_data_mean[11]
    xH2Ovap_cat_in_gas_norm = xH2Ovap_cat_in_frac_gas / gpr_model.input_data_mean[12]
    m_dot_cool_in_norm      = m_dot_cool_in_g_s / gpr_model.input_data_mean[13]
    m_dot_an_in_gas_norm    = m_dot_an_in_gas_g_s    / gpr_model.input_data_mean[14]
    m_dot_an_in_liq_norm    = m_dot_an_in_liq_g_s    / (gpr_model.input_data_mean[15]+1e-8)
    m_dot_cat_in_gas_norm   = m_dot_cat_in_gas_g_s   / gpr_model.input_data_mean[16]
    m_dot_cat_in_liq_norm   = m_dot_cat_in_liq_g_s   / (gpr_model.input_data_mean[17]+1e-8)
    
    input_values = [[I_Stack_norm,p_cool_in_norm ,p_an_in_norm,p_cat_in_norm,T_cat_in_norm,T_an_in_norm,T_cool_in_norm,xH2_an_in_gas_norm,xN2_an_in_gas_norm,xH2Ovap_an_in_gas_norm,xO2_cat_in_gas_norm,xN2_cat_in_gas_norm,xH2Ovap_cat_in_gas_norm,m_dot_cool_in_norm,m_dot_an_in_gas_norm,m_dot_an_in_liq_norm,m_dot_cat_in_gas_norm,m_dot_cat_in_liq_norm]]
    mean = predict_with_gpr_model(gpr_model, input_values)
    print("Mean prediction:", mean)
elif version == "standalone":
    # standalone model
    gpr_model = load_gpr_model(os.path.join(os.getcwd(), "Trained_Models", "gpr_model_U_Stack_standalone.pth"))
    I_Stack_norm            = I_Stack_A / gpr_model.input_data_mean[0]
    RH_an_in_norm           = RH_an_in_percent / gpr_model.input_data_mean[1]
    RH_cat_in_norm          = RH_cat_in_percent / gpr_model.input_data_mean[2]
    stoich_an_norm            = stoich_an_1 / gpr_model.input_data_mean[3]
    stoich_cat_norm            = stoich_cat_1 /gpr_model.input_data_mean[4]
    p_cool_in_norm          = p_cool_in_bara / gpr_model.input_data_mean[5]    
    p_an_in_norm            = p_an_in_bara / gpr_model.input_data_mean[6]
    p_cat_in_norm           = p_cat_in_bara / gpr_model.input_data_mean[7] 
    T_cat_in_norm           = T_cat_in_K / gpr_model.input_data_mean[8] 
    T_an_in_norm            = T_an_in_K / gpr_model.input_data_mean[9]
    T_cool_in_norm          = T_cool_in_K / gpr_model.input_data_mean[10]
    xN2_an_in_gas_norm      = xN2_an_in_frac_gas / gpr_model.input_data_mean[11]
    m_dot_cool_in_norm      = m_dot_cool_in_g_s / gpr_model.input_data_mean[12]
    m_dot_an_in_liq_norm    = m_dot_an_in_liq_g_s / (gpr_model.input_data_mean[13]+1e-8)
    m_dot_cat_in_liq_norm   = m_dot_cat_in_liq_g_s / (gpr_model.input_data_mean[14]+1e-8)

    input_values = [[I_Stack_norm,RH_an_in_norm,RH_cat_in_norm,stoich_an_norm,stoich_cat_norm,p_cool_in_norm ,p_an_in_norm,p_cat_in_norm,T_cat_in_norm,T_an_in_norm,T_cool_in_norm,xN2_an_in_gas_norm,m_dot_cool_in_norm,m_dot_an_in_liq_norm,m_dot_cat_in_liq_norm]]
    mean = predict_with_gpr_model(gpr_model, input_values)
    print("Mean prediction:", mean)
#print("Lower bound of confidence interval:", lower)
#print("Upper bound of confidence interval:", upper)
