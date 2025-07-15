"""
Streamlined EKPO Model Evaluation
=================================
Clean, modular approach for evaluating H175 fuel cell stack models.

Structure:
1. Create DOE dataset
2. Load models via functions (sklearn and pytorch)
3. Input DOE dataset into both models and capture responses in dataframes
4. Post-processing (to be added later)

Date: July 2025
"""

import sys
import os
import pandas as pd
import numpy as np
import time
from pyDOE2 import lhs
import matplotlib.pyplot as plt
import os
import shutil
from filelock import FileLock
import re
import torch
import gpytorch
from Trained_Models.gpr_model import ExactGPModel_RBF, ExactGPModel_RBF_MultiLenscale, GPRModelContainer

# Add path for sklearn model import
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '00_vendor_files'))

# PyTorch imports
try:
    import torch
    import gpytorch
    PYTORCH_AVAILABLE = True
    print("PyTorch available:", torch.__version__)
    print("GPyTorch available:", gpytorch.__version__)
except ImportError as e:
    PYTORCH_AVAILABLE = False
    print("Warning: PyTorch/GPyTorch not available:", e)

# sklearn model import
try:
    from model_wrapper import ModelPredictor
    SKLEARN_AVAILABLE = True
    print("Sklearn model wrapper available")
except ImportError as e:
    SKLEARN_AVAILABLE = False
    print("Warning: Sklearn model wrapper not available:", e)


# ===========================
# 1. DOE DATASET CREATION
# ===========================

def create_doe_dataset(n_samples=1000, doe_type='lhs'):
    """
    Create Design of Experiments dataset
    
    Args:
        n_samples: Number of samples to generate
        doe_type: Type of DOE ('lhs' for Latin Hypercube Sampling)
    
    Returns:
        pandas.DataFrame: DOE dataset with all input parameters
    """
    print(f"Creating {doe_type.upper()} DOE dataset with {n_samples} samples...")
    
    # Define parameter ranges (min, max) for all features
    param_ranges = {
        "j": (0.1, 3.0),              # Current density [A/cm²]
        "T_Co_in": (50, 85),          # Coolant inlet temp [°C]
        "T_Co_out": (55, 90),         # Coolant outlet temp [°C]
        "T_DP_AN_in": (40, 70),       # Anode dewpoint temp [°C] - Fixed case to match PyTorch
        "c_H2_out": (50, 100),         # H2 concentration [%]
        "lambda_ca": (1.2, 3.0),      # Cathode stoichiometry [-]
        "RH_Ca_in": (30, 95),         # Cathode RH [%]
        "p_ca": (1.0, 3.0),           # Cathode pressure [barA]
        "stack": (1, 1)               # Stack number (fixed for sklearn)
    }
    
    param_names = list(param_ranges.keys())
    n_factors = len(param_names)
    
    if doe_type == 'lhs':
        design = lhs(n_factors, samples=n_samples)
    else:
        raise ValueError(f"Unknown DoE type: {doe_type}")
    
    # Scale design to parameter ranges
    doe_data = {}
    for i, param in enumerate(param_names):
        min_val, max_val = param_ranges[param]
        if param == 'stack':
            # Fixed value for stack
            doe_data[param] = np.ones(n_samples)
        else:
            scaled_vals = min_val + (max_val - min_val) * design[:, i]
            doe_data[param] = scaled_vals
    
    doe_df = pd.DataFrame(doe_data)
    # remove points where T_Co_out-T_Co_in <0
    doe_df = doe_df[doe_df['T_Co_out'] - doe_df['T_Co_in'] >= 0]
    print(f"  DOE dataset created with {len(doe_df)} samples")
    print(f"  Columns: {list(doe_df.columns)}")
    
    return doe_df


# ===========================
# 2. MODEL LOADING FUNCTIONS
# ===========================

def load_sklearn_model():
    """
    Load sklearn MLPRegressor model with scalers
    
    Returns:
        ModelPredictor: Loaded sklearn model wrapper
    """
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("Sklearn model wrapper not available")
    
    print("Loading sklearn model...")
    start_time = time.time()
    
    # Define file paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    vendor_files_dir = os.path.join(os.path.dirname(script_dir), '00_vendor_files')
    
    model_path = os.path.join(vendor_files_dir, 'NMi_mlp_model.pkl')
    scaler_X_path = os.path.join(vendor_files_dir, 'NMi_scaler_X.pkl')
    scaler_y_path = os.path.join(vendor_files_dir, 'NMi_scaler_y.pkl')
    
    # Load model
    model = ModelPredictor(model_path, scaler_X_path, scaler_y_path)
    
    load_time = time.time() - start_time
    print(f"Sklearn model loaded in {load_time:.3f}s")
    
    return model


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
    model_type = save_dict['model_type']


    # Initialize the likelihood
    likelihood = gpytorch.likelihoods.GaussianLikelihood()

    # Initialize the model
    if model_type == 'rbf_simple':
        model = ExactGPModel_RBF(train_input_tensor, train_target_tensor, likelihood)
    elif model_type == 'rbf_multilenscale':
        model = ExactGPModel_RBF_MultiLenscale(train_input_tensor, train_target_tensor, likelihood)
    else:
        raise ValueError('Invalid model type in saved file!')
    
    # Load the state dictionaries into the model and likelihood
    model.load_state_dict(model_state_dict)
    likelihood.load_state_dict(likelihood_state_dict)

    # Set the model and likelihood in evaluation mode
    model.eval()
    likelihood.eval()

    # Return a single encapsulated object
    return GPRModelContainer(model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names)


# ===========================
# 3. MODEL EVALUATION FUNCTIONS
# ===========================

def evaluate_sklearn_model(sklearn_model, doe_df):
    """
    Evaluate sklearn model on DOE dataset
    
    Args:
        sklearn_model: Loaded sklearn model
        doe_df: DOE dataset DataFrame
    
    Returns:
        pandas.DataFrame: DOE dataset with sklearn predictions
    """
    print("Evaluating sklearn model...")
    start_time = time.time()
    
    # sklearn uses all columns including 'stack', but expects "T_DP_An_in" (not "T_DP_AN_in")
    input_data = doe_df.copy()
    
    # Rename column to match sklearn model expectations
    if "T_DP_AN_in" in input_data.columns:
        input_data = input_data.rename(columns={"T_DP_AN_in": "T_DP_An_in"})
    
    input_cols = ["j", "T_Co_in", "T_Co_out", "T_DP_An_in", "c_H2_out", 
                  "lambda_ca", "RH_Ca_in", "p_ca", "stack"]
    
    input_data = input_data[input_cols]
    
    # Make predictions
    predictions = sklearn_model.predict(input_data)
    
    # Create result dataframe
    result_df = doe_df.copy()
    result_df['U_sklearn'] = predictions[:, 0]  # Cell voltage
    result_df['model_type'] = 'sklearn'
    
    eval_time = time.time() - start_time
    print(f"  Sklearn model evaluated in {eval_time:.3f}s")
    print(f"  Voltage range: {result_df['U_sklearn'].min():.3f} - {result_df['U_sklearn'].max():.3f} V")
    
    return result_df


def evaluate_pytorch_model(cell_voltage_model, doe_df):
    """
    Evaluate PyTorch GPR model on DOE dataset using your exact workflow pattern
    
    Args:
        cell_voltage_model: GPRModelContainer with PyTorch GPR model components
        doe_df: DOE dataset DataFrame
    
    Returns:
        pandas.DataFrame: DOE dataset with PyTorch predictions
    """
    print("Evaluating PyTorch GPR model...")
    start_time = time.time()
    feature_names = cell_voltage_model.feature_names
    
    # Get input data (PyTorch features without 'stack' column)
    input_data = doe_df[feature_names].values.astype(np.float32)
    
    # Convert to tensor - correct shape [N, features]
    x_tensor = torch.tensor(input_data, dtype=torch.float)
    
    # Normalize input data using model's scaling parameters
    x_normalized = (x_tensor - cell_voltage_model.input_data_mean) / cell_voltage_model.input_data_std
    
    # Evaluate model
    cell_voltage_model.model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        predictions = cell_voltage_model.model(x_normalized)
        cell_voltage = predictions.mean.cpu().numpy()       # shape: [N]
        cell_voltage_std = predictions.stddev.cpu().numpy() # shape: [N]

    # Convert target stats to scalar floats
    target_mean = cell_voltage_model.target_data_mean.item()
    target_std = cell_voltage_model.target_data_std.item()

    # Denormalize
    optimized_cell_voltage_V = cell_voltage * target_std + target_mean
    optimized_cell_voltage_std_V = cell_voltage_std * target_std

    # Add to DataFrame - use consistent column naming
    result_df = doe_df.copy()
    result_df['U_pytorch'] = optimized_cell_voltage_V
    result_df['U_pytorch_std'] = optimized_cell_voltage_std_V
    result_df['model_type'] = 'pytorch'
    
    eval_time = time.time() - start_time
    print(f"  PyTorch GPR model evaluated in {eval_time:.3f}s")
    print(f"  Voltage range: {result_df['U_pytorch'].min():.3f} - {result_df['U_pytorch'].max():.3f} V")
    print(f"  Uncertainty range: {result_df['U_pytorch_std'].min():.3f} - {result_df['U_pytorch_std'].max():.3f} V")
    
    return result_df


# ===========================
# 4. POST-PROCESSING / PLOTTING
# ===========================

def plot_model_comparison(results, color_by='T_Co_in', save_plot=True):

    sklearn_df = results['sklearn']
    pytorch_df = results['pytorch']
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Get global ranges for consistent scaling
    all_j = list(sklearn_df['j']) + list(pytorch_df['j'])
    all_u_sklearn = sklearn_df['U_sklearn']
    all_u_pytorch = pytorch_df['U_pytorch']
    all_color_vals = list(sklearn_df[color_by]) + list(pytorch_df[color_by])
    
    color_range = [min(all_color_vals), max(all_color_vals)]
    
    # Plot 1: Sklearn model
    sklearn_current_A = sklearn_df['j']*307
    scatter1 = ax1.scatter(sklearn_current_A, sklearn_df['U_sklearn'], 
                          c=sklearn_df[color_by], cmap='viridis',
                          vmin=color_range[0], vmax=color_range[1],
                          alpha=0.7, s=40, edgecolors='black', linewidth=0.3,
                          label='ANN Model by EKPO')
    ax1.vlines(x=801, ymin=0,ymax=1,colors='black', alpha=1, linewidth=0.7, label="max current: 801 A")
    
    ax1.set_xlabel('Current (A)')
    ax1.set_ylabel('Cell Voltage U (V)')
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.4, linestyle='-', linewidth=0.5)
    ax1.legend(loc='lower left')
    
   
    # Plot 2: PyTorch model
    torch_current_A = pytorch_df['j']*300
    scatter2 = ax2.scatter(torch_current_A, pytorch_df['U_pytorch'], 
                          c=pytorch_df[color_by], cmap='viridis',
                          vmin=color_range[0], vmax=color_range[1],
                          alpha=0.7, s=40, edgecolors='black', linewidth=0.3,
                          label='PyTorch Model with P10 High Amp Data')
    ax2.vlines(x=600, ymin=0,ymax=1,colors='black', alpha=1, linewidth=0.7, label="max current: 600 A")
    
    ax2.set_xlabel('Current (A)')
    #ax2.set_ylabel('Cell Voltage U (V)')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.4, linestyle='-', linewidth=0.5)
    ax2.legend(loc='lower left')
    
    #add small text box with dataset size to the top right hand corner:
    dataset_size_text = f"Dataset Size: {len(pytorch_df)} samples"
    ax2.text(0.95, -0.07, dataset_size_text, transform=ax2.transAxes,
             fontsize=8, verticalalignment='top', horizontalalignment='right',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    
    
    # Add colorbar only for the right plot (since both use same colormap/range)
    cbar2 = plt.colorbar(scatter2, ax=ax2)
    
    # Set colorbar labels based on variable
    if color_by in ['T_Co_in', 'T_Co_out', 'T_DP_AN_in']:
        cbar_label = f'{color_by} (°C)'
    elif color_by in ['c_H2_out', 'RH_Ca_in']:
        cbar_label = f'{color_by} (%)'
    elif color_by == 'lambda_ca':
        cbar_label = f'{color_by} (-)'
    elif color_by == 'p_ca':
        cbar_label = f'{color_by} (barA)'
    else:
        cbar_label = color_by
    
    cbar2.set_label(cbar_label)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, 'model_comparison_professional.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"  plot saved")
        
    plt.show()


# ===========================
# MAIN EXECUTION
# ===========================

def main():
    print("=" * 50)
    
    # Step 1: Create DOE dataset
    print("\nStep 1: Creating DOE dataset...")
    doe_df = create_doe_dataset(n_samples=int(1e6), doe_type='lhs')
    
    # Step 2: Load models
    print("\nStep 2: Loading models...")
    sklearn_model = load_sklearn_model()
    
    # Use relative path from script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path_to_pth = os.path.join(script_dir, "P10_Stack_Model_highamp_EKPO_features", "gpr_model_cell_voltage.pth")
    pytorch_model = load_gpr_model(path_to_pth)

    # Step 3: Evaluate models and capture responses
    print("\nStep 3: Evaluating models...")
    
    results = {}
    
    if sklearn_model is not None:
        sklearn_results = evaluate_sklearn_model(sklearn_model, doe_df)
        results['sklearn'] = sklearn_results
    
    if pytorch_model is not None:
        pytorch_results = evaluate_pytorch_model(pytorch_model, doe_df)
        results['pytorch'] = pytorch_results

    # Step 4: Generate plots if both models are available
    print("\nStep 4: Generate visuals")
    plot_model_comparison(results, color_by='T_Co_out')
    #     param_ranges = {
    #     "j": (0.1, 3.0),              # Current density [A/cm²]
    #     "T_Co_in": (50, 85),          # Coolant inlet temp [°C]
    #     "T_Co_out": (55, 90),         # Coolant outlet temp [°C]
    #     "T_DP_AN_in": (40, 70),       # Anode dewpoint temp [°C] - Fixed case to match PyTorch
    #     "c_H2_out": (50, 100),         # H2 concentration [%]
    #     "lambda_ca": (1.2, 3.0),      # Cathode stoichiometry [-]
    #     "RH_Ca_in": (30, 95),         # Cathode RH [%]
    #     "p_ca": (1.0, 3.0),           # Cathode pressure [barA]
    #     "stack": (1, 1)               # Stack number (fixed for sklearn)
    # }
    return results

if __name__ == '__main__':
    results = main()
