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

def create_doe_dataset(param_ranges, n_samples=1000, doe_type='lhs'):
    """
    Create Design of Experiments dataset
    
    Args:
        n_samples: Number of samples to generate
        doe_type: Type of DOE ('lhs' for Latin Hypercube Sampling)
    
    Returns:
        pandas.DataFrame: DOE dataset with all input parameters
    """
    print(f"Creating {doe_type.upper()} DOE dataset with {n_samples} samples...")
    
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

def plot_model_comparison(results, color_by='T_Co_in', cmin=None, cmax=None, save_plot=True):

    sklearn_df = results['sklearn']
    pytorch_df = results['pytorch']
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Get global ranges for consistent scaling
    all_j = list(sklearn_df['j']) + list(pytorch_df['j'])
    all_u_sklearn = sklearn_df['U_sklearn']
    all_u_pytorch = pytorch_df['U_pytorch']
    all_color_vals = list(sklearn_df[color_by]) + list(pytorch_df[color_by])
    
    # Use specified cmin/cmax or calculate from data
    if cmin is None:
        cmin = min(all_color_vals)
    if cmax is None:
        cmax = max(all_color_vals)
    
    # Plot 1: Sklearn model
    sklearn_current_A = sklearn_df['j']*307
    scatter1 = ax1.scatter(sklearn_current_A, sklearn_df['U_sklearn'], 
                          c=sklearn_df[color_by], cmap='viridis',
                          vmin=cmin, vmax=cmax,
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
                          vmin=cmin, vmax=cmax,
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
        plot_path = os.path.join(script_dir, f'{color_by}_model_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"  plot saved")
        
    plt.show()

def plot_sklearn_3d(sklearn_df, variable_param='T_Co_in', save_plot=True):
    """
    Create 3D surface plot for sklearn model
    X-axis: Current density (j)
    Y-axis: Variable parameter (e.g., T_Co_in)
    Z-axis: Cell voltage (U)
    """
    from mpl_toolkits.mplot3d import Axes3D
    from scipy.interpolate import griddata
    
    print(f"Creating 3D plot for sklearn model with variable parameter: {variable_param}")
    
    # Create figure and 3D axis
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract data
    #filter data to only include points with j*307 < 801 A
    sklearn_df = sklearn_df[sklearn_df['j'] * 307 <= 801]
    
    j_data = (sklearn_df['j'].values)*307
    var_data = sklearn_df[variable_param].values
    u_data = sklearn_df['U_sklearn'].values
    
    # Create regular grid for surface
    j_min, j_max = j_data.min(), j_data.max()
    var_min, var_max = var_data.min(), var_data.max()
    
    j_grid = np.linspace(j_min, j_max, 50)
    var_grid = np.linspace(var_min, var_max, 50)
    J_grid, Var_grid = np.meshgrid(j_grid, var_grid)
    
    # Interpolate U values onto regular grid
    points = np.column_stack((j_data, var_data))
    U_grid = griddata(points, u_data, (J_grid, Var_grid), method='cubic')
    
    # Plot 3D surface
    surf = ax.plot_surface(J_grid, Var_grid, U_grid, 
                          cmap='viridis', alpha=0.7, 
                          edgecolor='k', rstride=2, cstride=2)
    
    # Plot contour projections on walls
    z_offset = u_data.min() - 0.05
    x_offset = j_min - 0.2
    y_offset = var_max + (var_max - var_min) * 0.1
    
    #ax.contour(J_grid, Var_grid, U_grid, zdir='z', offset=z_offset, cmap='viridis', alpha=0.6)
    #ax.contour(J_grid, Var_grid, U_grid, zdir='x', offset=x_offset, cmap='viridis', alpha=0.6)
    #ax.contour(J_grid, Var_grid, U_grid, zdir='y', offset=y_offset, cmap='viridis', alpha=0.6)
    
    # Set labels and limits
    ax.set_xlabel('Current [A]')
    if variable_param in ['T_Co_in', 'T_Co_out', 'T_DP_AN_in']:
        ax.set_ylabel(f'{variable_param} [°C]')
    elif variable_param in ['c_H2_out', 'RH_Ca_in']:
        ax.set_ylabel(f'{variable_param} [%]')
    elif variable_param == 'lambda_ca':
        ax.set_ylabel(f'{variable_param} [-]')
    elif variable_param == 'p_ca':
        ax.set_ylabel(f'{variable_param} [barA]')
    else:
        ax.set_ylabel(variable_param)
    
    ax.set_zlabel('Cell Voltage U [V]')
    
    # Set limits
    ax.set_xlim(j_min - 0.2, j_max + 0.2)
    ax.set_ylim(var_min, var_max + (var_max - var_min) * 0.1)
    ax.set_zlim(z_offset, u_data.max() + 0.05)
    
    # Add colorbar
    cbar = plt.colorbar(surf, ax=ax, shrink=0.5, aspect=20)
    cbar.set_label('Cell Voltage U [V]')
    
    # Set title and grid
    ax.set_title('ANN Model by EKPO', pad=20)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    # Save plot
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, f'sklearn_3d_{variable_param}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"  3D sklearn plot saved: sklearn_3d_{variable_param}.png")

def plot_pytorch_3d(pytorch_df, variable_param='T_Co_in', save_plot=True):
    """
    Create 3D surface plot for PyTorch model
    X-axis: Current density (j)
    Y-axis: Variable parameter (e.g., T_Co_in)
    Z-axis: Cell voltage (U)
    """
    from mpl_toolkits.mplot3d import Axes3D
    from scipy.interpolate import griddata
    
    print(f"Creating 3D plot for PyTorch model with variable parameter: {variable_param}")
    
    # Create figure and 3D axis
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract data
    #filter data to only include points with j*300 < 800 A
    pytorch_df = pytorch_df[pytorch_df['j'] * 300 <= 600]
    
    j_data = (pytorch_df['j'].values)*300 
    var_data = pytorch_df[variable_param].values
    u_data = pytorch_df['U_pytorch'].values
    
    # Create regular grid for surface
    j_min, j_max = j_data.min(), j_data.max()
    var_min, var_max = var_data.min(), var_data.max()
    
    j_grid = np.linspace(j_min, j_max, 50)
    var_grid = np.linspace(var_min, var_max, 50)
    J_grid, Var_grid = np.meshgrid(j_grid, var_grid)
    
    # Interpolate U values onto regular grid
    points = np.column_stack((j_data, var_data))
    U_grid = griddata(points, u_data, (J_grid, Var_grid), method='cubic')
    
    # Plot 3D surface
    surf = ax.plot_surface(J_grid, Var_grid, U_grid, 
                          cmap='viridis', alpha=0.7, 
                          edgecolor='k', rstride=2, cstride=2)
    
    # Plot contour projections on walls
    z_offset = u_data.min() - 0.05
    x_offset = j_min - 0.2
    y_offset = var_max + (var_max - var_min) * 0.1
    
    #ax.contour(J_grid, Var_grid, U_grid, zdir='z', offset=z_offset, cmap='viridis', alpha=0.6)
    #ax.contour(J_grid, Var_grid, U_grid, zdir='x', offset=x_offset, cmap='viridis', alpha=0.6)
    #ax.contour(J_grid, Var_grid, U_grid, zdir='y', offset=y_offset, cmap='viridis', alpha=0.6)
    
    # Set labels and limits
    ax.set_xlabel('Current [A]')
    if variable_param in ['T_Co_in', 'T_Co_out', 'T_DP_AN_in']:
        ax.set_ylabel(f'{variable_param} [°C]')
    elif variable_param in ['c_H2_out', 'RH_Ca_in']:
        ax.set_ylabel(f'{variable_param} [%]')
    elif variable_param == 'lambda_ca':
        ax.set_ylabel(f'{variable_param} [-]')
    elif variable_param == 'p_ca':
        ax.set_ylabel(f'{variable_param} [barA]')
    else:
        ax.set_ylabel(variable_param)
    
    ax.set_zlabel('Cell Voltage U [V]')
    
    # Set limits
    ax.set_xlim(j_min - 0.2, j_max + 0.2)
    ax.set_ylim(var_min, var_max + (var_max - var_min) * 0.1)
    ax.set_zlim(z_offset, u_data.max() + 0.05)
    
    # Add colorbar
    cbar = plt.colorbar(surf, ax=ax, shrink=0.5, aspect=20)
    cbar.set_label('Cell Voltage U [V]')
    
    # Set title and grid
    ax.set_title('PyTorch Model with P10 High Amp Data', pad=20)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    # Save plot
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, f'pytorch_3d_{variable_param}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"  3D PyTorch plot saved: pytorch_3d_{variable_param}.png")

#Small plot function using the pytorch dataframe and visualizing a histogram of cell voltage SD for all points
def plot_pytorch_cell_voltage_std(pytorch_df, save_plot=True):
    """
    Create histogram of cell voltage standard deviation from PyTorch model
    """
    print("Creating histogram of cell voltage standard deviation...")
    
    # Create figure
    plt.figure(figsize=(8, 6))
    
    # Plot histogram
    plt.hist(pytorch_df['U_pytorch_std'], bins=50, color='blue', alpha=0.7, edgecolor='black')
    
    # Set labels and title
    plt.xlabel('Cell Voltage Standard Deviation (V)')
    plt.ylabel('Frequency')
    plt.title('Histogram of Cell Voltage Standard Deviation from PyTorch Model')
    
    # Add grid
    plt.grid(True, alpha=0.3)
    
    # Save plot
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, 'pytorch_cell_voltage_std_histogram.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"  Histogram plot saved: pytorch_cell_voltage_std_histogram.png")
    
    plt.show()

# lets create a new scatter plot on x j*300, and the sd of ucell on y axis
def plot_pytorch_cell_voltage_std_scatter(pytorch_df, save_plot=True):
    """
    Create scatter plot of cell voltage standard deviation from PyTorch model
    """
    print("Creating scatter plot of cell voltage standard deviation...")
    
    # Create figure
    plt.figure(figsize=(8, 6))
    
    # Plot scatter
    plt.scatter(pytorch_df['j'] * 300, pytorch_df['U_pytorch_std'], 
                color='tab:blue', alpha=0.7, edgecolor='black', s=10)
    
    # Set labels and title
    plt.xlabel('Current [A]')
    plt.ylabel('Cell Voltage Standard Deviation (V)')
    plt.title('Scatter Plot of Cell Voltage Standard Deviation from PyTorch Model')
    
    # Add grid
    plt.grid(True, alpha=0.3)
    
    # Save plot
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, 'pytorch_cell_voltage_std_scatter.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"  Scatter plot saved: pytorch_cell_voltage_std_scatter.png")
    
    plt.show()

# ===========================
# MAIN EXECUTION
# ===========================

def main():
    print("=" * 50)
    
    # Step 1: Create DOE dataset
    print("\nStep 1: Creating DOE dataset...")
        # Define parameter ranges (min, max) for all features
    param_ranges = {
        "j": (0.1, 3.0),              # Current density [A/cm²]
        "T_Co_in": (50, 85),          # Coolant inlet temp [°C]
        "T_Co_out": (55, 90),         # Coolant outlet temp [°C]
        "T_DP_AN_in": (40, 70),       # Anode dewpoint temp [°C]
        "c_H2_out": (50, 100),        # H2 concentration [%]
        "lambda_ca": (1.2, 3.0),      # Cathode stoichiometry [-]
        "RH_Ca_in": (30, 95),         # Cathode RH [%]
        "p_ca": (1.0, 3.0),           # Cathode pressure [barA]
        "stack": (1, 1)               # Stack number (fixed for sklearn Model)
    }
    
    # param_ranges = {
    # "j": (0.1, 3.0),              # Current density [A/cm²]
    # "T_Co_in": (65, 65),          # Coolant inlet temp [°C]
    # "T_Co_out": (86, 86),         # Coolant outlet temp [°C]
    # "T_DP_AN_in": (50, 50),       # Anode dewpoint temp [°C]
    # "c_H2_out": (85, 85),        # H2 concentration [%]
    # "lambda_ca": (1.6, 1.6),      # Cathode stoichiometry [-]
    # "RH_Ca_in": (95, 95),         # Cathode RH [%]
    # "p_ca": (2.72, 2.72),           # Cathode pressure [barA]
    # "stack": (1, 1)               # Stack number (fixed for sklearn Model)
    # }
    
    n_samples = int(1e5)  # Number of samples for DOE
    doe_df = create_doe_dataset(param_ranges, n_samples=n_samples, doe_type='lhs')
    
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
    key = 'p_ca' 
    #plot_model_comparison(results, color_by=key, cmin=param_ranges[key][0], cmax=param_ranges[key][1], save_plot=True)
    plot_pytorch_cell_voltage_std(pytorch_results, save_plot=False)
    plot_pytorch_cell_voltage_std_scatter(pytorch_results, save_plot=False)
    #plot_sklearn_3d(results['sklearn'], variable_param='c_H2_out', save_plot=False)
    #plot_pytorch_3d(results['pytorch'], variable_param='c_H2_out', save_plot=False)
    
    return results

if __name__ == '__main__':
    results = main()
