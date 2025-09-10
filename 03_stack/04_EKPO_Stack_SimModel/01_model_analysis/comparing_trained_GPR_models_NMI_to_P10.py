"""
EKPO Model Evaluation – Two GPR Models
======================================
Lean workflow to compare two trained GPR cell-voltage models:

1) Build a DOE input dataset using defined parameter ranges
2) Load both GPR models (.pth with feature_names and scalers)
3) Evaluate both models (return mean and std for voltage)
4) Visualize agreement and behavior with multiple plots

Date: July 2025
"""

import sys
import os
import pandas as pd
import numpy as np
import time
from pyDOE2 import lhs
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from Trained_Models.gpr_model import ExactGPModel_RBF, ExactGPModel_RBF_MultiLenscale, GPRModelContainer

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

## Note: This script evaluates only GPR models; no sklearn models are used here.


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
    # remove points where temp_coolant_outlet_degC - temp_coolant_inlet_degC < 0
    if 'temp_coolant_outlet_degC' in doe_df.columns and 'temp_coolant_inlet_degC' in doe_df.columns:
        doe_df = doe_df[doe_df['temp_coolant_outlet_degC'] - doe_df['temp_coolant_inlet_degC'] >= 0]
    print(f"  DOE dataset created with {len(doe_df)} samples")
    print(f"  Columns: {list(doe_df.columns)}")
    
    return doe_df


# ===========================
# 2. MODEL LOADING FUNCTIONS
# ===========================

def load_gpr_model(file_path):
    """Load a saved GPR model container from a .pth checkpoint."""

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"GPR model file not found: {file_path}")

    # Load the saved dictionary (force CPU for portability)
    save_dict = torch.load(file_path, map_location=torch.device('cpu'))
    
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


def evaluate_gpr_model(cell_voltage_model, doe_df, label: str):
    """
    Evaluate a GPR model and return a dataframe with uniquely labeled columns for mean/std.

    Args:
        cell_voltage_model: GPRModelContainer
        doe_df: DataFrame of inputs
        label: string label used to suffix the output columns (e.g., 'model_a')

    Returns:
        pandas.DataFrame with columns 'U_{label}' and 'U_{label}_std'
    """
    df = evaluate_pytorch_model(cell_voltage_model, doe_df)
    # Rename prediction columns to avoid collisions when comparing two models
    df = df.rename(columns={
        'U_pytorch': f'cell_voltage_V_{label}',
        'U_pytorch_std': f'cell_voltage_std_V_{label}'
    })
    return df


# ===========================
# 4. POST-PROCESSING / PLOTTING
# ===========================


def plot_two_gpr_models(results, color_by='temp_coolant_inlet_degC', cmin=None, cmax=None, save_plot=True):
    """
    Side-by-side comparison of two GPR models.

    Args:
        results: dict with keys 'model_a' and 'model_b' DataFrames
        color_by: column name in DOE to color points
        cmin/cmax: explicit color limits (optional)
        save_plot: whether to save the figure next to this script
    """
    df_a = results['model_a']
    df_b = results['model_b']

    # Determine color limits
    all_color_vals = list(df_a[color_by]) + list(df_b[color_by])
    if cmin is None:
        cmin = min(all_color_vals)
    if cmax is None:
        cmax = max(all_color_vals)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Model A
    xA = df_a['current_A'] if 'current_A' in df_a.columns else df_a[color_by]
    sc1 = ax1.scatter(xA, df_a['cell_voltage_V_model_a'], c=df_a[color_by], cmap='viridis',
                      vmin=cmin, vmax=cmax, alpha=0.7, s=40, edgecolors='black', linewidth=0.3,
                      label='GPR Model A')
    ax1.vlines(x=600, ymin=0, ymax=1, colors='black', alpha=1, linewidth=0.7, label='max current: 600 A')
    ax1.set_xlabel('Current (A)' if 'current_A' in df_a.columns else color_by)
    ax1.set_ylabel('Cell Voltage U (V)')
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.4, linestyle='-', linewidth=0.5)
    ax1.legend(loc='lower left')

    # Model B
    xB = df_b['current_A'] if 'current_A' in df_b.columns else df_b[color_by]
    sc2 = ax2.scatter(xB, df_b['cell_voltage_V_model_b'], c=df_b[color_by], cmap='viridis',
                      vmin=cmin, vmax=cmax, alpha=0.7, s=40, edgecolors='black', linewidth=0.3,
                      label='GPR Model B')
    ax2.vlines(x=600, ymin=0, ymax=1, colors='black', alpha=1, linewidth=0.7, label='max current: 600 A')
    ax2.set_xlabel('Current (A)' if 'current_A' in df_b.columns else color_by)
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.4, linestyle='-', linewidth=0.5)
    ax2.legend(loc='lower left')

    # Dataset size note
    dataset_size_text = f"Dataset Size: {len(df_a)} samples"
    ax2.text(0.95, -0.07, dataset_size_text, transform=ax2.transAxes,
             fontsize=8, va='top', ha='right', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    # Colorbar (right only)
    cbar2 = plt.colorbar(sc2, ax=ax2)
    if color_by in ['temp_coolant_inlet_degC', 'temp_coolant_outlet_degC', 'dew_point_anode_degC', 'dew_point_cathode_degC']:
        cbar_label = f'{color_by} (°C)'
    elif color_by in ['h2_concentration_perc']:
        cbar_label = f'{color_by} (%)'
    elif color_by in ['stoich_cathode_']:
        cbar_label = f'{color_by} (-)'
    elif color_by in ['pressure_cathode_in_bara']:
        cbar_label = f'{color_by} (barA)'
    elif color_by in ['current_A']:
        cbar_label = f'{color_by} (A)'
    else:
        cbar_label = color_by
    cbar2.set_label(cbar_label)

    plt.tight_layout()
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, f'two_gpr_model_comparison_{color_by}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print('  plot saved')
    plt.show()


def plot_violin_means_stds(results, save_plot=True):
    """Violin plots: left = means of both models, right = stds of both models."""
    df_a = results['model_a']
    df_b = results['model_b']

    a_mean = df_a['cell_voltage_V_model_a'].values
    b_mean = df_b['cell_voltage_V_model_b'].values
    a_std = df_a['cell_voltage_std_V_model_a'].values
    b_std = df_b['cell_voltage_std_V_model_b'].values

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Means
    vp1 = axes[0].violinplot([a_mean, b_mean], positions=[1, 2], showmeans=True, showextrema=True, showmedians=True)
    for i, body in enumerate(vp1['bodies']):
        body.set_facecolor(['tab:blue', 'tab:orange'][i])
        body.set_alpha(0.6)
    axes[0].set_xticks([1, 2])
    axes[0].set_xticklabels(['Model A', 'Model B'])
    axes[0].set_ylabel('Cell Voltage (V)')
    axes[0].set_title('Predicted cell voltage (means)')
    axes[0].grid(True, alpha=0.3)

    # STDs
    vp2 = axes[1].violinplot([a_std, b_std], positions=[1, 2], showmeans=True, showextrema=True, showmedians=True)
    for i, body in enumerate(vp2['bodies']):
        body.set_facecolor(['tab:blue', 'tab:orange'][i])
        body.set_alpha(0.6)
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(['Model A', 'Model B'])
    axes[1].set_ylabel('Std. Dev. of Cell Voltage (V)')
    axes[1].set_title('Prediction uncertainty (std)')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, 'violin_means_stds.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print('  plot saved: violin_means_stds.png')
    plt.show()


def plot_hist_stds(results, bins=50, save_plot=True, model_name_a='Model A', model_name_b='Model B', xticks_count=12, tick_step: float | None = None):
    """Overlaid histograms of predicted stds from both models.

    Args:
        results: dict with DataFrames for 'model_a' and 'model_b'
        bins: number of histogram bins
        save_plot: whether to save the figure
        model_name_a: display name for model A
        model_name_b: display name for model B
    xticks_count: target number of major ticks when tick_step is not provided
    tick_step: explicit major tick spacing (e.g., 0.005 or 0.01) for round-number ticks
    """
    df_a = results['model_a']
    df_b = results['model_b']
    a_std = df_a['cell_voltage_std_V_model_a'].values
    b_std = df_b['cell_voltage_std_V_model_b'].values

    plt.figure(figsize=(8, 6))
    plt.hist(a_std, bins=bins, alpha=0.6, color='tab:blue', edgecolor='black', label=model_name_a)
    plt.hist(b_std, bins=bins, alpha=0.6, color='tab:orange', edgecolor='black', label=model_name_b)
    plt.xlabel('Std. Dev. of Cell Voltage (V)')
    plt.ylabel('Frequency')
    plt.title('Distribution of prediction uncertainty (std)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Set round-number x-axis ticks using a 1-2-5 nice step or a user-provided step
    ax = plt.gca()
    xmin, xmax = ax.get_xlim()

    def choose_nice_step(xmin, xmax, target=xticks_count):
        span = float(xmax - xmin)
        if not (np.isfinite(span) and span > 0):
            return None
        rough = span / max(3, int(target))
        exp = np.floor(np.log10(rough))
        base = 10 ** exp
        frac = rough / base
        for nice in (1.0, 2.0, 2.5, 5.0, 10.0):
            if frac <= nice:
                return nice * base
        return 10.0 * base

    step = tick_step if (tick_step is not None and tick_step > 0) else choose_nice_step(xmin, xmax)
    if step is not None and np.isfinite(step) and step > 0:
        ax.xaxis.set_major_locator(MultipleLocator(step))
        # Format with 3 decimals which nicely shows 0.005, 0.010, etc.
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))

    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, 'hist_stds.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print('  plot saved: hist_stds.png')
    plt.show()


def plot_mean_difference_vs_current(results, save_plot=True):
    """Extra: scatter of (Model A - Model B) predicted mean vs current_A, with histogram of differences."""
    df_a = results['model_a']
    df_b = results['model_b']
    if 'current_A' not in df_a.columns:
        return  # skip if current not available

    diff = df_a['cell_voltage_V_model_a'].values - df_b['cell_voltage_V_model_b'].values
    current = df_a['current_A'].values

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(current, diff, s=8, alpha=0.6, edgecolors='none', c='tab:purple')
    axes[0].axhline(0.0, color='black', lw=0.8, alpha=0.7)
    axes[0].set_xlabel('Current (A)')
    axes[0].set_ylabel('Mean voltage difference (A - B) [V]')
    axes[0].set_title('Mean difference vs current')
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(diff, bins=60, color='tab:purple', alpha=0.8, edgecolor='black')
    axes[1].axvline(0.0, color='black', lw=0.8, alpha=0.7)
    axes[1].set_xlabel('Mean voltage difference (A - B) [V]')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of mean differences')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, 'mean_difference.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print('  plot saved: mean_difference.png')
    plt.show()


def plot_identity_hexbin_means(results, gridsize=60, save_plot=True, model_name_a='Model A', model_name_b='Model B'):
    """Hexbin of Model A vs Model B mean predictions with y=x line, square axes."""
    df_a = results['model_a']
    df_b = results['model_b']
    x = df_a['cell_voltage_V_model_a'].values
    y = df_b['cell_voltage_V_model_b'].values

    fig, ax = plt.subplots(figsize=(6, 6))
    hb = ax.hexbin(x, y, gridsize=gridsize, cmap='viridis', mincnt=1)
    cbar = plt.colorbar(hb)
    cbar.set_label('count')
    lim_min = min(x.min(), y.min())
    lim_max = max(x.max(), y.max())
    ax.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', lw=1, alpha=0.8)
    # Make axes equal and square
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel(f'{model_name_a} mean (V)')
    ax.set_ylabel(f'{model_name_b} mean (V)')
    ax.set_title(f'{model_name_a} vs {model_name_b} (means)')
    ax.grid(True, alpha=0.3)

    # Quick stats annotation
    if x.size > 1 and y.size > 1:
        r = np.corrcoef(x, y)[0, 1]
        bias = float(np.mean(x - y))
        ax.text(0.05, 0.95, f"r={r:.3f}\nbias(A-B)={bias:.4f} V", transform=ax.transAxes,
                va='top', ha='left', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    plt.tight_layout()
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, 'identity_hexbin_means.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print('  plot saved: identity_hexbin_means.png')
    plt.show()


def plot_binned_summaries_vs_current(results, nbins=15, save_plot=True, model_name_a='Model A', model_name_b='Model B'):
    """Binned summaries vs current_A: left=mean predictions with error bars, right=avg predicted std with error bars."""
    df_a = results['model_a']
    df_b = results['model_b']
    if 'current_A' not in df_a.columns:
        print('Skipping binned summaries: current_A not found.')
        return

    cur = df_a['current_A'].values
    edges = np.linspace(cur.min(), cur.max(), nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def bin_stats(df, edges):
        mean_vals = []
        mean_err = []
        unc_vals = []
        unc_err = []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            mask = (df['current_A'] >= lo) & (df['current_A'] < hi) if i < len(edges) - 2 else (df['current_A'] >= lo) & (df['current_A'] <= hi)
            m = df.loc[mask, 'cell_voltage_V_model_a' if 'cell_voltage_V_model_a' in df.columns else 'cell_voltage_V_model_b']
            s = df.loc[mask, 'cell_voltage_std_V_model_a' if 'cell_voltage_std_V_model_a' in df.columns else 'cell_voltage_std_V_model_b']
            if m.size:
                mean_vals.append(float(m.mean()))
                mean_err.append(float(m.std(ddof=1)) if m.size > 1 else 0.0)
                unc_vals.append(float(s.mean()))
                unc_err.append(float(s.std(ddof=1)) if s.size > 1 else 0.0)
            else:
                mean_vals.append(np.nan)
                mean_err.append(np.nan)
                unc_vals.append(np.nan)
                unc_err.append(np.nan)
        return np.array(mean_vals), np.array(mean_err), np.array(unc_vals), np.array(unc_err)

    a_mean, a_mean_err, a_unc, a_unc_err = bin_stats(df_a, edges)
    b_mean, b_mean_err, b_unc, b_unc_err = bin_stats(df_b, edges)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    # Means with error bars
    axes[0].errorbar(centers, a_mean, yerr=a_mean_err, fmt='-o', color='tab:blue', alpha=0.8, label=model_name_a)
    axes[0].errorbar(centers, b_mean, yerr=b_mean_err, fmt='-o', color='tab:orange', alpha=0.8, label=model_name_b)
    axes[0].set_xlabel('Current (A)')
    axes[0].set_ylabel('Mean predicted voltage (V)')
    axes[0].set_title('Binned mean predictions')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Avg predicted std with error bars
    axes[1].errorbar(centers, a_unc, yerr=a_unc_err, fmt='-o', color='tab:blue', alpha=0.8, label=model_name_a)
    axes[1].errorbar(centers, b_unc, yerr=b_unc_err, fmt='-o', color='tab:orange', alpha=0.8, label=model_name_b)
    axes[1].set_xlabel('Current (A)')
    axes[1].set_ylabel('Average predicted std (V)')
    axes[1].set_title('Binned uncertainties')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, 'binned_summaries_vs_current.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print('  plot saved: binned_summaries_vs_current.png')
    plt.show()


def plot_mean_vs_current_with_uncertainty(results, nbins=30, save_plot=True, model_name_a='Model A', model_name_b='Model B'):
    """Mean cell voltage vs current_A with ± predicted std as shaded area for each model."""
    df_a = results['model_a']
    df_b = results['model_b']
    if 'current_A' not in df_a.columns:
        print('Skipping mean vs current plot: current_A not found.')
        return

    cur = df_a['current_A'].values
    edges = np.linspace(cur.min(), cur.max(), nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def binned_mean_and_unc(df, edges, mean_col, std_col):
        means, uncs = [], []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            mask = (df['current_A'] >= lo) & (df['current_A'] < hi) if i < len(edges) - 2 else (df['current_A'] >= lo) & (df['current_A'] <= hi)
            m = df.loc[mask, mean_col]
            s = df.loc[mask, std_col]
            means.append(float(m.mean()) if m.size else np.nan)
            # Use average predicted std as uncertainty band
            uncs.append(float(s.mean()) if s.size else np.nan)
        return np.array(means), np.array(uncs)

    a_mean, a_unc = binned_mean_and_unc(df_a, edges, 'cell_voltage_V_model_a', 'cell_voltage_std_V_model_a')
    b_mean, b_unc = binned_mean_and_unc(df_b, edges, 'cell_voltage_V_model_b', 'cell_voltage_std_V_model_b')

    plt.figure(figsize=(10, 5))
    col_a, col_b = 'tab:blue', 'tab:orange'

    valid_a = ~np.isnan(a_mean) & ~np.isnan(a_unc)
    valid_b = ~np.isnan(b_mean) & ~np.isnan(b_unc)

    # Model A line and band
    plt.plot(centers[valid_a], a_mean[valid_a], color=col_a, label=model_name_a)
    plt.fill_between(centers[valid_a], a_mean[valid_a] - a_unc[valid_a], a_mean[valid_a] + a_unc[valid_a],
                     color=col_a, alpha=0.2)

    # Model B line and band
    plt.plot(centers[valid_b], b_mean[valid_b], color=col_b, label=model_name_b)
    plt.fill_between(centers[valid_b], b_mean[valid_b] - b_unc[valid_b], b_mean[valid_b] + b_unc[valid_b],
                     color=col_b, alpha=0.2)

    plt.xlabel('Current (A)')
    plt.ylabel('Cell Voltage (V)')
    plt.title('Mean cell voltage vs current with ± predicted std')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    if save_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_path = os.path.join(script_dir, 'mean_vs_current_with_uncertainty.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print('  plot saved: mean_vs_current_with_uncertainty.png')
    plt.show()


print("=" * 50)

# Set your two model paths here
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path_a = r"C:\dev\h175_model\03_stack\04_EKPO_Stack_SimModel\01_model_analysis\1_experiment_gpr_doe_model_high_amp_multicsale_P10_with EKPO_features\gpr_model_cell_voltage_high_amp.pth"
model_path_b = r"C:\dev\h175_model\03_stack\04_EKPO_Stack_SimModel\01_model_analysis\2_experiment_gpr_doe_model_EKPO_ANN_multiscale_cathode_dpt\gpr_model_cell_voltage_EKPO_ANN.pth"
model_name_a = 'P10'
model_name_b = 'EKPO'

# Step 1: Create DOE dataset
print("\nStep 1: Creating DOE dataset...")
param_ranges = {
    "current_A": (400, 800),
    "h2_concentration_perc": (50, 100),
    "stoich_cathode_": (1.5, 5.0),
    "pressure_cathode_in_bara": (1.0, 3.0),
    "dew_point_anode_degC": (40, 70),
    "dew_point_cathode_degC": (30, 95),
    "temp_coolant_inlet_degC": (60, 85),
    "temp_coolant_outlet_degC": (60, 90),
}
n_samples = int(1e5)
doe_df = create_doe_dataset(param_ranges, n_samples=n_samples, doe_type='lhs')

# Step 2: Load two GPR models
print("\nStep 2: Loading GPR models...")
model_a = load_gpr_model(model_path_a)
model_b = load_gpr_model(model_path_b)

# Step 3: Evaluate both models on DOE
print("\nStep 3: Evaluating GPR models...")
# Quick validation: ensure DOE has all required features
required_a = list(model_a.feature_names)
required_b = list(model_b.feature_names)
missing_a = [c for c in required_a if c not in doe_df.columns]
missing_b = [c for c in required_b if c not in doe_df.columns]
if missing_a or missing_b:
    print("ERROR: DOE is missing required feature columns.")
    if missing_a:
        print("  Missing for model A:", missing_a)
    if missing_b:
        print("  Missing for model B:", missing_b)
    raise KeyError("DOE column mismatch with model feature_names. Update param_ranges names to match.")
df_a = evaluate_gpr_model(model_a, doe_df, label='model_a')
df_b = evaluate_gpr_model(model_b, doe_df, label='model_b')
results = {"model_a": df_a, "model_b": df_b}

# Step 4: Generate comparison plots
print("\nStep 4: Plots")

# Pairwise agreement of means (square axes)
plot_identity_hexbin_means(results, save_plot=False, model_name_a=model_name_a, model_name_b=model_name_b)

# Uncertainty distribution comparison
plot_hist_stds(results, save_plot=False, model_name_a=model_name_a, model_name_b=model_name_b)

# Optional: distribution of mean differences vs current
plot_mean_difference_vs_current(results, save_plot=False)

# Mean vs current with ±std band
#plot_mean_vs_current_with_uncertainty(results, save_plot=False, model_name_a=model_name_a, model_name_b=model_name_b)