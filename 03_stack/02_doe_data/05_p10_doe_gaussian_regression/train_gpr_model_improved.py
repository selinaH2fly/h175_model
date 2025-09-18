"""The objective of this project is to train a Gaussian process regression model on Powercell DoE data.

This improved version uses the new data_processing_improved.py module for standardized, 
maintainable data loading, filtering, and feature selection.

Author: Stefan Notter
Date: June 2024
Improved: December 2024
"""

# Import libraries
import os
import csv
import numpy as np
import torch
import gpytorch
import matplotlib.pyplot as plt
import seaborn as sns  # For correlation matrix heatmap
import random
from pathlib import Path
import argparse


# Import custom classes and functions
import gpr_onnx_fmu_toolkit
import parameters
from file_handling import create_experiment_folder
from gpr_model import (ExactGPModel_RBF, ExactGPModel_RBF_MultiLenscale, 
                      ExactGPModel_RBF_ARD, ExactGPModel_Matern_ARD,GPRExportWrapper,
                      analyze_learned_hyperparameters, setup_enhanced_likelihood)

# Import improved data processing functions
from data_processing_improved import (
    load_dataset, 
    select_features, 
    show_available_features,
    set_debug_mode,
    info_print,
    debug_print,
    _validate_all_mappings,
    load_external_file,
    get_features_for_target
)

# Import existing evaluation and analysis functions
from prediction_performance_evaluation import eval_prediction_performance, plot_prediction_performance
from partial_dependence_analysis import plot_partial_dependence


def preprocess_data_improved(df, target_column, test_fraction=0.2, random_seed=42):
    """
    Improved preprocessing function that converts pandas DataFrame to normalized tensors
    
    Args:
        df: pandas DataFrame with features and target (already filtered and selected)
        target_column: str - name of target column
        test_fraction: float - fraction of data to use for testing
        random_seed: int - random seed for reproducible train/test split
        
    Returns:
        tuple: (train_input_tensor, train_target_tensor, test_input_tensor, test_target_tensor,
                (input_data_mean, input_data_std), (target_data_mean, target_data_std), feature_names)
    """
    
    # Separate features and target
    feature_columns = [col for col in df.columns if col != target_column]
    features_df = df[feature_columns]
    target_series = df[target_column]
    
    info_print(f"Preprocessing data: {len(df)} samples, {len(feature_columns)} features")
    debug_print(f"Features: {feature_columns}")
    debug_print(f"Target: {target_column}")
    
    # Convert to numpy arrays
    X = features_df.values.astype(np.float32)
    y = target_series.values.astype(np.float32)
    
    # Check for NaN or inf values
    if np.isnan(X).any() or np.isinf(X).any():
        info_print("WARNING: NaN or inf values found in features. Removing affected rows...")
        valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X = X[valid_mask]
        y = y[valid_mask]
        info_print(f"Data after cleaning: {len(X)} samples")
    
    if np.isnan(y).any() or np.isinf(y).any():
        info_print("WARNING: NaN or inf values found in target. Removing affected rows...")
        valid_mask = np.isfinite(y)
        X = X[valid_mask]
        y = y[valid_mask]
        info_print(f"Data after cleaning: {len(X)} samples")
    
    # Set random seed for reproducible train/test split
    np.random.seed(random_seed)
    
    # Create train/test split
    n_samples = len(X)
    n_test = int(n_samples * test_fraction)
    n_train = n_samples - n_test
    
    # Random shuffle indices
    indices = np.random.permutation(n_samples)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]
    
    # Split the data
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    info_print(f"Train/test split: {len(X_train)} train, {len(X_test)} test samples")
    
    # Normalize features (fit on training data only)
    input_data_mean = X_train.mean(axis=0)
    input_data_std = X_train.std(axis=0)
    
    # Avoid division by zero for constant features
    input_data_std = np.where(input_data_std == 0, 1.0, input_data_std)
    
    X_train_normalized = (X_train - input_data_mean) / input_data_std
    X_test_normalized = (X_test - input_data_mean) / input_data_std
    
    # Normalize target (fit on training data only)
    target_data_mean = y_train.mean()
    target_data_std = y_train.std()
    
    # Avoid division by zero for constant target
    if target_data_std == 0:
        target_data_std = 1.0
    
    y_train_normalized = (y_train - target_data_mean) / target_data_std
    y_test_normalized = (y_test - target_data_mean) / target_data_std
    
    # Convert to PyTorch tensors
    train_input_tensor = torch.tensor(X_train_normalized, dtype=torch.float32)
    train_target_tensor = torch.tensor(y_train_normalized, dtype=torch.float32)
    test_input_tensor = torch.tensor(X_test_normalized, dtype=torch.float32)
    test_target_tensor = torch.tensor(y_test_normalized, dtype=torch.float32)
    
    # Convert normalization parameters to tensors for compatibility with existing plot functions
    input_data_mean = torch.tensor(input_data_mean, dtype=torch.float32)
    input_data_std = torch.tensor(input_data_std, dtype=torch.float32)
    target_data_mean = torch.tensor(target_data_mean, dtype=torch.float32)
    target_data_std = torch.tensor(target_data_std, dtype=torch.float32)
    
    # Store feature names
    feature_names = feature_columns
    
    debug_print(f"Input normalization - mean: {input_data_mean}, std: {input_data_std}")
    debug_print(f"Target normalization - mean: {target_data_mean}, std: {target_data_std}")
    debug_print(f"Tensor shapes: train_input {train_input_tensor.shape}, train_target {train_target_tensor.shape}")
    debug_print(f"Tensor shapes: test_input {test_input_tensor.shape}, test_target {test_target_tensor.shape}")
    
    return (train_input_tensor, train_target_tensor, test_input_tensor, test_target_tensor,
            (input_data_mean, input_data_std), (target_data_mean, target_data_std), feature_names)



def train_gpr_model_improved(target='cell_voltage_V', cutoff_current=0, pretrained_model=None, 
                            data='275_cells_750A', kernel='rbf_simple', custom_features=None, compile_model=False):
    """
    Train a GPR model using improved data processing pipeline
    
    Args:
        target: str - target variable name (using standardized nomenclature)
        cutoff_current: float - minimum current threshold for filtering
        pretrained_model: str - path to pretrained model (optional)
        data: str - dataset identifier ('275_cells_750A', '275_cells_HT', '455_cells_550A', 'EKPO_ANN')
        kernel: str - kernel type ('rbf_simple', 'rbf_multilenscale') 
        custom_features: list - custom feature selection (optional)
        compile_model: bool - whether to compile the model
    """
    
    # Load parameters
    _params_training = parameters.Training_Parameters()
    _params_logging = parameters.Logging_Parameters()
    _params_physics = parameters.Physical_Parameters()

    # Set the random seed for reproducibility
    if _params_training.seed is not None:
        random.seed(_params_training.seed)
        np.random.seed(_params_training.seed)
        torch.manual_seed(_params_training.seed)

    # Create a folder to store the training results
    create_experiment_folder(_params_training=_params_training, _params_logging=_params_logging, data=data, target=target, kernel=kernel)

    info_print(f"=" * 80)
    info_print(f"TRAINING GPR MODEL")
    info_print(f"=" * 80)
    info_print(f"Target: {target}")
    info_print(f"Dataset: {data}")
    info_print(f"Kernel: {kernel}")
    info_print(f"Cutoff current: {cutoff_current} A")

    # =====================================================================================
    # STEP 1: LOAD AND STANDARDIZE DATA
    # =====================================================================================
    
    info_print(f"\n" + "-" * 50)
    info_print("STEP 1: Loading and standardizing data...")
    info_print("-" * 50)
    

    
    # if data not in predefined_datasets:
    #     # This is likely an external file path
    #     info_print(f"External file detected: {data}")
    #     df, units = load_external_file(data)
    #     info_print("External file loading is currently in test mode")
    #     #return None  # For now, exit early to test the argument passing
    # else:
    # Load predefined dataset
    df, units = load_dataset(
        dataset_type=data, 
        params_physics=_params_physics,
        target_sheet=target,
        cutoff_current=cutoff_current,
        max_stoich_anode=5.0,
        max_stoich_cathode=5.0
    )
    
    info_print(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns")
    
    #Show actual columns available in the processed dataframe

    debug_print(f"\nActual columns available in processed dataset ({len(df.columns)} total):")
    for i, col in enumerate(sorted(df.columns)):
        debug_print(f"  {i+1:2d}: {col}")
    
    # Show available features for user reference
    if custom_features is None or (isinstance(custom_features, list) and len(custom_features) == 1 and custom_features[0] is None):
        info_print(f"\nNo custom features specified.")
        info_print("\nInstead of training, features were listed. Provide features to start training.")
        info_print("Example usage:")
        info_print(f'python train_gpr_model_improved.py --data {data} --features "current_A" "stoich_cathode_" "temperature_coolant_inlet_degC"')
        return None

    _validate_all_mappings()
    # =====================================================================================
    # STEP 2: FEATURE SELECTION
    # =====================================================================================
    
    info_print(f"\n" + "-" * 50)
    info_print("STEP 2: Feature selection...")
    info_print("-" * 50)


    target_specific_features = get_features_for_target(target, features=custom_features)
    features_df = select_features(df, features=target_specific_features)
    
    # Check if target exists in the loaded dataframe
    if target not in df.columns:
        available_targets = [col for col in df.columns if any(x in col.lower() for x in ['voltage', 'current', 'power', 'temperature'])]
        raise ValueError(f"Target '{target}' not found in dataset. Available potential targets: {available_targets}")
    
    # Create final dataframe with features + target
    modeling_df = features_df.copy()
    modeling_df[target] = df[target]
    
    info_print(f"Final modeling dataset: {len(modeling_df)} rows, {len(modeling_df.columns)} columns")
    info_print(f"Target: {target}")

    # =====================================================================================
    # STEP 3: PREPROCESSING
    # =====================================================================================
    
    info_print(f"\n" + "-" * 50)
    info_print("STEP 3: Preprocessing data...")
    info_print("-" * 50)
    
    train_input_tensor, train_target_tensor, test_input_tensor, test_target_tensor, \
    (input_data_mean, input_data_std), (target_data_mean, target_data_std), feature_names = \
        preprocess_data_improved(modeling_df, target, test_fraction=0.2, random_seed=42)

    # Print the features used for training
    info_print(f'\nTraining GPR model for target "{target}" with features:')
    for i, feature in enumerate(feature_names):
        info_print(f'  {i:2d}: {feature}')

    # =====================================================================================
    # STEP 4: MODEL SETUP AND TRAINING
    # =====================================================================================
    
    info_print(f"\n" + "-" * 50)
    info_print("STEP 4: Setting up and training model...")
    info_print("-" * 50)
    
    # Enhanced likelihood with better uncertainty quantification
    likelihood = setup_enhanced_likelihood(target_data=train_target_tensor, noise_level='auto')
    
    # Enhanced kernel selection with ARD capabilities
    if kernel == 'rbf_simple':
        model = ExactGPModel_RBF(train_input_tensor, train_target_tensor, likelihood)
        print("\nUsing Simple RBF Kernel.\n")
    elif kernel == 'rbf_multilenscale':
        model = ExactGPModel_RBF_MultiLenscale(train_input_tensor, train_target_tensor, likelihood)
        print("\nUsing Multi Length Scale RBF Kernel.")
        debug_print("This is a new kernel. Please verify model performance with snapshots!\n")
    elif kernel == 'rbf_ard':
        model = ExactGPModel_RBF_ARD(train_input_tensor, train_target_tensor, likelihood)
        print("\nUsing RBF with Automatic Relevance Determination (ARD).")
        debug_print("This kernel learns individual feature importance and provides better uncertainty quantification.\n")
    elif kernel == 'matern_ard':
        model = ExactGPModel_Matern_ARD(train_input_tensor, train_target_tensor, likelihood)
        nu_value = model.covar_module.base_kernel.nu
        info_print(f"Using Nu={nu_value}, rough->1.5->2.5->smooth")
        debug_print("Less smooth than RBF, learns feature importance, good for fuel cell applications.\n")
    else:
        raise ValueError('Invalid kernel selection!')
        
    print(f"Model uses ARD: {hasattr(model.covar_module.base_kernel, 'ard_num_dims') if hasattr(model.covar_module, 'base_kernel') else False}")
    
    # Load the pretrained model if provided
    if pretrained_model is not None:
        my_dir = os.getcwd()
        pretrained_model_path = os.path.join(Path(my_dir).parents[0], pretrained_model)
        model.load_state_dict(torch.load(pretrained_model_path))

    # Standard optimizer setup - works reliably with all GPyTorch models
    optimizer = torch.optim.Adam(model.parameters(), lr=_params_training.learning_rate)
    
    # Add learning rate scheduler for better convergence
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(_params_training.iterations)//4, eta_min=_params_training.learning_rate * 0.01
    )
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    # List to store the loss values and iterations
    loss_list = []
    test_loss_list = []
    iterations = []

    # =====================================================================================
    # STEP 5: TRAINING LOOP
    # =====================================================================================
    
    info_print(f"\nStarting training for {_params_training.iterations:.0f} iterations...")
    info_print(f"Logging every {_params_logging.log_interval} iterations")
    
    # Initialize hyperparameter logging CSV file with proper headers
    hyperparameter_file = 'hyperparameter_evolution.csv'
    with open(hyperparameter_file, 'w', newline='') as f:
        writer = csv.writer(f)
        # Write header with feature-specific column names
        if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
            lengthscale_names = [f'lengthscale_{name}' for name in feature_names]
            header = ['iteration', 'outputscale', 'noise'] + lengthscale_names
        else:
            header = ['iteration', 'outputscale', 'noise', 'lengthscales']
        writer.writerow(header)

    # Training loop
    training_iterations = int(_params_training.iterations)
    for i in range(training_iterations):

        model.train()
        likelihood.train()

        optimizer.zero_grad()
        output = model(train_input_tensor)
        loss = -mll(output, train_target_tensor)

        if i % _params_logging.log_interval == 0:

            # Plot the model performance
            plot_prediction_performance(model, likelihood, test_input_tensor, test_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=True)
            plot_prediction_performance(model, likelihood, train_input_tensor, train_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=False)

            # Compute the test loss
            test_loss = eval_prediction_performance(model, likelihood, mll, test_input_tensor, test_target_tensor)
            print(f'Iteration {i:04d}/{training_iterations} - Training Loss: {loss.item():02.4f} - Test Loss: {test_loss.item():02.4f}')
            loss_list.append(loss.item())
            test_loss_list.append(test_loss.item())
            iterations.append(i)
            
            # Log hyperparameter evolution (append to CSV during training)
            try:
                with open(hyperparameter_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    outputscale = model.covar_module.outputscale.detach().item() if hasattr(model.covar_module, 'outputscale') else 0.0
                    noise = likelihood.noise.detach().item() if hasattr(likelihood, 'noise') else 0.0
                    
                    if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
                        lengthscales = model.covar_module.base_kernel.lengthscale.detach().cpu().numpy().flatten()
                        row = [i, outputscale, noise] + list(lengthscales)
                    else:
                        lengthscale_str = "N/A"
                        row = [i, outputscale, noise, lengthscale_str]
                    writer.writerow(row)
            except Exception as e:
                debug_print(f"Warning: Hyperparameter logging failed at iteration {i}: {e}")

        loss.backward()
        optimizer.step()  # the actual update step!
        scheduler.step()  # Update learning rates

    # Print and save the final loss values
    i = i + 1
    if i % _params_logging.log_interval != 0:  # Only log final if not already logged

        plot_prediction_performance(model, likelihood, test_input_tensor, test_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=True)
        plot_prediction_performance(model, likelihood, train_input_tensor, train_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=False)

        test_loss = eval_prediction_performance(model, likelihood, mll, test_input_tensor, test_target_tensor)
        print(f'Final - Iteration {i:04d}/{training_iterations} - Training Loss: {loss.item():02.4f} - Test Loss: {test_loss.item():02.4f}\n')
        loss_list.append(loss.item())
        test_loss_list.append(test_loss.item())
        iterations.append(i)
        
        # Log final hyperparameter values (append to existing CSV)
        try:
            with open(hyperparameter_file, 'a', newline='') as f:
                writer = csv.writer(f)
                outputscale = model.covar_module.outputscale.detach().item() if hasattr(model.covar_module, 'outputscale') else 0.0
                noise = likelihood.noise.detach().item() if hasattr(likelihood, 'noise') else 0.0
                
                if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
                    lengthscales = model.covar_module.base_kernel.lengthscale.detach().cpu().numpy().flatten()
                    row = [i, outputscale, noise] + list(lengthscales)
                else:
                    lengthscale_str = "N/A"
                    row = [i, outputscale, noise, lengthscale_str]
                writer.writerow(row)
        except Exception as e:
            debug_print(f"Warning: Final hyperparameter logging failed: {e}")
    
    info_print(f"Hyperparameter evolution saved: {hyperparameter_file}")
    
    # Analyze learned hyperparameters (works for all kernel types)
    try:
        hyperparameter_results = analyze_learned_hyperparameters(model, feature_names, target, save_to_file=True)
    except Exception as e:
        print(f"Warning: Hyperparameter analysis failed: {e}")
        hyperparameter_results = {}

    # =====================================================================================
    # STEP 6: SAVE MODEL AND RESULTS
    # =====================================================================================
    
    info_print(f"\n" + "-" * 50)
    info_print("STEP 6: Saving model and results...")
    info_print("-" * 50)
    
    # Save model dictionary
    model_dict = {
        'model_state_dict': model.state_dict(),
        'likelihood_state_dict': likelihood.state_dict(),
        'input_data_mean': input_data_mean,
        'input_data_std': input_data_std,
        'target_data_mean': target_data_mean,
        'target_data_std': target_data_std,
        'feature_names': feature_names,
        'train_input_tensor': train_input_tensor,
        'train_target_tensor': train_target_tensor,
        'model_type': kernel,
        'target': target
    }
    
    model_filename = f'gpr_model_{target}_{data}'
    
    # Model compilation if requested
    if compile_model:

        ## TODO pth wieder weg machen, nur für test
        model_filename_pth = model_filename+ '.pth'
        torch.save(model_dict, model_filename_pth)
        ## TODO achtung achtung siehe oben 

        wrapped = GPRExportWrapper(model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std)
        wrapped.eval().cpu()
        wrapped.zero_grad() 
        
        model_filename_onnx = gpr_onnx_fmu_toolkit.create_onnx_from_pth(wrapped, model_filename)
        model_filename_fmu = gpr_onnx_fmu_toolkit.create_fmu_from_onnx(model_filename_onnx)
        gpr_onnx_fmu_toolkit.test_predictions(model_filename_onnx, model_filename_pth, target, model_filename_fmu)
        model_filename=model_filename_onnx
    else:   
        model_filename = model_filename+ '.pth'
        torch.save(model_dict, model_filename)
       

    # Save loss evolution
    with open('loss_values.dat', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(zip(iterations, loss_list, test_loss_list))
    info_print("Loss values saved: loss_values.dat")

    # =====================================================================================
    # STEP 7: ANALYSIS AND VISUALIZATION
    # =====================================================================================
    
    # info_print(f"\n" + "-" * 50)
    # info_print("STEP 7: Creating analysis plots...")
    # info_print("-" * 50)
    
    # # Create directories for analysis
    # os.makedirs('partial_dependence_analysis', exist_ok=True)
    # os.makedirs('partial_dependence_analysis/partial_dependence_plots', exist_ok=True) 
    # os.makedirs('partial_dependence_analysis/partial_dependence_data', exist_ok=True)

    # # Generate correlation matrix heatmap for selected features
    # info_print("Creating correlation matrix plot...")
    # features_only_df = modeling_df.drop(columns=[target])  # Remove target from correlation analysis
    # corr_matrix = features_only_df.corr()
    
    # # Create correlation heatmap with fixed color range from -1 to 1
    # plt.figure(figsize=(12, 10))
    # sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', square=True, 
    #             linewidths=0.5, cbar_kws={"shrink": .8}, 
    #             vmin=-1, vmax=1, center=0)
    # plt.title('Correlation Matrix of Selected Features')
    # plt.tight_layout()
    # plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
    # plt.close()
    # info_print("Correlation matrix plot saved: correlation_matrix.png")

    # # Generate partial dependence plots if current_A is in features
    # if 'current_A' in feature_names:
    #     current_values = [200, 300, 400, 500, 600, 700]
    #     info_print(f"Generating partial dependence plots for current values: {current_values}")
    #     for current_value in current_values:
    #         plot_partial_dependence(model, train_input_tensor, feature_names=feature_names, 
    #                               target=target, input_normalization=(input_data_mean, input_data_std), 
    #                               target_normalization=(target_data_mean, target_data_std), 
    #                               fixed_feature='current_A', fixed_value=current_value)

    # # Plot the loss to a new figure with smart log scale handling
    # fig = plt.figure(figsize=(8, 6))
    # plt.plot(iterations, loss_list, label='Training Loss')
    # plt.plot(iterations, test_loss_list, label='Validation Loss')    
    # plt.xlabel('Iterations')
    
    # # Smart log scale handling
    # all_losses = loss_list + test_loss_list
    # if min(all_losses) > 0:
    #     plt.yscale('log')
    #     plt.ylabel('Negative MLL (Loss) - Log Scale')
    # else:
    #     plt.ylabel('Negative MLL (Loss) - Linear Scale')
    #     print(f"Note: Using linear scale because minimum loss is {min(all_losses):.4f}")
    #     print("      Negative MLL indicates very good model fit!")
    
    # plt.legend()
    # plt.grid(True, zorder=1)
    # plt.title('Loss During Training')
    # plt.savefig('loss_evolution.png', dpi=300, bbox_inches='tight')
    # plt.close()

    # =====================================================================================
    # TRAINING COMPLETED
    # =====================================================================================
    
    info_print(f"\n" + "=" * 80)
    info_print(f"TRAINING COMPLETED SUCCESSFULLY!")
    info_print(f"=" * 80)
    info_print(f"Target: {target}")
    info_print(f"Dataset: {data} ({len(modeling_df)} samples)")
    info_print(f"Features: {len(feature_names)} selected")
    info_print(f"Final Training Loss: {loss_list[-1]:.4f}")
    info_print(f"Final Test Loss: {test_loss_list[-1]:.4f}")
    info_print(f"Model saved: {model_filename}")
    info_print("=" * 80)

    return model, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names


# =====================================================================================
# COMMAND LINE INTERFACE
# =====================================================================================

if __name__ == '__main__':
    # Create argument parser
    parser = argparse.ArgumentParser(description="Train a GPR model using improved data processing pipeline")
    ## TODO Raus machen
    # parser.add_argument("--debug", action='store_true', help="Enable debug mode for detailed output")
    
    parser.add_argument("--compile", action='store_true', help="Compile the trained model for optimized inference")
    
    parser.add_argument("-t", "--target", type=str, default="cell_voltage_V", help="Target variable (standardized name, e.g., 'cell_voltage_V')")

    parser.add_argument("-c", "--cutoff", type=float, default=20.0, help="Minimum current threshold for data filtering (A)")

    parser.add_argument("-m", "--model", type=str, default=None, help="Path to pretrained GPR model")
    ## TODO Raus machen
    # parser.add_argument("--data", type=str, default="275_cells_750A", choices=["275_cells_750A", "23_cells_HT", "455_cells_550A", "EKPO_ANN"], help="Dataset identifier")

    parser.add_argument("--data-file", type=str, default=None, help="Path to external data file (alternative to --data)")

    parser.add_argument("-k", "--kernel", default="matern_ard", type=str, choices=["rbf_simple", "rbf_multilenscale", "rbf_ard", ""], help="Kernel type")

    parser.add_argument("--features", type=str, nargs='*',
                        help="Custom feature list (standardized names). Leave empty to see available features.",
                        default=[# None
                                'current_A',
                                "hydrogen_concentration_anode_perc",
                                "stoich_anode_",
                                "stoich_cathode_",
                                "pressure_anode_inlet_barg",
                                "pressure_cathode_inlet_barg",
                                "temperature_dewpoint_anode_gas_degC",
                                "temperature_dewpoint_cathode_gas_degC",
                                "temperature_coolant_inlet_degC",
                                "temperature_coolant_outlet_degC",
                                 ])
    
    args = parser.parse_args()
    
    # Set debug mode if requested
    if args.debug:
        set_debug_mode(False)
    
    info_print("Starting GPR training with improved data processing...")
    info_print(f"Arguments: {vars(args)}")

    # Handle empty feature list case
    features_to_use = args.features if args.features and len(args.features) > 0 else None

    # Train the model
    result = train_gpr_model_improved(
        target=args.target,
        cutoff_current=args.cutoff,
        pretrained_model=args.model,
        data=args.data_file if args.data_file else args.data,
        kernel=args.kernel,
        custom_features=features_to_use,
        compile_model=args.compile
    )
    
    # If result is None, it means features were listed instead of training
    if result is None:
        info_print("\nScript completed successfully - features listed.")
    else:
        info_print("\nScript completed successfully - training finished.")
