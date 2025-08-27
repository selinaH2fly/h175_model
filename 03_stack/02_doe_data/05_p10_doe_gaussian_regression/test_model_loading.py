#!/usr/bin/env python3
"""
Temporary test script to load all 4 trained GPR models and print their information.
This script tests the robust model loading functionality across different kernel types.
"""

import os
import torch
from file_handling import load_gpr_model

def print_model_info(model_container, model_name):
    """Print detailed information about a loaded model."""
    print(f"\n{'='*60}")
    print(f"MODEL: {model_name}")
    print(f"{'='*60}")
    
    # Basic model information
    print(f"Target: {model_container.target}")
    print(f"Model Type: {model_container.model.__class__.__name__}")
    print(f"Likelihood Type: {model_container.likelihood.__class__.__name__}")
    print(f"Number of Features: {len(model_container.feature_names)}")
    print(f"Training Data Shape: {model_container.model.train_inputs[0].shape}")
    
    # Feature information
    print(f"\nFeature Names:")
    for i, feature in enumerate(model_container.feature_names):
        print(f"  {i+1:2d}. {feature}")
    
    # Normalization information
    print(f"\nData Normalization:")
    print(f"  Input mean range: [{model_container.input_data_mean.min():.4f}, {model_container.input_data_mean.max():.4f}]")
    print(f"  Input std range:  [{model_container.input_data_std.min():.4f}, {model_container.input_data_std.max():.4f}]")
    print(f"  Target mean: {model_container.target_data_mean:.4f}")
    print(f"  Target std:  {model_container.target_data_std:.4f}")
    
    # Model-specific hyperparameters
    print(f"\nModel Hyperparameters:")
    
    # Likelihood noise
    if hasattr(model_container.likelihood, 'noise'):
        noise_val = model_container.likelihood.noise.item()
        print(f"  Likelihood noise: {noise_val:.6f}")
    
    # Kernel information
    kernel = model_container.model.covar_module
    print(f"  Kernel type: {kernel.__class__.__name__}")
    
    # Output scale (if available)
    if hasattr(kernel, 'outputscale'):
        output_scale = kernel.outputscale.item()
        print(f"  Output scale: {output_scale:.6f}")
    
    # Base kernel information
    if hasattr(kernel, 'base_kernel'):
        base_kernel = kernel.base_kernel
        print(f"  Base kernel: {base_kernel.__class__.__name__}")
        
        # Lengthscales (key for ARD analysis)
        if hasattr(base_kernel, 'lengthscale'):
            lengthscales = base_kernel.lengthscale.squeeze()
            if lengthscales.numel() > 1:  # ARD kernel
                print(f"  Lengthscales (ARD): {lengthscales.numel()} individual scales")
                for i, ls in enumerate(lengthscales):
                    print(f"    {model_container.feature_names[i]:20s}: {ls.item():.6f}")
                    
                # Feature importance analysis (inverse of lengthscale)
                importance = 1.0 / lengthscales
                importance_normalized = importance / importance.sum()
                print(f"\n  Feature Importance (normalized):")
                sorted_indices = torch.argsort(importance_normalized, descending=True)
                for rank, idx in enumerate(sorted_indices):
                    print(f"    {rank+1:2d}. {model_container.feature_names[idx]:20s}: {importance_normalized[idx].item():.4f}")
            else:  # Single lengthscale
                print(f"  Lengthscale: {lengthscales.item():.6f}")
    
    # Mean function information
    if hasattr(model_container.model, 'mean_module'):
        mean_val = model_container.model.mean_module.constant.item()
        print(f"  Mean function: {mean_val:.6f}")
    
    print(f"{'='*60}")

def main():
    """Main function to test loading all 4 models."""
    
    print("Testing GPR Model Loading Functionality")
    print("=" * 60)
    
    # Define model paths
    model_paths = {
        #"RBF Simple": r"rbf_simple\gpr_model_cell_voltage_high_temp.pth",
        #"RBF Multi-scale": r"rbf_multiscale\gpr_model_cell_voltage_high_temp.pth", 
        #"RBF ARD": r"rbf_ard\gpr_model_cell_voltage_high_temp.pth",
        #"Matérn ARD": r"matern_ard\gpr_model_cell_voltage_high_temp.pth",
        "Legacy Model": r"C:\dev\h175_model\03_stack\05_trained_models\GPR_Modelle\gpr_model_cathode_pressure_drop.pth",
        #"High Amp Fully Informed": r"C:\dev\h175_model\03_stack\05_trained_models\GPR_Modelle\gpr_model_cell_voltage_high_amp_fully_informed.pth"
    }
    
    loaded_models = {}
    
    # Load each model
    for model_name, model_path in model_paths.items():
        try:
            print(f"\nLoading {model_name} model...")
            if os.path.exists(model_path):
                model_container = load_gpr_model(model_path)
                loaded_models[model_name] = model_container
                print(f"✓ Successfully loaded {model_name}")
            else:
                print(f"✗ Model file not found: {model_path}")
                
        except Exception as e:
            print(f"✗ Failed to load {model_name}: {str(e)}")
            print(f"  Error type: {type(e).__name__}")
            import traceback
            print(f"  Full traceback:")
            traceback.print_exc()
    
    # # Quick feature check for each loaded model
    # if loaded_models:
    #     print(f"\n\nQUICK FEATURE CHECK")
    #     print(f"{'='*60}")
    #     for model_name, model_container in loaded_models.items():
    #         print(f"\n{model_name}:")
    #         print(f"  Target: {model_container.target}")
    #         print(f"  Features ({len(model_container.feature_names)}):")
    #         for i, feature in enumerate(model_container.feature_names):
    #             print(f"    {i+1:2d}. {feature}")
    
    # # Print detailed information for each successfully loaded model
    # print(f"\n\nDETAILED MODEL INFORMATION")
    # print(f"{'='*60}")
    
    # for model_name, model_container in loaded_models.items():
    #     print_model_info(model_container, model_name)
    
    # # Summary comparison
    # if len(loaded_models) > 1:
    #     print(f"\n\nMODEL COMPARISON SUMMARY")
    #     print(f"{'='*60}")
    #     print(f"{'Model':<15} {'Type':<20} {'Features':<10} {'Noise':<12} {'Status'}")
    #     print(f"{'-'*60}")
        
    #     for model_name, model_container in loaded_models.items():
    #         model_type = model_container.model.__class__.__name__.replace('ExactGPModel_', '')
    #         n_features = len(model_container.feature_names)
            
    #         if hasattr(model_container.likelihood, 'noise'):
    #             noise = f"{model_container.likelihood.noise.item():.6f}"
    #         else:
    #             noise = "N/A"
            
    #         # Check if it's an ARD model
    #         kernel = model_container.model.covar_module
    #         is_ard = False
    #         if hasattr(kernel, 'base_kernel') and hasattr(kernel.base_kernel, 'lengthscale'):
    #             lengthscales = kernel.base_kernel.lengthscale.squeeze()
    #             is_ard = lengthscales.numel() > 1
            
    #         status = "ARD" if is_ard else "Standard"
            
    #         print(f"{model_name:<15} {model_type:<20} {n_features:<10} {noise:<12} {status}")
    
    print(f"\n✓ Model loading test completed. Loaded {len(loaded_models)}/4 models successfully.")

if __name__ == "__main__":
    main()
