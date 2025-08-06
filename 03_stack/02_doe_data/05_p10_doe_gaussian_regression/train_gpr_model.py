"""The objective of this project is to train a Gaussian process regression model on Powercell DoE data.

Author: Stefan Notter
Date: June 2024
"""

# Import libraries
import os
import csv
import numpy as np
import torch
import gpytorch
import matplotlib.pyplot as plt
import random
from pathlib import Path
import argparse


# Import custom classes and functions
import parameters
from file_handling import create_experiment_folder, load_gpr_model
from gpr_model import (ExactGPModel_RBF, ExactGPModel_RBF_MultiLenscale, 
                      ExactGPModel_RBF_ARD, ExactGPModel_Matern_ARD,
                      analyze_learned_hyperparameters, setup_enhanced_likelihood)
from data_processing import load_high_amp_doe_data, load_high_temp_doe_data, load_455_cell_DOE_data, preprocess_data, load_EKPO_ANN_DOE_data
from prediction_performance_evaluation import eval_prediction_performance, plot_prediction_performance#, create_prediction_performance_video
from partial_dependence_analysis import plot_partial_dependence
import csv

def train_gpr_model(target='voltage', cutoff_current=0, pretrained_model=None, data='high_amp', kernel='rbf_multilenscale'):
    # Load parameters
    _params_training = parameters.Training_Parameters()
    _params_logging = parameters.Logging_Parameters()
    _params_pyhsics = parameters.Physical_Parameters()

    # Set the random seed for reproducibility
    if _params_training.seed is not None:
        random.seed(_params_training.seed)
        np.random.seed(_params_training.seed)
        torch.manual_seed(_params_training.seed)

    # Create a folder to store the training results
    create_experiment_folder(_params_training=_params_training, _params_logging=_params_logging, data=data)

    # Load and assign the data
    if data == 'high_amp':
        pd_dataframe, _ = load_high_amp_doe_data()
    elif data == 'high_temp':
        pd_dataframe, _ = load_high_temp_doe_data()
    elif data == '455_cells':
        pd_dataframe = load_455_cell_DOE_data()
    elif data == 'EKPO_ANN':
        pd_dataframe = load_EKPO_ANN_DOE_data()
    else:
        raise ValueError('Invalid data selection!')
    
    train_input_tensor, train_target_tensor, test_input_tensor, test_target_tensor, (input_data_mean, input_data_std), (target_data_mean, target_data_std), feature_names = \
        preprocess_data(pd_dataframe, target, cutoff_current, params_pyhsics=_params_pyhsics, data=data)
    
    # print the names of the features used for training
    print(f'\nTraining the Gaussian process regression model for target variable {target} with the following features:')
    for i, feature in enumerate(feature_names):
        print(f'{i}: {feature}')
        
    # Enhanced likelihood with better uncertainty quantification
    likelihood = setup_enhanced_likelihood(target_data=train_target_tensor, noise_level='auto')
    
    # Enhanced kernel selection with ARD capabilities
    if kernel == 'rbf_simple':
        model = ExactGPModel_RBF(train_input_tensor, train_target_tensor, likelihood)
        print("\nUsing Simple RBF Kernel...\n")
    elif kernel == 'rbf_multilenscale':
        model = ExactGPModel_RBF_MultiLenscale(train_input_tensor, train_target_tensor, likelihood)
        print("\nUsing Multi Length Scale RBF Kernel. This is a new kernel. Please verify model performance with snapshots!\n")
    elif kernel == 'rbf_ard':
        model = ExactGPModel_RBF_ARD(train_input_tensor, train_target_tensor, likelihood)
        print("\nUsing RBF with Automatic Relevance Determination (ARD)...")
        print("This kernel learns individual feature importance and provides better uncertainty quantification.\n")
    elif kernel == 'matern_ard':
        model = ExactGPModel_Matern_ARD(train_input_tensor, train_target_tensor, likelihood)
        print("\nUsing Matérn kernel with ARD (often better for engineering data)...")
        print("Less smooth than RBF, learns feature importance, good for fuel cell applications.\n")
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
    
    # Initialize hyperparameter logging file
    with open('hyperparameter_evolution.dat', 'w') as f:
        f.write("iteration,outputscale,noise,lengthscales...\n")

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
            
            # Log hyperparameter evolution for ARD kernels
            if i % (_params_logging.log_interval * 2) == 0:  # Less frequent than loss logging
                try:
                    with open('hyperparameter_evolution.dat', 'a') as f:
                        outputscale = model.covar_module.outputscale.detach().item() if hasattr(model.covar_module, 'outputscale') else 0.0
                        noise = likelihood.noise.detach().item() if hasattr(likelihood, 'noise') else 0.0
                        
                        if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
                            lengthscales = model.covar_module.base_kernel.lengthscale.detach().numpy().flatten()
                            lengthscale_str = ','.join(map(str, lengthscales))
                        else:
                            lengthscale_str = "N/A"
                            
                        f.write(f"{i},{outputscale},{noise},{lengthscale_str}\n")
                except Exception as e:
                    pass  # Continue training even if logging fails

        loss.backward()
        optimizer.step()  # the actual update step!
        scheduler.step()  # Update learning rates

    # Print and save the final loss values
    i = i + 1
    if i % _params_logging.log_interval == 0:

        plot_prediction_performance(model, likelihood, test_input_tensor, test_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=True)
        plot_prediction_performance(model, likelihood, train_input_tensor, train_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=False)

        test_loss = eval_prediction_performance(model, likelihood, mll, test_input_tensor, test_target_tensor)
        print(f'Iteration {i:04d}/{training_iterations} - Training Loss: {loss.item():02.4f} - Test Loss: {test_loss.item():02.4f}\n')
        loss_list.append(loss.item())
        test_loss_list.append(test_loss.item())
        iterations.append(i)
        
        # Final hyperparameter logging
        try:
            with open('hyperparameter_evolution.csv', 'w', newline='') as f:
                writer = csv.writer(f)
                # Write header
                if hasattr(model.covar_module, 'base_kernel') and hasattr(model.covar_module.base_kernel, 'lengthscale'):
                    lengthscale_names = [f'lengthscale_{name}' for name in feature_names]
                    header = ['iteration', 'outputscale', 'noise'] + lengthscale_names
                else:
                    header = ['iteration', 'outputscale', 'noise', 'lengthscales']
                writer.writerow(header)
                # Write values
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
            pass
    
    # Analyze learned hyperparameters (works for all kernel types)
    print(f"\n{'='*80}")
    print("POST-TRAINING HYPERPARAMETER ANALYSIS")
    print(f"{'='*80}")
    try:
        hyperparameter_results = analyze_learned_hyperparameters(model, feature_names, target, save_to_file=True)
    except Exception as e:
        print(f"Warning: Hyperparameter analysis failed: {e}")
        hyperparameter_results = {}

    # Save all the necessary information to a "model" subfolder for restoring the trained model (refering to the target variable)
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

    torch.save(model_dict, f'gpr_model_{target}_{data}.pth')   

    # Save the loss values and the corresponding iteration values to a dat file
    with open('loss_values.dat', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(zip(iterations, loss_list, test_loss_list))

    # Create PDP directories
    os.mkdir('partial_dependence_analysis')
    os.mkdir('partial_dependence_analysis/partial_dependence_plots')
    os.mkdir('partial_dependence_analysis/partial_dependence_data')

    # Plot the partial dependence plots
    for current_value in [200, 300, 400, 500, 600, 700]:
        plot_partial_dependence(model, train_input_tensor, feature_names=feature_names, target=target, input_normalization=(input_data_mean, input_data_std), target_normalization=(target_data_mean, target_data_std), fixed_feature='current_A', fixed_value=current_value)
            
    # Plot the loss to a new figure with smart log scale handling
    fig = plt.figure(figsize=(8, 6))
    plt.plot(iterations, loss_list, label='Training Loss')
    plt.plot(iterations, test_loss_list, label='Validation Loss')    
    plt.xlabel('Iterations')
    
    # Smart log scale handling
    all_losses = loss_list + test_loss_list
    if min(all_losses) > 0:
        plt.yscale('log')
        plt.ylabel('Negative MLL (Loss) - Log Scale')
    else:
        plt.ylabel('Negative MLL (Loss) - Linear Scale')
        print(f"Note: Using linear scale because minimum loss is {min(all_losses):.4f}")
        print("      Negative MLL indicates very good model fit!")
    
    plt.legend()
    plt.grid(True, zorder=1)
    plt.title('Loss During Training')
    plt.savefig('loss_evolution.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Create a video from the model performance snapshots
    #create_prediction_performance_video(test=True)
    #create_prediction_performance_video(test=False)

    print(f'\nTraining of the Gaussian process regression model for target variable {target} is completed!')
    print('___________________________________________________________________________________________\n')

    return model, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names

# Entry point of the script
if __name__ == '__main__':
    # Create an ArgumentParser object
    parser = argparse.ArgumentParser(description="Train a Gaussian process regression model on Powercell DoE data")
    parser.add_argument("-t", "--target", type=str, help="Target variable for Gaussian process regression", default="cell_voltage")
    parser.add_argument("-c", "--cutoff", type=float, help="Datapoints below cutoff current are removed from training data", default=20.0)
    parser.add_argument("-m", "--model", type=str, help="Load a pretrained GPR model", default=None)
    parser.add_argument("--data", type=str, choices=["high_amp","high_temp","455_cells","EKPO_ANN"], help="Select the DoE dataset (data s.t. std. MEA is default)", default="high_temp")
    parser.add_argument("-k", "--kernel", type=str, 
                       choices=["rbf_simple", "rbf_multilenscale", "rbf_ard", "matern_ard"], 
                       help="Select the kernel type. ARD kernels learn individual feature importance.", 
                       default="matern_ard")

    args = parser.parse_args()

    # Call the train_gpr_model function                        
    train_gpr_model(args.target, args.cutoff, args.model, args.data, args.kernel)


    ## load model to test if target works:
    #model = load_gpr_model('33_experiment_gpdr_doe_model_high_amp/gpr_model_cell_voltage_high_amp.pth')
    #print(f"Model target: {model.target}")