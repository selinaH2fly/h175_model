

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
import torch.optim as optim
import torch.nn as nn
import random
from pathlib import Path
import argparse

# Import custom classes and functions
import parameters
from file_handling import create_experiment_folder
from ann_model import ANN_Stack_Model
from data_processing import load_high_amp_doe_data, load_high_temp_doe_data, preprocess_data
from prediction_performance_evaluation import eval_prediction_performance, plot_prediction_performance, plot_prediction_performance_multi_target, plot_model_performance, create_prediction_performance_video, create_prediction_performance_video_multiple_target
from partial_dependence_analysis import plot_partial_dependence, plot_partial_dependence_multi_target

def train_gpr_model(target='voltage', cutoff_current=0, pretrained_model=None, data='high_amp'):
    # Load parameters
    _params_model = parameters.Model_Parameters()
    _params_training = parameters.Training_Parameters()
    _params_logging = parameters.Logging_Parameters()
    _params_pyhsics = parameters.Physical_Parameters()

    # Set the random seed for reproducibility
    if _params_training.seed is not None:
        random.seed(_params_training.seed)
        np.random.seed(_params_training.seed)
        torch.manual_seed(_params_training.seed)

    # Create a folder to store the training results
    create_experiment_folder(_params_model=_params_model,_params_training=_params_training, _params_logging=_params_logging, data=data)

    # Load and assign the data
    if data == 'high_amp':
        pd_dataframe, _ = load_high_amp_doe_data()
    elif data == 'high_temp':
        pd_dataframe, _ = load_high_temp_doe_data()
    else:
        raise ValueError('Invalid data selection!')
            
    train_input_tensor, train_target_tensor, test_input_tensor, test_target_tensor, (input_data_mean, input_data_std), (target_data_mean, target_data_std), feature_names, trainloader, dataset, train_sampler, test_sampler = \
        preprocess_data(pd_dataframe, target, cutoff_current, params_pyhsics=_params_pyhsics,params_training=_params_training, data=data)


    # Instantiate the network with size of input and output layer according to the data
    #model = ANN_Stack_Model(num_inputs=len(train_input_tensor), num_outputs=len(train_target_tensor),
    #                        hidden_layer_sizes=[_params_model.hidden_layer_size_1, _params_model.hidden_layer_size_2],
    #                        dropout_prob=_params_training.dropout_prob)
    if train_target_tensor.dim() > 1:
        model = ANN_Stack_Model(num_inputs=train_input_tensor.size(1), num_outputs=train_target_tensor.size(1),
                            hidden_layer_sizes=[_params_model.hidden_layer_size_1, _params_model.hidden_layer_size_2],
                            dropout_prob=_params_training.dropout_prob)
    elif train_target_tensor.dim() == 1:
        model = ANN_Stack_Model(num_inputs=train_input_tensor.size(1), num_outputs=train_target_tensor.dim(),
                            hidden_layer_sizes=[_params_model.hidden_layer_size_1, _params_model.hidden_layer_size_2],
                            dropout_prob=_params_training.dropout_prob)

#    # Load the pretrained model if provided
#    if pretrained_model is not None:
#        my_dir = os.getcwd()
#        pretrained_model_path = os.path.join(Path(my_dir).parents[0], pretrained_model)
#        model.load_state_dict(torch.load(pretrained_model_path))

    # Define the loss function and the optimizer
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=_params_training.learning_rate, momentum=_params_training.momentum)

    # Set up file to save average losses
    lossFile = open("lossFile_running.dat", "w")
    lossFile.write("epoch,avg_loss\n")
    lossFile.close()

    # List to store the loss values and iterations
    loss_list = []
    test_loss_list = []
    iterations = []
    loss_history = []
    average_loss = []

    # Training loop
    training_iterations = int(_params_training.epochs)
    for i in range(training_iterations):
        epoch_loss = 0
        model.train()

        # Loop over the dataset
        for inputs, targets in trainloader:

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass, backward pass, and optimize
            outputs = model(inputs)
            if targets.ndim == 1:
                targets=targets.unsqueeze(1) # reshape target tensor(1D) to [batch_size,1]
            elif targets.ndim == 3 and targets.size(1) == 1: #multi-target case with extra dimension
                targets = targets.squeeze(1) # remove the unnecessary singleton dimension
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            # Assign loss
            epoch_loss += loss.item()

        epoch_loss /= len(trainloader)
        loss_history.append(epoch_loss)

        n_mean = _params_logging.log_interval if len(loss_history) >= _params_logging.log_interval else len(loss_history)
        average_loss.append(np.convolve(list(loss_history)[-n_mean:], np.ones((n_mean,)) / n_mean, mode='valid')[0])
        
        # Print results to display and log them to file
        if len(average_loss) and (i + 1) % _params_logging.log_interval == 0:
            print('iteration: %d, avg. loss: %.6f' % (i + 1, average_loss[-1]))

        if i % _params_logging.log_interval == 0:

            plot_prediction_performance_multi_target(model, test_input_tensor, test_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=True)
            plot_prediction_performance_multi_target(model, train_input_tensor, train_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=False)

            # Plot the model performance
            #plot_prediction_performance(model, test_input_tensor, test_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=True)
            #plot_prediction_performance(model, train_input_tensor, train_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=False)

            # # Compute the test loss
            output_test = model(test_input_tensor)
            if test_target_tensor.ndim == 1:
                test_target_tensor=test_target_tensor.unsqueeze(1) # reshape target tensor(1D) to [batch_size,1]
            elif test_target_tensor.ndim == 3 and test_target_tensor.size(1) == 1: #multi-target case with extra dimension
                test_target_tensor = test_target_tensor.squeeze(1) # remove the unnecessary singleton dimension
            # test_loss = criterion(output_test,test_target_tensor.unsqueeze(1))
            test_loss = criterion(output_test,test_target_tensor)
            # test_loss = eval_prediction_performance(model, test_input_tensor, test_target_tensor)
            # def eval_prediction_performance(model, mll, input_tensor, target_tensor):
            print(f'Iteration {i:04d}/{training_iterations} - Training Loss: {loss.item():02.4f} - Test Loss: {test_loss.item():02.4f}')
            loss_list.append(loss.item())
            test_loss_list.append(test_loss.item())
            iterations.append(i)

       # from  
       # # loss.backward()
       # # optimizer.step() # the actual update step!

    # Print and save the final loss values
    i = i + 1
    if i % _params_logging.log_interval == 0:

          #  plot_prediction_performance(model, test_input_tensor, test_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=True)
          #  plot_prediction_performance(model, train_input_tensor, train_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=False)
            plot_prediction_performance_multi_target(model, test_input_tensor, test_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=True)
            plot_prediction_performance_multi_target(model, train_input_tensor, train_target_tensor, i, target=target, target_normalization=(target_data_mean, target_data_std), test=False)

        # test_loss = eval_prediction_performance(model, mll, test_input_tensor, test_target_tensor)
        # print(f'Iteration {i:04d}/{training_iterations} - Training Loss: {loss.item():02.4f} - Test Loss: {test_loss.item():02.4f}\n')
        # loss_list.append(loss.item())
        # test_loss_list.append(test_loss.item())
        # iterations.append(i)

    # Save all the necessary information to a "model" subfolder for restoring the trained model (refering to the target variable)
    model_dict = {
        'model_state_dict': model.state_dict(),
        #'likelihood_state_dict': likelihood.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'input_data_mean': input_data_mean,
        'input_data_std': input_data_std,
        'target_data_mean': target_data_mean,
        'target_data_std': target_data_std,
        'feature_names': feature_names,
        'train_input_tensor': train_input_tensor,
        'train_target_tensor': train_target_tensor
    }
        # Determine whether we're handling single or multiple targets
    if isinstance(target, list):  # Multi-target case
        torch.save(model_dict,'ann_model_multi_target.pt')
        # torch.save(model.state_dict(), "ann_doe_mode_final.pt")
        torch.save(model_dict, f'ann_model_multi_target.pt') 
    else: # single target
        torch.save(model_dict,'ann_model.pt')
        # torch.save(model.state_dict(), "ann_doe_mode_final.pt")
        torch.save(model_dict, f'ann_model_{target}.pt')  

    # Save the loss values and the corresponding iteration values to a dat file
    with open('loss_values.dat', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(zip(iterations, loss_list, test_loss_list))

    # Create PDP directories
    os.mkdir('partial_dependence_analysis')
    os.mkdir('partial_dependence_analysis/partial_dependence_plots')
    os.mkdir('partial_dependence_analysis/partial_dependence_data')

  #  # Plot the partial dependence plots
  #  for current_value in [200, 300, 400, 500, 600, 700]:
  #      plot_partial_dependence(model, train_input_tensor, feature_names=feature_names, target=target, input_normalization=(input_data_mean, input_data_std), target_normalization=(target_data_mean, target_data_std), fixed_feature='current_A', fixed_value=current_value)

    # Plot the partial dependence plots
    # for current_value in [200, 300, 400, 500, 600, 700]:
    for current_value in [200, 300]:
        plot_partial_dependence_multi_target(model, train_input_tensor, feature_names=feature_names, target=target, input_normalization=(input_data_mean, input_data_std), target_normalization=(target_data_mean, target_data_std), fixed_feature='current_A', fixed_value=current_value)
            
    # Plot the loss to a new figure
    fig = plt.figure(figsize=(8, 6))
    plt.plot(iterations, loss_list, label='Training Loss')
    plt.plot(iterations, test_loss_list, label='Validation Loss')    
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, zorder=1)
    plt.title('Loss During Training')
    plt.savefig('loss_evolution.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Create a video from the model performance snapshots
   # create_prediction_performance_video(test=True)
   # create_prediction_performance_video(test=False)
    create_prediction_performance_video_multiple_target(test=True,target=target)
    create_prediction_performance_video_multiple_target(test=False,target=target)

    print(f'\nTraining of the artificial neural network model for target variable {target} is completed!')
    print('___________________________________________________________________________________________\n')

    return model, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names

# Entry point of the script
if __name__ == '__main__':
    # Create an ArgumentParser object
    parser = argparse.ArgumentParser(description="Train a Gaussian process regression model on Powercell DoE data")
    #parser.add_argument("-t", "--target", type=str, help="Target variable for Gaussian process regression", default="cell_voltage")
    parser.add_argument("-c", "--cutoff", type=float, help="Datapoints below cutoff current are removed from training data", default=20.0)
    parser.add_argument("-m", "--model", type=str, help="Load a pretrained ANN model", default=None)
    parser.add_argument("--data", type=str, choices=["high_amp","high_temp"], help="Select the DoE dataset (data s.t. std. MEA is default)", default="high_amp")

    target_selected = input("Enter target of training (options: 'cell_voltage', 'cathode_pressure_drop', 'anode_pressure_drop','eta_lhv','IRIS'):")
    if target_selected == 'IRIS':
        target = ['cell_voltage_V',
                  'press_cat_out_bara',
                  'Temp_cat_out_degC',
                  'RH_cat_out_perc',
                  'press_an_out_bara',
                  'Temp_an_out_degC',
                  'press_cool_out_bara',
                  'Temp_cool_out_degC']
    elif target_selected in ['cell_voltage','cathode_pressure_drop','anode_pressure_drop','eta_lhv']:
        target = target_selected 
    else:
        raise ValueError(f'Invalid target variable selected.')

    args = parser.parse_args()
    # Call the train_gpr_model function                        
    #train_gpr_model(args.target, args.cutoff, args.model, args.data)
    train_gpr_model(target, args.cutoff, args.model, args.data)