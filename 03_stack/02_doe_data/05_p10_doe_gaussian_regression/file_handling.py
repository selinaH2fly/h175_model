import os
import shutil

import torch
import gpytorch
from gpr_model import ExactGPModel_RBF, ExactGPModel_RBF_MultiLenscale, GPRModelContainer

# Create and browse to folder for storing experiment results
def create_experiment_folder(_params_model=None, _params_training=None, _params_logging=None, _params_optimization=None, data='high_amp'):
    """ Creates new folder to store training and/or optimization results and writes parameters to file. """

    # Check if we're in Docker (results directory exists) or local environment
    results_dir = "/workspace/results" if os.path.exists("/workspace/results") else "results"
    
    # Ensure results directory exists
    os.makedirs(results_dir, exist_ok=True)

    # create folder to store data for the experiment running
    experimentID = 1
    dirName = f"{experimentID}_gpr_model_{target}_{data}_{kernel}"
    full_path = os.path.join(results_dir, dirName)

    # Find unique experiment ID
    while os.path.exists(full_path):
        experimentID += 1
        dirName = f"{experimentID}_gpr_model_{target}_{data}_{kernel}"
        full_path = os.path.join(results_dir, dirName)

    # Create experiment directory in results folder
    os.makedirs(full_path)
    
    # Copy source files for reproducibility
    sources_path = os.path.join(full_path, "Sources_unzipped")
    shutil.copytree(os.getcwd(), sources_path,
                    ignore=shutil.ignore_patterns('*experiment*', '*consolidated*', 'archive', '.git*', 
                                                  '*model*', '../.idea', '__pycache__', 'README*', 'results'))

    # Change to experiment directory for file outputs
    os.chdir(full_path)
    
    # Create zip of sources
    shutil.make_archive("Sources", 'zip', "Sources_unzipped")
    shutil.rmtree("Sources_unzipped")
    
    print(f"\nDirectory for training a GPR model on {data} data, experiment no. {experimentID} created")
    print(f"Results will be saved to: {full_path}")

    # write parameters to file if they are not None
    parameterFile = open("parameterFile.txt", "w")
    if _params_model is not None:
        parameterFile.write(format(vars(_params_model)) + "\n")
    if _params_training is not None:
        parameterFile.write(format(vars(_params_training)) + "\n")
    if _params_logging is not None:
        parameterFile.write(format(vars(_params_logging)))
    parameterFile.close()

    return None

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
    target = save_dict['target']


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
    return GPRModelContainer(model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names, target)
