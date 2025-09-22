import os
import shutil

import torch
import gpytorch
from gpr_model import (ExactGPModel_RBF, ExactGPModel_RBF_MultiLenscale, 
                      ExactGPModel_RBF_ARD, ExactGPModel_Matern_ARD, 
                      GPRModelContainer, setup_enhanced_likelihood)

# Create and browse to folder for storing experiment results
def create_experiment_folder(_params_model=None, _params_training=None, _params_logging=None, _params_optimization=None, data='high_amp', target='output', kernel='rbf', compile=False):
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
    
    # if not compile:
    #     sources_path = os.path.join(full_path, "Sources_unzipped")
    #     shutil.copytree(os.getcwd(), sources_path,
    #                 ignore=shutil.ignore_patterns('*experiment*', '*consolidated*', 'archive', '.git*', 
    #                                               '*model*', '../.idea', '__pycache__', 'README*', 'results'))
    #     # Create zip of sources
    #     shutil.make_archive("Sources", 'zip', "Sources_unzipped")
            
    #     def remove_readonly(func, path, excinfo):
    #         os.chmod(path, 0o777)
    #         func(path)

    #     shutil.rmtree("Sources_unzipped", onerror=remove_readonly)
    # Change to experiment directory for file outputs
    os.chdir(full_path)  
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
    
    # Extract components with backward compatibility
    model_state_dict = save_dict['model_state_dict']
    likelihood_state_dict = save_dict['likelihood_state_dict']
    input_data_mean = save_dict['input_data_mean']
    input_data_std = save_dict['input_data_std']
    target_data_mean = save_dict['target_data_mean']
    target_data_std = save_dict['target_data_std']
    feature_names = save_dict['feature_names']
    train_input_tensor = save_dict['train_input_tensor']
    train_target_tensor = save_dict['train_target_tensor']
    
    # Handle model_type field with backward compatibility
    model_type = save_dict.get('model_type', None)
    target = save_dict.get('target', 'unknown_target')
    
    # If model_type is missing (legacy model), try to infer it from the model structure
    if model_type is None:
        print("  → Legacy model detected (no model_type field). Attempting to infer model type...")
        
        # Try to determine model type from state dict structure
        # Check for ARD lengthscales (multiple lengthscale parameters)
        covar_keys = [k for k in model_state_dict.keys() if 'covar_module' in k and 'lengthscale' in k]
        
        if any('lengthscale' in k for k in covar_keys):
            # Check the shape of lengthscale to determine if it's ARD
            lengthscale_key = next(k for k in covar_keys if 'lengthscale' in k)
            lengthscale_shape = model_state_dict[lengthscale_key].shape
            
            if len(lengthscale_shape) > 1 and lengthscale_shape[-1] > 1:
                model_type = 'rbf_simple'  # Legacy ARD models are typically RBF-based, but use simple for compatibility
                print(f"  → Inferred as RBF-based model (legacy ARD detected with {lengthscale_shape[-1]} lengthscales)")
            else:
                model_type = 'rbf_simple'
                print("  → Inferred as RBF Simple model")
        else:
            # Default to RBF simple for very old models
            model_type = 'rbf_simple'
            print("  → Defaulting to RBF Simple model (safest compatibility option)")

    # Initialize the likelihood - use enhanced likelihood for ARD models only
    if model_type in ['rbf_ard', 'matern_ard']:
        # Use enhanced likelihood for better uncertainty quantification
        likelihood = setup_enhanced_likelihood(target_data=train_target_tensor, noise_level='auto')
        print(f"  → Using enhanced likelihood for {model_type}\n")
    else:
        # Use standard likelihood for backward compatibility
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        print(f"  → Using standard likelihood for {model_type}")

    # Initialize the model
    if model_type == 'rbf_simple':
        model = ExactGPModel_RBF(train_input_tensor, train_target_tensor, likelihood)
    elif model_type == 'rbf_multilenscale':
        model = ExactGPModel_RBF_MultiLenscale(train_input_tensor, train_target_tensor, likelihood)
    elif model_type == 'rbf_ard':
        model = ExactGPModel_RBF_ARD(train_input_tensor, train_target_tensor, likelihood)
    elif model_type == 'matern_ard':
        model = ExactGPModel_Matern_ARD(train_input_tensor, train_target_tensor, likelihood)
    else:
        raise ValueError(f'Invalid or unsupported model type: {model_type}. Supported types: rbf_simple, rbf_multilenscale, rbf_ard, matern_ard')
    
    # Load the state dictionaries into the model and likelihood
    try:
        model.load_state_dict(model_state_dict)
        likelihood.load_state_dict(likelihood_state_dict)
    except Exception as e:
        print(f"Warning: Error loading state dictionaries: {e}")
        print("This might be due to model structure changes. Attempting compatibility fix...")
        
        # Try to load with strict=False for better compatibility
        try:
            model.load_state_dict(model_state_dict, strict=False)
            likelihood.load_state_dict(likelihood_state_dict, strict=False)
            print(" Loaded with compatibility mode (some parameters may be missing)")
        except Exception as e2:
            raise RuntimeError(f"Failed to load model even with compatibility mode: {e2}")

    # Set the model and likelihood in evaluation mode
    model.eval()
    likelihood.eval()

    # Return a single encapsulated object
    return GPRModelContainer(model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names, target)
