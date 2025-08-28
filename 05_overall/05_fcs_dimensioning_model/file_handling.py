import os
import shutil
from filelock import FileLock
import re
import torch
import gpytorch
from Trained_Models.gpr_model import ExactGPModel_RBF, ExactGPModel_RBF_MultiLenscale, GPRModelContainer

# Create and browse to folder for storing experiment results
def create_experiment_folder(_params_model=None, _params_training=None, _params_logging=None, _params_optimization=None, type='training'):
    """ Creates new folder to store training and/or optimization results and writes parameters to file. """

    if type not in ['training', 'optimization']:
        raise ValueError("Invalid experiment type. Choose 'training' or 'optimization'.")

    base_suffix = f"gpr_doe_model_{type}_experiment"
    base_path = os.getcwd()
    lock_path = os.path.join(base_path, ".dir_creation.lock")
    lock = FileLock(lock_path)

    # Safely determine unique experimentID under a file lock
    with lock:
        pattern = re.compile(r"^(\d+)_gpr_doe_model_" + re.escape(type) + r"_experiment$")

        existing_ids = []
        for d in os.listdir(base_path):
            if os.path.isdir(os.path.join(base_path, d)):
                match = pattern.match(d)
                if match:
                    existing_ids.append(int(match.group(1)))

        experimentID = max(existing_ids) + 1 if existing_ids else 1
        dirName = f"{experimentID}_{base_suffix}"
        os.mkdir(dirName)  # atomic creation
        
    shutil.copytree(os.getcwd(), os.path.join(dirName, "Sources_unzipped"),
                    ignore=shutil.ignore_patterns('*experiment*', '*consolidated*', 'archive', '.git*', 
                                                  '*model*', '../.idea', '__pycache__', 'README*','test_data'))

    os.chdir(dirName)
    shutil.make_archive("Sources", 'zip', "Sources_unzipped")
    shutil.rmtree("Sources_unzipped")
    print(f"\nDirectory for running {type} experiment no. {experimentID} created\n")

    # write paramters to file if they are not None
    parameterFile = open("parameterFile.txt", "w")
    if _params_model is not None:
        parameterFile.write(format(vars(_params_model)) + "\n")
    if _params_training is not None:
        parameterFile.write(format(vars(_params_training)) + "\n")
    if _params_logging is not None:
        parameterFile.write(format(vars(_params_logging)))
    if _params_optimization is not None:
        parameterFile.write(format(vars(_params_optimization)))
    parameterFile.close()

    return None


def load_model_wrapper(model_path, stack):
        """Load the GPR voltage model for the current stack configuration"""
        try:
            model = load_gpr_model(model_path)
            #print(f"\n----------Using {stack.description}----------")
            
            # # Print feature information if available
            # print(f"Loaded Model: {model_path}")
            # if hasattr(model, 'feature_names'):
            #     feature_names = list(model.feature_names)
            #     print("\nFeature Names:")
            #     for i, feature in enumerate(feature_names):
            #         print(f"  Feature {i}: {feature}")
            
            return model
        
        except FileNotFoundError:
            raise FileNotFoundError(f"Model file not found: {model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model for {model_path}: {str(e)}")
        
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
