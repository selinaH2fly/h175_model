import os
import torch
import gpytorch




class Modelcontainer:
    #def __init__(self, parent, model_container, input):
    def __init__(self, path):
        self.path = path
        self.input_normalization=None, 
        self.target_normalization= None
        """         
        self.train_inputs = model_container.model.train_inputs[0]
        self.feature_names = model_container.feature_names 
        self.input_data_mean = model_container.input_data_mean, 
        self.input_data_std = model_container.input_data_std, 
        self.target_data_mean = model_container.target_data_mean
        self.target_data_std = model_container.target_data_std """
        self.model = self._load_model(path)
        #self.input_normalization = self.get_normalization(self.model.input_data_mean, self.model.input_data_std)
        #self.target_normalization = self.get_normalization(self.model.target_data_mean, self.model.target_data_std) 
     

    def _get_normalization(self, mean, std): 
        if isinstance(mean, tuple):
            mean = mean[0] 
        if isinstance(std, tuple):
            std = std[0] 
        return (mean, std)
    
    #def load_model(self, path): 
        #print(os.getcwd())
    #    #three_levels_up = os.path.abspath(os.path.join(os.getcwd(),"..", "..","..", ".."))
    #    trained_model = self.load_gpr_model(path)
    #    return trained_model
    

    def _load_model(self, model_path):
        trained_model = self.load_gpr_model(model_path)
        self.input_normalization = self._get_normalization(trained_model.input_data_mean, trained_model.input_data_std)
        self.target_normalization = self._get_normalization(trained_model.target_data_mean, trained_model.target_data_std)
        return trained_model



    

    def denormalize_input(self, normalization): 
        #targets = target_tensor.numpy() * target_normalization[1].numpy() + target_normalization[0].numpy()
        #X_temp_new_norm =  (input_denormalized - normalization[0]) / normalization[1]
        return self.model.model.train_inputs[0] * normalization[1]  + normalization[0]
        
    def load_gpr_model(self, file_path):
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

        # Initialize the model and likelihood
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        model = ExactGPModel(train_input_tensor, train_target_tensor, likelihood)
        
        # Load the state dictionaries into the model and likelihood
        model.load_state_dict(model_state_dict)
        likelihood.load_state_dict(likelihood_state_dict)

        # Set the model and likelihood in evaluation mode
        model.eval()
        likelihood.eval()

        # Return a single encapsulated object
        return GPRModelContainer(model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names)


# Define a GP model
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood=gpytorch.likelihoods.GaussianLikelihood())
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
    
class GPRModelContainer:
    def __init__(self, model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names):
        self.model = model
        self.likelihood = likelihood
        self.input_data_mean = input_data_mean
        self.input_data_std = input_data_std
        self.target_data_mean = target_data_mean
        self.target_data_std = target_data_std
        self.feature_names = feature_names

    