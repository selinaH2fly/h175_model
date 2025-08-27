import torch
import gpytorch




class Modelcontainer:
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
        
        # Print target information
        target_name = save_dict.get('target', 'Unknown Target')
        print(f"Target: {target_name}")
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
        
        # Print additional target statistics
        print(f"Target mean: {target_data_mean}")
        print(f"Target std: {target_data_std}")
        print(f"Target tensor shape: {train_target_tensor.shape}")
        print(f"Target range: [{train_target_tensor.min():.4f}, {train_target_tensor.max():.4f}]")
        print("==========================")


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
        target_name = save_dict.get('target', 'Unknown Target')
        return GPRModelContainer(model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names, target_name)


# This is the basic default model with RBF kernel we have been using throughout
class ExactGPModel_RBF(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel_RBF, self).__init__(train_x, train_y, likelihood=likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

# More complex model with linear combination of 3 RBF kernels, initialized at 3 different lengthscales 0.1, 1, 10
class ExactGPModel_RBF_MultiLenscale(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel_RBF_MultiLenscale, self).__init__(train_x, train_y, likelihood=likelihood)
        self.mean_module = gpytorch.means.ConstantMean()

       # Create three RBF kernels and set different initial length scales
        rbf_kernels = [gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel()) for _ in range(3)]
        
        # Set different initial length scales using the `.initialize` method
        initial_lengthscales = [0.1, 1.0, 10.0]
        for i, kernel in enumerate(rbf_kernels):
            kernel.base_kernel.initialize(lengthscale=initial_lengthscales[i])

        # Combine the kernels using AdditiveKernel
        self.covar_module = gpytorch.kernels.AdditiveKernel(*rbf_kernels)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
    
class GPRModelContainer:
    def __init__(self, model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names, target_name=None):
        self.model = model
        self.likelihood = likelihood
        self.input_data_mean = input_data_mean
        self.input_data_std = input_data_std
        self.target_data_mean = target_data_mean
        self.target_data_std = target_data_std
        self.feature_names = feature_names
        self.target_name = target_name or 'Unknown Target'

    