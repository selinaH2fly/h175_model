import torch
import gpytorch

# Load your model class
class GPRegressionModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(GPRegressionModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel()
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

# Load the saved state dictionary
state_dict = torch.load("gpr_model_U_Stack.pth")

# Assuming GPRegressionModel is defined as before
likelihood = gpytorch.likelihoods.GaussianLikelihood()
model = GPRegressionModel(None, None, likelihood)  # Modify as needed

# Extract and load model and likelihood states
model.load_state_dict(state_dict["model_state_dict"])
likelihood.load_state_dict(state_dict["likelihood_state_dict"])

# Additional information (optional)
input_data_mean = state_dict.get("input_data_mean")
input_data_std = state_dict.get("input_data_std")
target_data_mean = state_dict.get("target_data_mean")
target_data_std = state_dict.get("target_data_std")

# Switch to evaluation mode
model.eval()
likelihood.eval()



# Convert to TorchScript
scripted_model = torch.jit.script(model)

# Save as a TorchScript model
scripted_model.save("model_scripted.pt")


