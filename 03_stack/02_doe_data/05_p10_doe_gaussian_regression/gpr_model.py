import gpytorch
import numpy as np
import torch

# This is the basic default model with RBF kernel
class ExactGPModel_RBF(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel_RBF, self).__init__(train_x, train_y, likelihood=likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


# Enhanced RBF model with Automatic Relevance Determination (ARD)
class ExactGPModel_RBF_ARD(gpytorch.models.ExactGP):
    """RBF kernel with Automatic Relevance Determination - learns individual feature importance"""
    
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel_RBF_ARD, self).__init__(train_x, train_y, likelihood=likelihood)
        
        self.mean_module = gpytorch.means.ConstantMean()
        
        # ARD RBF kernel - separate lengthscale per feature
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(
                ard_num_dims=train_x.size(-1),  # Individual lengthscales for each feature
                lengthscale_constraint=gpytorch.constraints.Interval(0.01, 100.0)
            ),
            outputscale_constraint=gpytorch.constraints.Interval(0.1, 1000.0)
        )
        
        # Set informed priors based on domain knowledge
        self._set_informed_priors(train_x, train_y)
        
    def _set_informed_priors(self, train_x, train_y):
        """Set priors based on domain knowledge and data statistics"""
        
        # Output scale prior - based on target variable range
        target_var = train_y.var().item()
        self.covar_module.outputscale_prior = gpytorch.priors.GammaPrior(
            concentration=2.0, 
            rate=2.0/max(target_var, 1e-6)  # Avoid division by zero
        )
        
        # Lengthscale priors - encourage reasonable feature lengthscales
        self.covar_module.base_kernel.lengthscale_prior = gpytorch.priors.GammaPrior(2.0, 0.5)
        
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


# Matérn kernel with ARD
class ExactGPModel_Matern_ARD(gpytorch.models.ExactGP):
    """Matérn kernel with ARD - less smooth than RBF, better for engineering applications"""
    
    def __init__(self, train_x, train_y, likelihood, nu=2.5):
        super(ExactGPModel_Matern_ARD, self).__init__(train_x, train_y, likelihood=likelihood)
        
        self.mean_module = gpytorch.means.ConstantMean()
        
        # Matérn kernel with ARD
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(
                nu=nu,  # 1.5 or 2.5 are common choices
                ard_num_dims=train_x.size(-1),
                lengthscale_constraint=gpytorch.constraints.Interval(0.01, 100.0)
            ),
            outputscale_constraint=gpytorch.constraints.Interval(0.1, 1000.0)
        )
        
        # Set similar priors as RBF
        target_var = train_y.var().item()
        self.covar_module.outputscale_prior = gpytorch.priors.GammaPrior(2.0, 2.0/max(target_var, 1e-6))
        self.covar_module.base_kernel.lengthscale_prior = gpytorch.priors.GammaPrior(2.0, 0.5)
        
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
    def __init__(self, model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names, target):
        self.model = model
        self.likelihood = likelihood
        self.input_data_mean = input_data_mean
        self.input_data_std = input_data_std
        self.target_data_mean = target_data_mean
        self.target_data_std = target_data_std
        self.feature_names = feature_names
        self.target = target  


# ========== HYPERPARAMETER ANALYSIS FUNCTIONS ==========

def has_ard_kernel(model):
    """Check if model has ARD (Automatic Relevance Determination) capability"""
    try:
        if hasattr(model.covar_module, 'base_kernel'):
            kernel = model.covar_module.base_kernel
        else:
            kernel = model.covar_module
            
        # Check if it's an RBF or Matérn kernel with ARD
        if hasattr(kernel, 'lengthscale') and hasattr(kernel, 'ard_num_dims'):
            return kernel.ard_num_dims is not None and kernel.ard_num_dims > 1
        
        # Check for RBF or Matérn kernels specifically
        if hasattr(kernel, 'lengthscale'):
            lengthscale = kernel.lengthscale
            if torch.is_tensor(lengthscale):
                return lengthscale.numel() > 1
                
        return False
    except:
        return False


def analyze_learned_hyperparameters(model, feature_names, target, save_to_file=True):
    """
    Analyze learned hyperparameters from a trained GP model.
    Works generically with any kernel type, with special handling for ARD kernels.
    
    Args:
        model: Trained GP model
        feature_names: List of feature names
        target: Target variable name
        save_to_file: Whether to save analysis to text file
        
    Returns:
        dict: Dictionary containing hyperparameter analysis results
    """
    
    model.eval()
    results = {}
    
    print(f"\n{'='*60}")
    print(f"HYPERPARAMETER ANALYSIS FOR {target.upper()}")
    print(f"{'='*60}")
    
    # Extract basic hyperparameters
    try:
        if hasattr(model.likelihood, 'noise'):
            noise_level = model.likelihood.noise.item()
            results['noise_level'] = noise_level
            print(f"Noise Level (σ²_n): {noise_level:.6f}")
        
        if hasattr(model.covar_module, 'outputscale'):
            outputscale = model.covar_module.outputscale.detach().item()
            results['outputscale'] = outputscale
            print(f"Output Scale (σ²_f): {outputscale:.4f}")
            
    except Exception as e:
        print(f"Warning: Could not extract basic hyperparameters: {e}")
    
    # Check if model has ARD capability
    if has_ard_kernel(model):
        print(f"\n{'='*40}")
        print("ARD FEATURE IMPORTANCE ANALYSIS")
        print(f"{'='*40}")
        
        try:
            # Extract lengthscales
            if hasattr(model.covar_module, 'base_kernel'):
                kernel = model.covar_module.base_kernel
            else:
                kernel = model.covar_module
                
            lengthscales = kernel.lengthscale.detach().numpy().flatten()
            results['lengthscales'] = lengthscales
            
            # Calculate feature importance (inverse of lengthscale)
            importance_scores = 1.0 / lengthscales
            importance_scores = importance_scores / importance_scores.sum() * 100  # Normalize to percentages
            results['importance_scores'] = importance_scores
            
            # Sort by importance
            sorted_indices = np.argsort(importance_scores)[::-1]
            
            print("Feature Importance Ranking (higher = more important):")
            print(f"{'Rank':<4} {'Feature':<30} {'Lengthscale':<12} {'Importance':<12}")
            print("-" * 60)
            
            analysis_text = []
            for i, idx in enumerate(sorted_indices):
                feature_name = feature_names[idx] if idx < len(feature_names) else f"Feature_{idx}"
                line = f"{i+1:2d}.  {feature_name:<30} {lengthscales[idx]:8.3f}     {importance_scores[idx]:6.1f}%"
                print(line)
                analysis_text.append(line)
            
            results['ranking_text'] = analysis_text
                
            # Save to file if requested
            if save_to_file:
                _save_hyperparameter_analysis(results, target, feature_names)
                
        except Exception as e:
            print(f"Error in ARD analysis: {e}")
            
    else:
        print(f"\nModel does not have ARD capability.")
        print("Consider using 'rbf_ard' or 'matern_ard' kernels for feature importance analysis.")
        
        # Still try to extract basic kernel info
        try:
            if hasattr(model.covar_module, 'base_kernel'):
                kernel = model.covar_module.base_kernel
                if hasattr(kernel, 'lengthscale'):
                    lengthscale = kernel.lengthscale.detach().item()
                    results['global_lengthscale'] = lengthscale
                    print(f"Global Lengthscale: {lengthscale:.4f}")
        except:
            pass
    
    print(f"\n{'='*60}")
    return results


def _analyze_features(feature_names, importance_scores):
    """
    Provide a streamlined, generic overview of ARD feature importance.
    Highlights top/bottom features and distribution of importance.
    """
    insights = []
    n_features = len(feature_names)
    sorted_indices = np.argsort(importance_scores)[::-1]
    sorted_features = [(feature_names[i], importance_scores[i]) for i in sorted_indices]

    # Top features
    top_n = min(5, n_features)
    insights.append(f"Top {top_n} most important features (by ARD):")
    for i in range(top_n):
        fname, score = sorted_features[i]
        insights.append(f"  {i+1}. {fname}: {score:.1f}%")

    # Least important features
    bottom_n = min(3, n_features)
    insights.append(f"Least important features (by ARD):")
    for i in range(1, bottom_n+1):
        fname, score = sorted_features[-i]
        insights.append(f"  {n_features-i+1}. {fname}: {score:.1f}%")

    # Distribution overview
    mean_imp = np.mean(importance_scores)
    std_imp = np.std(importance_scores)
    max_imp = np.max(importance_scores)
    min_imp = np.min(importance_scores)
    insights.append(f"Feature importance stats: mean={mean_imp:.2f}%, std={std_imp:.2f}%, max={max_imp:.2f}%, min={min_imp:.2f}%")

    # Highlight if one feature dominates
    if max_imp > 40:
        insights.append(f"Note: '{sorted_features[0][0]}' dominates with {max_imp:.1f}% importance.")
    elif std_imp < 5:
        insights.append("Note: Feature importances are relatively uniform (low ARD selectivity).")

    return insights


def _save_hyperparameter_analysis(results, target, feature_names):
    """Save hyperparameter analysis to file"""
    
    filename = f'hyperparameter_analysis_{target}.txt'
    
    try:
        with open(filename, 'w') as f:
            f.write(f"Hyperparameter Analysis for {target}\n")
            f.write("=" * 50 + "\n\n")
            
            # Basic hyperparameters
            if 'noise_level' in results:
                f.write(f"Noise Level: {results['noise_level']:.6f}\n")
            if 'outputscale' in results:
                f.write(f"Output Scale: {results['outputscale']:.4f}\n")
            
            # ARD results
            if 'ranking_text' in results:
                f.write("\nFeature Importance Ranking:\n")
                f.write("-" * 30 + "\n")
                for line in results['ranking_text']:
                    f.write(line + "\n")
            
            # Domain insights
            if 'domain_insights' in results:
                f.write("\nFuel Cell Domain Insights:\n")
                f.write("-" * 30 + "\n")
                for insight in results['domain_insights']:
                    f.write(insight + "\n")
                    
        print(f"\nHyperparameter analysis saved to: {filename}")
        
    except Exception as e:
        print(f"Warning: Could not save analysis to file: {e}")


def setup_enhanced_likelihood(target_data=None, noise_level='auto'):
    """
    Setup likelihood with enhanced uncertainty quantification.
    
    Args:
        target_data: Target data tensor for automatic noise estimation
        noise_level: 'auto', 'low', 'medium', 'high', or specific float value
        
    Returns:
        gpytorch.likelihoods.GaussianLikelihood: Configured likelihood
    """
    
    if noise_level == 'auto' and target_data is not None:
        # Estimate reasonable noise based on target variance
        target_var = target_data.var().item()
        estimated_noise = max(target_var * 0.01, 1e-6)  # 1% of target variance
        noise_constraint = gpytorch.constraints.Interval(1e-6, estimated_noise * 10)
        noise_prior = gpytorch.priors.GammaPrior(1.1, 0.05)
        
    elif noise_level == 'low':
        noise_constraint = gpytorch.constraints.Interval(1e-6, 1e-3)
        noise_prior = gpytorch.priors.GammaPrior(1.1, 0.1)
        
    elif noise_level == 'medium':
        noise_constraint = gpytorch.constraints.Interval(1e-5, 1e-2)
        noise_prior = gpytorch.priors.GammaPrior(1.1, 0.05)
        
    elif noise_level == 'high':
        noise_constraint = gpytorch.constraints.Interval(1e-4, 1e-1)
        noise_prior = gpytorch.priors.GammaPrior(1.1, 0.01)
        
    elif isinstance(noise_level, (int, float)):
        # Specific noise value
        noise_constraint = gpytorch.constraints.Interval(noise_level * 0.1, noise_level * 10)
        noise_prior = gpytorch.priors.GammaPrior(1.1, 1.0/noise_level)
        
    else:
        # Default
        noise_constraint = gpytorch.constraints.Interval(1e-6, 1e-2)
        noise_prior = gpytorch.priors.GammaPrior(1.1, 0.05)
    
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=noise_constraint,
        noise_prior=noise_prior
    )
    
    return likelihood