"""
EKPO Model DoE Evaluator - Tightened Version
============================================
Automated evaluation of H175 fuel cell stack models using Design of Experiments (DoE).
Supports model comparison and provides U vs j scatter plots.

Author: GitHub Copilot
Date: July 2025
"""

import sys
import os
# Add the parent directory to Python path to import model_wrapper
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '00_vendor_files'))

from model_wrapper import ModelPredictor
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from pyDOE2 import fullfact, lhs

# PyTorch imports for Gaussian regression model
try:
    import torch
    import torch.nn as nn
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("Warning: PyTorch not available")

class PyTorchModelWrapper:
    """Wrapper for PyTorch Gaussian regression model to match sklearn interface"""
    
    def __init__(self, model_path, feature_names=None):
        """Load PyTorch model"""
        self.model_path = model_path
        
        # Load the PyTorch model
        if not PYTORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not available")
        
        self.model = torch.load(model_path, map_location='cpu')
        self.model.eval()  # Set to evaluation mode
        
        # Expected feature names for PyTorch model (no "stack" column)
        if feature_names is None:
            self.feature_names = ["j", "T_Co_in", "T_Co_out", "T_DP_An_in", "c_H2_out", 
                                "lambda_ca", "RH_Ca_in", "p_ca"]
        else:
            self.feature_names = feature_names
    
    def predict(self, input_df):
        """Make predictions using PyTorch model"""
        # Convert to DataFrame if it's a numpy array
        if isinstance(input_df, np.ndarray):
            input_df = pd.DataFrame(input_df, columns=self.feature_names)
        
        # Drop the "stack" column if it exists (PyTorch model doesn't use it)
        df_filtered = input_df.copy()
        if 'stack' in df_filtered.columns:
            df_filtered = df_filtered.drop(columns=['stack'])
        
        # Ensure correct column order
        df_filtered = df_filtered[self.feature_names]
        
        # Convert to numpy array
        X = df_filtered.values.astype(np.float32)
        
        # Convert to PyTorch tensor
        X_tensor = torch.FloatTensor(X)
        
        # Make predictions
        with torch.no_grad():
            if hasattr(self.model, 'predict'):
                # For Gaussian Process models that have a predict method
                predictions = self.model.predict(X_tensor)
                if isinstance(predictions, tuple):
                    predictions = predictions[0]  # Take mean if GP returns (mean, var)
            else:
                # For standard neural networks
                predictions = self.model(X_tensor)
            
            # Convert back to numpy and ensure correct shape
            predictions_np = predictions.cpu().numpy()
            if predictions_np.ndim == 1:
                predictions_np = predictions_np.reshape(-1, 1)
            
            return predictions_np
            predictions = predictions.cpu().numpy()
            if predictions.ndim == 1:
                predictions = predictions.reshape(-1, 1)
        
        return predictions

class EKPODoEEvaluator:
    """DoE-focused evaluator for EKPO H175 fuel cell stack model"""
    
    def __init__(self, model_name="sklearn", model_type="sklearn"):
        """Initialize the DoE evaluator and load the trained model"""
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_name = model_name
        self.model_type = model_type
        
        if model_type == "sklearn":
            # Define file paths - model files are in the 00_vendor_files directory
            vendor_files_dir = os.path.join(os.path.dirname(self.script_dir), '00_vendor_files')
            self.model_path = os.path.join(vendor_files_dir, 'NMi_mlp_model.pkl')
            self.scaler_X_path = os.path.join(vendor_files_dir, 'NMi_scaler_X.pkl')
            self.scaler_y_path = os.path.join(vendor_files_dir, 'NMi_scaler_y.pkl')
            
            # Define column names (sklearn uses "stack" column)
            self.input_cols = ["j", "T_Co_in", "T_Co_out", "T_DP_An_in", "c_H2_out", 
                              "lambda_ca", "RH_Ca_in", "p_ca", "stack"]
            
            # Load sklearn model
            start_time = time.time()
            self.model = ModelPredictor(self.model_path, self.scaler_X_path, self.scaler_y_path)
            load_time = time.time() - start_time
            print(f"Model '{model_name}' (sklearn) loaded in {load_time:.3f}s")
            
        elif model_type == "pytorch":
            # Define file paths - PyTorch model is in the model analysis directory
            pytorch_model_dir = os.path.join(self.script_dir, 'P10_Stack_Model_highamp_EKPO_features')
            self.model_path = os.path.join(pytorch_model_dir, 'gpr_model_cell_voltage.pth')
            
            # Define column names (PyTorch does NOT use "stack" column)
            self.input_cols = ["j", "T_Co_in", "T_Co_out", "T_DP_An_in", "c_H2_out", 
                              "lambda_ca", "RH_Ca_in", "p_ca"]
            
            # Load PyTorch model
            start_time = time.time()
            self.model = PyTorchModelWrapper(self.model_path)
            load_time = time.time() - start_time
            print(f"Model '{model_name}' (PyTorch) loaded in {load_time:.3f}s")
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Define parameter ranges for DoE (min, max) - same for both models
        self.param_ranges = {
            "j": (0.1, 3.0),              # Current density [A/cm²]
            "T_Co_in": (50, 85),          # Coolant inlet temp [°C]
            "T_Co_out": (55, 90),         # Coolant outlet temp [°C]
            "T_DP_An_in": (40, 70),       # Anode dewpoint temp [°C]
            "c_H2_out": (40, 80),         # H2 concentration [%]
            "lambda_ca": (1.2, 3.0),      # Cathode stoichiometry [-]
            "RH_Ca_in": (30, 95),         # Cathode RH [%]
            "p_ca": (1.0, 3.0),           # Cathode pressure [barA]
            "stack": (1, 1)               # Stack number (fixed for sklearn)
        }
        
    def generate_doe(self, doe_type='lhs', n_samples=10000, levels=3):
        """Generate DoE matrix"""
        # For both models, generate parameters for all features (including stack for sklearn)
        if self.model_type == "sklearn":
            param_names = [col for col in self.input_cols]  # Include all columns including "stack"
        else:  # pytorch
            param_names = [col for col in self.input_cols if col != 'stack']  # Exclude "stack"
        
        n_factors = len(param_names) - (1 if 'stack' in param_names else 0)  # Don't vary stack
        
        if doe_type == 'lhs':
            design = lhs(n_factors, samples=n_samples)
        elif doe_type == 'factorial':
            design = fullfact([levels] * n_factors)
        else:
            raise ValueError(f"Unknown DoE type: {doe_type}")
        
        # Scale to parameter ranges
        doe_matrix = []
        for point in design:
            row = []
            point_idx = 0
            for param in param_names:
                if param == 'stack':
                    row.append(1)  # Fixed value for stack
                else:
                    min_val, max_val = self.param_ranges[param]
                    if doe_type == 'lhs':
                        scaled_val = min_val + (max_val - min_val) * point[point_idx]
                    else:  # factorial
                        scaled_val = min_val + (max_val - min_val) * point[point_idx] / (levels - 1)
                    row.append(scaled_val)
                    point_idx += 1
            doe_matrix.append(row)
            
        return np.array(doe_matrix)
    
    def evaluate_model(self, doe_matrix):
        """Run model predictions on DoE matrix"""
        df = pd.DataFrame(doe_matrix, columns=self.input_cols)
        
        start_time = time.time()
        predictions = self.model.predict(df)
        pred_time = time.time() - start_time
        
        df['U_predicted'] = predictions[:, 0]  # Cell voltage
        df['model_name'] = self.model_name
        
        print(f"Evaluated {len(df)} points in {pred_time:.3f}s")
        return df
    
    def plot_u_vs_j(self, df, color_by='T_Co_in', save_plot=True, title_suffix=""):
        """Create U vs j scatter plot"""
        plt.figure(figsize=(10, 6))
        
        scatter = plt.scatter(df['j'], df['U_predicted'], 
                            c=df[color_by], cmap='viridis', 
                            alpha=0.7, s=40, edgecolors='black', linewidth=0.3)
        
        plt.xlabel('Current Density j [A/cm²]')
        plt.ylabel('Cell Voltage U [V]')
        
        # Add colorbar with proper units
        cbar = plt.colorbar(scatter)
        if color_by in ['T_Co_in', 'T_Co_out', 'T_DP_An_in']:
            cbar.set_label(f'{color_by} [°C]')
        elif color_by in ['c_H2_out', 'RH_Ca_in']:
            cbar.set_label(f'{color_by} [%]')
        elif color_by == 'lambda_ca':
            cbar.set_label(f'{color_by} [-]')
        elif color_by == 'p_ca':
            cbar.set_label(f'{color_by} [barA]')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_plot:
            plot_name = f'EKPO_DoE_U_vs_j_{self.model_name}.png'
            plot_path = os.path.join(self.script_dir, plot_name)
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved: {plot_name}")
        
        return plt.gcf()

    def get_model_info(self):
        """Get information about the underlying model architecture"""
        model_info = {
            'model_type': type(self.model.model).__name__,
            'model_name': self.model_name
        }
        
        # For sklearn MLPRegressor
        if hasattr(self.model.model, 'hidden_layer_sizes'):
            model_info['hidden_layers'] = self.model.model.hidden_layer_sizes
            model_info['n_layers'] = len(self.model.model.hidden_layer_sizes) + 1  # +1 for output layer
            model_info['activation'] = self.model.model.activation
            model_info['solver'] = self.model.model.solver
            model_info['alpha'] = self.model.model.alpha
            model_info['learning_rate'] = self.model.model.learning_rate
            model_info['max_iter'] = self.model.model.max_iter
            
            # Calculate total parameters
            layer_sizes = [len(self.input_cols)] + list(self.model.model.hidden_layer_sizes) + [1]  # Assuming 1 output
            total_params = 0
            for i in range(len(layer_sizes) - 1):
                total_params += layer_sizes[i] * layer_sizes[i+1] + layer_sizes[i+1]  # weights + biases
            model_info['total_parameters'] = total_params
            model_info['layer_sizes'] = layer_sizes
        
        # For scalers
        if hasattr(self.model, 'scaler_X'):
            model_info['input_scaler'] = type(self.model.scaler_X).__name__
            if hasattr(self.model.scaler_X, 'mean_'):
                model_info['input_features'] = len(self.model.scaler_X.mean_)
        
        if hasattr(self.model, 'scaler_y'):
            model_info['output_scaler'] = type(self.model.scaler_y).__name__
            if hasattr(self.model.scaler_y, 'mean_'):
                model_info['output_features'] = len(self.model.scaler_y.mean_)
        
        return model_info
    
    def print_model_summary(self):
        """Print a formatted summary of the model"""
        info = self.get_model_info()
        
        print(f"\nModel Summary: {info['model_name']}")
        print("=" * 40)
        print(f"Type: {info['model_type']}")
        
        if 'hidden_layers' in info:
            print(f"Architecture: {info['layer_sizes'][0]} → {' → '.join(map(str, info['hidden_layers']))} → {info['layer_sizes'][-1]}")
            print(f"Hidden layers: {info['hidden_layers']}")
            print(f"Total layers: {info['n_layers']}")
            print(f"Total parameters: {info['total_parameters']:,}")
            print(f"Activation: {info['activation']}")
            print(f"Solver: {info['solver']}")
            print(f"Learning rate: {info['learning_rate']}")
            print(f"Alpha (L2 penalty): {info['alpha']}")
            print(f"Max iterations: {info['max_iter']}")
        
        if 'input_scaler' in info:
            print(f"Input scaler: {info['input_scaler']}")
            print(f"Input features: {info.get('input_features', 'N/A')}")
        
        if 'output_scaler' in info:
            print(f"Output scaler: {info['output_scaler']}")
            print(f"Output features: {info.get('output_features', 'N/A')}")
        
        print("=" * 40)

class ModelComparator:
    """Compare multiple models using the same DoE matrix"""
    
    def __init__(self):
        self.evaluators = {}
        self.doe_matrix = None
        self.doe_df = None  # Store as DataFrame with all columns
        self.results = {}
        
    def add_model(self, model_name, evaluator):
        """Add a model evaluator"""
        self.evaluators[model_name] = evaluator
        print(f"Added model: {model_name}")
        
    def generate_shared_doe(self, doe_type='lhs', n_samples=10000):
        """Generate shared DoE matrix for all models"""
        if not self.evaluators:
            raise ValueError("No models added")
        
        # Generate DoE with all columns (including stack for sklearn compatibility)
        sklearn_evaluator = None
        for name, evaluator in self.evaluators.items():
            if evaluator.model_type == "sklearn":
                sklearn_evaluator = evaluator
                break
        
        if sklearn_evaluator is None:
            # If no sklearn model, use the first evaluator but ensure we have all columns
            first_evaluator = next(iter(self.evaluators.values()))
            self.doe_matrix = first_evaluator.generate_doe(doe_type, n_samples)
            # Add stack column if not present
            if 'stack' not in first_evaluator.input_cols:
                stack_column = np.ones((len(self.doe_matrix), 1))
                self.doe_matrix = np.column_stack([self.doe_matrix, stack_column])
                all_cols = first_evaluator.input_cols + ['stack']
            else:
                all_cols = first_evaluator.input_cols
        else:
            # Use sklearn evaluator to generate full DoE
            self.doe_matrix = sklearn_evaluator.generate_doe(doe_type, n_samples)
            all_cols = sklearn_evaluator.input_cols
        
        # Convert to DataFrame for easy column handling
        self.doe_df = pd.DataFrame(self.doe_matrix, columns=all_cols)
        print(f"Generated {len(self.doe_df)} DoE points ({doe_type})")
        
    def evaluate_all_models(self):
        """Evaluate all models on the shared DoE matrix"""
        if self.doe_df is None:
            raise ValueError("No DoE matrix generated")
            
        for name, evaluator in self.evaluators.items():
            # Create appropriate input for each model type
            if evaluator.model_type == "sklearn":
                input_df = self.doe_df[evaluator.input_cols].copy()
            else:  # pytorch - exclude stack column
                input_df = self.doe_df[evaluator.input_cols].copy()
            
            self.results[name] = evaluator.evaluate_model(input_df.values)
            
    def plot_comparison(self, color_by='T_Co_in'):
        """Plot side-by-side comparison of sklearn and PyTorch models"""
        if not self.results:
            raise ValueError("No results to plot")
            
        # Prepare data for plotting
        model_names = list(self.results.keys())
        if len(model_names) != 2:
            print(f"Warning: Expected 2 models for comparison, found {len(model_names)}")
            
        # Create subplot figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Get global y-axis range for consistent scaling
        all_u_values = []
        for df in self.results.values():
            all_u_values.extend(df['U_predicted'].values)
        y_min, y_max = min(all_u_values), max(all_u_values)
        y_margin = (y_max - y_min) * 0.05  # 5% margin
        y_range = [0.5,1.0]#[y_min - y_margin, y_max + y_margin]
        
        # Plot each model
        axes = [ax1, ax2]
        model_types = ['sklearn', 'pytorch']  # Expected order
        
        for idx, (name, df) in enumerate(self.results.items()):
            ax = axes[idx]
            
            # Get color values for scatter plot
            if color_by in df.columns:
                color_values = df[color_by].values
            else:
                color_values = df['T_Co_in'].values  # fallback
            
            scatter = ax.scatter(df['j'], df['U_predicted'], 
                               c=color_values, cmap='viridis',
                               alpha=0.7, s=40, edgecolors='black', linewidth=0.3)
            
            ax.set_xlabel('Current Density j [A/cm²]')
            ax.set_ylabel('Cell Voltage U [V]')
            ax.set_ylim(y_range)
            
            ax.grid(True, alpha=0.3)
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            if color_by in ['T_Co_in', 'T_Co_out', 'T_DP_An_in']:
                cbar.set_label(f'{color_by} [°C]')
            elif color_by in ['c_H2_out', 'RH_Ca_in']:
                cbar.set_label(f'{color_by} [%]')
            elif color_by == 'lambda_ca':
                cbar.set_label(f'{color_by} [-]')
            elif color_by == 'p_ca':
                cbar.set_label(f'{color_by} [barA]')
        
        plt.tight_layout()
        
        plot_path = os.path.join(next(iter(self.evaluators.values())).script_dir, 
                               'model_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved: model_comparison.png")
        
        return plt.gcf()

def main():
    """Main execution function"""
    print("EKPO H175 DoE Evaluation - Model Comparison")
    print("=" * 50)
    
    # Initialize both evaluators
    print("Loading sklearn model...")
    sklearn_evaluator = EKPODoEEvaluator("sklearn", "sklearn")
    print("Sklearn model loaded successfully.")
    
    # Try to initialize PyTorch evaluator
    pytorch_evaluator = None
    if PYTORCH_AVAILABLE:
        try:
            print("Loading PyTorch model...")
            pytorch_evaluator = EKPODoEEvaluator("pytorch", "pytorch")
            print("PyTorch model loaded successfully.")
        except Exception as e:
            print(f"Warning: Could not load PyTorch model: {e}")
    else:
        print("Warning: PyTorch not available, only sklearn model will be evaluated")
    
    # Show model information
    sklearn_evaluator.print_model_summary()
    
    # Use ModelComparator for side-by-side evaluation
    comparator = ModelComparator()
    comparator.add_model("sklearn", sklearn_evaluator)
    
    if pytorch_evaluator is not None:
        comparator.add_model("pytorch", pytorch_evaluator)
    
    # Generate shared DoE and evaluate all models
    print("\nGenerating DoE and evaluating models...")
    comparator.generate_shared_doe('lhs', n_samples=10000)  # Reduced for testing
    comparator.evaluate_all_models()
    
    print(f"Number of models evaluated: {len(comparator.results)}")
    for name in comparator.results:
        print(f"Model '{name}': {len(comparator.results[name])} predictions")
    
    # Create comparison plot
    if len(comparator.results) > 1:
        print("\nCreating comparison plot...")
        comparator.plot_comparison(color_by='T_Co_in')
    else:
        print("\nOnly one model available - skipping comparison plot")
    
    # Individual plots for each model
    for name, evaluator in comparator.evaluators.items():
        if name in comparator.results:
            print(f"\nCreating individual plot for {name}...")
            evaluator.plot_u_vs_j(comparator.results[name], color_by='T_Co_in')
    
    print(f"\nEvaluation completed!")
    return comparator.results

if __name__ == '__main__':
    results = main()
