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

class EKPODoEEvaluator:
    """DoE-focused evaluator for EKPO H175 fuel cell stack model"""
    
    def __init__(self, model_name="sklearn"):
        """Initialize the DoE evaluator and load the trained model"""
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_name = model_name
        
        # Define file paths - model files are in the 00_vendor_files directory
        vendor_files_dir = os.path.join(os.path.dirname(self.script_dir), '00_vendor_files')
        self.model_path = os.path.join(vendor_files_dir, 'NMi_mlp_model.pkl')
        self.scaler_X_path = os.path.join(vendor_files_dir, 'NMi_scaler_X.pkl')
        self.scaler_y_path = os.path.join(vendor_files_dir, 'NMi_scaler_y.pkl')
        
        # Define column names
        self.input_cols = ["j", "T_Co_in", "T_Co_out", "T_DP_An_in", "c_H2_out", 
                          "lambda_ca", "RH_Ca_in", "p_ca", "stack"]
        
        # Define parameter ranges for DoE (min, max)
        self.param_ranges = {
            "j": (0.1, 3.0),              # Current density [A/cm²]
            "T_Co_in": (50, 85),          # Coolant inlet temp [°C]
            "T_Co_out": (55, 90),         # Coolant outlet temp [°C]
            "T_DP_An_in": (40, 70),       # Anode dewpoint temp [°C]
            "c_H2_out": (40, 80),         # H2 concentration [%]
            "lambda_ca": (1.2, 3.0),      # Cathode stoichiometry [-]
            "RH_Ca_in": (30, 95),         # Cathode RH [%]
            "p_ca": (1.0, 3.0),           # Cathode pressure [barA]
            "stack": (1, 1)               # Stack number (fixed)
        }
        
        # Load model
        start_time = time.time()
        self.model = ModelPredictor(self.model_path, self.scaler_X_path, self.scaler_y_path)
        load_time = time.time() - start_time
        print(f"Model '{model_name}' loaded in {load_time:.3f}s")
        
    def generate_doe(self, doe_type='lhs', n_samples=100, levels=3):
        """Generate DoE matrix"""
        param_names = [col for col in self.input_cols if col != 'stack']
        n_factors = len(param_names)
        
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
            for i, param in enumerate(param_names):
                min_val, max_val = self.param_ranges[param]
                if doe_type == 'lhs':
                    scaled_val = min_val + (max_val - min_val) * point[i]
                else:  # factorial
                    scaled_val = min_val + (max_val - min_val) * point[i] / (levels - 1)
                row.append(scaled_val)
            row.append(1)  # Add stack = 1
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
            #plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            #print(f"Plot saved: {plot_name}")
        
        plt.show()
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
        self.results = {}
        
    def add_model(self, model_name, evaluator):
        """Add a model evaluator"""
        self.evaluators[model_name] = evaluator
        print(f"Added model: {model_name}")
        
    def generate_shared_doe(self, doe_type='lhs', n_samples=100):
        """Generate shared DoE matrix for all models"""
        if not self.evaluators:
            raise ValueError("No models added")
        
        # Use first evaluator to generate DoE
        first_evaluator = next(iter(self.evaluators.values()))
        self.doe_matrix = first_evaluator.generate_doe(doe_type, n_samples)
        print(f"Generated {len(self.doe_matrix)} DoE points ({doe_type})")
        
    def evaluate_all_models(self):
        """Evaluate all models on the shared DoE matrix"""
        if self.doe_matrix is None:
            raise ValueError("No DoE matrix generated")
            
        for name, evaluator in self.evaluators.items():
            self.results[name] = evaluator.evaluate_model(self.doe_matrix)
            
    def plot_comparison(self, color_by='T_Co_in'):
        """Plot comparison of all models"""
        if not self.results:
            raise ValueError("No results to plot")
            
        plt.figure(figsize=(12, 8))
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        for i, (name, df) in enumerate(self.results.items()):
            plt.scatter(df['j'], df['U_predicted'], 
                       c=colors[i % len(colors)], alpha=0.6, 
                       label=f'Model: {name}', s=20)
        
        plt.xlabel('Current Density j [A/cm²]')
        plt.ylabel('Cell Voltage U [V]')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = os.path.join(next(iter(self.evaluators.values())).script_dir, 
                               'model_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved: model_comparison.png")
        
        plt.show()
        return plt.gcf()

def main():
    """Main execution function"""
    print("EKPO H175 DoE Evaluation")
    print("=" * 30)
    
    # Initialize evaluator
    evaluator = EKPODoEEvaluator("sklearn")
    
    # Show model information
    evaluator.print_model_summary()
    
    # Generate DoE and evaluate
    doe_matrix = evaluator.generate_doe('lhs', n_samples=1000)
    df_results = evaluator.evaluate_model(doe_matrix)
    
    # Create plot
    evaluator.plot_u_vs_j(df_results, color_by='T_Co_in')
    
    print(f"Evaluation completed: {len(df_results)} points")
    return df_results

if __name__ == '__main__':
    df_results = main()
