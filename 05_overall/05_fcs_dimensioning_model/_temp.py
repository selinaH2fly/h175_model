import os
import sys

# Add project root to path
project_root = r"C:\dev\h175_model\05_overall\05_fcs_dimensioning_model"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from data_export_csv import plot_components

def test_plot_with_data():
    """Simple wrapper to test plot_components with existing CSV data"""
    
    # Change to experiment directory
    experiment_dir = r"C:\dev\h175_model\05_overall\05_fcs_dimensioning_model\121_gpr_doe_model_optimization_experiment"
    original_dir = os.getcwd()
    
    try:
        os.chdir(experiment_dir)
        plot_components()
    finally:
        os.chdir(original_dir)

if __name__ == "__main__":
    test_plot_with_data()