# app/services/model_service.py
from pathlib import Path
import os
import sys
from typing import List, Dict
from datetime import datetime

# Add path to import GPR modules
current_dir = Path(__file__).parent
gpr_module_path = current_dir.parent.parent.parent.parent.parent / "02_doe_data" / "05_p10_doe_gaussian_regression"
sys.path.append(str(gpr_module_path))

# Import GPR classes
# from gpr_model import ExactGPModel_RBF, ExacGPModel_RBF_MultiLenscale, GPRModelContainer
# from file_handling import load_gpr_model


class PlotterService:
    pass

plotter_service = PlotterService()