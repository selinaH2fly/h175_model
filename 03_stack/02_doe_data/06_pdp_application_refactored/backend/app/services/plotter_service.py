# app/services/model_service.py
from pathlib import Path
import os
import sys
from typing import List, Dict, Any
from datetime import datetime
from app.services.model_service import model_service
# Add path to import GPR modules
current_dir = Path(__file__).parent
gpr_module_path = current_dir.parent.parent.parent.parent.parent / "02_doe_data" / "05_p10_doe_gaussian_regression"
sys.path.append(str(gpr_module_path))

# Import GPR classes
# from gpr_model import ExactGPModel_RBF, ExacGPModel_RBF_MultiLenscale, GPRModelContainer
# from file_handling import load_gpr_model


class PlotterService:




    def calculate_plot(self, feature_values: Dict[str, float]) -> Dict[str, Any]:
        # Hier die Logik zur Berechnung der Plot-Daten implementieren
        plot_data = {"x": [1, 2, 3], "y": [4, 5, 6]}  # Beispiel-Daten
        models = model_service.get_loaded_models()
            # Nur die model_id-Werte extrahieren
        model_ids = [model["model_id"] for model in models]
        print("Geladene Model-IDs:", model_ids)
        #grids, pdps, model_names =[], [], []

            # for model in self.model_container:
            #     grid, pdp = self._calc_and_plot_pdp(model)
            #     model_name = model.path.split("/")[-1].split(".")[0]
            #     grids.append(grid)
            #     pdps.append(pdp)
            #     model_names.append(model_name)

            # self.pdp_plotter.plot_pdps(grids=grids, pdps=pdps, model_names=model_names, axes=self.axes, figure=self.fig)

            # self._create_pdp_plot(self.plot_frame)
        return plot_data

plotter_service = PlotterService()