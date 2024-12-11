
from gui.gui import App
import os, sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..','05_overall', '05_fcs_dimensioning_model')))
import file_handling

if __name__ == "__main__":
    three_levels_up = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
    gpr_model_cell_voltage = file_handling.load_gpr_model(os.path.join(three_levels_up,'05_overall', '05_fcs_dimensioning_model', "Trained_Models", "gpr_model_cell_voltage.pth"))
    app = App('Partial Dependency Plot', (900, 800), gpr_model_cell_voltage)
