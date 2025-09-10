from pathlib import Path
import sys
import tempfile
import onnxruntime as ort
import numpy as np
import os
import zipfile
import shutil
import gpytorch
import torch
import re
import numpy as np
import mlfmu
from fmpy import simulate_fmu

# Add path to import GPR modules
current_dir = Path(__file__).parent
gpr_module_path = current_dir.parent 
sys.path.append(str(gpr_module_path))

from file_handling import load_gpr_model

### REIHENFOLGE DER INPUTS:
example_inputs = {
        'current_A': 385.49,
        'hydrogen_concentration_anode_perc': 85.0,
        'stoich_anode_': 3.01,
        'stoich_cathode_': 2.91,
        'pressure_anode_inlet_barg': 1.03,
        'pressure_cathode_inlet_barg': 1.18,
        'temperature_dewpoint_anode_gas_degC': 52.26,
        'temperature_dewpoint_cathode_gas_degC': 49.51,
        'temperature_coolant_inlet_degC': 55.19,
        'temperature_coolant_outlet_degC': 59.31,
    }



def test_predictions(model_filename_onnx, model_filename_pth, model_filename_fmu=None): 
    input_array = np.array([[
            example_inputs.get('current_A', 0.0),
            example_inputs.get('hydrogen_concentration_anode_perc', 0.0),
            example_inputs.get('stoich_anode_', 0.0),
            example_inputs.get('stoich_cathode_', 0.0),
            example_inputs.get('pressure_anode_inlet_barg', 0.0),
            example_inputs.get('pressure_cathode_inlet_barg', 0.0),
            example_inputs.get('temperature_dewpoint_anode_gas_degC', 0.0),
            example_inputs.get('temperature_dewpoint_cathode_gas_degC', 0.0),
            example_inputs.get('temperature_coolant_inlet_degC', 0.0),
            example_inputs.get('temperature_coolant_outlet_degC', 0.0)
        ]], dtype=np.float32)
    print(model_filename_fmu)
    onnx_available, pth_available = _check_files(model_filename_onnx, model_filename_pth, model_filename_fmu)
    
    print("Vergleich der Modell-Vorhersagen:")
    print("=" * 60)
    if pth_available: pth_mean, pth_std = _predict_pth(model_filename_pth, input_array)
    if onnx_available: onnx_mean, onnx_std = _predict_onnx(model_filename_onnx, input_array)
   # if fmu_available: fmu_mean, fmu_std = _predict_fmu(model_filename_fmu, input_array)
    # 5. Vergleich der Ergebnisse
    if onnx_available and pth_available and onnx_mean is not None and pth_mean is not None:
        print("\nVergleich:")
        print("-" * 30)
        print(f"PTH:  {pth_mean[0]:.4f} ± {pth_std[0]:.4f} V")
        print(f"ONNX: {onnx_mean[0]:.4f} ± {onnx_std[0]:.4f} V")
        print(f"Differenz Mean: {abs(pth_mean[0] - onnx_mean[0]):.6f} V")
        print(f"Differenz Std:  {abs(pth_std[0] - onnx_std[0]):.6f} V")
        
        if abs(pth_mean[0] - onnx_mean[0]) < 1e-5:
            print("Modelle stimmen sehr gut überein!")
        elif abs(pth_mean[0] - onnx_mean[0]) < 1e-3:
            print("Modelle stimmen gut überein!")
        else:
            print("Modelle zeigen unterschiedliche Ergebnisse!")
    

    print(f"\nModell-Vergleich abgeschlossen!")

def _normalize_tensor(array, normalization_mean, normalization_std):
        """Normalisiert ein Array mit den gegebenen Mean und Std Werten"""
        # Konvertiere zu numpy falls nötig
        if torch.is_tensor(normalization_mean):
            normalization_mean = normalization_mean.numpy()
        if torch.is_tensor(normalization_std):
            normalization_std = normalization_std.numpy()
        
        return (array - normalization_mean) / normalization_std
    
def _denormalize_preds( predictions, mean, std, sd=False):
        """Denormalisiert Vorhersagen"""
        # Konvertiere zu numpy falls nötig
        if torch.is_tensor(mean):
            mean = mean.numpy()

        if torch.is_tensor(std):
            std = std.numpy()
        return predictions*std + (0 if sd else mean) 

def _predict_onnx(onnx_path, input, providers=None, input_name="input",
                 output_names=("mean","std")):

    
    sess = ort.InferenceSession(onnx_path, providers=providers or ["CPUExecutionProvider"])
    
    feeds = {input_name: input.astype(np.float32, copy=False)}
    outs = sess.run(list(output_names), feeds)
    out = {name: np.asarray(val).reshape(-1) for name, val in zip(output_names, outs)}
    mean = out.get("mean", list(out.values())[0])   # Fallback, falls Name anders ist
    std  = out.get("std",  None)
    print(f"ONNX Prediction: mean={mean[0]:.6f}, std={std[0]:.6f}")
    return mean, std
def _predict_pth(pth_path, input):
    model = load_gpr_model(pth_path)
    input_normalized = _normalize_tensor(input, model.input_data_mean, model.input_data_std)

    input_normalized_tensor = torch.tensor(input_normalized, dtype=torch.float)
    model.model.eval()
    model.likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        model_output = model.model(input_normalized_tensor)
        predictions_mean = model.likelihood(model_output).mean.numpy()
        predictions_sd = model.likelihood(model_output).stddev.numpy()

    predictions_mean = _denormalize_preds(predictions_mean, model.target_data_mean, model.target_data_std)
    predictions_sd = _denormalize_preds(predictions_sd, model.target_data_mean, model.target_data_std, True)


    print(f"PTH Prediction: mean={predictions_mean}, sd={predictions_sd}")
    return predictions_mean, predictions_sd
from pyfmi import load_fmu

# def _predict_fmu(fmu_path, input):
#     import os, tempfile, shutil
from fmpy import read_model_description, extract, instantiate_fmu
from fmpy import *
def _predict_fmu(fmu_path, x, output_names=('mean','std')):
    #dump(fmu_path)
    pass
    # Erstelle flaches Input-Array
    # input_flat = input.flatten()  # Von (1, 10) zu (10,)
    
    # try:
    #     # *** METHODE 1: Mit simulate_fmu (einfacher) ***
        
    #     # Die onnx2fmu FMU erwartet wahrscheinlich input[0], input[1], etc.
    #     input_names = [f'input[{i}]' for i in range(len(input_flat))]
        
    #     # Input-Signal: Zeit + alle Features
    #     n = len(input_names)
    #     u = np.zeros((2, 1 + n))   
    #     u[:, 0] = [0.0, 1e-3]      # Zeit
    #     for i in range(n):
    #         u[:, i+1] = input_flat[i]  # Konstante Werte
        
    #     result = simulate_fmu(
    #         fmu_path,
  
    #     )
        
    #     mean_val = result['mean'][-1]
    #     std_val = result['std'][-1]
        
    #     print(f"FMU Prediction: mean={mean_val:.6f}, std={std_val:.6f}")
    #     return np.array([mean_val]), np.array([std_val])
    # except Exception as e1:
    #     print(f"⚠️ simulate_fmu mit input[i] fehlgeschlagen: {e1}")

def _check_files(onnx_path, pth_path, fmu_path):
    # Prüfe ONNX
    if not os.path.exists(onnx_path):
        print(f"ONNX-Modell nicht gefunden: {onnx_path}")
        onnx_available = False
    else:
        onnx_available = True
    
    # Prüfe PTH
    if not os.path.exists(pth_path):
        print(f"PyTorch-Modell nicht gefunden: {pth_path}")
        pth_available = False
    else:
        pth_available = True
    # Prüfe FMU
    # if fmu_path is not None:
    #     if not os.path.exists(fmu_path):
    #         print(f"FMU-Modell nicht gefunden: {fmu_path}")
    #         fmu_available = False
    #     else:
    #         fmu_available = True

    # if not onnx_available and not pth_available and not fmu_available:
    #     print("❌ Keine Modell-Dateien gefunden!")
    #     exit(1)
    return onnx_available, pth_available



test_predictions(
    model_filename_onnx="gprmodelcellvoltageV275cells750A.onnx",
    model_filename_pth="gpr_model_cell_voltage_V_275_cells_750A.pth",
    model_filename_fmu="gprmodelcellvoltageV275cells750A.fmu"
)