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
from fmpy import simulate_fmu

# Add path to import GPR modules
current_dir = Path(__file__).parent
gpr_module_path = current_dir.parent 
sys.path.append(str(gpr_module_path))

from file_handling import load_gpr_model

### REIHENFOLGE DER INPUTS:
### cell_voltage_V:
example_inputs_cell_voltage = {
        'current_A': 385.49,
        'stoich_anode_': 3.01,
        'stoich_cathode_': 2.91,
        'hydrogen_concentration_anode_perc': 85.0,
        'pressure_anode_inlet_barg': 1.03,
        'pressure_cathode_inlet_barg': 1.18,
        'temperature_dewpoint_anode_gas_degC': 52.26,
        'temperature_dewpoint_cathode_gas_degC': 49.51,
        'temperature_coolant_inlet_degC': 55.19,
        'temperature_coolant_outlet_degC': 59.31,
    }

# pressure_drop_anode_barg:
example_inputs_pressure_drop_anode = {
        'current_A': 385.49,
        'hydrogen_concentration_anode_perc': 85.0,
        'temperature_coolant_inlet_degC': 55.19,
        'temperature_coolant_outlet_degC': 59.31,
        'pressure_anode_inlet_barg': 1.03,
        'stoich_anode_': 3.01,
        
    }
# pressure_drop_cathode_barg:
example_inputs_pressure_drop_cathode = {
        'current_A': 385.49,
        'stoich_cathode_': 2.91,
        'temperature_coolant_inlet_degC': 55.19,
        'temperature_coolant_outlet_degC': 59.31,
        'pressure_cathode_inlet_barg': 1.18,
        
    }

# pressure_drop_cathode_barg:
example_inputs_pressure_drop_coolant_bar = {
        'flow_coolant_lpm': 273.05,
        'temperature_coolant_inlet_degC': 55.19,
        'temperature_coolant_outlet_degC': 59.31,    
        'pressure_coolant_inlet_bara': 1.18,
        
    }
def test_predictions(model_filename_onnx, model_filename_pth, target, model_filename_fmu=None): 
    ## cell_voltage_V:
    input_array = None
    print(f"\nTeste Modell-Vorhersagen für Zielgröße: '{target}'")

    if target == 'cell_voltage_V':
        input_array = np.array([[
            example_inputs_cell_voltage.get('current_A', 0.0),
            example_inputs_cell_voltage.get('stoich_anode_', 0.0),
            example_inputs_cell_voltage.get('stoich_cathode_', 0.0),
            example_inputs_cell_voltage.get('hydrogen_concentration_anode_perc', 0.0),
            example_inputs_cell_voltage.get('pressure_anode_inlet_barg', 0.0),
            example_inputs_cell_voltage.get('pressure_cathode_inlet_barg', 0.0),
            example_inputs_cell_voltage.get('temperature_dewpoint_anode_gas_degC', 0.0),
            example_inputs_cell_voltage.get('temperature_dewpoint_cathode_gas_degC', 0.0),
            example_inputs_cell_voltage.get('temperature_coolant_inlet_degC', 0.0),
            example_inputs_cell_voltage.get('temperature_coolant_outlet_degC', 0.0)
        ]], dtype=np.float32)
        

    elif target == 'pressure_drop_anode_bar':
        input_array = np.array([[
            example_inputs_pressure_drop_anode.get('current_A', 0.0),
            example_inputs_pressure_drop_anode.get('hydrogen_concentration_anode_perc', 0.0),
            example_inputs_pressure_drop_anode.get('temperature_coolant_inlet_degC', 0.0),
            example_inputs_pressure_drop_anode.get('temperature_coolant_outlet_degC', 0.0),
            example_inputs_pressure_drop_anode.get('pressure_anode_inlet_barg', 0.0),
            example_inputs_pressure_drop_anode.get('stoich_anode_', 0.0),

        ]], dtype=np.float32)

    elif target == 'pressure_drop_cathode_barg' or target == 'pressure_drop_cathode_bar':
        print(f"Matched pressure_drop_cathode case for target: {target}")
        input_array = np.array([[
            example_inputs_pressure_drop_cathode.get('current_A', 0.0),
            example_inputs_pressure_drop_cathode.get('stoich_cathode_', 0.0),
            example_inputs_pressure_drop_cathode.get('temperature_coolant_inlet_degC', 0.0),
            example_inputs_pressure_drop_cathode.get('temperature_coolant_outlet_degC', 0.0),
            example_inputs_pressure_drop_cathode.get('pressure_cathode_inlet_barg', 0.0),

        ]], dtype=np.float32)
    elif target=="pressure_drop_coolant_bar": 
        input_array = np.array([[
            example_inputs_pressure_drop_coolant_bar.get('flow_coolant_lpm', 0.0),
            example_inputs_pressure_drop_coolant_bar.get('temperature_coolant_inlet_degC', 0.0),
            example_inputs_pressure_drop_coolant_bar.get('temperature_coolant_outlet_degC', 0.0),
            example_inputs_pressure_drop_coolant_bar.get('pressure_coolant_inlet_bara', 0.0),
  

        ]], dtype=np.float32)
    else:
        print(f"WARNING: No input_array case matched for target '{target}'")
        print("Available targets: 'cell_voltage_V', 'pressure_drop_anode_barg', 'pressure_drop_cathode_barg', 'pressure_drop_cathode_bar'")

    onnx_available, pth_available, fmu_available = _check_files(model_filename_onnx, model_filename_pth, model_filename_fmu)
    
    print("Vergleich der Modell-Vorhersagen:")
    print("=" * 60)
    if pth_available: pth_mean, pth_std = _predict_pth(model_filename_pth, input_array)
    if onnx_available: onnx_mean, onnx_std = _predict_onnx(model_filename_onnx, input_array)
    if fmu_available: fmu_mean, fmu_std = _predict_fmu(model_filename_fmu, input_array)
    # 5. Vergleich der Ergebnisse
    if onnx_available and pth_available and onnx_mean is not None and pth_mean is not None:
        print("\nVergleich:")
        print("-" * 30)
        print(f"PTH:  {pth_mean[0]:.4f} ± {pth_std[0]:.4f} V")
        print(f"ONNX: {onnx_mean[0]:.4f} ± {onnx_std[0]:.4f} V")
        print(f"FMU:  {fmu_mean[0]:.4f} ± {fmu_std[0]:.4f} V")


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
from fmpy import extract, read_model_description, instantiate_fmu, simulate_fmu, plot_result


def _predict_fmu(fmu_path, x):
    input_flat = x.flatten()
    
    # Erstelle start_values Dictionary
    start_values = {}
    for i, value in enumerate(input_flat):
        start_values[f'input_0_{i}'] = float(value)
    # extract the FMU to a temporary directory
    unzipdir = extract(fmu_path)

    # read the model description
    # model_description = read_model_description(unzipdir)

    # # instantiate the FMU beforehand, so we can keep it alive
    # fmu_instance = instantiate_fmu(unzipdir=unzipdir, model_description=model_description)
    # Simuliere 
    result = simulate_fmu(
        filename=unzipdir,
        start_values=start_values,
    )

    mean = result[0][1]
    std = result[0][2]
    print(f"FMU Prediction: mean={mean:.6f}, std={std:.6f}")
    return np.array([mean]), np.array([std])
 
    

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
    if fmu_path is not None:
        if not os.path.exists(fmu_path):
            print(f"FMU-Modell nicht gefunden: {fmu_path}")
            fmu_available = False
        else:
            fmu_available = True

    if not onnx_available and not pth_available and not fmu_available:
        print(" Keine Modell-Dateien gefunden!")
        exit(1)
    return onnx_available, pth_available, fmu_available



# test_predictions(
#     model_filename_onnx="1_gpr_model_cell_voltage_V_275_cells_750A_matern_ard\gprmodelcellvoltageV275cells750A.onnx",
#     model_filename_pth="1_gpr_model_cell_voltage_V_275_cells_750A_matern_ard\gpr_model_cell_voltage_V_275_cells_750A.pth",
#     model_filename_fmu="1_gpr_model_cell_voltage_V_275_cells_750A_matern_ard\gprmodelcellvoltageV275cells750A.fmu"
# )
import subprocess
import tempfile
import shutil
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import platform

def create_fmu_from_onnx(onnx_path: str) -> str:
    """
    Nimmt eine .onnx, erzeugt eine modelDescription.json (nach Vorgabe),
    ruft `onnx2fmu build MODEL DESCRIPTION TARGET` auf
    und legt die erzeugte .fmu neben der ONNX-Datei ab.
    Voraussetzung: onnx2fmu ist im PATH.
    Rückgabe: Pfad zur erzeugten .fmu (str)
    """
    onnx = Path(onnx_path).resolve()
    if not onnx.exists():
        raise FileNotFoundError(f"ONNX nicht gefunden: {onnx}")
    print("\nErzeuge FMU aus ONNX...\n")

    model_name = onnx.stem  # z.B. "gprmodelcellvoltageV275cells750A"
    with tempfile.TemporaryDirectory(prefix="onnx2fmu_") as td:
        tmp = Path(td)
        tmp_onnx = tmp / onnx.name
        shutil.copy2(onnx, tmp_onnx)

        # Deine gewünschte Model Description (exakte Struktur & Keys)
        md_content = {
            "name": model_name,
            "description": "Gaussian Process Regression model for fuel cell voltage prediction using Matern ARD kernel",
            "FMIVersion": "2.0",
            "inputs": [
                {
                    "name": "input",
                    "description": (
                        "Input array with 10 features: "
                        "[current_A, temperature_coolant_outlet_degC, pressure_cathode_inlet_barg, "
                        "temperature_coolant_inlet_degC, pressure_anode_inlet_barg, stoich_cathode_, "
                        "temperature_dewpoint_cathode_gas_degC, hydrogen_concentration_anode_perc, "
                        "temperature_dewpoint_anode_gas_degC, stoich_anode_]"
                    )
                }
            ],
            "outputs": [
                {"name": "mean", "description": "Predicted cell voltage mean in Volts"},
                {"name": "std",  "description": "Predicted cell voltage standard deviation in Volts"}
            ]
        }

        tmp_md = (tmp / "modelDescription.json")
        tmp_md.write_text(json.dumps(md_content, indent=2), encoding="utf-8")

        target = tmp / "out"
        target.mkdir(parents=True, exist_ok=True)

        cmd = ["onnx2fmu", "build", str(tmp_onnx), str(tmp_md), str(target)]
        # Umgebungsvariable CL nur für diesen Aufruf setzen (Windows/MSVC)
        env = os.environ.copy()
        if platform.system() == "Windows":
            prev = env.get("CL", "")
            extra = "/WX- /Wv:18"
            env["CL"] = (prev + " " + extra).strip() if prev else extra

        res = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, env=env)
        # ---- FMU robust finden ----
        search_places = [
            target,                  # <tmp>/out
            target / "dist",         # <tmp>/out/dist
            tmp / "dist",            # <tmp>/dist (einige Versionen ignorieren target)
            tmp,                     # <tmp>
        ]
        candidates = []
        for base in search_places:
            if base.exists():
                candidates += list(base.glob("*.fmu"))
                if not candidates:
                    # rekursiv als Fallback (falls build/<irgendwas>/dist/*.fmu)
                    candidates += list(base.rglob("*.fmu"))
            if candidates:
                break

        if not candidates:
            # Diagnose: zeige Verzeichnisstruktur an
            tree = []
            for p in [target, tmp]:
                if p.exists():
                    tree.append(f"\nInhalt von {p}:")
                    for root, dirs, files in os.walk(p):
                        rel = Path(root).relative_to(p)
                        tree.append(f"  {rel if str(rel)!='.' else '.'}/")
                        for d in dirs:
                            tree.append(f"    [D] {d}")
                        for f in files:
                            tree.append(f"    [F] {f}")
            diag = "\n".join(tree) if tree else "(keine Dateien gefunden)"
            raise RuntimeError(
                "Keine FMU gefunden. Mögliche Ursachen:\n"
                "- onnx2fmu legt die FMU in einen anderen Unterordner (z. B. build/dist) ab\n"
                "- der Build-Prozess hat nichts erzeugt, obwohl RC=0\n"
                "- Dateiberechtigungen/Pfade\n\n"
                f"STDOUT:\n{res.stdout}\n\nSTDERR:\n{res.stderr}\n\n{diag}"
            )

        fmu_src = candidates[0]
        fmu_out = onnx.with_suffix(".fmu")
        shutil.copy2(fmu_src, fmu_out)
        return fmu_out
# create_fmu_from_onnx(
#     onnx_path="1_gpr_model_cell_voltage_V_275_cells_750A_matern_ard\gprmodelcellvoltageV275cells750A.onnx",
# )



def create_onnx_from_pth(wrapped, model_filename: str) -> str: 
    print("\nErzeuge ONNX aus PTH...\n")

    model_filename = model_filename.replace('_', '')
    D = int(wrapped.input_mean.shape[-1])
    example = torch.zeros(1, D, dtype=torch.float32)

    model_filename_onnx = model_filename+ '.onnx'

    with torch.no_grad():
        torch.onnx.export(
            wrapped, example, model_filename_onnx,
            opset_version=17, do_constant_folding=False,
            input_names=["input"], output_names=["mean", "std"],
            dynamic_axes={"input": {0:"N"}, "mean": {0:"N"}, "std": {0:"N"}}
    )
    return model_filename_onnx