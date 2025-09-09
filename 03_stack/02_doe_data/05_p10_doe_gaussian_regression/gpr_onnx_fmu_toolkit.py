from pathlib import Path
import sys
import onnxruntime as ort
import numpy as np
import os
import zipfile
import shutil
import gpytorch
import torch
import re
import numpy as np
from fmpy import read_model_description, extract, instantiate_fmu
import mlfmu

# Add path to import GPR modules
current_dir = Path(__file__).parent
gpr_module_path = current_dir.parent 
sys.path.append(str(gpr_module_path))

from file_handling import load_gpr_model

example_inputs = {
        'current_A': 385.49,
        'temperature_coolant_outlet_degC': 59.31,
        'pressure_cathode_inlet_barg': 1.18,
        'temperature_coolant_inlet_degC': 55.19,
        'pressure_anode_inlet_barg': 1.03,
        'stoich_cathode_': 2.91,
        'temperature_dewpoint_cathode_gas_degC': 49.51,
        'hydrogen_concentration_anode_perc': 85.0,
        'temperature_dewpoint_anode_gas_degC': 52.26,
        'stoich_anode_': 3.01
    }



class GPRFMUPredictor:
    def __init__(self, fmu_path, input_base_name="input", output_names=("mean", "std")):
        self.fmu_path = fmu_path
        self.md = read_model_description(fmu_path)
        if self.md.coSimulation is None:
            raise RuntimeError("Die FMU ist keine Co-Simulation-FMU (FMI 2.0 CS).")

        self.unzipdir = extract(fmu_path)
        self.fmu = instantiate_fmu(unzipdir=self.unzipdir,
                                   model_description=self.md,
                                   fmi_type='CoSimulation')
        self.fmu.instantiate()
        self.fmu.setupExperiment(startTime=0.0)
        self.fmu.enterInitializationMode()
        self.fmu.exitInitializationMode()

        # name -> valueReference
        self.vr = {v.name: v.valueReference for v in self.md.modelVariables}

        # Eingangsvariablen erkennen (onnx2fmu flacht Arrays zu Skalarvariablen ab)
        names = list(self.vr.keys())
        # Muster: input[1], input[2], ...
        idx_vars = [n for n in names if re.fullmatch(fr"{re.escape(input_base_name)}\[\d+\]", n)]
        if idx_vars:
            idx_vars.sort(key=lambda s: int(re.findall(r"\[(\d+)\]", s)[0]))
            self.input_vars = idx_vars
        else:
            # Fallback Muster: input_0, input_1 ...
            idx_vars = [n for n in names if re.fullmatch(fr"{re.escape(input_base_name)}[_\.]\d+", n)]
            if idx_vars:
                idx_vars.sort(key=lambda s: int(re.findall(r"(\d+)$", s)[0]))
                self.input_vars = idx_vars
            elif input_base_name in self.vr:
                # selten: ein einzelnes Skalar – dann muss dein Modell auch nur 1 Feature erwarten
                self.input_vars = [input_base_name]
            else:
                raise KeyError("Eingangsvariablen nicht gefunden – prüfe die modelDescription.xml der FMU.")

        # Ausgänge prüfen
        self.output_vars = list(output_names)
        missing = [n for n in self.output_vars if n not in self.vr]
        if missing:
            raise KeyError(f"Ausgangsvariablen nicht gefunden: {missing}")

    def predict(self, x):
        """x: Sequenz der Länge D (z. B. list/np.array); FMI nutzt float64"""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 1 or x.size != len(self.input_vars):
            raise ValueError(f"Erwarte Feature-Vektor der Länge {len(self.input_vars)}, bekommen {x.shape}.")

        # Inputs setzen
        in_vrs = [self.vr[n] for n in self.input_vars]
        self.fmu.setReal(in_vrs, x.tolist())

        # kleiner Schritt, um Berechnung auszulösen
        self.fmu.doStep(currentCommunicationPoint=0.0, communicationStepSize=1e-9)

        # Outputs holen
        out_vrs = [self.vr[n] for n in self.output_vars]
        vals = self.fmu.getReal(out_vrs)
        # Rückgabe als dict + Tupel
        return {name: float(val) for name, val in zip(self.output_vars, vals)}

    def close(self):
        try:
            self.fmu.terminate()
        finally:
            self.fmu.freeInstance()



def export_fmu_from_onnx(model_filename, onnx_path, pth_path, feature_names):
    # 1. Prüfe Dateien
    fmu_name = model_filename + '.fmu'
    onnx_available,_= _check_files(onnx_path, pth_path)

    
    # Lösche alte FMU falls vorhanden
    if os.path.exists(fmu_name):
        os.remove(fmu_name)
    
    # Erstelle temporären Ordner
    if os.path.exists("temp_fmu"):
        shutil.rmtree("temp_fmu")
    os.makedirs("temp_fmu")
    os.makedirs("temp_fmu/resources", exist_ok=True)
    
    # Erstelle modelDescription.xml
    model_description_xml= _create_model_description_xml(feature_names, onnx_path)
 
    
    # Schreibe modelDescription.xml
    with open("temp_fmu/modelDescription.xml", "w") as f:
        f.write(model_description_xml)
    
    # Kopiere ONNX-Modell
    shutil.copy(onnx_path, "temp_fmu/resources/")
    
    # Erstelle FMU (ZIP-Datei)
    with zipfile.ZipFile(fmu_name, 'w', zipfile.ZIP_DEFLATED) as fmu:
        # modelDescription.xml im Root
        fmu.write("temp_fmu/modelDescription.xml", "modelDescription.xml")
        
        # ONNX-Modell in resources/
        fmu.write(f"temp_fmu/resources/{os.path.basename(onnx_path)}", 
                 f"resources/{os.path.basename(onnx_path)}")
    
    # Aufräumen
    shutil.rmtree("temp_fmu")
    
    print(f"✅ FMU-Container erfolgreich erstellt: {fmu_name}")
    print(f"📁 Größe: {os.path.getsize(fmu_name) / 1024 / 1024:.2f} MB")
    
    return fmu_name
            
         
    

def _create_model_description_xml(feature_names, onnx_path):
    return '''<?xml version="1.0" encoding="UTF-8"?>
<fmiModelDescription 
    fmiVersion="2.0" 
    modelName="GPRModel" 
    guid="{12345678-1234-1234-1234-123456789abc}"
    description="Gaussian Process Regression model for fuel cell voltage prediction"
    author="Your Name"
    version="1.0">
    
  <CoSimulation modelIdentifier="GPRModel" canHandleVariableCommunicationStepSize="true"/>
  
  <ModelVariables>
    <!-- Inputs -->
    <ScalarVariable name="current_A" valueReference="0" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    <ScalarVariable name="temperature_coolant_outlet_degC" valueReference="1" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    <ScalarVariable name="pressure_cathode_inlet_barg" valueReference="2" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    <ScalarVariable name="temperature_coolant_inlet_degC" valueReference="3" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    <ScalarVariable name="pressure_anode_inlet_barg" valueReference="4" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    <ScalarVariable name="stoich_cathode_" valueReference="5" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    <ScalarVariable name="temperature_dewpoint_cathode_gas_degC" valueReference="6" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    <ScalarVariable name="hydrogen_concentration_anode_perc" valueReference="7" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    <ScalarVariable name="temperature_dewpoint_anode_gas_degC" valueReference="8" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    <ScalarVariable name="stoich_anode_" valueReference="9" causality="input" variability="continuous">
      <Real start="0.0"/>
    </ScalarVariable>
    
    <!-- Outputs -->
    <ScalarVariable name="mean" valueReference="10" causality="output" variability="continuous">
      <Real/>
    </ScalarVariable>
    <ScalarVariable name="std" valueReference="11" causality="output" variability="continuous">
      <Real/>
    </ScalarVariable>
  </ModelVariables>
  
  <ModelStructure>
    <Outputs>
      <Unknown index="11"/>
      <Unknown index="12"/>
    </Outputs>
  </ModelStructure>
  
</fmiModelDescription>'''
#start_script("3_gpr_model_cell_voltage_V_275_cells_750A_matern_ard/gpr_model_cell_voltage_V_275_cells_750A.onnx", "3_gpr_model_cell_voltage_V_275_cells_750A_matern_ard/gpr_model_cell_voltage_V_275_cells_750A.pth")model = load_gpr_model("your_model.pth")
# Direkt zu FMU konvertieren


def test_predictions(model_filename_onnx, model_filename_pth): 
    input_array = np.array([[
            example_inputs.get('current_A', 0.0),
            example_inputs.get('temperature_coolant_outlet_degC', 0.0),
            example_inputs.get('pressure_cathode_inlet_barg', 0.0),
            example_inputs.get('temperature_coolant_inlet_degC', 0.0),
            example_inputs.get('pressure_anode_inlet_barg', 0.0),
            example_inputs.get('stoich_cathode_', 0.0),
            example_inputs.get('temperature_dewpoint_cathode_gas_degC', 0.0),
            example_inputs.get('hydrogen_concentration_anode_perc', 0.0),
            example_inputs.get('temperature_dewpoint_anode_gas_degC', 0.0),
            example_inputs.get('stoich_anode_', 0.0)
        ]], dtype=np.float32)

    onnx_available, pth_available = _check_files(model_filename_onnx, model_filename_pth)
    
    print("Vergleich der Modell-Vorhersagen:")
    print("=" * 60)
    if pth_available: pth_mean, pth_std = _predict_pth(model_filename_pth, input_array)
    if onnx_available: onnx_mean, onnx_std = _predict_onnx(model_filename_onnx, input_array)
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
        
        return predictions * std + (0 if sd else mean)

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

def _check_files(onnx_path, pth_path):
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
    
    if not onnx_available and not pth_available:
        print("❌ Keine Modell-Dateien gefunden!")
        exit(1)
    return onnx_available, pth_available