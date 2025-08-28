import numpy as np
import torch
import gpytorch

def predict_gpr(x, model, model_name)->dict:
    
    model_features = extract_model_features(x, model_name=model_name)
    _normalized_features = normalize_features(model_features, model)
    
    # Evaluate the cell voltage model using likelihood
    x_tensor = torch.tensor(_normalized_features, dtype=torch.float).unsqueeze(0)

    model.model.eval()
    model.likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        output = model.likelihood(model.model(x_tensor))
        _normalized_target_mean = output.mean.item()
        _normalized_target_std = output.stddev.item()

    target_mean = (_normalized_target_mean * model.target_data_std + model.target_data_mean).numpy()
    target_std = (_normalized_target_std * model.target_data_std).numpy()

    target_dict = {"mean": target_mean, "std": target_std}
    return target_dict

def extract_model_features(x, model_name="P10_fully_informed"):
    """
    Extracts the model features from the vector x based on the specified model.
    Parameters:
        x (list or np.array): Input vector containing the parameters.
        model (str): The model type for which features are to be extracted. Default is "CellVoltage".
    
    """
    if model_name == "p10_fully_informed":
        # Extract features for CellVoltage model from x as a list 
        # Refere to bounds in Optimization_Parameters for order of features
        
        return [x[0],                       # Feature 0: current_A
                x[1],                       # Feature 1: h2_concentration_perc
                x[2],                       # Feature 2: stoich_anode_
                x[3],                       # Feature 3: stoich_cathode_
                x[4],                       # Feature 4: pressure_anode_in_bara
                x[5],                       # Feature 5: pressure_cathode_in_bara
                x[6],                       # Feature 6: dew_point_anode_degC
                x[7],                       # Feature 7: dew_point_cathode_degC
                x[8],                       # Feature 8: temp_coolant_inlet_degC
                x[9]                        # Feature 9: temp_coolant_outlet_degC
                ] 
            
    elif model_name == "NMI":
        # Extract features for EKPO Cell Voltage model from x as a list, matching the order of the model's input features
        from basic_physics import convert_DPT_to_RH  # Import only when needed
        
        return [
            x[0],                           # Feature 0: current_A
            x[1],                           # Feature 1: h2_concentration_perc
            x[3],                           # Feature 2: stoich_cathode_
            x[5],                           # Feature 3: pressure_cathode_in_bara
            x[6],                           # Feature 4: dew_point_anode_degC
            #convert_DPT_to_RH(x[7], x[8]),  # Feature 5: cathode_rh_in_perc
            x[7],                           # Feature 5: dew_point_cathode_degC
            x[8],                           # Feature 6: temp_coolant_inlet_degC
            x[9]                            # Feature 7: temp_coolant_outlet_degC
        ]
            
    elif model_name == "gpr_model_cathode_pressure_drop_455cell_DOE_pin_Tin_Tout":
        return [x[0],                       # Feature 0: current_A
                x[3],                       # Feature 1: stoich_cathode_
                x[8],                       # Feature 2: temp_coolant_inlet_degC
                x[9],                       # Feature 3: temp_coolant_outlet_degC
                x[5]                        # Feature 4: pressure_cathode_in_bara
                ]
    
    elif model_name == "gpr_model_anode_pressure_drop_455cell_DOE_pin_Tin_Tout":

        return [x[0],                       # Feature 0: current_A
                x[1]*1e-2,                  # Feature 1: h2_concentration_
                x[8],                       # Feature 2: temp_coolant_inlet_degC
                x[9],                       # Feature 3: temp_coolant_outlet_degC
                x[4],                       # Feature 4: pressure_anode_in_bara
                x[2]                        # Feature 5: stoich_anode_
                ]
        
    else:
        raise ValueError(f"Unknown model type: {model_name}. Supported models are 'P10_fully_informed', 'NMI', 'PressureDropCathode', and 'PressureDropAnode'.")
        
def denormalize_features(x_features, gpr_model):
    """
    Denormalizes the features from the vector x_features based on the input data mean and standard deviation
    Parameters:
        x_features (list or np.array): Input vector containing the normalized features.
        mode (object): An object containing input_data_mean and input_data_std attributes.
    
    """

    x_denormalized = np.array([x_features[index]*np.array(gpr_model.input_data_std[index]) + np.array(gpr_model.input_data_mean[index]) for index in range(len(x_features))])
    return x_denormalized

def normalize_features(x_features, gpr_model):
    """
    Normalizes the features from the vector x_features based on the input data mean and standard deviation
    Parameters:
        x_features (list or np.array): Input vector containing the features to be normalized.
        mode (object): An object containing input_data_mean and input_data_std attributes.
    
    """
    x_normalized = np.array([(x_features[index] - gpr_model.input_data_mean[index]) / gpr_model.input_data_std[index] for index in range(len(x_features))])
    return x_normalized
