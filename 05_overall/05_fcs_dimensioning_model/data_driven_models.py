from pyexpat import features
import numpy as np
import torch
import gpytorch
import basic_physics as bp

# Functions for GPR Models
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
        return [#current, T_cool_in, dT_cool, lambda_cat, RH_cat_in, p_cat_in, T_DP_an_in, cH2_out
                x[0],                       # Feature 1: current_A
                x[8],                       # Feature 2: temp_coolant_inlet_degC
                x[9]-x[8],                  # dT_cool 3
                x[3],                       # Feature 4: stoich_cathode_
                bp.convert_DPT_to_RH(x[7], x[8]), #Feature 5: cathode_rh_in_perc
                x[5],                       # Feature 6: pressure_cathode_in_bara
                x[6],                       # Feature 7: dew_point_anode_degC
                x[1]*1e-2,                  # Feature 8: h2_concentration_perc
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
    elif model_name == "NMi_dp_anode":#current, T_cool_in, dT_cool, T_DP_an_in, cH2_out, RH_an_out=95
        return [x[0],
                x[8],                       # Feature 1: temp_coolant_inlet_degC
                x[9]-x[8],                  # Feature 2: dT_cool
                x[6],                       # Feature 3: dew_point_anode_degC
                x[1]*1e-2,                  # Feature 4: h2_concentration_perc
                95                          # Feature 5: anode_rh_out_perc
                ]

    elif model_name == "NMi_dp_cathode":#current, T_cool_in, dT_cool, lambda_cat, RH_cat_in, p_cat_in
        return[x[0],
               x[8],                       
               x[9]-x[8],
               x[3],                       # Feature 1: stoich_cathode_
               bp.convert_DPT_to_RH(x[7], x[8]), #Feature 5: cathode_rh_in_perc
               x[5]                        # Feature 4: pressure_cathode_in_bara                   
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


# Other functions:

def calc_U_cell(features):
    """calculates U_cell / V
    source:
    date: 2025-08-25
    R-Square = 0.992

    Args:
        current (float or array): current [A] or j_cell__A_cm2 [A/cm2] of stack
        current_input_type (str): 'A' or 'A_cm2'
        T_cool_in (float or array): coolant inlet temperature [°C]
        dT_cool (float or array): [K]
        lambda_cat (float or array): [1]
        RH_cat_in (float or array): [%]
        p_cat_in (float or array): [barA]
        T_DP_an_in (float or array): [°C]
        cH2_out (float or array): [%] refered to dry gas
        var_inp_check (bool, optional): if operating conditions allowable input range shall be checked or not. Defaults to False.

    Returns:
        array: U_cell [V]
    """
    # map features to needed variables:
    current, T_cool_in, dT_cool, lambda_cat, RH_cat_in, p_cat_in, T_DP_an_in, cH2_out = features
    
    # Convert inputs to numpy arrays and ensure they are at least 1D
    current     = np.atleast_1d(current)
    T_cool_in   = np.atleast_1d(T_cool_in)
    dT_cool     = np.atleast_1d(dT_cool)
    lambda_cat  = np.atleast_1d(lambda_cat)
    RH_cat_in   = np.atleast_1d(RH_cat_in)
    p_cat_in    = np.atleast_1d(p_cat_in)
    T_DP_an_in  = np.atleast_1d(T_DP_an_in)
    cH2_out     = np.atleast_1d(cH2_out)
     
    j_cell__A_cm2 = current / 307
    T_cool_out = T_cool_in + dT_cool
    Constant = np.ones_like(j_cell__A_cm2)
    ### calculate ###
    coeff = np.array([
        -0.39993458, # 1
        -0.14032778,
        0.025298207,
        0.003418188,
        -0.00536513,
        0.003196788,
        0.184354415,
        -0.00186817,
        -0.11014802,
        -0.02296248,
        -0.0109808,
        0.009424459,
        -0.00019194,
        0.053239071,
        -0.00091814,
        0.023925746,
        -0.00087762,
        0.001017545,
        0.000814522,
        -4.4199e-05,
        -7.9143e-05,
        -0.00036628,
        -0.00065275,
        -0.00383976,
        9.67081e-05,
        0.001143074,
        -7.7557e-05,
        0.001449271,
        0.003525197,
        -0.00053395,
        0.00068012,
        -0.03436711 # 32
    ])
    term = np.vstack([
        Constant,      #1
        j_cell__A_cm2,                    #2
        T_cool_in,                        #3
        T_cool_out,                       #4
        T_DP_an_in,                       #5
        cH2_out,                          #6
        lambda_cat,                       #7
        RH_cat_in,                       #8
        p_cat_in,                    #9
        j_cell__A_cm2**2,            #10
        j_cell__A_cm2 * T_cool_in,             #11
        j_cell__A_cm2 * T_cool_out,               #12
        cH2_out * j_cell__A_cm2,                  #13
        j_cell__A_cm2 * lambda_cat,        #14
        j_cell__A_cm2 * RH_cat_in,          #15
        j_cell__A_cm2 * p_cat_in,                 #16
        T_cool_in**2,       #17
        T_cool_in * T_cool_out,                        #18
        T_cool_in * T_DP_an_in,                #19
        cH2_out * T_cool_in,                 #20
        RH_cat_in * T_cool_in,                        #21
        T_cool_out**2,
        T_cool_out * T_DP_an_in,
        lambda_cat * T_cool_out,
        RH_cat_in * T_cool_out,
        p_cat_in * T_cool_out,
        T_DP_an_in**2,
        lambda_cat * T_DP_an_in,
        p_cat_in * T_DP_an_in,
        lambda_cat**2,
        p_cat_in * RH_cat_in,
        p_cat_in**2
    ])
    U_cell = np.dot(coeff, term)
    U_cell = np.sqrt(np.maximum(U_cell, 0.0)) # backtransformation
    return U_cell.item()

def calculate_anode_pressure_drop_EKPO_NMI(features):
    """calculates dp_an in mbar
    source: 
    date: 2025-08-25
    R-Square = 0.915

    Args:
        current (float or array): current [A] or j_cell__A_cm2 [A/cm2] of stack
        current_input_type (str): 'A' or 'A_cm2'
        T_cool_in (float or array): coolant inlet temperature [°C]
        dT_cool (float or array): [K]
        T_DP_an_in (float or array): [°C]
        cH2_out (float or array): [%] refered to dry gas
        RH_an_out (float or array) : [%]. to respect normal assumption with RH_an_out = 100 % and HOT operation, where RH_an_out < 100 %. Defaults to 95 % which represents 100 % due to T_DP measurement limitations and inaccuracies.
        var_inp_check (bool, optional): if operating conditions allowable input range shall be checked or not. Defaults to False.

    Returns:
        array: dp_an [mbar]
    """

    current, T_cool_in, dT_cool, T_DP_an_in, cH2_out, RH_an_out = features
    # Convert inputs to numpy arrays and ensure they are at least 1D
    current     = np.atleast_1d(current)
    T_cool_in   = np.atleast_1d(T_cool_in)
    dT_cool     = np.atleast_1d(dT_cool)
    T_DP_an_in  = np.atleast_1d(T_DP_an_in)
    cH2_out     = np.atleast_1d(cH2_out)
    RH_an_out   = np.atleast_1d(RH_an_out)
    # reshape RH_an_out, if not given
    inp_shape   = np.shape(np.atleast_1d(current))
    if RH_an_out == 95 and np.shape(RH_an_out) is not np.shape(current):
        RH_an_out = np.full(inp_shape, RH_an_out)
    
    j_cell__A_cm2 = current / 307
    T_cool_out = T_cool_in + dT_cool
    Constant = np.ones_like(j_cell__A_cm2)
    ### calculate ###
    coeff = np.array([
        -4.64118973,
        0.501562787,
        -0.21425139,
        0.211759085,
        0.209407602,
        0.151984238,
        -0.48256222,
        -0.26854431,
        0.242895386,
        0.011477233,
        -0.04296477,
        0.082710259,
        -0.00270466,
        0.001763036,
        -0.03851926,
        -0.00318742,
        0.000795691,
        -0.00081984,
        -0.02279547
    ])
    term = np.vstack([
        Constant,      #1
        j_cell__A_cm2,
        T_cool_in,
        T_cool_out,
        T_DP_an_in,
        cH2_out,
        j_cell__A_cm2**2,
        j_cell__A_cm2 * T_cool_in,
        j_cell__A_cm2 * T_cool_out,
        cH2_out * j_cell__A_cm2, # 10
        T_cool_in**2,
        T_cool_in * T_cool_out,
        T_cool_in * T_DP_an_in,
        cH2_out * T_cool_in,
        T_cool_out**2,
        cH2_out * T_cool_out,
        T_DP_an_in**2,
        cH2_out * T_DP_an_in,
        RH_an_out # 19
    ])
    dp_an = np.dot(coeff, term)
    dp_an = np.exp(dp_an) # backtransformation
    dp_an = dp_an / 1000  # convert mbar to bar
    return dp_an.item()

def calculate_cathode_pressure_drop_EKPO_NMI(features):
    """calculates cathode pressure drop over the 298 cell full size stack
    source:
    date: 2025-08-25
    R-Square = 0.989

    Args:
        current (float or array): current or j_cell__A_cm2 of stack
        current_input_type (str): 'A' or 'A_cm2'
        T_cool_in (float or array): coolant inlet temperature [°C]
        dT_cool (float or array): [K]
        lambda_cat (float or array): [1]
        RH_cat_in (float or array): [%]
        p_cat_in (float or array): [barA]
        var_inp_check (bool, optional): if operating conditions allowable input range shall be checked or not. Defaults to False.

    Returns:
        array: returns cathode pressure drop [mbar]
    """
    current, T_cool_in, dT_cool, lambda_cat, RH_cat_in, p_cat_in = features
    
    # Convert inputs to numpy arrays and ensure they are at least 1D
    current     = np.atleast_1d(current)
    T_cool_in   = np.atleast_1d(T_cool_in)
    dT_cool     = np.atleast_1d(dT_cool)
    lambda_cat  = np.atleast_1d(lambda_cat)
    RH_cat_in   = np.atleast_1d(RH_cat_in)
    p_cat_in    = np.atleast_1d(p_cat_in)


    j_cell__A_cm2 = current / 307 
    T_cool_out = T_cool_in + dT_cool
    Constant = np.ones_like(j_cell__A_cm2)

    ### calculate ###
    coeff = np.array([
        545.5582712, # 1
        -136.029747,
        1.829539371,
        -11.8689706,
        -166.261354,
        -0.10396582,
        47.17624567,
        155.1791219,
        19.40165437,
        -14.2069846,
        268.4953655,
        -333.909664,
        1.31771227,
        -2.58900885,
        -4.21258377,
        1.323380093,
        3.690758325,
        7.690780384,
        -125.663678,
        0.419935748,
        180.2379991 # 21
    ])
    term = np.vstack([
        Constant,           #1
        j_cell__A_cm2,                        #2
        T_cool_in,                              #3
        T_cool_out,                             #4
        lambda_cat,                            #5
        RH_cat_in,                             #6
        p_cat_in,                              #7
        j_cell__A_cm2**2,                     #8
        j_cell__A_cm2 * T_cool_in,              #9
        j_cell__A_cm2 * T_cool_out,            #10
        j_cell__A_cm2 * lambda_cat,             #11
        j_cell__A_cm2 * p_cat_in,               #12
        T_cool_in**2,                  #13
        T_cool_in * T_cool_out,        #14
        T_cool_in * p_cat_in,          #15
        T_cool_out**2,                 #16
        lambda_cat * T_cool_out,       #17
        lambda_cat**2,                        #18
        lambda_cat * p_cat_in,                #19
        p_cat_in * RH_cat_in,                 #20
        p_cat_in**2                        #21 
    ])
    dp_Ca_mbar = np.dot(coeff, term)
    dp_Ca_bar = dp_Ca_mbar / 1000  # convert mbar to bar
    return dp_Ca_bar.item()

def calculate_coolant_pressure_drop_EKPO_NMI(coolant_flow_L_min):
    """calculates dp_cool of 298 cell full size stack
    source: 
    date: 2025-08-25
    R-Square = 0.967

    Args:
        V_dot_cool (float or array): Cooling flow rate per cell [l/min]

    Returns:
        array: Calculated pressure drop [mbar]
    """

    
    # Convert inputs to numpy arrays and ensure they are at least 1D
    V_dot_cool  = np.atleast_1d(coolant_flow_L_min)
    # T_cool_in   = np.atleast_1d(T_cool_in)
    
    #TODO input var check
    Constant = np.ones_like(V_dot_cool)
    ### calculate ###

    coeff = np.array([
        3.889852818,
        35.63015393,
        3.190138173
    ])
    term = np.vstack([
        Constant,      #1
        V_dot_cool,
        V_dot_cool**2
    ])
    dp_cool = np.dot(coeff, term)
    dp_cool = dp_cool**2 # backtransformation
    return dp_cool.item()