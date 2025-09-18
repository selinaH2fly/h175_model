import sys
import os
import pandas as pd
import numpy as np

def convert_RH_DPT(rh_percent, t_degC, pressure_Pa: float = 101325.0):
    """
    Convert Relative Humidity (in %) and dry-bulb temperature (degC) to dew point temperature (degC).

    Preference order:
      1) Use CoolProp's HAPropsSI if available (humid air model, accounts for pressure)
      2) Fallback to Magnus-Tetens approximation (assumes ~1 atm)

    Parameters
    - rh_percent: scalar/array-like/Series of relative humidity in percent [0..100]
    - t_degC:     scalar/array-like/Series of dry-bulb temperature in degC
    - pressure_Pa: ambient pressure in Pa (used only when CoolProp available). Default 101325 Pa.

    Returns
    - dew point temperature(s) in degC with the same shape/index as inputs
    """
    # Convert inputs to numpy arrays for vectorized math, keep index if Series
    rh_is_series = isinstance(rh_percent, pd.Series)
    t_is_series = isinstance(t_degC, pd.Series)
    index = None
    if rh_is_series:
        index = rh_percent.index
        rh_arr = rh_percent.to_numpy(dtype=float)
    else:
        rh_arr = np.asarray(rh_percent, dtype=float)

    if t_is_series:
        index = t_degC.index if index is None else index
        t_arr = t_degC.to_numpy(dtype=float)
    else:
        t_arr = np.asarray(t_degC, dtype=float)

    # Broadcast shapes if needed
    rh_arr, t_arr = np.broadcast_arrays(rh_arr, t_arr)

    # Sanitize RH values to avoid log(0) issues
    rh_arr = np.clip(rh_arr, 1e-6, 100.0)

    # Try CoolProp first
    tdp_arr = None
    try:
        try:
            from CoolProp.HumidAir import HAPropsSI  # Preferred import path
        except Exception:
            from CoolProp.CoolProp import HAPropsSI  # Alternate path

        # Vectorize HAPropsSI over arrays
        def _tdp_one(t_c, rh_pct):
            T_K = float(t_c) + 273.15
            R = float(rh_pct) / 100.0  # RH as fraction
            # HAPropsSI returns dew point in Kelvin for key 'Tdp'
            Tdp_K = HAPropsSI('Tdp', 'T', T_K, 'P', float(pressure_Pa), 'R', R)
            return Tdp_K - 273.15

        vfunc = np.vectorize(_tdp_one, otypes=[float])
        tdp_arr = vfunc(t_arr, rh_arr)
    except Exception:
        # Fallback: Magnus-Tetens approximation
        # Use water constants for T>=0C and ice constants for T<0C
        t_arr_safe = np.array(t_arr, dtype=float)
        rh_frac = rh_arr / 100.0

        # Constants
        a_w, b_w = 17.62, 243.12   # over water (degC)
        a_i, b_i = 22.46, 272.62   # over ice (degC)

        # Piecewise constants depending on temperature
        a = np.where(t_arr_safe >= 0.0, a_w, a_i)
        b = np.where(t_arr_safe >= 0.0, b_w, b_i)

        # gamma formula
        # Avoid division by zero: b + T always > 0 for these constants in normal ranges
        gamma = np.log(rh_frac) + (a * t_arr_safe) / (b + t_arr_safe)
        tdp_arr = (b * gamma) / (a - gamma)

    # Convert back to original container type
    if index is not None and (rh_is_series or t_is_series):
        return pd.Series(tdp_arr, index=index)
    return tdp_arr

def generate_transformed_sklearn_df(n_samples = int(1e2)):
    # Import functions from 01_model_analysis
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '01_model_analysis'))
    import comparing_models_NMI_to_P10

    # Import specific functions for easier use
    create_doe_dataset = comparing_models_NMI_to_P10.create_doe_dataset
    load_sklearn_model = comparing_models_NMI_to_P10.load_sklearn_model
    evaluate_sklearn_model = comparing_models_NMI_to_P10.evaluate_sklearn_model

    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '00_vendor_files'))

    # Step 1: Create DOE dataset
    param_ranges = {
        "j": (0.06644, 2.6091),
        "T_Co_in": (50, 85),
        "T_Co_out": (55, 90),
        "T_DP_AN_in": (40, 70),
        "c_H2_out": (50, 100),
        "lambda_ca": (1.2, 5.0),
        "RH_Ca_in": (30, 95),
        "p_ca": (1.0, 3.0),
        "stack": (1, 1)
    }
    
    doe_df = create_doe_dataset(param_ranges, n_samples=n_samples, doe_type='lhs')

    # Step 2: Load models
    sklearn_model = load_sklearn_model()
    results = {}

    if sklearn_model is not None:
        sklearn_results = evaluate_sklearn_model(sklearn_model, doe_df)
        results['sklearn'] = sklearn_results

    # Step 3: Transform the results df
    sklearn_df = results['sklearn'].copy()
    sklearn_df['current_A'] = sklearn_df['j'] * 307
    sklearn_df['dewpoint_cathode_degC'] = convert_RH_DPT(sklearn_df['RH_Ca_in'], sklearn_df['T_Co_in'])

    sklearn_df.rename(columns={
        'T_Co_in':      'temp_coolant_inlet_degC',
        'T_Co_out':     'temp_coolant_outlet_degC',
        'T_DP_AN_in':   'dewpoint_anode_degC',
        'c_H2_out':     'h2_concentration_perc',
        'lambda_ca':    'stoich_cathode_',
        #'RH_Ca_in':     'cathode_rh_in_perc',
        'p_ca':         'pressure_cathode_in_bara',
        "U_sklearn":    'cell_voltage_V',
    }, inplace=True)

    sklearn_df.drop(columns=['j', 'RH_Ca_in', 'stack', 'model_type'], inplace=True)
    # sort the columns in the right order:
    
    return sklearn_df



#df = generate_transformed_sklearn_df(n_samples = int(1e2))
#print("done")