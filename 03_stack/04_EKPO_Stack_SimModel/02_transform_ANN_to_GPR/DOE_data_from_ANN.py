import sys
import os
import pandas as pd

def generate_transformed_sklearn_df(n_samples = int(1e3)):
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

    sklearn_df.rename(columns={
        'T_Co_in':      'temp_coolant_inlet_degC',
        'T_Co_out':     'temp_coolant_outlet_degC',
        'T_DP_AN_in':   'dewpoint_anode_degC',
        'c_H2_out':     'h2_concentration_perc',
        'lambda_ca':    'stoich_cathode_',
        'RH_Ca_in':     'cathode_rh_in_perc',
        'p_ca':         'pressure_cathode_in_bara',
        "U_sklearn":    'cell_voltage_V',
    }, inplace=True)

    sklearn_df.drop(columns=['j', 'stack', 'model_type'], inplace=True)

    return sklearn_df
