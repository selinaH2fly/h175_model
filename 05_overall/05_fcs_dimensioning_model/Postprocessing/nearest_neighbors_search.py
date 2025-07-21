# Import necessary libraries
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from tabulate import tabulate

# For colored console output
try:
    from colorama import init, Fore, Style
    init(autoreset=True)  # Automatically reset colors after each print
    COLORAMA_AVAILABLE = True
except ImportError:
    COLORAMA_AVAILABLE = False
    print("Note: Install 'colorama' package for colored output: pip install colorama")


def get_color_for_percentage_deviation(deviation_percent):
    """Get color based on percentage deviation.
    
    Args:
        deviation_percent: Absolute percentage deviation
        
    Returns:
        Color code string if colorama is available, empty string otherwise
    """
    if not COLORAMA_AVAILABLE:
        return ""
    
    # Color scale: blue (low deviation) to pink/red (high deviation)
    if deviation_percent <= 3:  # Very low deviation (≤1%)
        return Fore.CYAN + Style.BRIGHT
    elif deviation_percent <= 5:  # Low deviation (1-3%)
        return Fore.BLUE + Style.BRIGHT
    elif deviation_percent <= 10:  # Medium-low deviation (3-5%)
        return Fore.GREEN
    elif deviation_percent <= 20:  # Medium deviation (5-10%)
        return Fore.YELLOW + Style.BRIGHT
    elif deviation_percent <= 30:  # High deviation (10-20%)
        return Fore.MAGENTA + Style.BRIGHT
    else:  # Very high deviation (>20%)
        return Fore.RED + Style.BRIGHT


def print_nearest_neighbors_results(input_vector, nearest_df, deltas, mapped_columns, inv_mapping):
    """Print the nearest neighbors search results in one comprehensive table.
    
    Args:
        input_vector: The input vector (numpy array)
        nearest_df: DataFrame containing the nearest neighbors
        deltas: Array of differences between nearest neighbors and input
        mapped_columns: List of column names from the dataset
        inv_mapping: Dictionary mapping dataset columns to feature names
    """
    headers = [inv_mapping.get(col, col) for col in mapped_columns]
    input_values = [round(val, 3) for val in input_vector.flatten()]
    num_neighbors = len(nearest_df)
    
    print("\n" + "="*120)
    print("NEAREST NEIGHBORS SEARCH RESULTS")
    print("="*120)
    
    # Prepare data for neighbors
    neighbor_data = []
    for idx, (i, row) in enumerate(nearest_df.iterrows()):
        nn_values = [round(val, 3) for val in row.values]
        neighbor_data.append(nn_values)
    
    # Create comprehensive table with all information
    # Headers: Feature | Input | NN1 | ΔNN1 | NN2 | ΔNN2 | ... | NNn | ΔNNn
    table_headers = ["Feature", "Input"]
    for i in range(num_neighbors):
        table_headers.extend([f"NN{i+1}", f"ΔNN{i+1}"])
    
    # Create data rows with colored delta values
    table_data = []
    for feature_idx, header in enumerate(headers):
        row = [header, f"{input_values[feature_idx]:.3f}"]
        
        # Add NN values and deltas alternately
        for neighbor_idx in range(num_neighbors):
            nn_value = neighbor_data[neighbor_idx][feature_idx]
            delta_value = deltas[neighbor_idx][feature_idx]
            input_value = input_values[feature_idx]
            
            # Calculate percentage deviation for coloring
            if input_value != 0:
                deviation_percent = abs(delta_value / input_value) * 100
            else:
                deviation_percent = abs(delta_value) * 100  # If input is 0, use absolute delta
            
            # Get color for this deviation
            color = get_color_for_percentage_deviation(deviation_percent)
            reset = Style.RESET_ALL if COLORAMA_AVAILABLE else ""
            
            # Add NN value (no color) and colored delta value
            row.extend([f"{nn_value:.3f}", f"{color}{delta_value:+.3f}{reset}"])
        
        table_data.append(row)
    
    print(tabulate(table_data, headers=table_headers, tablefmt="grid", floatfmt=".3f"))
    
    # Print compact color legend if colorama is available
    if COLORAMA_AVAILABLE:
        legend = (f"{Style.BRIGHT}ΔNN Color Legend:{Style.RESET_ALL} "
                 f"{Fore.CYAN + Style.BRIGHT}≤1%{Style.RESET_ALL} | "
                 f"{Fore.BLUE + Style.BRIGHT}≤3%{Style.RESET_ALL} | "
                 f"{Fore.GREEN}≤5%{Style.RESET_ALL} | "
                 f"{Fore.YELLOW + Style.BRIGHT}≤10%{Style.RESET_ALL} | "
                 f"{Fore.MAGENTA + Style.BRIGHT}≤20%{Style.RESET_ALL} | "
                 f"{Fore.RED + Style.BRIGHT}>20%{Style.RESET_ALL}")
        print(f"\n{legend}")
    
    print("="*120)


def nearest_neighbors_search(input_dict, num_neighbors=1):
    """Perform a k-nearest neighbors search on a dataset based on input features.
    
    Args:
        input_dict (dict): Dictionary containing model type and features.
            Expected keys:
                - 'model': str, either 'high_amp' or 'high_temp'
                - 'features': dict, mapping feature names to their values
                
    Available feature keys for input_dict['features']:
        - 'current_A': Current in Amperes
        - 'cell_voltage_V': Cell voltage in Volts (for high_temp model)
        - 'h2_concentration_perc': H2 concentration in percentage
        - 'stoich_anode_': Anode stoichiometry
        - 'stoich_cathode_': Cathode stoichiometry  
        - 'pressure_anode_in_bara': Anode pressure in bara
        - 'pressure_cathode_in_bara': Cathode pressure in bara
        - 'dew_point_anode_degC': Anode dew point in degrees Celsius
        - 'dew_point_cathode_degC': Cathode dew point in degrees Celsius
        - 'temp_coolant_inlet_degC': Coolant inlet temperature in degrees Celsius
        - 'temp_coolant_outlet_degC': Coolant outlet temperature in degrees Celsius
                
    """
    
    # If num_neighbors >4 the console output will beonly showing the first 4 neighbors
    if num_neighbors > 4:
        print("Warning: num_neighbors > 4, only the first 4 neighbors will be displayed in the output.")
        
    # Get the directory containing this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Navigate to the repository root h175_model (go up 3 levels: Postprocessing -> 05_fcs_dimensioning_model -> 05_overall -> h175_model)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
    
    # Load Excel file based on model
    if input_dict["model"] == "high_amp":
        excel_path = os.path.join(repo_root, "03_stack", "02_doe_data", "01_p10_doe_basic_files", 
                                 "02_TV500106_750A", "FC-P10-275C-H0C-SN0014 - H2Fly DOE averaged_cleaned.xlsx")
        df = pd.read_excel(excel_path)
        
        # define feature mapping between input features and dataset columns
        # feature_mapping = {# Model-Parameters, we could extend to more later
        # "current_A": "current_A",
        # "h2_concentration_perc": "h2_concentration_perc",
        # "stoich_anode": "stoich_anode",
        # "stoich_cathode": "stoich_cathode",
        # "pressure_anode_in_bara": "pressure_anode_in_bara",
        # "pressure_cathode_in_bara": "pressure_cathode_in_bara",
        # "dew_point_anode_degC": "dew_point_anode_degC",
        # "dew_point_cathode_degC": "dew_point_cathode_degC",
        # "temp_coolant_inlet_degC": "temp_coolant_inlet_degC",
        # "temp_coolant_outlet_degC": "temp_coolant_outlet_degC",
        # }

    elif input_dict["model"] == "high_temp":
        excel_path = os.path.join(repo_root, "03_stack", "02_doe_data", "01_p10_doe_basic_files", 
                                 "03_TV501006_2_HT", "1_Averaged test point data", 
                                 "H2FLY HT DOE - Averaged test points - 20240912_CC_cleaned.xlsx")
        df = pd.read_excel(excel_path)
        #remove fist 3 rows
        df = df.iloc[3:].reset_index(drop=True)
        
        # Define feature mapping between input features and dataset columns for high_temp model
        feature_mapping = {
            "current_A": "current",
            "cell_voltage_V": "Mean Cell Voltage",
            # Extended mapping based on training data structure
            "h2_concentration_perc": "concentration_anode_h2_set",  # Alternative column name
            "stoich_anode_": "anode_stoich",
            "stoich_cathode_": "cathode_stoich", 
            "pressure_anode_in_bara": "pressure_anode_inlet",
            "pressure_cathode_in_bara": "pressure_cathode_inlet",
            "dew_point_anode_degC": "temp_anode_dewpoint_gas",
            "dew_point_cathode_degC": "temp_cathode_dewpoint_gas",
            "temp_coolant_inlet_degC": "temp_coolant_inlet",
            "temp_coolant_outlet_degC": "temp_coolant_outlet",
        }
        
    else:
        raise ValueError("Unknown model type specified in input_dict['model']")

    # Extract features from input
    features = input_dict["features"]
    
    # Adjust only the pressure_anode_in_bara and pressure_cathode_in_bara from bara --> barg using "ambient_pressure_(Pa)"
    for key, pressure in features.items():
        if "_bara" in key:
            features[key] = pressure - input_dict["ambient_pressure_(Pa)"]

    # Reverse mapping for output readability
    inv_mapping = {v: k for k, v in feature_mapping.items()}

    # Validate feature keys
    for key in features:
        if key not in feature_mapping:
            raise KeyError(f"Unknown feature key: {key}")

    # Extract corresponding columns from Excel
    mapped_columns = [feature_mapping[key] for key in features]
    df_filtered = df[mapped_columns].dropna()

    if df_filtered.empty:
        print("No data in selected DOE file after filtering.")
        return False

    # Create input vector in the same column order as mapped_columns
    input_vector = np.array([features[key] for key in features]).reshape(1, -1)
    
    # Normalize dataset and input features
    scaler = StandardScaler()
    X_dataset = scaler.fit_transform(df_filtered.values)
    input_vector_scaled = scaler.transform(input_vector)

    # Perform k-nearest neighbor search
    k = min(num_neighbors, len(X_dataset))  # Avoid asking for more neighbors than available
    knn = NearestNeighbors(n_neighbors=k)
    knn.fit(X_dataset)
    distances, indices = knn.kneighbors(input_vector_scaled)

    # Fetch nearest neighbors (already in original scale)
    nearest_df = df_filtered.iloc[indices[0]].copy()
    # Calculate deltas in original scale (NN - Input)
    deltas = nearest_df.values - input_vector

    print_nearest_neighbors_results(input_vector, nearest_df, deltas, mapped_columns, inv_mapping)
    
    return True  # Indicate successful processing

    
    
    
#Testing
input_dict = {
    "model": "high_temp",  # or "high_amp"
    "features": {
        "current_A": 550.9,#
        "cell_voltage_V": 0.566,#
        "h2_concentration_perc": 80,#
        "stoich_anode_": 1.3,#
        "stoich_cathode_": 1.6,#
        "pressure_anode_in_bara": 1.2,#
        "pressure_cathode_in_bara": 0.95,#
        "dew_point_anode_degC": 39.429,#
        "dew_point_cathode_degC": 31.25,#
        "temp_coolant_inlet_degC": 50.231,#
        "temp_coolant_outlet_degC": 63.752#
    },
    "ambient_pressure_(Pa)": 0}#0.644029

nearest_neighbors_search(input_dict, 1)