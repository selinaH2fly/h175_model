# Import necessary libraries
import os
import pandas as pd
import numpy as np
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

# Default color configuration - easily customizable
DEFAULT_COLOR_CONFIG = [
    (2, Fore.WHITE + Style.BRIGHT, "≤2%"),    # Very precise
    (5, Fore.CYAN + Style.BRIGHT, "≤5%"),        # Good
    (10, Fore.BLUE + Style.BRIGHT, "≤10%"),                      # Acceptable
    (15, Fore.YELLOW + Style.BRIGHT, "≤15%"),    # Moderate
    (20, Fore.MAGENTA + Style.BRIGHT, "≤20%"),   # High
    (float('inf'), Fore.RED + Style.BRIGHT, ">20%")  # Very high
]

# Global normalization parameters - consistent across all datasets
GLOBAL_NORMALIZATION_PARAMS = {
    # Current (A)
    'current_A': {'min': 0, 'max': 1000},
    
    # Voltage (V) 
    'cell_voltage_V': {'min': 0.4, 'max': 0.9},
    
    # Concentrations (%)
    'h2_concentration_perc': {'min': 50, 'max': 100},
    
    # Stoichiometry (dimensionless)
    'stoich_anode_': {'min': 1.0, 'max': 5.0},
    'stoich_cathode_': {'min': 1.0, 'max': 5.0},
    
    # Pressures (bara)
    'pressure_anode_in_bara': {'min': 1.0, 'max': 10.0},
    'pressure_cathode_in_bara': {'min': 1.0, 'max': 10.0},
    
    # Temperatures (°C)
    'dew_point_anode_degC': {'min': 0, 'max': 80},
    'dew_point_cathode_degC': {'min': 0, 'max': 80},
    'temp_coolant_inlet_degC': {'min': 40, 'max': 90},
    'temp_coolant_outlet_degC': {'min': 40, 'max': 95},
}

def apply_global_normalization(data, feature_names, normalization_params):
    """Apply global min-max normalization using predefined parameters."""
    normalized_data = np.copy(data)
    
    for i, feature_name in enumerate(feature_names):
        if feature_name in normalization_params:
            min_val = normalization_params[feature_name]['min']
            max_val = normalization_params[feature_name]['max']
            normalized_data[:, i] = (data[:, i] - min_val) / (max_val - min_val)
    
    return normalized_data

def get_color_for_percentage_deviation(deviation_percent, color_config=None):
    """Get color based on percentage deviation with configurable thresholds."""
    if not COLORAMA_AVAILABLE:
        return ""
    
    if color_config is None:
        color_config = DEFAULT_COLOR_CONFIG
    
    for threshold, color_code, _ in color_config:
        if deviation_percent <= threshold:
            return color_code
    
    return ""

def save_neighbors_to_csv(input_vector, nearest_df, mapped_columns, idx, saving=True, filename="nearest_neighbors.csv"):
    """Save nearest neighbors DataFrame to a CSV file with input and neighbors as rows.
    Creates new file if it doesn't exist, appends if it does exist."""

    if not saving:
        return

    # Get the current directory
    current_dir = os.getcwd()
    csv_path = os.path.join(current_dir, filename)

    # Create input row with same structure as nearest_df
    input_row = pd.DataFrame([input_vector.flatten()], columns=mapped_columns)
    input_row.index = ['INPUT']

    # Add row labels to nearest_df for clarity
    nearest_df_labeled = nearest_df.copy()
    nearest_df_labeled.index = [f'NN{i+1}' for i in range(len(nearest_df))]

    # Concatenate input row with nearest neighbors
    result_df = pd.concat([input_row, nearest_df_labeled], ignore_index=False)

    # Add proper index name for the row labels column
    result_df.index.name = 'Row_Type'

    # Add idx column and move it to the first position
    if idx is not None:
        result_df['idx'] = idx
        cols = result_df.columns.tolist()
        cols = ['idx'] + [col for col in cols if col != 'idx']
        result_df = result_df[cols]

    # Check if file exists to determine if we need to write header
    file_exists = os.path.exists(csv_path)

    if not file_exists:
        # Create new file with header
        result_df.to_csv(csv_path, index=True, mode='w')
    else:
        # Append to existing file without header
        result_df.to_csv(csv_path, index=True, mode='a', header=False)

def print_nearest_neighbors_results(input_vector, nearest_df, deltas, mapped_columns, inv_mapping, color_config=None, silent=True):
    """Print the nearest neighbors search results in a comprehensive table with color-coded deltas."""
    if silent:
        return
    
    headers = [inv_mapping.get(col, col) for col in mapped_columns]
    input_values = [round(val, 3) for val in input_vector.flatten()]
    num_neighbors = len(nearest_df)
    
    print("\n" + "="*120)
    print("NEAREST NEIGHBORS SEARCH RESULTS")
    print("="*120)
    
    # Prepare neighbor data
    neighbor_data = []
    for idx, (i, row) in enumerate(nearest_df.iterrows()):
        nn_values = [round(val, 3) for val in row.values]
        neighbor_data.append(nn_values)
    
    # Create table headers: Feature | Input | NN1 | ΔNN1 | NN2 | ΔNN2 | ...
    table_headers = ["Feature", "Input"]
    for i in range(num_neighbors):
        table_headers.extend([f"NN{i+1}", f"ΔNN{i+1}"])
    
    # Create data rows with colored delta values
    table_data = []
    for feature_idx, header in enumerate(headers):
        row = [header, f"{input_values[feature_idx]:.3f}"]
        
        for neighbor_idx in range(num_neighbors):
            nn_value = neighbor_data[neighbor_idx][feature_idx]
            delta_value = deltas[neighbor_idx][feature_idx]
            input_value = input_values[feature_idx]
            
            # Calculate percentage deviation for coloring
            if input_value != 0:
                deviation_percent = abs(delta_value / input_value) * 100
            else:
                deviation_percent = abs(delta_value) * 100
            
            # Get color and add values to row
            color = get_color_for_percentage_deviation(deviation_percent, color_config)
            reset = Style.RESET_ALL if COLORAMA_AVAILABLE else ""
            
            row.extend([f"{nn_value:.3f}", f"{color}{delta_value:+.3f}{reset}"])
        
        table_data.append(row)
    
    print(tabulate(table_data, headers=table_headers, tablefmt="grid", floatfmt=".3f"))
    
    # Print compact color legend
    if COLORAMA_AVAILABLE:
        config_to_use = color_config if color_config is not None else DEFAULT_COLOR_CONFIG
        legend_parts = [f"{Style.BRIGHT}ΔNN Color Legend:{Style.RESET_ALL}"]
        for threshold, color_code, label in config_to_use:
            legend_parts.append(f"{color_code}{label}{Style.RESET_ALL}")
        
        legend = " | ".join(legend_parts)
        print(f"\n{legend}")
    
    print("="*120)

def nearest_neighbors_search(input_dict, num_neighbors=1, saving=True, silent=True):
    """Perform k-nearest neighbors search with global normalization.
    
    Args:
        input_dict: Dict with 'model' (str: 'high_amp' or 'high_temp') and 'features' (dict)
        num_neighbors: Number of nearest neighbors to find (default: 1)
        show_normalization_info: Display normalization status (default: False)
    """
    
    # Get repository root path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
    
    # check input_dict field convergence pass if False go on if true
    if not input_dict.get("converged", True):
        print("\nInput not converged, skipping nearest neighbors search.")
        return False
    
    # Load Excel file based on model
    if input_dict["model"] == "high_amp":
        excel_path = os.path.join(repo_root, "03_stack", "02_doe_data", "01_p10_doe_basic_files", 
                                 "02_TV500106_750A", "FC-P10-275C-H0C-SN0014 - H2Fly DOE averaged_cleaned.xlsx")
        df = pd.read_excel(excel_path)
        
        # Feature mapping for high_amp model matches feature names directly
        feature_mapping = {key: key for key in input_dict["features"].keys()}

    elif input_dict["model"] == "high_temp":
        excel_path = os.path.join(repo_root, "03_stack", "02_doe_data", "01_p10_doe_basic_files", 
                                 "03_TV501006_2_HT", "1_Averaged test point data", 
                                 "H2FLY HT DOE - Averaged test points - 20240912_CC_cleaned.xlsx")
        df = pd.read_excel(excel_path)
        df = df.iloc[3:].reset_index(drop=True)  # Remove first 3 rows
       
        # Adjust pressure columns to bara (add 1 atm)
        df["pressure_anode_inlet"] += 1
        df["pressure_cathode_inlet"] += 1

        # Feature mapping for high_temp model
        feature_mapping = {
            "current_A": "current",
            "h2_concentration_perc": "concentration_anode_h2_set",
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
        raise ValueError("Unknown model type. Use 'high_amp' or 'high_temp'")

    # Extract features and validate
    features = input_dict["features"]
    idx = input_dict.get("idx")
    
    # Create reverse mapping for output readability
    inv_mapping = {v: k for k, v in feature_mapping.items()}

    # Validate and extract data
    for key in features:
        if key not in feature_mapping:
            raise KeyError(f"Unknown feature key: {key}")

    mapped_columns = [feature_mapping[key] for key in features]
    df_filtered = df[mapped_columns].dropna() 

    if df_filtered.empty:
        print("No data available after filtering.")
        return False

    # Prepare and normalize data
    input_vector = np.array([features[key] for key in features]).reshape(1, -1)
    feature_names = list(features.keys())
    
    X_dataset = apply_global_normalization(df_filtered.values, feature_names, GLOBAL_NORMALIZATION_PARAMS)
    input_vector_scaled = apply_global_normalization(input_vector, feature_names, GLOBAL_NORMALIZATION_PARAMS)

    # Perform k-nearest neighbor search
    k = min(num_neighbors, len(X_dataset))
    knn = NearestNeighbors(n_neighbors=k)
    knn.fit(X_dataset)
    distances, indices = knn.kneighbors(input_vector_scaled)

    # Get results and calculate deltas
    nearest_df = df_filtered.iloc[indices[0]].copy()
    deltas = nearest_df.values - input_vector
    
    print_nearest_neighbors_results(input_vector, nearest_df, deltas, mapped_columns, inv_mapping, silent=silent)

    save_neighbors_to_csv(input_vector, nearest_df, mapped_columns, idx, saving=saving, filename="nearest_neighbors.csv")
    
    return True

def formate_batch_run_data(df1, stack_model="high_temp"):
    """
    Transforms a pandas DataFrame containing batch run data into a list of dictionaries with a specific nested structure.
    Each dictionary in the returned list represents a single row from the DataFrame, containing:
        - 'model': The model identifier.
        - 'converged': The convergence status.
        - 'features': A nested dictionary with selected feature values:
            - 'current_A'
            - 'h2_concentration_perc'
            - 'stoich_anode_'
            - 'stoich_cathode_'
            - 'pressure_anode_in_bara'
            - 'pressure_cathode_in_bara'
            - 'dew_point_anode_degC'
            - 'dew_point_cathode_degC'
            - 'temp_coolant_inlet_degC'
            - 'temp_coolant_outlet_degC'
    Args:
        df1 (pandas.DataFrame): DataFrame containing batch run data with required columns.
    Returns:
        List[dict]: List of dictionaries, each representing a batch run with nested features.
    """
    input_dicts = []
    
    for _, row in df1.iterrows():
        input_dict = {
            "model": stack_model,
            "idx": row["idx"],
            "converged": row["converged_(bool)"],
            "features": {
                "current_A": round(row["current_(A)"], 2),
                "h2_concentration_perc": row["h2_concentration_(perc)"],
                "stoich_anode_": row["stoich_anode_(-)"],
                "stoich_cathode_": row["stoich_cathode_(-)"],
                "pressure_anode_in_bara": row["pressure_anode_in_(bara)"],
                "pressure_cathode_in_bara": row["pressure_cathode_in_(bara)"],
                "dew_point_anode_degC": row["dew_point_anode_(degC)"],
                "dew_point_cathode_degC": row["dew_point_cathode_(degC)"],
                "temp_coolant_inlet_degC": row["temp_coolant_inlet_(degC)"],
                "temp_coolant_outlet_degC": row["temp_coolant_outlet_(degC)"]
            }
        }
        input_dicts.append(input_dict)
    
    return input_dicts

# Testing example
# input_dict = {
#     "model": "high_temp",  # or "high_amp"
#     "idx": 1,
#     "converged": True, 
#     "features": {
#         "current_A": 479.7470,
#         "h2_concentration_perc": 85,
#         "stoich_anode_": 1.5000,
#         "stoich_cathode_": 1.6000,
#         "pressure_anode_in_bara": 2.9139,
#         "pressure_cathode_in_bara": 2.6643,
#         "dew_point_anode_degC": 52.0347,
#         "dew_point_cathode_degC": 60.1898,
#         "temp_coolant_inlet_degC": 75.1948,
#         "temp_coolant_outlet_degC": 90.0000
#     }
# }

# nearest_neighbors_search(input_dict, 3, saving=True, silent=False)

# ===================================
# CUSTOMIZATION EXAMPLES
# ===================================
# Customize color thresholds and normalization parameters as needed:
#
# Custom color config:
# custom_colors = [
#     (2, Fore.GREEN + Style.BRIGHT, "≤2%"),
#     (10, Fore.YELLOW + Style.BRIGHT, "≤10%"),
#     (float('inf'), Fore.RED + Style.BRIGHT, ">10%")
# ]
# nearest_neighbors_search(input_dict, color_config=custom_colors)