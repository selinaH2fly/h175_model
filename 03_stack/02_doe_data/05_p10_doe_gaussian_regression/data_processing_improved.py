import os
from pathlib import Path
import pandas as pd
import torch
import sys
import numpy as np

# Import CoolProp for thermodynamic calculations
from CoolProp.CoolProp import PropsSI

# Add path to the transform_ANN_to_GPR module
# Robust path handling for both local and Docker environments
try:
    # Try local development path (from 05_p10_doe_gaussian_regression to 03_stack)
    transform_path = os.path.join(Path(__file__).parents[2], '04_EKPO_Stack_SimModel', '02_transform_ANN_to_GPR')
    if not os.path.exists(transform_path):
        raise FileNotFoundError("Local path not found")
except (IndexError, FileNotFoundError):
    # Fallback for Docker container (absolute path)
    transform_path = '/workspace/04_EKPO_Stack_SimModel/02_transform_ANN_to_GPR'

sys.path.append(transform_path)
from DOE_data_from_ANN import generate_transformed_sklearn_df


# =====================================================================================
# GLOBAL CONFIGURATION
# =====================================================================================

# Set to True for detailed debug output, False for minimal output
DEBUG_MODE = False

def debug_print(message):
    """Print message only if DEBUG_MODE is True"""
    if DEBUG_MODE:
        print(message)

def info_print(message):
    """Print important information regardless of debug mode"""
    print(message)

# =====================================================================================
# FEATURE REGISTRY - Common standardized features across datasets
# =====================================================================================

# Common standardized features that should be consistent across all datasets
# Derived from analysis of all COLUMN_MAPPINGS - serves as the canonical vocabulary
COMMON_FEATURES = [
    # Core electrical measurements
    'current_A',
    'cell_voltage_V', 
    'power_W',
    #'current_set_A',
    
    # Stoichiometry and concentrations
    'stoich_anode_',
    'stoich_cathode_',
    'hydrogen_concentration_anode_perc',
    
    # Pressures - Anode
    'pressure_anode_inlet_barg',
    'pressure_anode_outlet_barg',
    'pressure_anode_inlet_bara',
    'pressure_anode_outlet_bara',
    'pressure_drop_anode_bar',
    'pressure_drop_anode_mbar',
    
    # Pressures - Cathode  
    'pressure_cathode_inlet_barg',
    'pressure_cathode_outlet_barg',
    'pressure_cathode_inlet_bara',
    'pressure_cathode_outlet_bara',
    'pressure_drop_cathode_bar',
    'pressure_drop_cathode_mbar',
    
    'pressure_drop_anode_cathode_bar',

    # Pressures - Coolant
    'pressure_coolant_inlet_barg',
    'pressure_coolant_outlet_barg',
    
    # Temperatures - Anode
    'temperature_anode_inlet_degC',
    'temperature_anode_outlet_degC',
    'temperature_anode_inlet_outlet_diff_degC',
    'temperature_dewpoint_anode_gas_degC',

    
    # Temperatures - Cathode
    'temperature_cathode_inlet_degC', 
    'temperature_cathode_outlet_degC',
    'temperature_cathode_inlet_outlet_diff_degC',
    'temperature_dewpoint_cathode_gas_degC',
    'temperature_dewpoint_cathode_outlet_degC',

    
    # Temperatures - Coolant
    'temperature_coolant_inlet_degC',
    'temperature_coolant_outlet_degC',
    'temperature_coolant_inlet_outlet_diff_degC',
    
    # Flow rates - Anode
    'flow_anode_stack_total_nlpm',
    'flow_anode_h2_mfc_total_slpm',
    'flow_anode_n2_mfc_total_slpm',
    
    # Flow rates - Cathode
    'flow_cathode_stack_total_nlpm',
    'flow_cathode_air_mfc_total_slpm',
    'flow_cathode_n2_mfc_total_slpm',
    
    # Flow rates - Coolant
    'flow_coolant_lpm',
    
    # Humidity measurements
    'RH_anode_inlet_perc',
    'RH_anode_outlet_perc',
    'RH_cathode_inlet_perc',
    'RH_cathode_outlet_perc',
    
    # Drainage system status
    #'level_anode_exhaust_drainer_high_',
    #'level_anode_exhaust_drainer_mid_low_',
    #'level_cathode_exhaust_drainer_high_',
    #'level_cathode_exhaust_drainer_mid_low_',
    
    # Test execution status
    'point_successfully_run_',
    
    # Calculated features (added automatically)
    'temperature_coolant_delta_degC',
    'RH_cathode_inlet_perc',
]

# =====================================================================================
# DATASET CONFIGURATION - Standardized Column Mappings  
# =====================================================================================

# Standardized column name mappings for each dataset
# Format: 'standardized_name': 'original_column_name_in_dataset'
COLUMN_MAPPINGS = {
    '275_cells_750A': {
        # Current and electrical
        'current_A': 'current',
        'cell_voltage_V': 'metis_CVM_Cell_Voltage_Mean',
        
        # Concentrations and stoichiometry
        'hydrogen_concentration_anode_perc': 'Anode_H2_Concentration',
        'stoich_anode_': 'anode_stoich',
        'stoich_cathode_': 'cathode_stoich',
        
        # Pressures
        'pressure_anode_inlet_barg': 'pressure_anode_inlet',
        'pressure_cathode_inlet_barg': 'pressure_cathode_inlet',
        'pressure_cathode_outlet_barg': 'pressure_cathode_outlet',
        'pressure_anode_outlet_barg': 'pressure_anode_outlet',
        'pressure_coolant_inlet_barg': 'pressure_coolant_inlet',
        'pressure_coolant_outlet_barg': 'pressure_coolant_outlet',

        # Temperatures
        'temperature_anode_inlet_degC': 'temp_anode_inlet',
        'temperature_cathode_inlet_degC': 'temp_cathode_inlet',
        'temperature_dewpoint_anode_gas_degC': 'temp_anode_dewpoint_gas',
        'temperature_dewpoint_cathode_gas_degC': 'temp_cathode_dewpoint_gas',
        'temperature_dewpoint_cathode_outlet_degC': 'dewpoint_temperature_cathode_outlet',
        'temperature_coolant_inlet_degC': 'temp_coolant_inlet',
        'temperature_coolant_outlet_degC': 'temp_coolant_outlet',
        
        # Flow rates
        'flow_coolant_lpm': 'flow_coolant',
        'flow_cathode_stack_total_nlpm': 'total_cathode_stack_flow',
        'flow_anode_stack_total_nlpm': 'total_anode_stack_flow',
        
        # Other
        'RH_cathode_outlet_perc': 'RH_Cathode_Outlet',
        
        # Status
        'point_successfully_run_': 'Point successfully run',
    },
    
    '23_cells_HT': {
        # Current and electrical
        'current_A': 'current',
        'cell_voltage_V': 'cell_voltage_mean',
        
        # Concentrations and stoichiometry
        'hydrogen_concentration_anode_perc': 'concentration_anode_h2',
        'stoich_anode_': 'anode_stoich',
        'stoich_cathode_': 'cathode_stoich',
        
        # Pressures
        'pressure_anode_inlet_barg': 'pressure_anode_inlet',
        'pressure_cathode_inlet_barg': 'pressure_cathode_inlet',
        'pressure_cathode_outlet_barg': 'pressure_cathode_outlet',
        'pressure_anode_outlet_barg': 'pressure_anode_outlet',
        
        # Temperatures
        'temperature_anode_inlet_degC': 'temp_anode_inlet',
        'temperature_anode_outlet_degC': 'temp_anode_outlet',
        'temperature_cathode_inlet_degC': 'temp_cathode_inlet',
        'temperature_cathode_outlet_degC': 'temp_cathode_outlet',
        'temperature_coolant_inlet_degC': 'temp_coolant_inlet',
        'temperature_coolant_outlet_degC': 'temp_coolant_outlet',
        'temperature_dewpoint_anode_gas_degC': 'temp_anode_dewpoint_gas',
        'temperature_dewpoint_cathode_gas_degC': 'temp_cathode_dewpoint_gas',

        # Flow rates
        'flow_coolant_lpm': 'flow_coolant',
        'flow_anode_stack_total_nlpm': 'total_anode_stack_flow',
        'flow_cathode_stack_total_nlpm': 'total_cathode_stack_flow',

        # Status
        'point_successfully_run_': 'Point successfully run',
    },
    
    'EKPO_ANN': {
        # Current and electrical
        'current_A': 'current_A',
        'cell_voltage_V': 'cell_voltage_V',
        
        # Concentrations and stoichiometry
        'hydrogen_concentration_anode_perc': 'h2_concentration_perc',
        'stoich_cathode_': 'stoich_cathode_',
        
        # Pressures (already in bara for EKPO data)
        'pressure_cathode_inlet_bara': 'pressure_cathode_in_bara',
        
        # Temperatures
        'temperature_dewpoint_anode_gas_degC': 'dewpoint_anode_degC',
        'temperature_dewpoint_cathode_gas_degC': 'dewpoint_cathode_degC',
        'temperature_coolant_inlet_degC': 'temp_coolant_inlet_degC',
        'temperature_coolant_outlet_degC': 'temp_coolant_outlet_degC',
    },
    'data': {
        # Current and electrical
        'current_A': 'current',
        'cell_voltage_V': 'metis_CVM_Cell_Voltage_Mean',
        
        # Concentrations and stoichiometry
        'hydrogen_concentration_anode_perc': 'Anode_H2_Concentration',
        'stoich_anode_': 'anode_stoich',
        'stoich_cathode_': 'cathode_stoich',
        
        # Pressures
        'pressure_anode_inlet_barg': 'pressure_anode_inlet',
        'pressure_cathode_inlet_barg': 'pressure_cathode_inlet',
        'pressure_cathode_outlet_barg': 'pressure_cathode_outlet',
        'pressure_anode_outlet_barg': 'pressure_anode_outlet',
        'pressure_coolant_inlet_barg': 'pressure_coolant_inlet',
        'pressure_coolant_outlet_barg': 'pressure_coolant_outlet',

        # Temperatures
        'temperature_anode_inlet_degC': 'temp_anode_inlet',
        'temperature_cathode_inlet_degC': 'temp_cathode_inlet',
        'temperature_dewpoint_anode_gas_degC': 'temp_anode_dewpoint_gas',
        'temperature_dewpoint_cathode_gas_degC': 'temp_cathode_dewpoint_gas',
        'temperature_dewpoint_cathode_outlet_degC': 'dewpoint_temperature_cathode_outlet',
        'temperature_coolant_inlet_degC': 'temp_coolant_inlet',
        'temperature_coolant_outlet_degC': 'temp_coolant_outlet',
        
        # Flow rates
        'flow_coolant_lpm': 'flow_coolant',
        'flow_cathode_stack_total_nlpm': 'total_cathode_stack_flow',
        'flow_anode_stack_total_nlpm': 'total_anode_stack_flow',
        
        # Other
        'RH_cathode_outlet_perc': 'RH_Cathode_Outlet',
        
        # Status
        'point_successfully_run_': 'Point successfully run',
    },
    '455_cells_550A': {
        # Current and electrical
        'current_A': 'current',
        'cell_voltage_V': 'voltage',
        'power_W': 'power',
        
        # Stoichiometry
        'stoich_anode_': 'anode_stoich',
        'stoich_cathode_': 'cathode_stoich',
        
        # Flow rates - Anode
        'flow_anode_h2_mfc_total_slpm': 'flow_anode_h2_mfc_total',
        #'flow_anode_h2_mfc_total_set_slpm': 'flow_anode_h2_mfc_total_set',
        'flow_anode_n2_mfc_total_slpm': 'flow_anode_n2_mfc_total',
        #'flow_anode_n2_mfc_total_set_slpm': 'flow_anode_n2_mfc_total_set',
        'flow_anode_stack_total_nlpm': 'total_anode_stack_flow',
        #'flow_anode_stack_total_set_nlpm': 'total_anode_stack_flow_set',
        
        # Flow rates - Cathode
        'flow_cathode_air_mfc_total_slpm': 'flow_cathode_air_mfc_total',
        #'flow_cathode_air_mfc_total_set_slpm': 'flow_cathode_air_mfc_total_set',
        'flow_cathode_n2_mfc_total_slpm': 'flow_cathode_n2_mfc_total',
        #'flow_cathode_n2_mfc_total_set_slpm': 'flow_cathode_n2_mfc_total_set',
        'flow_cathode_stack_total_nlpm': 'total_cathode_stack_flow',
        #'flow_cathode_stack_total_set_nlpm': 'total_cathode_stack_flow_set',
        
        # Flow rates - Coolant
        'flow_coolant_lpm': 'flow_coolant',
        #'flow_coolant_set_lpm': 'flow_coolant_set',
        
        # Pressures - Anode
        'pressure_anode_inlet_barg': 'pressure_anode_inlet',
        'pressure_anode_outlet_barg': 'pressure_anode_outlet',
        #'pressure_anode_set_barg': 'pressure_anode_set',
        'pressure_drop_anode_bar': 'dp_Anode',
        
        # Pressures - Cathode
        'pressure_cathode_inlet_barg': 'pressure_cathode_inlet',
        'pressure_cathode_outlet_barg': 'pressure_cathode_outlet',
        #'pressure_cathode_set_barg': 'pressure_cathode_set',
        'pressure_drop_cathode_bar': 'dp_Cathode',
        'pressure_drop_anode_cathode_bar': 'dp_Anode_Cathode',
        
        # Pressures - Coolant
        'pressure_coolant_inlet_barg': 'pressure_coolant_inlet',
        'pressure_coolant_outlet_barg': 'pressure_coolant_outlet',
        #'pressure_coolant_set_barg': 'pressure_coolant_set',
        
        # Temperatures - Anode
        'temperature_anode_inlet_degC': 'temp_anode_inlet',
        'temperature_anode_outlet_degC': 'temp_anode_outlet',
        'temperature_anode_inlet_outlet_diff_degC': 'temp_anode_in_out_diff',
        #'temperature_anode_gas_inlet_set_degC': 'temp_anode_gas_inlet_set',
        'temperature_dewpoint_anode_gas_degC': 'temp_anode_dewpoint',
        #'temperature_dewpoint_anode_set_degC': 'temp_anode_dewpoint_set',
        'RH_anode_inlet_perc': 'anode_inlet_rel_hum',
        
        # Temperatures - Cathode
        'temperature_cathode_inlet_degC': 'temp_cathode_inlet',
        'temperature_cathode_outlet_degC': 'temp_cathode_outlet',
        'temperature_cathode_inlet_outlet_diff_degC': 'temp_cathode_in_out_diff',
        #'temperature_cathode_gas_inlet_set_degC': 'temp_cathode_gas_inlet_set',
        'temperature_dewpoint_cathode_gas_degC': 'temp_cathode_dewpoint',
        #'temperature_dewpoint_cathode_set_degC': 'temp_cathode_dewpoint_set',
        'RH_cathode_inlet_perc': 'cathode_inlet_rel_hum',
        
        # Temperatures - Coolant
        'temperature_coolant_inlet_degC': 'temp_coolant_inlet',
        'temperature_coolant_outlet_degC': 'temp_coolant_outlet',
        #'temperature_coolant_inlet_set_degC': 'temp_coolant_inlet_set',
        'temperature_coolant_inlet_outlet_diff_degC': 'temp_coolant_in_out_diff',
        
        # Concentrations and gas composition
        'hydrogen_concentration_anode_perc': 'C_Anode',
        
        # Drainage levels
        #'level_anode_exhaust_drainer_high_': 'level_anode_exhaust_drainer_high',
        #'level_anode_exhaust_drainer_mid_low_': 'level_anode_exhaust_drainer_mid_low',
        #'level_cathode_exhaust_drainer_high_': 'level_cathode_exhaust_drainer_high',
        #'level_cathode_exhaust_drainer_mid_low_': 'level_cathode_exhaust_drainer_mid_low',
    }
}

# =====================================================================================
# DATASET LOADING FUNCTIONS
# =====================================================================================

def load_275_cells_750A_doe_data():
    """
    Load the 275 cells 750A DoE data
    Returns: tuple (dataframe, units)
    """
    # Get path to data file - use absolute path from this script's location
    script_dir = Path(__file__).parent
    filename = "FC-P10-275C-H0C-SN0014 - H2Fly DOE averaged.xlsx"
    
    # Try Docker container path first, then local path
    container_path = Path('/workspace/02_doe_data/01_p10_doe_basic_files/02_TV500106_750A') / filename
    local_path = script_dir.parent / '01_p10_doe_basic_files' / '02_TV500106_750A' / filename
    
    if container_path.exists():
        path = container_path
    elif local_path.exists():
        path = local_path
    else:
        raise FileNotFoundError(f"File not found in container path: {container_path} or local path: {local_path}")

    debug_print(f"  Looking for file: {path}")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Load data file
    xls = pd.ExcelFile(str(path))

    # Get the name of the second sheet
    second_sheet_name = xls.sheet_names[1]

    # Load the second sheet into a DataFrame, skipping the first row
    df = pd.read_excel(str(path), sheet_name=second_sheet_name)

    # Extract the units row and set it as the DataFrame column names
    units = df.iloc[0]
    df.columns = df.iloc[1]
    df = df.drop([0, 1]).reset_index(drop=True)
    df = df.drop(0)
    df = df[df['Point successfully run'] == 1]
    df = df.loc[:, ~df.columns.duplicated()]

    return df, units


def load_23_cells_HT_doe_data():
    """
    Load the 275 cells high temperature DoE data
    Returns: tuple (dataframe, units)
    """
    # Get path to data file - use absolute path from this script's location
    script_dir = Path(__file__).parent
    filename = "H2FLY HT DOE - Averaged test points - 20240912_CC_cleaned.xlsx"
    
    # Try Docker container path first, then local path
    container_path = Path('/workspace/02_doe_data/01_p10_doe_basic_files/03_TV501006_2_HT/1_Averaged test point data') / filename
    local_path = script_dir.parent / '01_p10_doe_basic_files' / '03_TV501006_2_HT' / '1_Averaged test point data' / filename
    
    if container_path.exists():
        path = container_path
    elif local_path.exists():
        path = local_path
    else:
        raise FileNotFoundError(f"File not found in container path: {container_path} or local path: {local_path}")

    debug_print(f"  Looking for file: {path}")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Load data file
    xls = pd.ExcelFile(str(path))

    # Get the name of the first sheet
    first_sheet_name = xls.sheet_names[0]

    # Load the second sheet into a DataFrame, skipping the first row
    df = pd.read_excel(str(path), sheet_name=first_sheet_name)

    # Extract the units from the scnd row and set the identifiers in the thrd row as the DataFrame column names
    units = df.iloc[0]
    df.columns = df.iloc[1]
    df = df.drop([0, 1]).reset_index(drop=True)
    df = df.drop(0)

    # Clear failed runs and duplicates from the DataFrame
    df = df[df['Point successfully run'] == 1]
    df = df.loc[:, ~df.columns.duplicated()]

    # Drop columns missing values
    df = df.dropna(axis=1, how='all')

    return df, units


def load_455_cells_550A_DOE_data():
    """
    Load the 455 cells 550A DoE data
    Returns: dataframe (no units for this dataset)
    """
    # Get path to data file - use absolute path from this script's location
    script_dir = Path(__file__).parent
    filename = "DOE data_TV500873.xlsx"
    
    # Try Docker container path first, then local path
    container_path = Path('/workspace/02_doe_data/01_p10_doe_basic_files/01_TV500837_550A/vendor_provision/raw_data') / filename
    local_path = script_dir.parent / '01_p10_doe_basic_files' / '01_TV500837_550A' / 'vendor_provision' / 'raw_data' / filename
    
    if container_path.exists():
        path = container_path
    elif local_path.exists():
        path = local_path
    else:
        raise FileNotFoundError(f"File not found in container path: {container_path} or local path: {local_path}")
    
    debug_print(f"  Looking for file: {path}")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    # Load data file
    xls = pd.ExcelFile(str(path))
    
    # Get the name of the first sheet
    first_sheet_name = xls.sheet_names[0]
    
    # Load the second sheet into a DataFrame, skipping the first row
    df = pd.read_excel(str(path), sheet_name=first_sheet_name)
    
    return df


def load_EKPO_ANN_DOE_data():
    """
    Load the EKPO ANN generated data
    Returns: dataframe (synthetic data, no units)
    """
    df = generate_transformed_sklearn_df(n_samples=int(1e3))
    return df
def resolve_data_path(name_or_path: str, DATA_DIR) -> Path:
    """
    search for files in data dir
    """
    return DATA_DIR / Path(name_or_path).name

def load_external_file(file_arg: str):
    
    # Try Docker container path first, then local path
    file_arg = file_arg +".xlsx"
    container_path = Path('/workspace/data') / file_arg
    local_path = Path(__file__).resolve().parent / "data"/ file_arg

    if container_path.exists():
        path = container_path
    elif local_path.exists():
        path = local_path
    else:
        raise FileNotFoundError(f"File not found in container path: {container_path} or local path: {local_path}")
    
    

    try:
            # Load data file
        xls = pd.ExcelFile(str(path))

        # Get the name of the second sheet
        second_sheet_name = xls.sheet_names[1]

        # Load the second sheet into a DataFrame, skipping the first row
        df = pd.read_excel(str(path), sheet_name=second_sheet_name)

        # Extract the units row and set it as the DataFrame column names
        units = df.iloc[0]
        df.columns = df.iloc[1]
        df = df.drop([0, 1]).reset_index(drop=True)
        df = df.drop(0)
        df = df[df['Point successfully run'] == 1]
        df = df.loc[:, ~df.columns.duplicated()]

        return df, units
    except Exception as e:
        sys.exit(f"Fehler beim Lesen von {path}: {e}")
# =====================================================================================
# DATASET LOADER CLASS
# =====================================================================================

class DatasetLoader:
    """
    Handles loading and standardization of different datasets
    """
    
    def __init__(self, dataset_type, params_physics=None):
        """
        Initialize the dataset loader
        
        Args:
            dataset_type: str - '275_cells_750A', '23_cells_HT', '455_cells_550A', 'EKPO_ANN'
            params_physics: Physical parameters object (if needed for derived features)
        """
        self.dataset_type = dataset_type
        self.params_physics = params_physics
        self.column_mapping = COLUMN_MAPPINGS.get(dataset_type, {})
    
    def load_raw_data(self):
        """
        Load raw data based on dataset type
        Returns: tuple (dataframe, units) or just dataframe
        """
        debug_print(f"Loading raw data for dataset: {self.dataset_type}")
        
        try:
            if self.dataset_type == '275_cells_750A':
                return load_275_cells_750A_doe_data()
            elif self.dataset_type == '23_cells_HT':
                return load_23_cells_HT_doe_data()
            elif self.dataset_type == '455_cells_550A':
                df = load_455_cells_550A_DOE_data()
                return df, None  # No units for this dataset
            elif self.dataset_type == 'EKPO_ANN':
                df = load_EKPO_ANN_DOE_data()
                return df, None  # No units for synthetic data
            else:
                return load_external_file(self.dataset_type)
                #raise ValueError(f"Unknown dataset type: {self.dataset_type}")
        except Exception as e:
            info_print(f"Error loading dataset '{self.dataset_type}': {e}")
            raise
    
    def standardize_columns(self, df):
        """
        Map dataset-specific column names to standardized nomenclature
        Keep only the mapped columns, drop all others
        """
        ##TODO wenn data ist es gewähter data set der richtige columns hat
        if self.dataset_type=='_data': 
            return df
        if not self.column_mapping:
            raise ValueError(f"No column mapping defined for dataset '{self.dataset_type}'.")
        
        # Create reverse mapping (original -> standard)
        reverse_mapping = {v: k for k, v in self.column_mapping.items()}
        
        # Only keep columns that exist in both the dataframe AND the mapping
        existing_mappings = {old: new for old, new in reverse_mapping.items() if old in df.columns}
        
        if not existing_mappings:
            raise ValueError(f"No matching columns found for standardization in dataset '{self.dataset_type}'.")
        
        # Select only the original columns we want to map, rename them, and drop everything else
        mapped_columns = list(existing_mappings.keys())
        df_subset = df[mapped_columns].copy()  # Keep only mapped columns
        df_standardized = df_subset.rename(columns=existing_mappings)  # Rename to standard names
        
        debug_print(f"Kept {len(existing_mappings)} mapped columns, dropped {len(df.columns) - len(existing_mappings)} unmapped columns")
        
        return df_standardized
    
    def add_calculated_columns(self, df_standardized):
        # generate new data columns which are used often based on always available data columns, use as input standardized df 
        
        # Calculate coolant temperature delta
        if 'temperature_coolant_outlet_degC' in df_standardized.columns and 'temperature_coolant_inlet_degC' in df_standardized.columns:
            df_standardized["temperature_coolant_delta_degC"] = df_standardized["temperature_coolant_outlet_degC"] - df_standardized["temperature_coolant_inlet_degC"]
        
        # Calculate cathode inlet RH from dewpoint and inlet temperature using CoolProp
        if 'temperature_dewpoint_cathode_gas_degC' in df_standardized.columns and 'temperature_cathode_inlet_degC' in df_standardized.columns:
            from CoolProp.CoolProp import PropsSI
            
            # Calculate relative humidity for each row
            rh_values = []
            for idx, row in df_standardized.iterrows():
                try:
                    # Get temperatures in Kelvin
                    T_dewpoint = row['temperature_dewpoint_cathode_gas_degC'] + 273.15
                    T_inlet = row['temperature_cathode_inlet_degC'] + 273.15
                    P_atm = 101325  # 1 atm in Pa
                    
                    # Calculate saturation pressure at dewpoint and inlet temperature
                    P_sat_dewpoint = PropsSI('P', 'T', T_dewpoint, 'Q', 1, 'Water')
                    P_sat_inlet = PropsSI('P', 'T', T_inlet, 'Q', 1, 'Water')
                    
                    # RH = P_vapor / P_sat_inlet = P_sat_dewpoint / P_sat_inlet
                    RH = P_sat_dewpoint / P_sat_inlet * 100  # Convert to percentage
                    rh_values.append(RH)
                except:
                    rh_values.append(np.nan)
            
            df_standardized["RH_cathode_inlet_perc"] = rh_values
            
        return df_standardized

    def apply_data_filters(self, df_standardized, cutoff_current=0, max_stoich_anode=5.0, max_stoich_cathode=5.0):
        """
        Apply data quality filters using standardized column names
        
        Args:
            df: pandas DataFrame with standardized column names
            cutoff_current: float - minimum current threshold in A
            max_stoich_anode: float - maximum anode stoichiometry
            max_stoich_cathode: float - maximum cathode stoichiometry
            
        Returns:
            pandas DataFrame with filtered data
        """
        initial_rows = len(df_standardized)
        mask = pd.Series(True, index=df_standardized.index)  # Start with all True
        
        # Filter by current (remove low current data points)
        if 'current_A' in df_standardized.columns:
            current_mask = df_standardized['current_A'] >= cutoff_current
            mask &= current_mask
            filtered_out = (~current_mask).sum()
            debug_print(f"  Filtered out {filtered_out} rows with current < {cutoff_current} A")
        
        # Filter by cathode stoichiometry (remove unrealistic high values)
        if 'stoich_cathode_' in df_standardized.columns:
            cathode_stoich_mask = df_standardized['stoich_cathode_'] <= max_stoich_cathode
            mask &= cathode_stoich_mask
            filtered_out = (~cathode_stoich_mask).sum()
            debug_print(f"  Filtered out {filtered_out} rows with cathode stoich > {max_stoich_cathode}")
        
        # Filter by anode stoichiometry (remove unrealistic high values)
        if 'stoich_anode_' in df_standardized.columns:
            anode_stoich_mask = df_standardized['stoich_anode_'] <= max_stoich_anode
            mask &= anode_stoich_mask
            filtered_out = (~anode_stoich_mask).sum()
            debug_print(f"  Filtered out {filtered_out} rows with anode stoich > {max_stoich_anode}")
        
        # Filter by test point success (remove failed test points)
        if 'point_successfully_run_' in df_standardized.columns:
            success_mask = df_standardized['point_successfully_run_'] == 1
            mask &= success_mask
            filtered_out = (~success_mask).sum()
            debug_print(f"  Filtered out {filtered_out} rows where test point was not successfully run")
        
        # Apply the combined filter
        df_filtered = df_standardized[mask]
        final_rows = len(df_filtered)
        
        debug_print(f"Data filtering: {initial_rows} -> {final_rows} rows ({initial_rows - final_rows} removed)")
        
        return df_filtered 
        
    def load_and_standardize(self, cutoff_current=0, max_stoich_anode=5.0, max_stoich_cathode=5.0):
        """
        Complete loading, standardization, and filtering pipeline
        
        Args:
            cutoff_current: float - minimum current threshold in A
            max_stoich_anode: float - maximum anode stoichiometry
            max_stoich_cathode: float - maximum cathode stoichiometry
        
        Returns:
            tuple (processed_dataframe, units)
        """
        debug_print(f"Loading and standardizing dataset: {self.dataset_type}")
        debug_print("-" * 50)
        
        # Load raw data
        raw_data = self.load_raw_data()
        if isinstance(raw_data, tuple):
            df, units = raw_data
        else:
            df, units = raw_data, None
        
        debug_print(f"Raw dataset loaded with {len(df)} rows and {len(df.columns)} columns")
        
        # Standardize column names
        df_std = self.standardize_columns(df)
        
        # Add calculated columns to dataset
        df_std = self.add_calculated_columns(df_std)

        # Apply data quality filters
        df_filtered = self.apply_data_filters(df_std, cutoff_current, max_stoich_anode, max_stoich_cathode)

        info_print(f"Dataset '{self.dataset_type}' processed successfully: {len(df_filtered)} rows, {len(df_filtered.columns)} columns")
        debug_print("-" * 50)
        
        return df_filtered, units

# =====================================================================================
# CONVENIENCE FUNCTIONS
# =====================================================================================

def set_debug_mode(enabled=True):
    """
    Enable or disable debug mode for detailed output
    
    Args:
        enabled: bool - True for detailed debug output, False for minimal output
    """
    global DEBUG_MODE
    DEBUG_MODE = enabled
    info_print(f"Debug mode {'enabled' if enabled else 'disabled'}")

def load_dataset(dataset_type, params_physics=None, cutoff_current=0, max_stoich_anode=5.0, max_stoich_cathode=5.0):
    """
    Convenience function to load and standardize a dataset with clean column names
    
    Args:
        dataset_type: str - '275_cells_750A', '23_cells_HT', '455_cells_550A', 'EKPO_ANN'
        params_physics: Physical parameters object (if needed for derived features)
        cutoff_current: float - minimum current threshold in A (default: 0)
        max_stoich_anode: float - maximum anode stoichiometry (default: 5.0)
        max_stoich_cathode: float - maximum cathode stoichiometry (default: 5.0)
    
    Returns:
        tuple (processed_dataframe, units)
    """
    loader = DatasetLoader(dataset_type, params_physics)
    return loader.load_and_standardize(cutoff_current, max_stoich_anode, max_stoich_cathode)

def load_dataset_no_filters(dataset_type, params_physics=None):
    """
    Load dataset without applying any data quality filters
    
    Args:
        dataset_type: str - dataset identifier
        params_physics: Physical parameters object
    
    Returns:
        tuple (standardized_dataframe, units)
    """
    loader = DatasetLoader(dataset_type, params_physics)
    
    # Load and standardize without filtering
    raw_data = loader.load_raw_data()
    if isinstance(raw_data, tuple):
        df, units = raw_data
    else:
        df, units = raw_data, None
    
    df_std = loader.standardize_columns(df)
    info_print(f"Dataset '{dataset_type}' loaded (no filters): {len(df_std)} rows, {len(df_std.columns)} columns")
    
    return df_std, units

def get_available_features(dataset_type):
    """
    Get list of standardized feature names available for a dataset
    
    Args:
        dataset_type: str - dataset identifier
        
    Returns:
        list of standardized column names
    """
    if dataset_type not in COLUMN_MAPPINGS:
        debug_print(f"Unknown dataset type: {dataset_type}")
        return []
    
    return list(COLUMN_MAPPINGS[dataset_type].keys())

def show_column_mapping(dataset_type):
    """
    Display the column mapping for a specific dataset
    
    Args:
        dataset_type: str - dataset identifier
    """
    if dataset_type not in COLUMN_MAPPINGS:
        info_print(f"Unknown dataset type: {dataset_type}")
        return
    
    info_print(f"Column mapping for dataset '{dataset_type}':")
    info_print("-" * 50)
    mapping = COLUMN_MAPPINGS[dataset_type]
    for std_name, orig_name in mapping.items():
        info_print(f"  {std_name:<35} <- {orig_name}")
    info_print("-" * 50)


# =====================================================================================
# VALIDATION - Check dataset mappings at module import
# =====================================================================================

def _validate_all_mappings():
    """
    Quick validation that all dataset mappings use only standardized names from COMMON_FEATURES
    Called automatically when module is imported
    """
    common_features_set = set(COMMON_FEATURES)
    all_valid = True
    invalid_details = []
    
    for dataset_type, mapping in COLUMN_MAPPINGS.items():
        invalid_names = set(mapping.keys()) - common_features_set
        if invalid_names:
            invalid_details.append((dataset_type, sorted(invalid_names)))
            all_valid = False
    
    if not all_valid:
        print("=" * 80)
        print("MAPPING VALIDATION FAILED")
        print("=" * 80)
        print("The following datasets have invalid feature names that are NOT in COMMON_FEATURES:")
        print()
        
        for dataset_type, invalid_names in invalid_details:
            print(f"Dataset '{dataset_type}':")
            for name in invalid_names:
                print(f"  - '{name}'")
            print()
        
        print("SOLUTION: Add these feature names to COMMON_FEATURES list or remove them from dataset mappings.")
        print("Location: COMMON_FEATURES list at the top of this file")
        print("WARNING: Training will continue but may fail when using invalid features.")
        print("=" * 80)
    else:
        debug_print("All dataset mappings validated successfully")
    
    return all_valid

# Run validation when module is imported
_MAPPINGS_VALID = _validate_all_mappings()

def ensure_valid_mappings():
    """
    Ensure that all mappings are valid, exit with error if not.
    Call this at the beginning of training scripts for strict validation.
    """
    if not _MAPPINGS_VALID:
        raise RuntimeError("MAPPING VALIDATION FAILED - Cannot proceed with invalid feature mappings. Fix the issues above first.")

# =====================================================================================
# FEATURE SELECTION FUNCTIONS
# =====================================================================================

def select_features(df, features=None):
    """
    Select specific features from a standardized dataframe
    
    Args:
        df: pandas DataFrame with standardized column names
        features: list of str - specific feature names to select
        
    Returns:
        pandas DataFrame with only selected features
        
    Raises:
        ValueError: if no features specified, any features are missing, or none exist in dataframe
    """
    if features is None:
        raise ValueError("Must specify 'features' list")
    
    # Check if all requested features exist in the dataframe
    available_features = set(df.columns)
    missing_features = []
    existing_features = []
    
    for feature in features:
        if feature in available_features:
            existing_features.append(feature)
        else:
            missing_features.append(feature)
    
    # STRICT MODE: Fail immediately if ANY features are missing
    if missing_features:
        info_print(f"ERROR: {len(missing_features)} requested features NOT FOUND in dataset:")
        for feature in missing_features:
            info_print(f"> {feature}")
        
        info_print(f"\nAvailable features in dataset ({len(available_features)} total):")
        available_sorted = sorted(list(available_features))
        for i, feature in enumerate(available_sorted):
            info_print(f"  {i+1:2d}: {feature}")
        
        raise ValueError(f"Missing features: {missing_features}. Script cannot continue with incomplete feature set.")
    
    # Report successful selection
    # info_print(f"Successfully selected ALL {len(existing_features)} requested features:")
    # for feature in existing_features:
    #     info_print(f" {feature}")
    
    # Return dataframe with only selected features
    return df[existing_features]


def show_available_features(dataset_type):
    """
    Display all available standardized features for a dataset with quotes for easy copy-pasting
    
    Args:
        dataset_type: str - dataset identifier
    """
    features = get_available_features(dataset_type)
    
    # Show as a copy-pasteable list only
    info_print(f"For easy copy-pasting as a list ({len(features)} features):")
    info_print("-" * 40)
    feature_list_str = '[\n    "' + '",\n    "'.join(features) + '"\n]'
    info_print(feature_list_str)



# =====================================================================================
# TESTING FUNCTIONS
# =====================================================================================

# if __name__ == "__main__":
#     """
#     Test the dataset loading functionality
#     """
#     info_print("Testing dataset loading functionality...")
#     info_print("=" * 80)
    
#     # Enable debug mode for testing
#     set_debug_mode(True)
    
#     # Test all dataset types
#     dataset_types = ['275_cells_750A']#, '23_cells_HT', '455_cells_550A','EKPO_ANN'
    
#     for dataset_type in dataset_types:
#         try:
#             info_print(f"\n\nTesting dataset: {dataset_type}")
#             if DEBUG_MODE:
#                 show_column_mapping(dataset_type)

#             # Load and standardize the dataset
#             df, units = load_dataset(dataset_type)
            
#             debug_print(f"\nAvailable standardized features:")
#             available_features = [col for col in get_available_features(dataset_type) if col in df.columns]
#             if DEBUG_MODE:
#                 for i, feature in enumerate(available_features):
#                     debug_print(f"  {i:2d}: {feature}")
#             else:
#                 info_print(f"  {len(available_features)} features available")
                
#         except Exception as e:
#             info_print(f"Error loading dataset '{dataset_type}': {e}")
    
#     info_print("\n" + "=" * 80)
#     info_print("Dataset loading test completed!")
    
#     # Demonstrate feature selection functionality
#     info_print("\n\nTesting feature selection functionality:")
#     info_print("=" * 80)
#     set_debug_mode(False)  # Less verbose for feature selection demo
    
#     try:
#         # Load a dataset first
#         df, units = load_dataset('275_cells_750A', cutoff_current=20)
#         info_print(f"\nLoaded dataset with {len(df)} rows and {len(df.columns)} features")
        
#         # Show all available features organized by type
#         show_available_features('275_cells_750A')
        
#         # Example 1: Select specific features for efficiency modeling
#         efficiency_features = [
#             'current_A',
#             'stoich_cathode_',
#             'stoich_anode_', 
#             'temperature_coolant_inlet_degC',
#             'pressure_cathode_inlet_barg',
#             'pressure_anode_inlet_barg'
#         ]
        
#         info_print(f"\n" + "="*50)
#         info_print("EXAMPLE 1: Custom Feature Selection for Efficiency Modeling")
#         info_print(f"="*50)
        
#         features_df = select_features(df, features=efficiency_features)
#         info_print(f"Selected {len(features_df.columns)} features for efficiency modeling")
#         info_print(f"Dataset shape: {features_df.shape}")
#         info_print(f"Selected features: {list(features_df.columns)}")
        
#         # Example 2: Select features that don't all exist (show error handling)
#         info_print(f"\n" + "="*50) 
#         info_print("EXAMPLE 2: Missing Features Handling")
#         info_print(f"="*50)
        
#         mixed_features = [
#             'current_A',                    # exists
#             'temperature_stack_avg_degC',   # might not exist
#             'stoich_cathode_',              # exists
#             'fictional_feature_xyz'         # doesn't exist
#         ]
        
#         features_df2 = select_features(df, features=mixed_features)
#         info_print(f"Successfully selected {len(features_df2.columns)} out of {len(mixed_features)} requested features")
#         info_print(f"Final features: {list(features_df2.columns)}")
        
#     except Exception as e:
#         info_print(f"Error during feature selection example: {e}")
    
    # #Demonstrate filtering functionality
    # info_print("\n\nTesting data filtering functionality:")
    # info_print("-" * 50)
    # set_debug_mode(False)
    
    # try:
    #     # Test with different filtering parameters
    #     info_print("Testing with default filters (current >= 0, stoich <= 5.0):")
    #     df_default, units = load_dataset('275_cells_750A')
    #     info_print(f"  Default filters: {len(df_default)} rows")
        
    #     info_print("Testing with stricter current filter (current >= 50A):")
    #     df_filtered, units = load_dataset('275_cells_750A', cutoff_current=50)
    #     info_print(f"  Stricter current filter: {len(df_filtered)} rows")
        
    #     info_print("Testing without any filters:")
    #     df_no_filters, units = load_dataset_no_filters('275_cells_750A')
    #     info_print(f"  No filters: {len(df_no_filters)} rows")
        
    # except Exception as e:
    #     info_print(f"Failed: {e}")


