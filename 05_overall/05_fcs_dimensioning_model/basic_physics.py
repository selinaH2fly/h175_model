''' This script contains the basic physics functions used in the optimization problem. '''

from parameters import Physical_Parameters
import CoolProp.HumidAirProp as HAP
import CoolProp.CoolProp as CP
import inspect # for unit conversion
from CoolProp.CoolProp import PropsSI
from scipy.constants import physical_constants

    # Load the physical parameters
params_physics = Physical_Parameters()

def icao_atmosphere(flight_level_100ft):
    """
    Calculate the temperature and pressure at a given altitude using the ICAO atmosphere model.
    """

    # Load the physical parameters
    params_physics = Physical_Parameters()

    # Calculate the altitude in meters
    altitude_m = flight_level_100ft * 100 * 0.3048

    # Calculate the temperature and pressure at the given altitude
    temperature_K = params_physics.sea_level_ambient_temperature_K - params_physics.temperature_lapse_rate_K_m * altitude_m
    pressure_Pa = params_physics.sea_level_ambient_pressure_bar*1e5 * \
        (1 - params_physics.temperature_lapse_rate_K_m * altitude_m / params_physics.sea_level_ambient_temperature_K) ** \
            ((physical_constants['standard acceleration of gravity'][0]) / ((physical_constants['molar gas constant'][0]/CP.PropsSI('M', 'Air')) * params_physics.temperature_lapse_rate_K_m))  #calculation of specific gas constant by R/molar_mass(air)

    return temperature_K, pressure_Pa
    
def compute_air_mass_flow(stoichiometry, current_A, cellcount):
    """
    Compute the air mass flow rate in kg/s.
    """

    # Load the physical parameters
    params_physics = Physical_Parameters()

    # Calculate the air flow rates
    air_flow_mol_s = current_A * cellcount * stoichiometry / (4 * physical_constants['Faraday constant'][0] * params_physics.oxygen_mol_fraction)
    air_flow_kg_s = air_flow_mol_s * CP.PropsSI('M','Air')
    return air_flow_kg_s


def compute_h2_mass_flow(stoichiometry, current_A, cellcount):
    """
    Calculate required hydrogen mass flow based on stack current
    Args:
        current_A: Stack current [A]
        cellcount: Number of cells in stack
    Returns:
        H2 mass flow rate [kg/s]
    """

    # Calculate the air flow rates
    H2_flow_mol_s = current_A * cellcount * stoichiometry / (2 * physical_constants['Faraday constant'][0] * params_physics.hydrogen_mol_fraction )
    H2_flow_kg_s = H2_flow_mol_s *  CP.PropsSI('M','Hydrogen')

    return H2_flow_kg_s

def compute_h2_mass_flow_from_volumetric_flow(current_A,stoichiometry, cellcount, hydrogen_concentration):
    """
    Calculate hydrogen mass flow rate with explicit unit conversion steps
    
    Args:
        current_A: Stack current [A]
        stoichiometry: Stoichiometry ratio for hydrogen
        V_dot_H2_const: Hydrogen volumetric flow constant [m³/s]
        n_cell: Number of cells in stack
        hydrogen_concentration: Hydrogen concentration [%]
        rho_H2_std: Standard density of hydrogen [kg/m³]
        
    Returns:
        H2 mass flow rate [kg/s]
    """
    
    # Convert concentration from percentage to fraction
    hydrogen_concentration_fraction = hydrogen_concentration/ 100
    
   
    
    # Final calculation with unit conversions
    H2_flow_kg_s = (current_A * stoichiometry * params_physics.hydrogen_volumetric_flow_rate * cellcount) / (hydrogen_concentration_fraction * 1000) * 60 *params_physics.hydrogen_standard_density * 10 / 3600


    
    return H2_flow_kg_s


def compute_reacted_o2_mass_flow_kg_s(current_A, cellcount):
    """
    Calculate the reacted O2 mass flow rate in a fuel cell stack.

    Parameters:
    current_A, cellcount=275: Current per cell in amperes (A).
    cellcount: Number of cells in the stack.

    Returns:
    float: Reacted O2 mass flow rate in kg/s.
    """
   #TODO grab constants from coolprop

    M_O2 = 0.032  # Molar mass of O2 in kg/mol
    F = 96485  # Faraday's constant in C/mol
    mass_fraction = 0.23

    # Calculate reacted O2 mass flow rate
    o2_mass_flow_rate_kg_s  = (current_A * cellcount * M_O2) / (4 * F)

    return o2_mass_flow_rate_kg_s

def calculate_stack_water_mass_flow(current_A, cellcount):
    """
    Compute the mass flow rate of liquid water from a fuel cell stack in kg/s.

    Parameters:
        current_A (float): Electric current in Amperes (A).
        cellcount (int): Number of fuel cells in the stack.

    Returns:
        float: Mass flow rate of  water in kg/s.
    """

    # Load Faraday's constant (C/mol)
    F = physical_constants["Faraday constant"][0]  # 96485.33212 C/mol
    # Molar mass of water in kg/mol
    M_H2O = PropsSI("M", "Water")
    # Calculate the molar flow rate of water (mol/s)
    water_flow_mol_s = (current_A * cellcount) / (2 * F)
    stack_water_flow_kg_s = (current_A * cellcount * M_H2O) / (2 * F)
    #
    # # Convert to kg/s
    # stack_water_flow_kg_s = water_flow_mol_s * M_H2O

    return stack_water_flow_kg_s

def calculate_relative_humidity(T_K, P_Pa, m_vapor_kg_s, m_total_kg_s):
    """
    Calculate relative humidity (RH_out) given temperature, pressure, vapor mass flow, and total mass flow.

    Args:
    - T_K (float): Temperature in Kelvin.
    - P_Pa (float): Total pressure in Pascal.
    - m_vapor_kg_s (float): Mass flow of water vapor in kg/s.
    - m_total_kg_s (float): Total mass flow (dry air + vapor) in kg/s.

    Returns:
    - RH_out (float): Relative humidity as a percentage.
    """
    # Convert temperature to Celsius
    T_C = T_K - 273.15

    # Calculate humidity ratio (Y)
    m_dry_air_kg_s = m_total_kg_s - m_vapor_kg_s
    if m_dry_air_kg_s <= 0:
        raise ValueError("Dry air mass flow must be greater than zero.")
    Y = m_vapor_kg_s / m_dry_air_kg_s

    # Calculate vapor pressure (P_vapor)
    P_vapor_Pa = (Y * P_Pa) / (0.622 + Y)

    # Calculate saturation pressure (P_sat) using Antoine's equation
    A, B, C = 8.07131, 1730.63, 233.426
    P_sat_mmHg = 10 ** (A - (B / (C + T_C)))
    P_sat_Pa = P_sat_mmHg * 133.322

    # Calculate relative humidity (RH_out)
    RH = (P_vapor_Pa / P_sat_Pa) * 100 if P_sat_Pa > 0 else 0
    return RH

def calculate_saturation_pressure_antoine(temp_K):
    """
    Calculates the saturation vapor pressure of water using the Antoine equation.

    Parameters:
        temp_K (float): Temperature in Kelvin.

    Returns:
        float: Saturation vapor pressure in Pascals.
    """
    A, B, C = 8.07131, 1730.63, 233.426
    temp_C = temp_K - 273.15  # Convert to Celsius
    P_sat_Pa = 10 ** (A - (B / (C + temp_C))) * 133.322  # Convert mmHg to Pa
    return P_sat_Pa


def calculate_partial_vapor_pressure(RH, temp_K):
    """
    Calculates the partial vapor pressure of water vapor.

    Parameters:
        RH (float): Relative humidity in percentage (0-100).
        temp_K (float): Temperature in Kelvin.

    Returns:
        float: Partial vapor pressure in Pascals.
    """
    P_sat_Pa = calculate_saturation_pressure_antoine(temp_K)
    P_vapor_Pa = RH  * P_sat_Pa
    return P_vapor_Pa

def boiling_temperature(pressure_pa):
    """
    Returns the boiling temperature of water at a given pressure.

    Parameters:
    pressure_pa (float): Pressure in Pascals (Pa)

    Returns:
    float: Boiling temperature in Kelvin (K)
    """
    return PropsSI('T', 'P', pressure_pa, 'Q', 0, 'Water')

def calculate_specific_heat(self, t, p, rh) -> float:
    return HAP.HAPropsSI('C', 'T', t, 'P', p, 'R', rh)

# Density from temperature and pressure
def density_from_t_p(fluid_name, temperature_k, pressure_pa):
    """
    Calculate density from temperature and pressure
    
    Parameters:
    fluid_name: Name of fluid (e.g., 'Hydrogen', 'Nitrogen', 'Air')
    temperature_k: Temperature [K]
    pressure_pa: Pressure [Pa]
    
    Returns:
    Density [kg/m³]
    """
    return CP.PropsSI('D', 'T', temperature_k, 'P', pressure_pa, fluid_name)

def density_humid_air(temperature_k, pressure_pa, relative_humidity, fluid='Air'):
    """
    Calculate density of humid air
    
    Parameters:
    temperature_k: Temperature [K]
    pressure_pa: Pressure [Pa]
    relative_humidity: Relative humidity [0-1]
    
    Returns:
    Density [kg/m³]
    """
    return CP.PropsSI('D', 'T', temperature_k, 'P', pressure_pa, 'R', relative_humidity, fluid)


def density_gas_mixture(composition_dict, temperature_k, pressure_pa):
    """
    Calculate density of gas mixture
    
    Parameters:
    composition_dict: Dictionary of components and mole fractions
                     e.g., {'Hydrogen': 0.8, 'Nitrogen': 0.2}
    temperature_k: Temperature [K]
    pressure_pa: Pressure [Pa]
    
    Returns:
    Density [kg/m³]
    """
    # Create mixture string
    mixture_components = []
    for fluid, fraction in composition_dict.items():
        mixture_components.append(f"{fluid}[{fraction}]")
    
    mixture_string = '&'.join(mixture_components)
    
    return CP.PropsSI('D', 'T', temperature_k, 'P', pressure_pa, mixture_string)



def calculate_density_(self, t, p, rh):
    density = HAP.HAPropsSI('D', 'T', t, 'P', p, 'R', rh)
    return density


def calculate_dewpoint(self, t, p, rh):
    dew_point_temp = HAP.HAPropsSI('DewPoint', 'T', t, 'P', p, 'R', rh)
    return dew_point_temp

def calculate_humidity_ratio(P_total_Pa, RH, temp_K):
    """
    Calculates the humidity ratio.

    Parameters:
        P_total_Pa (float): Total air pressure in Pascals.
        RH (float): Relative humidity in percentage (0-100).
        temp_K (float): Temperature in Kelvin.

    Returns:
        float: Humidity ratio (kg water vapor / kg dry air).
    """
    P_vapor_Pa = calculate_partial_vapor_pressure(RH, temp_K)
    Y = (0.622 * P_vapor_Pa) / (P_total_Pa - P_vapor_Pa)
    return Y

# %% Unit conversion function:

# Dictionary to store allowed conversion functions
CONVERSION_FACTORS = {
    'temperature': {
        ('degC', 'K'): lambda c: c + 273.15,    # Celsius to Kelvin
        ('K', 'degC'): lambda k: k - 273.15,    # Kelvin to Celsius
    },
    'pressure': {
        ('Pa', 'bara'): lambda p: p / 1e5,      # Pascals to bar
        ('Pa', 'bar'):  lambda p: p / 1e5,      # Pascals to bar
        ('bara', 'Pa'): lambda b: b * 1e5,      # Bar to Pascals
        ('bar', 'Pa'):  lambda b: b * 1e5,      # Bar to Pascals
        
        
    }
}

def get_variable_type(variable_name):
    """
    Determines the variable type (temperature or pressure) and extracts the unit from the variable name.
    
    Parameters:
    - variable_name: The variable name containing the unit suffix (e.g., "*_degC", "*_Pa").
    
    Returns:
    - A tuple of (variable_type, unit), where variable_type is either 'temperature' or 'pressure',
      and unit is the detected unit (e.g., 'degC', 'K', 'Pa', 'bar').
    """
    
    if "_" not in variable_name:
        raise ValueError(f"Invalid variable name format: {variable_name}")
    
    # Extract the unit after the last underscore
    unit = variable_name.split('_')[-1]

    # Determine the variable type based on the unit
    if unit in ["degC", "K"]:
        return 'temperature', unit
    elif unit in ["Pa", "bara", "bar"]:
        return 'pressure', unit
    else:
        raise ValueError(f"Unrecognized unit in variable: {variable_name}")

def convert(value, target_unit):
    """
    Converts a given value from its detected unit (from the variable name) to the target unit.
    
    Parameters:
    - value: The numerical value to convert.
    - target_unit: The target unit as a string (e.g., "degC", "K", "Pa", "bara").
    
    Returns:
    - Converted value in the target unit.
    """
    
    if not isinstance(value, (int, float)):
        raise ValueError("Value must be a numerical type, not a string.")
    
    # Extract the varaible name from the function call
    caller_locals = inspect.currentframe().f_back.f_locals
    variable_name = next(name for name, var in caller_locals.items() if var is value)

    # Get the variable type and the current unit
    variable_type, unit = get_variable_type(variable_name)
    
    # Check if there is a direct conversion between the unit and target unit
    conversion_key = (unit, target_unit)
    
    # Fetch the conversion function from the dictionary
    conversion_function = CONVERSION_FACTORS[variable_type].get(conversion_key)
    
    if conversion_function is None:
        raise ValueError(f"Unsupported conversion from {unit} to {target_unit}")
    
    # Perform the conversion using the fetched function
    return conversion_function(value)
#
# # # Define the flight level
# flight_level = 80
# #
# # # Call the function to get temperature and pressure
# temperature_FL120, pressure_FL120 = icao_atmosphere(flight_level)
# #
# # # Print the results
# print(f"At FL{flight_level}:")
# print(f"Temperature: {temperature_FL120-273.15:.2f} K")
# print(f"Pressure: {pressure_FL120:.2f} Pa")

density_h2 = density_from_t_p('Hydrogen', 300, 101325)  # H2 at 300K, 1 atm
# density_n2 = density_from_t_p('Nitrogen', 2300, 101325)  # N2 at 20°C, 2 bar
# density_humid = density_humid_air(298.15, 101325, 0.6)  # Air at 25°C, 1 atm, 60% RH
# composition = {'Hydrogen': 0.95, 'Nitrogen': 0.05}
# density_mixture = density_gas_mixture(composition, 350, 150000)

print(f"H2 density at STP: {density_h2 :.6f} kg/m³")
# print(f"H2-N2 mixture density: {density_mixture:.6f} kg/m³")