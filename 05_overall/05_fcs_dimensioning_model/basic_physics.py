''' This script contains the basic physics functions used in the optimization problem. '''


from parameters import Physical_Parameters
import CoolProp.CoolProp as CP
import CoolProp.HumidAirProp as HAP
from CoolProp.HumidAirProp import HAPropsSI
from scipy.constants import physical_constants
import numpy as np
import psychro.lib as lib



molar_mass = CP.PropsSI('M', 'Air')

#default density
density=1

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
        ('bara', 'barg'):  lambda b: b - 1.01325,      # bar(a) to bar(g)
        ('mbar', 'bar'):  lambda m: m / 1e3,      # mbar to bar
        ('bar', 'mbar'):  lambda b: b * 1e3,      # bar to mbar
        ('Pa', 'mbar'):  lambda p: p / 100,      # Pa to mbar
        ('mbar', 'Pa'):  lambda m: m * 100,      # mbar to Pa
    },
    'flow': {
        ('kg_s', 'm3_min'): lambda kg: (kg / density) * 60,
        ('kg_s', 'l_min'):  lambda kg: kg / density * 1000 * 60, 
        ('m3_min', 'kg_s'): lambda m3: (m3 * density) / 60 ,
        ('l_min', 'kg_s'):  lambda l: l * density / (1000 *60),
    },
    'velocity': {
        ('kn', 'm_s'): lambda kn: kn * 0.514444,  # Knots to m/s
        ('m_s', 'kn'): lambda m: m / 0.514444,   # m/s to Knots
    },
}




def getDensity(temperature, pressure, fluid, humidity): 
    density = lib.humidDensity(lib.Temperature(temperature,'K'), relHumidity = humidity,pressure=lib.Pressure(pressure,'pa'))
    if not density: raise ValueError("Density is 0 or None.")
    return density if not density else density[0]


def icao_atmosphere(flight_level_100ft):
    """
    Calculate the temperature and pressure at a given altitude using the ICAO atmosphere model.
    """

    # Load the physical parameters
    params_physics = Physical_Parameters()

    # Calculate the altitude in meters
    altitude_m = flight_level_100ft * 100 * 0.3048

    # Calculate the temperature, pressure, and density at the given altitude
    temperature_K = params_physics.sea_level_ambient_temperature_K - params_physics.temperature_lapse_rate_K_m * altitude_m
    pressure_Pa = params_physics.sea_level_ambient_pressure_bar*1e5 * \
        (1 - params_physics.temperature_lapse_rate_K_m * altitude_m / params_physics.sea_level_ambient_temperature_K) ** \
            ((physical_constants['standard acceleration of gravity'][0]) / ((physical_constants['molar gas constant'][0]/molar_mass) * params_physics.temperature_lapse_rate_K_m))  #calculation of specific gas constant by R/molar_mass(air)
    density_kg_m3 = CP.PropsSI("D", "T", temperature_K, "P", pressure_Pa, "Air")


    return temperature_K, pressure_Pa, density_kg_m3
    
def compute_air_mass_flow(stoichiometry, current_A, cell_count=275):
    """
    Compute the air mass flow rate in kg/s.
    """

    # Load the physical parameters
    params_physics = Physical_Parameters()

    # Calculate the air flow rates
    air_flow_mol_s = current_A * cell_count * stoichiometry / (4 * physical_constants['Faraday constant'][0] * params_physics.oxygen_mol_fraction)
    air_flow_kg_s = air_flow_mol_s * molar_mass

    return air_flow_kg_s

def convert2NLPM(volume_flow_lpm, temperature_K, pressure_bara):
    """
    Convert a given volume flow rate from L/min to Nl/min.
    volume_flow_lpm = volume flow rate in L/min
    temperature_K = temperature in K
    pressure_bara = pressure in bar
    """
    
    # Load the physical parameters
    params_physics = Physical_Parameters()
    temperature_reference_K = params_physics.norm_temperature_K
    pressure_reference_bara = params_physics.sea_level_ambient_pressure_bar	
    volume_flow_nlpm = volume_flow_lpm * (pressure_bara / pressure_reference_bara) * (temperature_reference_K / temperature_K)
    
    return volume_flow_nlpm

def convert_NLPM_2_g_s(flow_NLPM, gas, temperature_K, pressure_bara):
    """
    Convert Normal Liters Per Minute (NLPM) to grams per second (g/s)
    
    Args:
        flow_NLPM (float): Flow rate in NLPM
        gas (str): Gas type ("Hydrogen" or "Nitrogen")
        temperature_K (float): Temperature in Kelvin
        pressure_bara (float): Pressure in bar absolute
        
    Returns:
        float: Mass flow rate in g/s
    """
    # Get gas density at operating conditions (kg/m³)
    density = CP.PropsSI("D", "T", temperature_K, "P", pressure_bara * 1e5, gas)  # Convert bar to Pascal

    # Convert NLPM to m³/s
    flow_m3_s = (flow_NLPM * 1e-3) / 60
    
    # Convert m³/s to g/s
    mass_flow_g_s = flow_m3_s * density * 1000  # Convert kg/s to g/s
    
    return mass_flow_g_s

def get_variable_type(input_unit):
    """
    Determines the variable type (temperature, pressure or flow) and extracts the unit from the variable name.
    
    Parameters:
    - variable_name: The variable name containing the unit suffix (e.g., "*_degC", "*_Pa").
    
    Returns:
    - A tuple of (variable_type, unit), where variable_type is either 'temperature' or 'pressure',
      and unit is the detected unit (e.g., 'degC', 'K', 'Pa', 'bar').
    """
    # Get conversion pairs per variable type
    temperature_units = list(set([unit for pair in list(CONVERSION_FACTORS['temperature'].keys()) for unit in pair]))
    pressure_units = list(set([unit for pair in list(CONVERSION_FACTORS['pressure'].keys()) for unit in pair]))
    flow_units = list(set([unit for pair in list(CONVERSION_FACTORS['flow'].keys()) for unit in pair]))
    velocity_units = list(set([unit for pair in list(CONVERSION_FACTORS['velocity'].keys()) for unit in pair]))

    # Check Input unit
    if all(input_unit not in units for units in [temperature_units, pressure_units, flow_units, velocity_units]):
        raise ValueError(f"Invalid unit: {input_unit}")

    # Determine the variable type based on the unit
    if input_unit in temperature_units:
        return 'temperature'
    elif input_unit in pressure_units:
        return 'pressure'
    elif input_unit in flow_units:
        return 'flow'
    elif input_unit in velocity_units:
        return 'velocity'
    else:
        raise ValueError(f"Unrecognized unit in variable: {input_unit}")

def checkHumidity(relative_humidity):
    return relative_humidity * 100 if 0 <= relative_humidity <= 1 else relative_humidity

def convert(value, input_unit , target_unit, fluid="Air", temperature=20, pressure=1, relative_humidity=0.3):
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
    
    # multiply humidity by 100 if it is between 0 and 1
    relative_humidity= checkHumidity(relative_humidity)

    # Get the variable type
    variable_type = get_variable_type(input_unit)

    # calc density for flows
    if variable_type == 'flow': 
        global density  
        density = getDensity(temperature, pressure, fluid, relative_humidity)
        
    # Check if there is a direct conversion between the unit and target unit
    conversion_key = (input_unit, target_unit)
    
    # Fetch the conversion function from the dictionary
    conversion_function = CONVERSION_FACTORS[variable_type].get(conversion_key)
    
    if conversion_function is None:
        raise ValueError(f"Unsupported conversion from {input_unit} to {target_unit}")
    
    # Perform the conversion using the fetched function
    return conversion_function(value)

def convert_DPT_to_RH(dew_point_degC, temperature_degC):
    """
    Convert dew point temperature to relative humidity using the Magnus formula.
    Valid for temperatures between 0 and 200°C.

    Parameters:
    - dew_point_degC: Dew point temperature in degrees Celsius.
    - temperature_degC: Ambient temperature in degrees Celsius.

    Returns:
    - Relative humidity as a percentage (0-100).
    """
    # Magnus formula constants for water vapor over liquid water
    a = 17.62
    b = 243.12  # °C

    # Calculate saturation vapor pressures
    def saturation_vapor_pressure(temp_c):
        return 6.112 * np.exp((a * temp_c) / (b + temp_c))

    p_ws = saturation_vapor_pressure(temperature_degC)
    p_w = saturation_vapor_pressure(dew_point_degC)

    rh = (p_w / p_ws) * 100
    return rh

def get_rh_from_dewpoint_degC_coolprop(air_temp_degC, dewpoint_temp_degC , pressure_bara):
    """
    Calculate relative humidity from air temperature and dew point temperature using CoolProp.

    Parameters:
    air_temp_K (float): Air temperature in Kelvin
    dewpoint_temp_K (float): Dew point temperature in Kelvin
    pressure_pa (float):  pressure in Pascal

    Returns:
    float: Relative humidity as a fraction (0-1)
    """
    # convert temperatures to K pressure into Pa
    air_temp_K = convert(air_temp_degC, "degC", "K")
    dewpoint_temp_K = convert(dewpoint_temp_degC, "degC", "K")
    pressure_pa = convert(pressure_bara, "bara", "Pa")

    if air_temp_K < dewpoint_temp_K:raise ValueError(f"Air temperature ({air_temp_degC}) cannot be less than dew point temperature ({air_temp_degC})")
    
    # Calculate relative humidity using CoolProp's humid air properties
    rh = HAPropsSI('R', 'T', air_temp_K, 'D', dewpoint_temp_K, 'P', pressure_pa)

    return rh




#Basic example:
# Pressure conversion: Pascals to bar
#Inlet_Pressure_Pa = 101325  # Inlet pressure in Pascals
#outlet_Pressure_bar = convert(Inlet_Pressure_Pa, "bar")

# Pressure conversion: bar to Pascals
#Inlet_Pressure_bar = 1.01325  # Inlet pressure in bar
#outlet_Pressure_Pa = convert(Inlet_Pressure_bar, "Pa")

# Temperature conversion: K to degC
# temperature_K = 293.15
# temperature_degC = convert(temperature_K, input_unit="K", target_unit="degC")
# print(f"Temperature in °C: {temperature_degC}")