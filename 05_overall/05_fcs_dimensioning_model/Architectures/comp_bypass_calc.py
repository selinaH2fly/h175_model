
# Antoine constants for water (valid roughly from 1°C to 100°C)
A = 8.07131
B = 1730.63
C = 233.426

def saturation_pressure(T_K):
    """Calculate the saturation pressure of water in Pa using the Antoine equation."""
    T_C = T_K - 273.15  # Convert temperature to Celsius for the Antoine equation
    saturation_pressure_mmHg = 10 ** (A - (B / (T_C + C)))
    saturation_pressure_Pa = saturation_pressure_mmHg * 133.322  # Convert mmHg to Pa
    return saturation_pressure_Pa

# Define constants and parameters
gamma = 1.4  # Heat capacity ratio for air

# Input data for the points
points_data = {
    "Point": [1, 2, 3, 4, 5, 6],
    "massflow_g_s": [167, 184, 184, 167, 17, 17],  # Mass flow rates at each point in g/s
    "Temperature_C": [6.3, None, 75, 75, 75, None],  # Initial temperatures at each point in °C
    "Pressure_bara": [0.63, 0.63, 3.25, 3.25, 3.25, 0.63],  # Pressures in bara
}

# Known values
RH_1 = 0.30  # Relative humidity at Point 1 (30%)
temp_1_C = points_data["Temperature_C"][0]  # Temperature at Point 1 in °C
temp_5_C = points_data["Temperature_C"][4]  # Temperature at Point 5 in °C
pressure_5 = points_data["Pressure_bara"][4] * 1e5  # Pressure at Point 5 in Pa
pressure_6 = points_data["Pressure_bara"][5] * 1e5  # Pressure at Point 6 in Pa

# Convert temperatures from Celsius to Kelvin
temp_5_K = temp_5_C + 273.15
temp_1_K = temp_1_C + 273.15

# Calculate temperature at Point 6 using the adiabatic expansion formula
temp_6_K = temp_5_K * (pressure_6 / pressure_5) ** ((gamma - 1) / gamma)
temp_6_C = temp_6_K - 273.15  # Convert back to Celsius
print(f"Calculated Temperature at Point 6: {temp_6_C:.2f} °C")

# Calculate the mass flows in kg/s
massflow_1 = points_data["massflow_g_s"][0] / 1000  # Convert from g/s to kg/s
massflow_6 = points_data["massflow_g_s"][5] / 1000  # Convert from g/s to kg/s

# Calculate the mixed temperature at Point 2
temp_2_K = (massflow_1 * temp_1_K + massflow_6 * temp_6_K) / (massflow_1 + massflow_6)
temp_2_C = temp_2_K - 273.15  # Convert back to Celsius
print(f"Calculated Mixed Temperature at Point 2: {temp_2_C:.2f} °C")

##TODO make one script:
import CoolProp.CoolProp as CP

# Given data for each point
points_data = {
    "Point": [1, 2, 3, 4, 5, 6],
    "massflow_g_s": [167, 184, 184, 167, 17, 17],  # Mass flow rates at each point in g/s
    "Temperature_C": [6.3, 9.57, 230, 230, 230, 41.7],  # Initial temperatures at each point in °C
    "Pressure_bara": [0.63, 0.63, 3.25, 3.25, 3.25, 0.63],  # Pressures in bara
}
mass_flow_point_1 = points_data["massflow_g_s"][0]  # Total mass flow at point 1 in g/s
mass_flow_point_2 = points_data["massflow_g_s"][1]  # Total mass flow at point 2 in g/s
mass_flow_point_6 = points_data["massflow_g_s"][5]  # Total mass flow at point 6 in g/s

# Known RH at Point 1 (30%) gives vapor at point 1
RH_point_1 = 0.30
vapor_1 = RH_point_1 * mass_flow_point_1  # Simplified calculation for vapor at point 1

# Initial guess for vapor flow at Point 6
vapor_6 = 1.0  # Initial guess in g/s

# Tolerance and max iterations for convergence
tolerance = 1e-3
max_iterations = 100

# Iteration loop to find vapor flow at point 6
for iteration in range(max_iterations):
    # Calculate vapor flow at point 2 based on vapor at points 1 and 6
    vapor_2 = vapor_1 + vapor_6  # Vapor at point 2 = vapor at point 1 + vapor at point 6
    vapor_3 = vapor_2  # Vapor at point 3 is equal to vapor at point 2
    vapor_5 = vapor_6  # Vapor at point 5 is equal to vapor at point 6
    vapor_4 = vapor_3 - vapor_5  # Vapor at point 4 = vapor at point 3 - vapor at point 5

    # Check if vapor at point 4 and vapor at point 5 add up to vapor at point 3
    if abs(vapor_3 - (vapor_4 + vapor_5)) < tolerance:
        break  # Converged
    else:
        # Update guess for vapor_6 based on the calculated difference
        vapor_6 = vapor_3 - vapor_1

# Final result after convergence
print("Vapor mass flow at each point (in g/s):")
print(f"Vapor at Point 1: {vapor_1:.2f} g/s")
print(f"Vapor at Point 2: {vapor_2:.2f} g/s")
print(f"Vapor at Point 3: {vapor_3:.2f} g/s")
print(f"Vapor at Point 4: {vapor_4:.2f} g/s")
print(f"Vapor at Point 5: {vapor_5:.2f} g/s")
print(f"Vapor at Point 6: {vapor_6:.2f} g/s")

# Calculating RH at Point 2 as a mixture of Points 1 and 6 using CoolProp for accurate saturation pressure
temperature_2_C = points_data["Temperature_C"][1]  # Temperature at Point 2 in °C
pressure_2_Pa = points_data["Pressure_bara"][1] * 1e5  # Pressure at Point 2 in Pa

# Calculate partial pressures of water vapor at Points 1 and 6
temperature_1_K = points_data["Temperature_C"][0] + 273.15
temperature_6_K = points_data["Temperature_C"][5] + 273.15
saturation_pressure_1_Pa = CP.PropsSI("P", "T", temperature_1_K, "Q", 1, "Water")
saturation_pressure_6_Pa = CP.PropsSI("P", "T", temperature_6_K, "Q", 1, "Water")

partial_pressure_vapor_1 = RH_point_1 * saturation_pressure_1_Pa
partial_pressure_vapor_6 = (vapor_6 / mass_flow_point_6) * pressure_2_Pa

# Calculate the mixed partial pressure of water vapor at Point 2
total_mass_flow_2 = mass_flow_point_1 + mass_flow_point_6
mixed_partial_pressure_vapor_2 = (
    (partial_pressure_vapor_1 * mass_flow_point_1 + partial_pressure_vapor_6 * mass_flow_point_6) / total_mass_flow_2
)

# Calculate saturation pressure at temperature of Point 2 using CoolProp
temperature_2_K = temperature_2_C + 273.15  # Convert °C to K
saturation_pressure_2_Pa = CP.PropsSI("P", "T", temperature_2_K, "Q", 1, "Water")  # Saturation pressure of water

# Calculate RH at Point 2
RH_2 = (mixed_partial_pressure_vapor_2 / saturation_pressure_2_Pa) * 100  # RH in percentage
print(f"Relative Humidity at Point 2: {RH_2:.2f}%")

# Calculating RH at Point 6 independently
temperature_6_C = points_data["Temperature_C"][5]
saturation_pressure_6_Pa = CP.PropsSI("P", "T", temperature_6_K, "Q", 1, "Water")
RH_6 = (partial_pressure_vapor_6 / saturation_pressure_6_Pa) * 100  # RH at Point 6
print(f"Relative Humidity at Point 6: {RH_6:.2f}%")