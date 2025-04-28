"""
Simulates the behavior of a cathode air supply system for a fuel cell at a given flight level.
The function models the performance of components like compressors, intercoolers, humidifiers,
and turbines, calculating key outputs such as temperature, pressure, humidity, and power.
"""

# System Architecture

# Import custom classes and functions
import cathode_model_run
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from Components.compressor import Compressor
from Components.heat_exchanger import Intercooler
from Components.heat_exchanger_ntu import HeatExchanger_NTU
from Components.filter import FuelCellAirFilter
from Components.moist_exchanger import Humidifier
from Components.valve import Valve
from Components.water_separator import WaterSeparator
from Components.turbine import Turbine
from basic_physics import compute_air_mass_flow, compute_reacted_o2_mass_flow_kg_s, icao_atmosphere
import CoolProp.HumidAirProp as HAP  # Ensure this library is installed or replace with an alternative


##TODO shift to basic physic??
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




# Function to simulate the architecture
def simulate_cathode_architecture(flight_level, inputs, current_A, cellcount=455):
    """
    Simulates the cathode air supply system for a given stack current.

    Arguments:
    - flight_level (int): Altitude in flight levels. Used to compute ambient conditions.
    - inputs: Input class instance containing pressures and temperatures for the system.
    - current_A: The electrical current in amperes drawn by the fuel cell stack.
    - cellcount: Number of individual cells in the fuel cell stack.
    """
    # Instantiate parameters for each component in the model
    _params_physics = cathode_model_run.PhysicalParameters()
    _params_compressor = cathode_model_run.Compressor_Parameters()
    _params_intercooler = cathode_model_run.IntercoolerParameters()
    _params_air_filter = cathode_model_run.AirFilterParameters()
    _params_humidifier = cathode_model_run.HumidifierParameters()
    _params_valve = cathode_model_run.ValveParameters()
    _params_water_separator = cathode_model_run.WaterSeparatorParameters()
    _params_turbine = cathode_model_run.TurbineParameters()
    _mass_estimator = cathode_model_run.Mass_Parameters()


    # Retrieve stoich_cathode dynamically from the inputs instance
    stoich_cathode = next(
        (stoich["Stoich"] for idx, stoich in enumerate(inputs.stoich_actual) if
         inputs.stack_current_levels[idx] == current_A),
        None
    )

    if stoich_cathode is None:
        raise ValueError(f"Stoichiometry not defined for the given current: {current_A}")

    # Calculate dry air mass flow based on stoich_cathode and stack current
    dry_air_mass_flow_kg_s = compute_air_mass_flow(stoichiometry=stoich_cathode, current_A=current_A,
                                                   cellcount=cellcount)
    stack_dry_air_mass_flow_kg_s = dry_air_mass_flow_kg_s #+ dry_air_mass_flow_kg_s * 0.1

    # Calculate the oxygen mass flow rate consumed in the stack
    depleted_o2 = compute_reacted_o2_mass_flow_kg_s(current_A=current_A, cellcount=cellcount)
    # print(f"Depleted O2 Mass Flow: {depleted_o2:.6f} kg/s")
    # Get the index of the current level
    current_idx = inputs.stack_current_levels.index(current_A)

    # Retrieve the dynamic isentropic efficiency for the current level
    isentropic_efficiency = inputs.compressor_efficiency[current_idx][
                                "Compressor Efficiency (%)"] / 100  # Convert to decimal
    compressor_map = "Iris"
    # Consider the compressor map if provided
    compressor_map = getattr(_params_compressor, "compressor_map_" + compressor_map) if compressor_map else None
    factor_parallel_compressor = _params_compressor.factor_parallel_compressor

    # Initialize the compressor with dynamic efficiency
    compressor = Compressor(
        mass_estimator=_mass_estimator,
        isentropic_efficiency=_params_compressor.isentropic_efficiency,  # Use dynamic efficiency
        electric_efficiency=_params_compressor.electric_efficiency,
        air_mass_flow_kg_s=stack_dry_air_mass_flow_kg_s /factor_parallel_compressor,
        temperature_in_K=inputs.temperatures_K[current_idx]["TTC1"],  # Use temperature for the current
        pressure_in_Pa=inputs.pressures_Pa[current_idx]["PTC1"],  # Use pressure for the current
        pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC2"],  # Use pressure for the current
        compressor_map=compressor_map,
        reference_ambient_conditions=(_params_compressor.reference_pressure_Pa, _params_compressor.reference_temperature_K)
    )

    #Calculate mass flow of water vapor given temperature, pressure, RH_out, and total mass flow.
    compressor.RH_in = inputs.humidity_rh[current_idx]["RH1"]

    # Antoine equation constants for water (valid for 0°C to 100°C)
    A, B, C = 8.07131, 1730.63, 233.426

    # Calculate saturation vapor pressure in mmHg
    T_C = compressor.temperature_in_K - 273.15  # Convert to Celsius
    P_sat_mmHg = 10 ** (A - (B / (C + T_C)))

    # Convert saturation pressure to Pascals
    P_sat_Pa = P_sat_mmHg * 133.322

    # Calculate partial vapor pressure (P_vapor)
    P_vapor_Pa = (compressor.RH_in / 100) * P_sat_Pa

    # Calculate humidity ratio (Y)
    Y = (0.622 * P_vapor_Pa) / (compressor.pressure_in_Pa- P_vapor_Pa)

    # Calculate vapor mass flow (m_vapor)
    compressor.m_vapor_kg_s = (Y * compressor.air_mass_flow_kg_s) / (1 + Y)


    # Initialize iterative loop variables for convergence
    tolerance = 1e-3
    max_iterations = 50
    iteration = 0
    converged = False

    # Initial guess for intercooler outlet pressure
    intercooler_air_air_primary_p_out_Pa = inputs.pressures_Pa[current_idx]["PTC3"]
    intercooler_air_liquid_primary_p_out_Pa = inputs.pressures_Pa[current_idx]["PTC4"]
    air_filter_pressure_out_Pa = inputs.pressures_Pa[current_idx]["PTC4"]
    # Initialize humidifier before the loop
    humidifier = None
    Valve_total_flow_kg_s = None

    while not converged and iteration < max_iterations:
        iteration += 1

        # Calculate compressor outlet temperature based on current outlet pressure
        compressor.isentropic_efficiency, _ = compressor._interpolate_efficiency()  # Unpack only efficiency

        # Calculate compressor outlet temperature based on current outlet pressure
        compressor.temperature_out_K = compressor.calculate_T_out()

        compressor.RH_out = calculate_relative_humidity(compressor.temperature_out_K, compressor.pressure_out_Pa,
                                                        compressor.m_vapor_kg_s, dry_air_mass_flow_kg_s)

        # Instantiate the intercooler
        intercooler_air_air = Intercooler(
            efficiency=_params_intercooler.efficiency,
            effectiveness=_params_intercooler.effectiveness_air_air,
            primary_fluid="Air", coolant_fluid="Air",
            primary_p_in_Pa=compressor.pressure_out_Pa,  # Compressor outlet pressure
            primary_T_in_K=compressor.temperature_out_K,  # Compressor outlet temperature
            primary_mdot_in_kg_s=compressor.air_mass_flow_kg_s * factor_parallel_compressor,  # Mass flow from compressor
            coolant_T_in_K=inputs.temperatures_K[current_idx]["TTC10"]       )

        # Use the current estimate of pout to calculate mean pressure and temperature
        intercooler_air_air.primary_pressure_out_Pa = intercooler_air_air_primary_p_out_Pa

        intercooler_air_air.primary_temperature_out_K = intercooler_air_air.calculate_primary_T_out()

        intercooler_air_air.mean_p_Pa = (intercooler_air_air.primary_pressure_in_Pa + intercooler_air_air.primary_pressure_out_Pa) / 2
        intercooler_air_air.mean_T_K = (intercooler_air_air.primary_Temperature_in_K + intercooler_air_air.primary_Temperature_out_K) / 2

        intercooler_air_air.primary_pressure_drop = intercooler_air_air.get_interpolated_pressure_drop(
            intercooler_air_air.mean_T_K, intercooler_air_air.mean_p_Pa, side="hot")

        if intercooler_air_air.primary_pressure_drop < 0:
            intercooler_air_air.primary_pressure_drop = 0

        # Instantiate and update the air-liquid intercooler with the conditions from the air-air intercooler output

        intercooler_air_liquid = Intercooler(
            efficiency=_params_intercooler.efficiency,
            effectiveness=_params_intercooler.effectiveness_air_liquid,
            primary_fluid="Air",
            coolant_fluid="INCOMP::MEG-50%",
            primary_p_in_Pa=intercooler_air_air.primary_pressure_out_Pa,
            primary_T_in_K=intercooler_air_air.primary_temperature_out_K,
            primary_mdot_in_kg_s=intercooler_air_air.primary_mdot_in_kg_s,
            primary_T_out_K=inputs.temperatures_K[current_idx]["TTC4"],  # Temperature after air-liquid intercooler
        )

        # Use the current estimate of pout to calculate mean pressure and temperature
        intercooler_air_liquid.primary_pressure_out_Pa = intercooler_air_liquid_primary_p_out_Pa

        intercooler_air_liquid.mean_p_in_Pa = (
                                                      intercooler_air_liquid.primary_pressure_in_Pa + intercooler_air_liquid.primary_pressure_out_Pa
                                              ) / 2

        intercooler_air_liquid.mean_T_in_K = (
                                                     intercooler_air_liquid.primary_Temperature_in_K + intercooler_air_liquid.primary_Temperature_out_K
                                             ) / 2

        # Calculate intercooler pressure drop
        intercooler_air_liquid.pressure_drop = intercooler_air_liquid.get_interpolated_pressure_drop(
            intercooler_air_liquid.mean_T_in_K, intercooler_air_liquid.mean_p_in_Pa
        )
        if intercooler_air_liquid.pressure_drop < 0:
            intercooler_air_liquid.pressure_drop = 0

        intercooler_air_liquid.RH = calculate_relative_humidity(intercooler_air_liquid.primary_Temperature_out_K, intercooler_air_liquid.primary_pressure_out_Pa,
                                                                compressor.m_vapor_kg_s, dry_air_mass_flow_kg_s)
        # print(f"Intercooler Air-Liquid Primary(Warm) Relative Humidity: {intercooler_air_liquid.RH:.2f} %")

        #Set up the air filter with the latest calculated pressure out
        air_filter = FuelCellAirFilter(
            air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
            temperature_in_K=intercooler_air_liquid.primary_Temperature_out_K,
            pressure_in_Pa=intercooler_air_liquid_primary_p_out_Pa,  # Set inlet pressure here
            temperature_out_K=intercooler_air_liquid.primary_Temperature_out_K,
            relative_humidity=_params_humidifier.dry_air_rh_in,
            pressure_out_Pa=air_filter_pressure_out_Pa  # Initialize with current value
        )

        # Calculate and update the air filter pressure drop
        air_filter.pressure_drop = air_filter.get_pressure_drop()

        if air_filter.pressure_drop < 0:
            air_filter.pressure_drop = 0
        air_filter_pressure_out_Pa = air_filter.pressure_in_Pa - air_filter.pressure_drop

        # Instantiate the humidifier
        humidifier = Humidifier(
            dry_air_mass_flow_kg_s=dry_air_mass_flow_kg_s,  # Mass flow rate from intercooler
            stack_air_mass_flow_kg_s = dry_air_mass_flow_kg_s,
            o2_mass_flow_rate=depleted_o2,  # Oxygen mass flow rate
            dry_air_temperature_in_K=intercooler_air_liquid.primary_Temperature_out_K,  # Temperature after intercooler
            dry_air_rh_in=intercooler_air_liquid.RH/100,  # Relative humidity of dry air inlet
            dry_air_temperature_out_K=inputs.temperatures_K[current_idx]["TTC7"],  # Dry air outlet temperature
            dry_air_pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC7"],  # Dry air pressure after humidifier
            wet_air_temperature_in_K=inputs.temperatures_K[current_idx]["TTC9"],  # Wet air inlet temperature
            wet_air_pressure_in_Pa=inputs.pressures_Pa[current_idx]["PTC9"],  # Wet air inlet pressure
            wet_air_rh_in=inputs.humidity_rh[current_idx]["RH9"]/100,  # Relative humidity of wet air inlet
            wet_air_temperature_out_K=inputs.temperatures_K[current_idx]["TTC10"]  # Wet air outlet temperature
        )

        humidifier.target_RH = inputs.humidity_rh[current_idx]["RH8"] / 100

        # Instantiate the valve VC520
        valve_VC420 = Valve(
            total_air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
            pressure_input_pa=inputs.pressures_Pa[current_idx]["PTC7"],  # Humidifier wet air outlet pressure
            pressure_output_pa=inputs.pressures_Pa[current_idx]["PTC8"]
            # Valve outlet pressure for the current stack level
        )
        #
        # def simulate_flow_split(target_RH, tolerance=0.01, max_iterations=50):
        #     result = {
        #         'converged': False,
        #         'iterations': 0,
        #         'split_ratio': 0.5,
        #         'humidifier_flow_kg_s': 0.0,
        #         'bypass_flow_kg_s': 0.0,
        #         'valve_opening_percent': 0.0,
        #         'achieved_RH': 0.0,
        #         'efficiency_used': 0.0
        #     }
        #
        #     try:
        #         # Safely get total flow with validation
        #         total_flow = max(1e-10, dry_air_mass_flow_kg_s)  # Prevent any near-zero values
        #         print(f"total_flow (validated): {total_flow:.6f}")
        #
        #         # Calculate dry inlet properties
        #         dry_inlet = humidifier.calculate_dry_inlet_mass_flows()
        #         total_dry_inlet = dry_inlet['m_dot_air_dry_in'] + dry_inlet['m_dot_vap_dry_in']
        #         humidifier.dry_inlet_air_mass_fraction = dry_inlet['m_dot_air_dry_in'] / max(1e-10, total_dry_inlet)
        #         print(f"Mass fraction: {humidifier.dry_inlet_air_mass_fraction:.6f}")
        #
        #         # Initialize with numerical safeguards
        #         MIN_FLOW = 1e-6  # More conservative minimum
        #         split_ratio = 0.5
        #         low_split = max(0.01, MIN_FLOW / total_flow)  # Minimum 1% to humidifier
        #         high_split = min(0.99, 1 - (MIN_FLOW / total_flow))  # Maximum 99% to humidifier
        #
        #         for iteration in range(max_iterations):
        #             # Numerically stable split ratio
        #             split_ratio = np.clip(split_ratio, low_split, high_split)
        #
        #             # Calculate flows with numerical safeguards
        #             m_dot_humidifier = max(MIN_FLOW, split_ratio * total_flow)
        #             m_dot_bypass = max(MIN_FLOW, total_flow - m_dot_humidifier)
        #
        #             # Enforce conservation of mass
        #             total_check = m_dot_humidifier + m_dot_bypass
        #             if abs(total_check - total_flow) > 1e-6:
        #                 m_dot_bypass = total_flow - m_dot_humidifier
        #
        #             print(f"Iter {iteration}: Humid={m_dot_humidifier:.6f}, Bypass={m_dot_bypass:.6f}")
        #
        #             # Set flow with validation
        #             humidifier.dry_air_mass_flow_kg_s = m_dot_humidifier
        #             if humidifier.dry_air_mass_flow_kg_s <= 1e-10:
        #                 raise ValueError(f"Invalid humidifier flow: {humidifier.dry_air_mass_flow_kg_s}")
        #
        #             # Get efficiency with safeguard
        #             try:
        #                 eta = max(0.0, min(1.0, humidifier.get_efficiency() / 100.0))
        #             except Exception as e:
        #                 print(f"Efficiency calc warning: {str(e)}")
        #                 eta = 0.5  # Fallback value
        #
        #             # Calculate outlets with validation
        #             dry_out = humidifier.calculate_dry_outlet_mass_flows()
        #             if dry_out['m_dot_air_dry_out'] <= 0 or dry_out['m_dot_vap_dry_out'] < 0:
        #                 raise ValueError("Invalid dry outlet flows")
        #
        #             wet_out = humidifier.calculate_wet_outlet_mass_flows(eta)
        #
        #             # Bypass path with validation
        #             bypass_air = m_dot_bypass * humidifier.dry_inlet_air_mass_fraction
        #             bypass_vap = m_dot_bypass * (1 - humidifier.dry_inlet_air_mass_fraction)
        #             if bypass_air <= 0 or bypass_vap < 0:
        #                 raise ValueError("Invalid bypass flow split")
        #
        #             # Bypass path calculations
        #             bypass_out = {
        #                 'm_dot_air': m_dot_bypass * humidifier.dry_inlet_air_mass_fraction,
        #                 'm_dot_vap': m_dot_bypass * (1 - humidifier.dry_inlet_air_mass_fraction),
        #                 'temperature': humidifier.dry_air_temperature_in_K,
        #                 'pressure': inputs.pressures_Pa[current_idx]["PTC7"]
        #             }
        #
        #             # Mix streams and calculate RH
        #             mixed = humidifier.mix_streams(dry_out, wet_out, bypass_out, m_dot_humidifier, m_dot_bypass)
        #             current_RH = calculate_relative_humidity(
        #                 mixed['m_dot_vap'],
        #                 mixed['m_dot_air'],
        #                 mixed['pressure'],
        #                 mixed['temperature']
        #             )
        #
        #             # Update result dictionary
        #             result.update({
        #                 'iterations': iteration + 1,
        #                 'split_ratio': split_ratio,
        #                 'humidifier_flow_kg_s': m_dot_humidifier,
        #                 'bypass_flow_kg_s': m_dot_bypass,
        #                 'achieved_RH': current_RH,
        #                 'efficiency_used': eta * 100
        #             })
        #
        #             # Check convergence
        #             if abs(current_RH - target_RH) < tolerance:
        #                 result.update({
        #                     'converged': True,
        #                     'valve_opening_percent':valve_VC420.get_valve_opening_from_map
        #                 })
        #                 return result
        #
        #             # Update search bounds
        #             if current_RH > target_RH:  # RH too high, need more bypass
        #                 high_split = split_ratio
        #             else:  # RH too low, need less bypass
        #                 low_split = split_ratio
        #             split_ratio = (low_split + high_split) / 2
        #
        #
        #         # Max iterations reached
        #         result['valve_opening_percent'] = valve_VC420.get_valve_opening_from_map
        #         return result
        #
        #     except Exception as e:
        #         print(f"Error in simulation: {str(e)}")
        #         return result

        # Call the iterate_for_mixed_RH function to get the updated humidifier parameters and RH_out
        result = humidifier.simulate_flow_split(target_RH=humidifier.target_RH)
        # Extract the results
        humidifier_flow = result['humidifier_flow_kg_s']
        bypass_flow = result['bypass_flow_kg_s']
        valve_opening = result['valve_opening_percent']
        achieved_rh = result['achieved_RH']
        efficiency = result['efficiency_used']

        # Print or use the results
        print(f"Humidifier Flow: {humidifier_flow:.4f} kg/s")
        print(f"Bypass Flow: {bypass_flow:.4f} kg/s")
        print(f"Valve Opening: {valve_opening:.1f}%")
        print(f"Target RH: {inputs.humidity_rh[current_idx]['RH8'] / 100:.3f}")
        # Changed inner double quotes to single quotes

        print(f"Achieved RH: {achieved_rh:.3f}")
        print(f"Humidifier Efficiency: {efficiency:.1f}%")

        # Update wet and dry air pressures based on pressure drops
        # Ensure wet pressure drop is not negative
        humidifier.wet_pressure_drop = max(0, humidifier.interpolate_wet_pressure_drop())
        humidifier.wet_air_pressure_out_Pa = humidifier.wet_air_pressure_in_Pa - humidifier.wet_pressure_drop
        # humidifier.wet_air_pressure_out_Pa = inputs.pressures_Pa[current_idx]["PTC10"]

        # Ensure dry pressure drop is not negative
        humidifier.dry_pressure_drop = max(0, humidifier.interpolate_dry_pressure_drop())
        humidifier.dry_air_pressure_in_Pa = humidifier.dry_air_pressure_out_Pa + humidifier.dry_pressure_drop

        # Calculate new compressor outlet pressure based on humidifier’s dry air inlet pressure
        new_compressor_pressure_out_Pa = (
                humidifier.dry_air_pressure_out_Pa
                + humidifier.interpolate_dry_pressure_drop()
                + air_filter.pressure_drop
                + intercooler_air_liquid.pressure_drop
                + intercooler_air_air.primary_pressure_drop
        )

        # Update intercooler outlet pressure and air filter outlet pressure
        intercooler_air_liquid_primary_p_out_Pa = humidifier.dry_air_pressure_in_Pa + air_filter.pressure_drop
        intercooler_air_air_primary_p_out_Pa = intercooler_air_liquid_primary_p_out_Pa+intercooler_air_liquid.pressure_drop
        air_filter_pressure_out_Pa = humidifier.dry_air_pressure_in_Pa

        # Check if values have converged
        if abs(compressor.pressure_out_Pa - new_compressor_pressure_out_Pa) < tolerance:
            converged = True
        else:
            compressor.pressure_out_Pa = new_compressor_pressure_out_Pa  # Update for next iteration

    if not converged:
        print("Warning: Solution did not converge within the maximum number of iterations")

    # Proceed with calculations using final conditions
    compressor.power_W = factor_parallel_compressor * compressor.calculate_power()
    compressor.RH_out = calculate_relative_humidity(compressor.temperature_out_K, compressor.pressure_out_Pa, compressor.m_vapor_kg_s, dry_air_mass_flow_kg_s)
    compressor.cm = compressor.calculate_corrected_mass_flow()
    compressor.PR = compressor.pressure_out_Pa/compressor.pressure_in_Pa

    # Re-instantiate the intercooler, air filter and humidifier with final compressor outlet conditions after convergence
    # Instantiate and update the air-air intercooler with the compressor's outlet conditions
    intercooler_air_air = Intercooler(
        efficiency=_params_intercooler.efficiency,
        effectiveness=_params_intercooler.effectiveness_air_air,
        primary_fluid="Air", coolant_fluid="Air",
        primary_p_in_Pa=compressor.pressure_out_Pa,  # Compressor outlet pressure
        primary_T_in_K=compressor.temperature_out_K,  # Compressor outlet temperature
        primary_mdot_in_kg_s=compressor.air_mass_flow_kg_s * factor_parallel_compressor,  # Mass flow from compressor
        coolant_T_in_K=inputs.temperatures_K[current_idx]["TTC10"]  )

    intercooler_air_air.primary_pressure_out_Pa = intercooler_air_air_primary_p_out_Pa

    intercooler_air_air.primary_temperature_out_K = intercooler_air_air.calculate_primary_T_out()

    intercooler_air_air.primary_deltaT = intercooler_air_air.primary_Temperature_in_K - intercooler_air_air.primary_temperature_out_K

    # Use the final stored outlet pressure from the iteration
    intercooler_air_air.mean_p_Pa = (intercooler_air_air.primary_pressure_in_Pa + intercooler_air_air.primary_pressure_out_Pa) / 2
    intercooler_air_air.mean_T_K = (intercooler_air_air.primary_Temperature_in_K + intercooler_air_air.primary_Temperature_out_K) / 2

    intercooler_air_air.primary_pressure_drop = intercooler_air_air.get_interpolated_pressure_drop(
        intercooler_air_air.mean_T_K, intercooler_air_air.mean_p_Pa, side="hot")
    if intercooler_air_air.primary_pressure_drop < 0:
        intercooler_air_air.primary_pressure_drop = 0
    intercooler_air_air.primary_pressure_out_Pa = intercooler_air_air.primary_pressure_in_Pa - intercooler_air_air.primary_pressure_drop

    intercooler_air_air.primary_Qdot_W = intercooler_air_air.calculate_heat_flux_NTU()


    intercooler_air_air.mechanical_power = intercooler_air_air.calculate_mechanical_power(temperature_K=intercooler_air_air.primary_Temperature_in_K, pressure_Pa=intercooler_air_air.primary_pressure_in_Pa, side="hot")

    intercooler_air_air.RH = calculate_relative_humidity(intercooler_air_air.primary_Temperature_out_K,
                                                         intercooler_air_air.primary_pressure_out_Pa,
                                                         compressor.m_vapor_kg_s, dry_air_mass_flow_kg_s)

    intercooler_air_liquid = Intercooler(
        efficiency=_params_intercooler.efficiency,
        effectiveness=_params_intercooler.effectiveness_air_liquid,
        primary_fluid="Air", coolant_fluid="INCOMP::MEG-50%",
        primary_p_in_Pa=intercooler_air_air.primary_pressure_out_Pa,
        primary_T_in_K=intercooler_air_air.primary_temperature_out_K,
        primary_T_out_K=inputs.temperatures_K[current_idx]["TTC4"],
        primary_mdot_in_kg_s=intercooler_air_air.primary_mdot_in_kg_s,
        coolant_T_in_K=inputs.temperatures_K[current_idx]["TTC10"] ,
        coolant_mdot_in_kg_s=_params_intercooler.coolant_mdot_in_kg_s
    )

    # Use the final stored outlet pressure from the iteration
    intercooler_air_liquid.primary_pressure_out_Pa = intercooler_air_liquid_primary_p_out_Pa


    intercooler_air_liquid.mean_p_in_Pa = (intercooler_air_liquid.primary_pressure_in_Pa + intercooler_air_liquid.primary_pressure_out_Pa) / 2
    intercooler_air_liquid.mean_T_in_K = (intercooler_air_liquid.primary_Temperature_in_K + intercooler_air_liquid.primary_Temperature_out_K) / 2

    # Calculate the pressure drop
    intercooler_air_liquid.pressure_drop = intercooler_air_liquid.get_interpolated_pressure_drop(intercooler_air_liquid.mean_T_in_K,
                                            intercooler_air_liquid.mean_p_in_Pa)
    if intercooler_air_liquid.pressure_drop < 0:
        intercooler_air_liquid.pressure_drop = 0

    intercooler_air_liquid.deltaT = intercooler_air_liquid.primary_Temperature_in_K - intercooler_air_liquid.primary_Temperature_out_K

    intercooler_air_liquid.coolant_temperature_in_K = intercooler_air_liquid.calculate_coolant_T_in()

    intercooler_air_liquid.primary_Qdot_W = intercooler_air_liquid.calculate_heat_flux()

    intercooler_air_liquid.mechanical_power = intercooler_air_liquid.calculate_mechanical_power(temperature_K=intercooler_air_liquid.primary_Temperature_in_K, pressure_Pa=intercooler_air_liquid.primary_pressure_in_Pa, side="hot")

    intercooler_air_liquid.RH = calculate_relative_humidity(intercooler_air_liquid.primary_Temperature_out_K,
                                                            intercooler_air_liquid.primary_pressure_out_Pa,
                                                            compressor.m_vapor_kg_s, dry_air_mass_flow_kg_s)

    # Instantiate the air filter with an initial guess for pressure_out_Pa
    air_filter = FuelCellAirFilter(
        air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
        temperature_in_K=intercooler_air_liquid.primary_Temperature_out_K,
        temperature_out_K=intercooler_air_liquid.primary_Temperature_out_K,
        pressure_in_Pa=intercooler_air_liquid.primary_pressure_out_Pa,
        pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC4"] , # Provide an initial value for pressure_out_Pa
        relative_humidity=_params_humidifier.dry_air_rh_in
    )
    # Calculate pressure drop based on initial or updated conditions
    air_filter.pressure_drop = air_filter.get_pressure_drop()


    if air_filter.pressure_drop < 0:
        air_filter.pressure_drop = 0


    humidifier.dry_air_pressure_in_Pa = humidifier.dry_air_pressure_out_Pa + humidifier.dry_pressure_drop

    # Ensure wet pressure drop is not negative
    humidifier.wet_pressure_drop = max(0, humidifier.interpolate_wet_pressure_drop())
    humidifier.wet_air_pressure_out_Pa = humidifier.wet_air_pressure_in_Pa - humidifier.wet_pressure_drop
    humidifier.target_RH = inputs.humidity_rh[current_idx]["RH8"] / 100



    # Calculate the humidifier's dry and wet inlet mass flows
    humidifier.drymassin = humidifier.calculate_dry_inlet_mass_flows()
    humidifier.m_dot_air_dry_in = humidifier.drymassin["m_dot_air_dry_in"]
    humidifier.m_dot_vap_dry_in = humidifier.drymassin["m_dot_vap_dry_in"]
    humidifier.m_dot_total_dry_in = humidifier.drymassin["total_mass_flow_dry_in"]
    # print(f"humidifier.m_dot_air_dry_in: {humidifier.m_dot_air_dry_in *1000:.6f}")
    # print(f"humidifier.m_dot_vap_dry_in : {humidifier.m_dot_vap_dry_in *1000:.6f}")
    # print(f"humidifier.m_dot_total_dry_in: {humidifier.m_dot_total_dry_in*1000:.6f}")

    # Calculate wet inlet flows
    wet_inlet_flows = humidifier.calculate_wet_inlet_mass_flows()
    humidifier.m_dot_vap_wet_in = wet_inlet_flows["m_dot_vap_wet_in"]
    humidifier.m_dot_air_wet_in = wet_inlet_flows["m_dot_air_wet_in"]
    humidifier.m_dot_total_wet_in = wet_inlet_flows["total_mass_flow_wet_in"]

    # Ensure wet pressure drop is not negative
    humidifier.wet_pressure_drop = max(0, humidifier.interpolate_wet_pressure_drop())
    humidifier.wet_air_pressure_out_Pa = humidifier.wet_air_pressure_in_Pa - humidifier.wet_pressure_drop


    humidifier.target_RH = inputs.humidity_rh[current_idx]["RH8"] / 100

    # Target vapor transfer
    humidifier.target_vapor_kg_s = humidifier.calculate_target_vapor_transfer(
        humidifier.dry_air_temperature_out_K, humidifier.target_RH)

    humidifier.efficiency = humidifier.target_vapor_kg_s / humidifier.m_dot_vap_wet_in

    # Calculate dry outlet flows

    humidifier.m_dot_air_dry_out = humidifier.m_dot_air_dry_in
    humidifier.m_dot_vap_dry_out = humidifier.target_vapor_kg_s
    humidifier.m_dot_total_dry_out = humidifier.m_dot_air_dry_out+humidifier.m_dot_vap_dry_out

    humidifier.m_dot_water_trans = humidifier.calculate_water_transfer_rate(humidifier.efficiency)
    humidifier.dewpoint = humidifier.calculate_dewpoint(humidifier.dry_air_temperature_out_K,humidifier.dry_air_pressure_out_Pa,humidifier.target_RH)

    # calculate wet out mass flows
    humidifier.wetmassout= humidifier.calculate_wet_outlet_mass_flows(humidifier.efficiency)
    humidifier.m_dot_air_wet_out = humidifier.wetmassout["m_dot_air_wet_out"]
    humidifier.m_dot_vap_wet_out = humidifier.wetmassout["m_dot_vap_wet_out"]
    humidifier.m_dot_total_wet_out = humidifier.wetmassout["total_mass_flow_wet_out"]


    humidifier.condensed_water = humidifier.calculate_condensed_water_wet_out(humidifier.efficiency)


    # Instantiate the valve VC520
    valve_VC520 = Valve(
        total_air_mass_flow_kg_s=humidifier.m_dot_total_wet_out - 0.1*humidifier.m_dot_total_wet_out ,  #10% for the bearing cooling
        pressure_input_pa=humidifier.wet_air_pressure_out_Pa ,  # Humidifier wet air outlet pressure
    )

    valve_VC520.pressure_drop_pa =valve_VC520.get_pressure_drop()
    valve_VC520.pressure_output_pa = valve_VC520.pressure_input_pa -valve_VC520.pressure_drop_pa

    # Instantiate the water separator
    water_separator = WaterSeparator(
        air_mass_flow_kg_s=valve_VC520.total_air_mass_flow_kg_s,
        temperature_in_K=humidifier.wet_air_temperature_out_K,
        pressure_in_Pa=valve_VC520.pressure_output_pa,
        relative_humidity=humidifier.calculate_relative_humidity_outlet_wet(humidifier.efficiency)
    )
    water_separator.pressure_drop = water_separator.get_pressure_drop()
    water_separator.pressure_out = water_separator.pressure_in_Pa - water_separator.pressure_drop

    # Calculate the Intercooler air-air with the humidifier's wet outlet conditions, 10% for the bearing cooling
    intercooler_air_air.coolant_mdot_in_kg_s = valve_VC520.total_air_mass_flow_kg_s
    intercooler_air_air.coolant_p_in_Pa = water_separator.pressure_out
    intercooler_air_air.coolant_T_out_K = intercooler_air_air.calculate_coolant_T_out()
    intercooler_air_air.coolant_mean_T_K = (intercooler_air_air.coolant_T_out_K + intercooler_air_air.coolant_T_in_K) / 2
    # Calculate mass flow of water vapor given temperature, pressure, RH_out, and total mass flow.
    intercooler_air_air.RH_in = inputs.humidity_rh[current_idx]["RH11"]


    intercooler_air_air.coolant_pressure_drop = intercooler_air_air.get_interpolated_pressure_drop(
        intercooler_air_air.coolant_T_in_K, intercooler_air_air.coolant_p_in_Pa, side="cold")
    if intercooler_air_air.coolant_pressure_drop < 0:
        intercooler_air_air.coolant_pressure_drop = 0

    intercooler_air_air.coolant_p_out_Pa = intercooler_air_air.coolant_p_in_Pa - intercooler_air_air.coolant_pressure_drop

    intercooler_air_air.coolant_Qdot_W = intercooler_air_air.calculate_heat_flux(fluid_type="coolant")

    intercooler_air_air.coolant_deltaT =  intercooler_air_air.coolant_T_out_K- intercooler_air_air.coolant_T_in_K


    # Instantiate the water separator
    water_separator = WaterSeparator(
        air_mass_flow_kg_s=humidifier.m_dot_total_wet_out,
        temperature_in_K=intercooler_air_air.coolant_T_out_K,
        pressure_in_Pa=intercooler_air_air.coolant_p_out_Pa,
        relative_humidity=humidifier.calculate_relative_humidity_outlet_wet(humidifier.efficiency)
    )
    water_separator.pressure_drop = water_separator.get_pressure_drop()
    water_separator.pressure_out = water_separator.pressure_in_Pa - water_separator.pressure_drop

    # Instantiate the turbine
    turbine = Turbine(
        mass_estimator=_mass_estimator,
        isentropic_efficiency=_params_turbine.isentropic_efficiency,  # Turbine isentropic efficiency
        temperature_in_K=intercooler_air_air.coolant_T_out_K,
        pressure_in_Pa=water_separator.pressure_out,  # Pressure from water separator outlet
        pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC14"],  # Turbine outlet pressure for current_A
        air_mass_flow_kg_s=humidifier.m_dot_total_wet_out  # Wet outlet mass flow from humidifier
    )

    turbine.temperature_in_K = intercooler_air_air.coolant_T_out_K

    # Check if turbine_temp is negative and update the turbine's temperature_in_K attribute
    if turbine.temperature_in_K < 0:
        turbine.temperature_in_K = 273
    else:
        turbine.temperature_in_K = intercooler_air_air.coolant_T_out_K

    # Calculate turbine output temperature, efficiency, and power
    turbine.temperature_out_K = turbine.turbine_temperature_out()
    turbine.power_W = turbine.calculate_power()
    compressor.DC_power_W = (compressor.power_W - turbine.power_W)/ compressor.electric_efficiency

    # Dictionary to store the results with converted units
    results = {
        "Compressor Inlet Temperature (°C)": f"{compressor.temperature_in_K - 273.15:.2f}",
        "Compressor Outlet Temperature (°C)": f"{compressor.temperature_out_K - 273.15:.2f}",
        "Compressor Inlet Pressure (bara)": f"{compressor.pressure_in_Pa / 1e5:.4f}",
        "Compressor Outlet Pressure (bara)": f"{compressor.pressure_out_Pa / 1e5:.4f}",
        "Compressor Inlet Relative Humidity (%)": f"{compressor.RH_in:.2f}",
        "Compressor Efficiency (%)": f"{compressor.isentropic_efficiency*100:.2f}",
        "Compressor Outlet Relative Humidity (%)": f"{compressor.RH_out:.2f}",
        "Compressor Power (kW)": f"{compressor.power_W / 1000:.2f}",
        "DC  Input Power (kW)": f"{compressor.DC_power_W / 1000:.2f}",
        "Each Compressor Air Mass Flow Rate (g/s)": f"{compressor.air_mass_flow_kg_s * 1000:.2f}",

        "Intercooler Air-Air Primary(Warm) Outlet Temperature": f"{intercooler_air_air.primary_temperature_out_K - 273.15:.2f} °C",
        "Intercooler Air-Air Primary(Warm) Temperature Difference": f"{intercooler_air_air.primary_deltaT:.2f} K",  # No conversion needed
        "Intercooler Air-Air Primary(Warm) Pressure Drop": f"{intercooler_air_air.primary_pressure_drop / 1e5:.4f} bara",
        "Intercooler Air-Air Primary(Warm) Outlet Pressure": f"{intercooler_air_air.primary_pressure_out_Pa / 1e5:.2f} bara",
        "Intercooler Air-Air Primary(Warm) Heat Transfer": f"{intercooler_air_air.primary_Qdot_W / 1000:.2f} kW",
        "Intercooler Air-Air Primary(Warm) Mechanical Power Required(kW)": f"{intercooler_air_air.mechanical_power / 1000:.2f}",

        "Intercooler Air-Air Secondary(Cold) Inlet Temperature": f"{intercooler_air_air.coolant_T_in_K - 273.15:.2f} °C",
        "Intercooler Air-Air Secondary(Cold) Outlet Temperature": f"{intercooler_air_air.coolant_T_out_K- 273.15:.2f} °C",
        "Intercooler Air-Air Secondary(Cold) Temperature Difference": f"{ intercooler_air_air.coolant_deltaT:.2f} K",  # No conversion needed
        "Intercooler Air-Air Secondary(Cold)  Pressure Drop": f"{intercooler_air_air.coolant_pressure_drop / 1e5:.4f} bara",
        "Intercooler Air-Air Secondary(Cold)  Outlet Pressure": f"{intercooler_air_air.coolant_p_out_Pa / 1e5:.2f} bara",
        "Intercooler Air-Air Secondary(Cold)  Heat Transfer": f"{intercooler_air_air.coolant_Qdot_W/ 1000:.2f} kW",

        "Intercooler Air-Liquid Primary(Warm) Temperature Difference (K)": f"{intercooler_air_liquid.deltaT:.2f}",
        "Intercooler Air-Liquid Primary(Warm) Pressure Drop (bara)": f"{intercooler_air_liquid.pressure_drop / 1e5:.4f}",
        "Intercooler Air-Liquid Primary(Warm) Outlet Pressure (bara)": f"{intercooler_air_liquid.primary_pressure_out_Pa / 1e5:.2f}",
        "Intercooler Air-Liquid Primary(Warm) Heat Transfer (kW)": f"{intercooler_air_liquid.primary_Qdot_W / 1000:.2f}",
        "Intercooler Air-Liquid Primary(Warm) Outlet Relative Humidity (%)": f"{intercooler_air_liquid.RH:.2f}",
        "Intercooler Air-Liquid Secondary(Cold) Inlet Temperature (°C)": f"{intercooler_air_liquid.coolant_temperature_in_K - 273.15:.2f}",
        "Intercooler Air-Liquid Primary(Warm) Mechanical Power Required(kW)": f"{intercooler_air_liquid.mechanical_power / 1000:.2f}",

        "Air Filter Pressure Drop": f"{air_filter.pressure_drop / 1e5:.5f} bara",

        "Humidifier Dry Air Inlet Pressure (bara)": f"{humidifier.dry_air_pressure_in_Pa / 1e5:.4f}",
        "Humidifier Wet Air Outlet Pressure (bara)": f"{humidifier.wet_air_pressure_out_Pa / 1e5:.4f}",
        "Humidifier Total Dry Inlet Mass Flow (g/s)": f"{humidifier.dry_air_mass_flow_kg_s * 1000:.2f}",
        "Humidifier  Dry Air Outlet Mass Flow (g/s)": f"{humidifier.m_dot_total_dry_out * 1000:.2f}",
        "Humidifier Water Transfer (g/s)": f"{humidifier.m_dot_water_trans * 1000:.2f}",
        "Humidifier Efficiency (%)": f"{humidifier.efficiency * 100:.2f}",
        "Humidifier Total Inlet Wet Mass Flow (g/s)": f"{humidifier.m_dot_total_wet_in * 1000:.2f}",

        "Valve VC520 Pressure Drop (bara)": f"{valve_VC520.pressure_drop_pa / 1e5:.4f}",
        "Valve VC520  Outlet Pressure (bara)": f"{valve_VC520.pressure_output_pa / 1e5:.4f}",

        "Water Separator Pressure Drop (bara)": f"{water_separator.pressure_drop / 1e5:.4f}",
        "Water Separator Outlet Pressure (bara)": f"{water_separator.pressure_out / 1e5:.4f}",

        "Turbine Inlet Temperature (°C)": f"{turbine.temperature_in_K - 273.15:.2f}",
        "Turbine Outlet Temperature (°C)": f"{turbine.temperature_out_K - 273.15:.2f}",
        "Turbine Inlet Pressure (bara)": f"{turbine.pressure_in_Pa / 1e5:.4f}",
        "Turbine Outlet Pressure (bara)": f"{turbine.pressure_out_Pa / 1e5:.4f}",
        "Turbine Efficiency (%)": f"{turbine.isentropic_efficiency * 100:.2f}",
        "Turbine Power (kW)": f"{turbine.power_W / 1000:.2f}",
        "Net Power (kW)": f"{(compressor.power_W - turbine.power_W) / 1000:.2f}",
    }

    # Return the results dictionary
    return results

    # Code to run the simulation and save results to Excel in column format


#
if __name__ == "__main__":
    # Load inputs from cathode_model_run
    inputs = cathode_model_run.Input()

    # Initialize a dictionary to store results for all current levels
    all_results = {}

    # Loop over each stack current level
    for idx, current_A in enumerate(inputs.stack_current_levels):
        # Run the simulation for the current level
        results = simulate_cathode_architecture(flight_level=120, inputs=inputs, current_A=current_A)
        for key, value in results.items():
            # Convert numerical part of the value to a float
            numerical_value = float(value.split()[0])  # Extract and convert only the numerical part
            if key not in all_results:
                all_results[key] = []
            all_results[key].append(numerical_value)

    # Convert results to a DataFrame with variables as rows
    df = pd.DataFrame.from_dict(all_results, orient="index")

    # Set the column headers to the current values
    df.columns = inputs.stack_current_levels

    # Drop the "Current (A)" row if it exists (just in case it was added previously)
    if "Current (A)" in df.index:
        df = df.drop("Current (A)")

    # Save results to Excel
    output_file = "test_28April.xlsx"
    df.to_excel(output_file, index=True, header=True)

    # Adjust column widths using openpyxl
    wb = load_workbook(output_file)
    ws = wb.active

    # Set column widths based on the maximum length of data in each column
    for col in ws.columns:
        max_length = 0
        col_letter = get_column_letter(col[0].column)  # Get column letter (e.g., A, B)
        for cell in col:
            try:
                if cell.value:
                    max_length = max(max_length, len(str(cell.value)))
            except Exception:
                pass
        adjusted_width = max_length + 2  # Add some padding
        ws.column_dimensions[col_letter].width = adjusted_width

    # Save the adjusted Excel file
    wb.save(output_file)

    print(f"Simulation results have been saved to '{output_file}'")
