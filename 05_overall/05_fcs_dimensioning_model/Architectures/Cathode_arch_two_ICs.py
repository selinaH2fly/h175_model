"""
Simulates the behavior of a cathode air supply system for a fuel cell at a given flight level.
The function models the performance of components like compressors, intercoolers, humidifiers,
and turbines, calculating key outputs such as temperature, pressure, humidity, and power.
"""
# This is the most up-to-date version of the model of Gen3 Cathode Subsystem
# Last updated: {28/05/2025}
#
# System Architecture

# Import custom classes and functions
import cathode_model_run
import numpy as np
import basic_physics
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from Components.compressor import Compressor
from Components.heat_exchanger import Intercooler
from Components.heat_exchanger_ntu import HeatExchanger_NTU
from Components.filter import FuelCellAirFilter
from Components.moist_exchanger import Humidifier
from Components.valve import  BypassValve
from Components.water_separator import WaterSeparator
from Components.turbine import Turbine
import CoolProp.HumidAirProp as HAP  # Ensure this library is installed or replace with an alternative




# Function to simulate the architecture
def simulate_cathode_architecture(flight_level, inputs, current_A, cellcount=360):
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
    _params_turbine = cathode_model_run.Turbine_Parameters()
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
    dry_air_mass_flow_kg_s = basic_physics.compute_air_mass_flow(stoichiometry=stoich_cathode, current_A=current_A,
                                                   cellcount=cellcount)
    stack_dry_air_mass_flow_kg_s = dry_air_mass_flow_kg_s #+ dry_air_mass_flow_kg_s * 0.1
    # print(f"stack_dry_air_mass_flow_kg_s: {stack_dry_air_mass_flow_kg_s*1000:.6f} kg/s")

    # Calculate the oxygen mass flow rate consumed in the stack
    depleted_o2 = basic_physics.compute_reacted_o2_mass_flow_kg_s(current_A=current_A, cellcount=cellcount)
    # print(f"Depleted O2 Mass Flow: {depleted_o2*1000:.6f} kg/s")

    # Get the index of the current level
    current_idx = inputs.stack_current_levels.index(current_A)

    # Retrieve the dynamic isentropic efficiency for the current level
    compressor_isentropic_efficiency = inputs.compressor_efficiency[current_idx][
                                "Compressor Efficiency (%)"] / 100  # Convert to decimal

    # Initialize the compressor with dynamic efficiency
    compressor = Compressor(
        mass_estimator=_mass_estimator,
        isentropic_efficiency=compressor_isentropic_efficiency,  # Use dynamic efficiency
        electric_efficiency=_params_compressor.electric_efficiency,
        air_mass_flow_kg_s=stack_dry_air_mass_flow_kg_s ,
        temperature_in_K=inputs.temperatures_K[current_idx]["TTC1"],  # Use temperature for the current
        pressure_in_Pa=inputs.pressures_Pa[current_idx]["PTC1"],  # Use pressure for the current
        pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC2"],  # Use pressure for the current
        compressor_map=None,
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
        compressor.temperature_out_K = compressor.calculate_T_out()

        compressor.RH_out = basic_physics.calculate_relative_humidity(compressor.temperature_out_K, compressor.pressure_out_Pa,
                                                        compressor.m_vapor_kg_s, dry_air_mass_flow_kg_s)

        # Instantiate the intercooler
        intercooler_air_air = Intercooler(
            efficiency=_params_intercooler.efficiency,
            effectiveness=_params_intercooler.effectiveness_air_air,
            primary_fluid="Air", coolant_fluid="Air",
            primary_p_in_Pa=compressor.pressure_out_Pa,  # Compressor outlet pressure
            primary_T_in_K=compressor.temperature_out_K,  # Compressor outlet temperature
            primary_mdot_in_kg_s=compressor.air_mass_flow_kg_s,  # Mass flow from compressor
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

        intercooler_air_liquid.RH = basic_physics.calculate_relative_humidity(intercooler_air_liquid.primary_Temperature_out_K, intercooler_air_liquid.primary_pressure_out_Pa,
                                                                compressor.m_vapor_kg_s, dry_air_mass_flow_kg_s)

        # Set up the air filter with the latest calculated pressure out
        air_filter = FuelCellAirFilter(
            air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
            temperature_in_K=intercooler_air_liquid.primary_Temperature_out_K,
            pressure_in_Pa=intercooler_air_liquid_primary_p_out_Pa,
            temperature_out_K=intercooler_air_liquid.primary_Temperature_out_K,
            relative_humidity=_params_humidifier.dry_air_rh_in,
            pressure_out_Pa=air_filter_pressure_out_Pa,
            filter_type="FCF_0530N"
        )

        # Calculate and update the air filter pressure drop
        air_filter.pressure_drop = air_filter.get_pressure_drop()

        if air_filter.pressure_drop < 0:
            air_filter.pressure_drop = 0
        air_filter_pressure_out_Pa = air_filter.pressure_in_Pa - air_filter.pressure_drop

        # Instantiate the humidifier
        humidifier = Humidifier(
            dry_air_mass_flow_kg_s=dry_air_mass_flow_kg_s,  # Mass flow rate from intercooler
            stack_dry_air_mass_flow_kg_s = dry_air_mass_flow_kg_s,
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


        # Ensure dry pressure drop is not negative
        humidifier.dry_pressure_drop = max(0, humidifier.interpolate_dry_pressure_drop())
        humidifier.dry_air_pressure_in_Pa = humidifier.dry_air_pressure_out_Pa + humidifier.dry_pressure_drop


        # Calculate new compressor outlet pressure based on humidifier’s dry air inlet pressure
        new_compressor_pressure_out_Pa = (
                humidifier.dry_air_pressure_out_Pa
                + humidifier.dry_pressure_drop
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


    compressor.temperature_out_K = compressor.calculate_T_out()
    compressor.power_W = compressor.calculate_power()
    compressor.RH_out = basic_physics.calculate_relative_humidity(compressor.temperature_out_K, compressor.pressure_out_Pa, compressor.m_vapor_kg_s, dry_air_mass_flow_kg_s)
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
        primary_mdot_in_kg_s=compressor.air_mass_flow_kg_s,  # Mass flow from compressor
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

    intercooler_air_air.RH = basic_physics.calculate_relative_humidity(intercooler_air_air.primary_Temperature_out_K,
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

    intercooler_air_liquid.RH = (basic_physics.
                                 calculate_relative_humidity(intercooler_air_liquid.primary_Temperature_out_K,
                                                            intercooler_air_liquid.primary_pressure_out_Pa,
                                                            compressor.m_vapor_kg_s, dry_air_mass_flow_kg_s))



    # Instantiate the air filter with an initial guess for pressure_out_Pa
    air_filter = FuelCellAirFilter(
        air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
        temperature_in_K=intercooler_air_liquid.primary_Temperature_out_K,
        pressure_in_Pa=intercooler_air_liquid_primary_p_out_Pa,
        temperature_out_K=intercooler_air_liquid.primary_Temperature_out_K,
        relative_humidity=_params_humidifier.dry_air_rh_in,
        pressure_out_Pa=air_filter_pressure_out_Pa,
        filter_type="FCF_0530N"
    )


    # Calculate pressure drop based on initial or updated conditions
    air_filter.pressure_drop = air_filter.get_pressure_drop()


    if air_filter.pressure_drop < 0:
        air_filter.pressure_drop = 0

    # Instantiate the valve VC310
    valve_VC310 = BypassValve(
        total_air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
        pressure_input_pa=inputs.pressures_Pa[current_idx]["PTC7"],  # Humidifier wet air outlet pressure
        pressure_output_pa=inputs.pressures_Pa[current_idx]["PTC8"]
        # Valve outlet pressure for the current stack level
    )

    # Instantiate the valve VC320
    valve_VC320 = BypassValve(
        total_air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
        pressure_input_pa=inputs.pressures_Pa[current_idx]["PTC7"],  # Humidifier wet air outlet pressure
        pressure_output_pa=inputs.pressures_Pa[current_idx]["PTC8"]
        # Valve outlet pressure for the current stack level
    )

    # Instantiate the humidifier
    humidifier = Humidifier(
        dry_air_mass_flow_kg_s=dry_air_mass_flow_kg_s,  # Mass flow rate from intercooler
        stack_dry_air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
        o2_mass_flow_rate=depleted_o2,  # Oxygen mass flow rate
        dry_air_temperature_in_K=intercooler_air_liquid.primary_Temperature_out_K,  # Temperature after intercooler
        dry_air_rh_in=intercooler_air_liquid.RH / 100,  # Relative humidity of dry air inlet
        dry_air_temperature_out_K=inputs.temperatures_K[current_idx]["TTC7"],  # Dry air outlet temperature
        dry_air_pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC7"],  # Dry air pressure after humidifier
        wet_air_temperature_in_K=inputs.temperatures_K[current_idx]["TTC9"],  # Wet air inlet temperature
        wet_air_pressure_in_Pa=inputs.pressures_Pa[current_idx]["PTC9"],  # Wet air inlet pressure
        wet_air_rh_in=inputs.humidity_rh[current_idx]["RH9"] / 100,  # Relative humidity of wet air inlet
        wet_air_temperature_out_K=inputs.temperatures_K[current_idx]["TTC10"]  # Wet air outlet temperature
    )

    # Ensure dry pressure drop is not negative
    humidifier.dry_pressure_drop = max(0, humidifier.interpolate_dry_pressure_drop())
    humidifier.dry_air_pressure_in_Pa = humidifier.dry_air_pressure_out_Pa + humidifier.dry_pressure_drop

    humidifier.dry_air_pressure_in_Pa = humidifier.dry_air_pressure_out_Pa + humidifier.dry_pressure_drop

    # Ensure wet pressure drop is not negative
    humidifier.wet_pressure_drop = max(0, humidifier.interpolate_wet_pressure_drop())
    humidifier.wet_air_pressure_out_Pa = humidifier.wet_air_pressure_in_Pa - humidifier.wet_pressure_drop

    humidifier.target_RH = inputs.humidity_rh[current_idx]["RH8"] / 100


    # calculate initial dry in mass flows
    humidifier.inlet_flows = humidifier.calculate_dry_inlet_mass_flows()

    humidifier.m_dot_air_dry_in= humidifier.inlet_flows['m_dot_air_dry_in']
    humidifier.m_dot_vap_dry_in = humidifier.inlet_flows['m_dot_vap_dry_in']
    #
    # print(f"pre_DEBUG: humidifier.humidifier.m_dot_air_dry_in = {humidifier.m_dot_air_dry_in * 1000:.2f} g/s")
    # print(f"pre_DEBUG: humidifier.m_dot_vap_dry_in = {humidifier.m_dot_vap_dry_in * 1000:.2f} g/s")
    # #
    #
    # print(f"pre_DEBUG: humidifier.stackT = {humidifier.dry_air_temperature_out_K:.2f} g/s")
    # print(f"pre_DEBUG: humidifier.stackpressure= {humidifier.dry_air_pressure_out_Pa:.2f} ")


    humidifier.stack_dry_air_mass_flow_kg_s = humidifier.m_dot_air_dry_in
    # calculate dry out mass flows
    humidifier.outlet_flows = humidifier.calculate_dry_outlet_mass_flows()


    # Calculate wet inlet flows
    wet_inlet_flows = humidifier.calculate_wet_inlet_mass_flows()
    # humidifier.m_dot_vap_wet_in = wet_inlet_flows["m_dot_vap_wet_in"]
    humidifier.m_dot_air_wet_in = wet_inlet_flows["m_dot_air_wet_in"]
    # humidifier.m_dot_total_wet_in = wet_inlet_flows["total_mass_flow_wet_in"]



    humidifier.target_RH = inputs.humidity_rh[current_idx]["RH8"] / 100

    # Target vapor transfer
    humidifier.target_vapor_kg_s = humidifier.calculate_target_vapor_transfer(
        humidifier.dry_air_temperature_out_K, humidifier.target_RH)
    # print(f"humidifier.target_vapor_g_s: {humidifier.target_vapor_kg_s * 1000:.6f}")

    # humidifier.m_dot_vap_dry_out = humidifier.m_dot_vap_dry_in
    # Calculate dry outlet flows

    humidifier.m_dot_air_dry_out = humidifier.m_dot_air_dry_in
    humidifier.m_dot_vap_dry_out = humidifier.target_vapor_kg_s
    humidifier.m_dot_total_dry_out = humidifier.m_dot_air_dry_out+humidifier.m_dot_vap_dry_out
    # print(f"humidifier.m_dot_air_dry_out: {humidifier.m_dot_air_dry_out *1000:.6f}")
    # print(f"humidifier.m_dot_vap_dry_out: {humidifier.m_dot_vap_dry_out * 1000:.6f}")
    # print(f"humidifier.m_dot_total_dry_out: {humidifier.m_dot_total_dry_out*1000:.6f}")

    #
    # # Mass flow of liquid water from stack
    stack_generated_water_mass_flow_kg_s  = basic_physics.calculate_stack_water_mass_flow(current_A, cellcount=360)
    # print(f"stack_generated_water_mass_flow_g_s: {stack_generated_water_mass_flow_kg_s*1000:.2f} ")

    stack_outlet_water_vapor_mass_flow_kg_s  = humidifier.m_dot_vap_dry_out + stack_generated_water_mass_flow_kg_s -0.2 *stack_generated_water_mass_flow_kg_s
    # print(f"stack_outlet_water_vapor_mass_flow_g_s: {stack_outlet_water_vapor_mass_flow_kg_s *1000:.2f} ")
    #
    stack_outlet_m_dot_air_kg_s = humidifier.m_dot_air_dry_in - depleted_o2
    # print(f"stack_outlet_m_dot_air_kg_s: {stack_outlet_m_dot_air_kg_s*1000:.2f} ")

    #
    # stack_outlet_m_dot_vapor_kg_s = humidifier.calculate_mdot_vapor_from_total( stack_outlet_m_dot_air_kg_s, humidifier.wet_air_pressure_in_Pa, humidifier.wet_air_temperature_in_K )
    # print(f"stack_outlet_m_dot_vapor_kg_s: {stack_outlet_m_dot_vapor_kg_s*1000:.2f} ")

    humidifier.m_dot_vap_wet_in = stack_outlet_water_vapor_mass_flow_kg_s

    humidifier.m_dot_total_wet_in = humidifier.m_dot_vap_wet_in + humidifier.m_dot_air_wet_in
    # print(f"DEBUG: humidifier.m_dot_vap_wet_in = {humidifier.m_dot_vap_wet_in * 1000:.2f} g/s")
    # print(f"DEBUG: humidifier.m_dot_air_wet_in = {humidifier.m_dot_air_wet_in * 1000:.2f} g/s")
    # print(f"DEBUG: humidifier.m_dot_total_wet_in = {humidifier.m_dot_total_wet_in * 1000:.2f} g/s")

    humidifier.efficiency = humidifier.target_vapor_kg_s / humidifier.m_dot_vap_wet_in
    # print(f"DEBUG:humidifier.efficiency : {humidifier.efficiency *100 :.6f}")


    humidifier.wet_air_rh_in = basic_physics.calculate_relative_humidity(humidifier.wet_air_temperature_in_K,
                                                         humidifier.wet_air_pressure_in_Pa,
                                                         humidifier.m_dot_vap_wet_in, humidifier.m_dot_total_wet_in )


    # print(f"DEBUG:humidifier.wet_air_rh_in : {humidifier.wet_air_rh_in  :.6f}")
    humidifier.m_dot_water_trans = humidifier.m_dot_vap_dry_out - humidifier.m_dot_vap_dry_in

    print(f"DEBUG: humidifier.m_dot_water_trans : {humidifier.m_dot_water_trans*1000:.2f}")


    def check_humidifier_parameters_detailed(humidifier):
        """
        Detailed check of humidifier parameters with tolerance for floating point comparisons.
        """
        results = {
            'check1': {'passed': False, 'message': ''},
            'check2': {'passed': False, 'message': ''}
        }

        # Check 1: m_dot_vap_wet_in >= target_vapor_kg_s
        check1_passed = humidifier.m_dot_vap_wet_in >= humidifier.target_vapor_kg_s
        results['check1']['passed'] = check1_passed
        results['check1']['message'] = (
            f"m_dot_vap_wet_in ({humidifier.m_dot_vap_wet_in}) {'>=' if check1_passed else '<'} "
            f"target_vapor_kg_s ({humidifier.target_vapor_kg_s})"
        )

        # Check 2: m_dot_vap_dry_out - m_dot_vap_dry_in ≈ m_dot_water_trans
        if hasattr(humidifier, 'm_dot_vap_dry_in'):
            vapor_difference = humidifier.m_dot_vap_dry_out - humidifier.m_dot_vap_dry_in
            tolerance = 1e-6
            check2_passed = abs(vapor_difference - humidifier.m_dot_water_trans) < tolerance
            results['check2']['passed'] = check2_passed
            results['check2']['message'] = (
                f"m_dot_vap_dry_out ({humidifier.m_dot_vap_dry_out}) - "
                f"m_dot_vap_dry_in ({humidifier.m_dot_vap_dry_in}) = {vapor_difference} "
                f"{'≈' if check2_passed else '≠'} m_dot_water_trans ({humidifier.m_dot_water_trans})"
            )
        else:
            results['check2']['passed'] = False
            results['check2']['message'] = "m_dot_vap_dry_in attribute not found"

        all_passed = all(check['passed'] for check in results.values())

        return all_passed, results

    passed, detailed_results = check_humidifier_parameters_detailed(humidifier)
    for check_name, result in detailed_results.items():
        status = "PASS" if result['passed'] else "FAIL"
        print(f"{check_name}: {status} - {result['message']}")





    # def solve_for_target_rh( max_iter=1000, tolerance=0.01):
    #     """
    #     Iteratively adjust V1 and V2 to achieve target RH at Point 5.
    #     Now uses actual valve characteristics for flow calculations.
    #
    #     Args:
    #         humidifier: Humidifier object with target_RH and calculation methods
    #         intercooler_air_liquid: Object with RH property
    #         dry_air_mass_flow_kg_s: Total dry air mass flow available
    #         max_iter: Maximum iterations
    #         tolerance: Convergence tolerance
    #
    #     Returns:
    #         dict: Results with valve positions, flows, and achieved RH
    #     """
    #     valve1  = BypassValve(
    #         total_air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
    #         valve_position_percent=100,  # Start fully open
    #         pressure_input_pa=inputs.pressures_Pa[current_idx]["PTC7"],  # Humidifier wet air outlet pressure
    #         pressure_output_pa=inputs.pressures_Pa[current_idx]["PTC8"]
    #
    #         # Valve outlet pressure for the current stack level
    #     )
    #
    #     # Instantiate the valve VC320
    #     valve2 = BypassValve(
    #         total_air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
    #         valve_position_percent=0,  # Start fully closed
    #         pressure_input_pa=inputs.pressures_Pa[current_idx]["PTC7"],  # Humidifier wet air outlet pressure
    #         pressure_output_pa=inputs.pressures_Pa[current_idx]["PTC8"]
    #         # Valve outlet pressure for the current stack level
    #     )
    #
    #     # Initialize valve positions
    #     V1 = valve1.valve_position_percent
    #     V2 = valve2.valve_position_percent
    #
    #
    #     # Initialize flow variables
    #     m_dot_2 = 0
    #     m_dot_3 = 0
    #     m_dot_4 = 0
    #     RH3 = 0
    #     RH5_mixed = 0
    #
    #     for iteration in range(max_iter):
    #         # Set valve positions
    #         valve1.valve_position_percent = V1
    #         valve2.valve_position_percent = V2
    #
    #         # Calculate actual flows based on valve characteristics
    #         m_dot_2 = valve1.opening_to_flow(V1)
    #         m_dot_4 = valve2.opening_to_flow(V2)
    #
    #         # Ensure mass conservation
    #         total_flow = m_dot_2 + m_dot_4
    #         if total_flow > 0:
    #             # Normalize to match total available flow
    #             scaling_factor = dry_air_mass_flow_kg_s / total_flow
    #             m_dot_2 *= scaling_factor
    #             m_dot_4 *= scaling_factor
    #         else:
    #             m_dot_2 = dry_air_mass_flow_kg_s
    #             m_dot_4 = 0
    #
    #         # Debug print to track valve behavior
    #         print(f"\n=== Iteration {iteration} ===")
    #         print(f"V1={V1}%, V2={V2}%")
    #         print(f"Flow through V1: {m_dot_2 * 1000:.2f}g/s")
    #         print(f"Flow through V2: {m_dot_4 * 1000:.2f}g/s")
    #
    #         # Set humidifier flow and calculate
    #         humidifier.dry_air_mass_flow_kg_s = m_dot_2
    #
    #         # Calculate dry inlet mass flows
    #         humidifier.inlet_flows = humidifier.calculate_dry_inlet_mass_flows()
    #         humidifier.m_dot_air_dry_in = humidifier.inlet_flows['m_dot_air_dry_in']
    #         humidifier.m_dot_vap_dry_in = humidifier.inlet_flows['m_dot_vap_dry_in']
    #
    #         # Calculate wet inlet mass flows
    #         wet_inlet_flows = humidifier.calculate_wet_inlet_mass_flows()
    #         humidifier.m_dot_air_wet_in = wet_inlet_flows["m_dot_air_wet_in"]
    #         humidifier.m_dot_vap_wet_in = wet_inlet_flows["m_dot_vap_wet_in"]
    #         humidifier.m_dot_total_wet_in = humidifier.m_dot_vap_wet_in + humidifier.m_dot_air_wet_in
    #
    #         # Compute humidifier efficiency
    #         humidifier.efficiency = humidifier.get_efficiency() / 100
    #
    #         # Calculate dry outlet mass flows
    #         humidifier.m_dot_air_dry_out = humidifier.m_dot_air_dry_in
    #         humidifier.m_dot_vap_dry_out = humidifier.m_dot_vap_wet_in * humidifier.efficiency
    #         humidifier.total_mass_flow_dry_out = humidifier.m_dot_air_dry_out + humidifier.m_dot_vap_dry_out
    #
    #         # Calculate RH3
    #         RH3 = humidifier.calculate_relative_humidity(
    #             humidifier.m_dot_vap_dry_out,
    #             humidifier.m_dot_air_dry_out,
    #             humidifier.dry_air_pressure_out_Pa,
    #             humidifier.dry_air_temperature_out_K
    #         )
    #
    #         if V1 <= 0:
    #             m_dot_3 = 0.0
    #         else:
    #             m_dot_3 = humidifier.total_mass_flow_dry_out
    #
    #         # Calculate mixed RH5
    #         RH5_mixed = (m_dot_3 * RH3 + m_dot_4 * intercooler_air_liquid.RH / 100) / (m_dot_3 + m_dot_4 + 1e-6)
    #
    #         print(
    #             f"RH3: {RH3 * 100:.2f}%, RH5_mixed: {RH5_mixed * 100:.2f}%, Target: {humidifier.target_RH * 100:.2f}%")
    #
    #         # Check convergence
    #         if abs(RH5_mixed - humidifier.target_RH) < tolerance:
    #             print(f"CONVERGED on iteration {iteration}")
    #             break
    #
    #         # Adaptive valve adjustment
    #         error = RH5_mixed - humidifier.target_RH
    #         step_size = max(1, int(abs(error) * 20))
    #
    #         if error > 0:  # RH too high
    #             if V2 < 100:
    #                 V2 = min(V2 + step_size, 100)
    #             else:
    #                 V1 = max(V1 - step_size, 10)
    #         else:  # RH too low
    #             if V2 > 0:
    #                 V2 = max(V2 - step_size, 0)
    #             else:
    #                 V1 = min(V1 + step_size, 100)
    #
    #         # Verify consistency with valve characteristics
    #         expected_V1_from_flow = valve1.flow_to_opening(m_dot_2)
    #         consistency_error = abs(V1 - expected_V1_from_flow)
    #
    #         if consistency_error > 10:  # More than 10% inconsistency
    #             print(f"Valve 1 inconsistency: {consistency_error:.1f}%")
    #             # Smooth adjustment toward consistency
    #             V1 = 0.7 * V1 + 0.3 * expected_V1_from_flow
    #
    #     # Final results
    #     return {
    #         "V1": V1,
    #         "V2": V2,
    #         "m_dot_2": m_dot_2,
    #         "m_dot_3": m_dot_3,
    #         "m_dot_4": m_dot_4,
    #         "RH5_achieved": RH5_mixed,
    #         "converged": abs(RH5_mixed - humidifier.target_RH) < tolerance,
    #         "humidifier_efficiency": humidifier.efficiency * 100
    #     }

    # def solve_for_target_rh(max_iter=1000, tolerance=0.01):
    #     """
    #     Iteratively adjust V1 and V2 to achieve target RH at Point 5.
    #
    #     Returns:
    #         dict: Valve positions, mass flows, and final RH.
    #     """
    #     # Initialize
    #     V1 = 100 # % open
    #     V2 = 0  # % open
    #     m_dot_1 = dry_air_mass_flow_kg_s
    #
    #     m_dot_5_prev = 0  # Track previous iteration's m_dot_5
    #
    #     m_dot_2 = m_dot_1  # All flow through V1 initially
    #     m_dot_4 = 0.0  # No bypass flow
    #     RH5_mixed = 0.0  # Initialize to avoid reference-before-assignment
    #
    #     for _ in range(max_iter):
    #
    #         # Normalize valve openings (0-1)
    #         v1_open = V1 / 100
    #         v2_open = V2 / 100
    #
    #         # Valve flow characteristics
    #         m_dot_2 = m_dot_1 * v1_open / (v1_open + v2_open + 1e-6)
    #         # print(f"m_dot_2 : {m_dot_2 * 1000:.2f}")
    #
    #         humidifier.dry_air_mass_flow_kg_s = m_dot_2
    #         humidifier.inlet_flows = humidifier.calculate_dry_inlet_mass_flows()
    #
    #         humidifier.m_dot_air_dry_in = humidifier.inlet_flows['m_dot_air_dry_in']
    #         humidifier.m_dot_vap_dry_in = humidifier.inlet_flows['m_dot_vap_dry_in']
    #         #
    #         # print(f"DEBUG: humidifier.humidifier.m_dot_air_dry_in = {humidifier.m_dot_air_dry_in * 1000:.2f} g/s")
    #         # print(f"DEBUG: humidifier.m_dot_vap_dry_in = {humidifier.m_dot_vap_dry_in * 1000:.2f} g/s")
    #
    #         m_dot_4 = m_dot_1 - m_dot_2
    #         print(f"m_dot_4 : {m_dot_4 * 1000:.2f}")
    #
    #         # Calculate partial vapor pressure (in Pa)
    #         m_dot_4_partial_pressure_vapor_Pa = humidifier.calculate_partial_pressure(humidifier.dry_air_temperature_in_K,
    #                                                                     humidifier.dry_air_rh_in)
    #
    #         #  Calculate specific humidity (Y)
    #         m_dot_4_specific_humidity_Y = 0.622 * m_dot_4_partial_pressure_vapor_Pa / (
    #                     humidifier.dry_air_pressure_in_Pa - m_dot_4_partial_pressure_vapor_Pa)
    #
    #         # Calculate vapor mass flow rate (in g/s)
    #         m_dot_4_vap_dry_in = (m_dot_4_specific_humidity_Y / (1 + m_dot_4_specific_humidity_Y)) * m_dot_4
    #         print(f"m_dot_4_vap_dry_in : {m_dot_4_vap_dry_in* 1000:.2f}")
    #
    #         #  Calculate dry air mass flow rate (in g/s)
    #         m_dot_4_air_dry_in = m_dot_4 - m_dot_4_vap_dry_in
    #         print(f"m_dot_4_air_dry_in: {m_dot_4_air_dry_in* 1000:.2f}")
    #
    #         # Calculate total dry inlet mass flow
    #         bypass_total_mass_flow_dry_in = m_dot_4_air_dry_in + m_dot_4_vap_dry_in
    #         print(f"bypass_total_mass_flow_dry_in : {bypass_total_mass_flow_dry_in * 1000:.2f}")
    #
    #
    #         # Update humidifier wet inlet flow (depends on m_dot_air_stack_in)
    #         wet_inlet_flows = humidifier.calculate_wet_inlet_mass_flows()
    #         humidifier.m_dot_air_wet_in = wet_inlet_flows["m_dot_air_wet_in"]
    #         #
    #         # # Mass flow of liquid water from stack
    #         # stack_generated_water_mass_flow_kg_s = basic_physics.calculate_stack_water_mass_flow(current_A,
    #         #                                                                                      cellcount=360)
    #         # # print(f"stack_generated_water_mass_flow_g_s: {stack_generated_water_mass_flow_kg_s * 1000:.2f} ")
    #         #
    #         # stack_outlet_water_vapor_mass_flow_kg_s =  humidifier.m_dot_vap_dry_out +stack_generated_water_mass_flow_kg_s - 0.2 * stack_generated_water_mass_flow_kg_s
    #         # # print(f"stack_outlet_water_vapor_mass_flow_g_s: {stack_outlet_water_vapor_mass_flow_kg_s * 1000:.2f} ")
    #
    #         humidifier.m_dot_vap_wet_in =  wet_inlet_flows["m_dot_vap_wet_in"]
    #         # print(f"humidifier.m_dot_vap_wet_in: {humidifier.m_dot_vap_wet_in * 1000:.2f} ")
    #
    #         humidifier.m_dot_total_wet_in = humidifier.m_dot_vap_wet_in + humidifier.m_dot_air_wet_in
    #         # print(f"humidifier.m_dot_total_wet_in: {humidifier.m_dot_total_wet_in * 1000:.2f} ")
    #
    #         # print(f"DEBUG: humidifier.dry_air_mass_flow_kg_s = {humidifier.dry_air_mass_flow_kg_s * 1000:.2f} g/s")
    #
    #         # Compute humidifier efficiency and RH3
    #         humidifier.efficiency = humidifier.get_efficiency() / 100
    #         # print(f"DEBUG: humidifier.efficiency  = {humidifier.efficiency  * 100:.2f} ")
    #
    #
    #         # After setting vapor input
    #         print(f"DEBUG: humidifier.m_dot_vap_wet_in = {humidifier.m_dot_vap_wet_in * 1000:.2f} g/s")
    #         print(f"DEBUG: humidifier.m_dot_air_wet_in = {humidifier.m_dot_air_wet_in * 1000:.2f} g/s")
    #         print(f"DEBUG: humidifier.m_dot_total_wet_in = {humidifier.m_dot_total_wet_in * 1000:.2f} g/s")
    #
    #         # calculate dry out mass flows
    #
    #         humidifier.m_dot_air_dry_out = humidifier.m_dot_air_dry_in
    #         humidifier.m_dot_vap_dry_out = humidifier.m_dot_vap_wet_in*humidifier.efficiency
    #         humidifier.total_mass_flow_dry_out = humidifier.m_dot_air_dry_out + humidifier.m_dot_vap_dry_out
    #
    #         humidifier.m_dot_air_mix_out =  humidifier.m_dot_air_dry_out+ m_dot_4_air_dry_in
    #         humidifier.m_dot_vap_mix_out =humidifier.m_dot_vap_dry_out + m_dot_4_vap_dry_in
    #
    #
    #         print(f"DEBUG: humidifier.m_dot_vap_dry_out : {humidifier.m_dot_vap_dry_out*1000:.2f}")
    #         print(f"DEBUG: humidifier.m_dot_air_dry_out : {humidifier.m_dot_air_dry_out *1000:.2f}")
    #         print(f"DEBUG: humidifier.stack_dry_air_mass_flow_kg_s : {humidifier.stack_dry_air_mass_flow_kg_s *1000:.2f}")
    #         print(f"DEBUG: humidifier.m_dot_air_mix_out  : {humidifier.m_dot_air_mix_out  *1000:.2f}")
    #         print(f"DEBUG: humidifier.m_dot_vap_mix_out  : {humidifier.m_dot_vap_mix_out *1000:.2f}")
    #
    #         ## RH3 is returned as fraction
    #         RH3 = humidifier.calculate_relative_humidity(humidifier.m_dot_vap_dry_out,
    #                                                                 humidifier.m_dot_air_dry_out,
    #                                                                 humidifier.dry_air_pressure_out_Pa,
    #                                                                 humidifier.dry_air_temperature_out_K)
    #
    #         # After calculating RH3, add validation:
    #         print(
    #             f"RH3: {RH3 * 100:.2f}%, Temp: {humidifier.dry_air_temperature_out_K - 273.15:.2f}°C, Pressure: {humidifier.dry_air_pressure_out_Pa :.2f}Pa")
    #         if RH3 > 1.0:
    #             print("WARNING: RH3 > 100% - check humidifier calculations")
    #
    #         # print(f"DEBUG: RH3 : {RH3 *100:.2f}")
    #
    #         if V1 <= 0:  # Explicit check for closed valve
    #             m_dot_3 = 0.0  # No flow through humidifier means zero output
    #         else:
    #             m_dot_3 = humidifier.total_mass_flow_dry_out  # Only calculate if V1 > 0
    #
    #         # Verify intercooler RH is what you expect
    #         print(f"Bypass RH: {intercooler_air_liquid.RH}%")
    #
    #
    #         # 2. Compute mixed RH5, fraction
    #         RH5_mixed = humidifier.calculate_relative_humidity(humidifier.m_dot_vap_mix_out,
    #                                                                 humidifier.m_dot_air_mix_out,
    #                                                                 humidifier.dry_air_pressure_out_Pa,
    #                                                                 humidifier.dry_air_temperature_out_K)
    #
    #         # 5. Update m_dot_5
    #         m_dot_5 = m_dot_3 + m_dot_4
    #         humidifier.stack_air_mass_flow_kg_s = m_dot_5
    #
    #
    #         # print(f"humidifier.stack_air_mass_flow_kg_s: {humidifier.stack_air_mass_flow_kg_s:.2f} ")
    #         # Add these debug prints right before the convergence check:
    #         #
    #         print(f"\n=== ITERATION {_} ===")
    #         print(f"V1: {V1}%, V2: {V2}%")
    #         print(f"m_dot_2 (to humidifier): {m_dot_2 * 1000:.2f} g/s")
    #         print(f"m_dot_3 (from humidifier): {m_dot_3 * 1000:.2f} g/s")
    #         print(f"m_dot_4 (bypass): {m_dot_4 * 1000:.2f} g/s")
    #         print(f"RH3 (humidifier output): {RH3 * 100:.2f}%")
    #         print(f"RH5_mixed: {RH5_mixed * 100:.2f}%")
    #         print(f"Target RH: {humidifier.target_RH * 100:.2f}%")
    #         print(f"Error: {abs(RH5_mixed - humidifier.target_RH):.6f}")
    #         print(f"Tolerance: {tolerance}")
    #         print(f"Converged: {abs(RH5_mixed - humidifier.target_RH) < tolerance}")
    #
    #         # 4. Check convergence
    #         if abs(RH5_mixed - humidifier.target_RH) < tolerance:
    #             print(f"CONVERGED on iteration {_}")
    #             break
    #
    #
    #         # 5. Adaptive valve adjustment
    #         error = RH5_mixed - humidifier.target_RH
    #         step_size = max(1, int(abs(error) * 20))  # Larger error → bigger steps
    #
    #         if error > 0:  # RH too high
    #             if V2 < 100:
    #                 V2 = min(V2 + step_size, 100)  # Open bypass more
    #             else:
    #                 V1 = max(V1 - step_size, 10)  # Close humidifier
    #         else:  # RH too low
    #             if V2 > 0:
    #                 V2 = max(V2 - step_size, 0)  # Close bypass
    #             else:
    #                 V1 = min(V1 + step_size, 100)  # Open humidifier
    #
    #
    #     return {
    #         "V1": V1,
    #         "V2": V2,
    #         "m_dot_2": m_dot_2,
    #         "m_dot_3": humidifier.total_mass_flow_dry_out,
    #         "m_dot_4": m_dot_4,
    #         "RH5_achieved": RH5_mixed,
    #         "converged": abs(RH5_mixed - humidifier.target_RH) < tolerance,
    #         "humidifier.m_dot_vap_wet_in": humidifier.m_dot_vap_wet_in,
    #         "humidifier.m_dot_air_wet_in": humidifier.m_dot_air_wet_in,
    #     }
    #
    # result = solve_for_target_rh()
    #
    # # print(result)
    # print(f"Valve 1 position: {result['V1']}%")
    # print(f"Valve 2 position: {result['V2']}%")
    #
    # humidifier.dry_air_mass_flow_kg_s= result["m_dot_2"]
    # humidifier.m_dot_total_dry_out = result["m_dot_3"]
    # humidifier.total_mass_flow_dry_out =  result["m_dot_3"]
    # humidifier.RH_achieved =result["RH5_achieved"]
    #
    # valve_VC310.total_air_mass_flow_kg_s= result["m_dot_2"]
    # valve_VC320.total_air_mass_flow_kg_s= result["m_dot_4"]
    #
    # humidifier.efficiency = humidifier.get_efficiency() / 100
    #
    # humidifier.m_dot_vap_wet_in = humidifier.m_dot_vap_wet_in
    # humidifier.m_dot_air_wet_in = humidifier.m_dot_air_wet_in
    # humidifier.m_dot_total_wet_in = humidifier.m_dot_air_wet_in + humidifier.m_dot_vap_wet_in
    #
    # Ensure wet pressure drop is not negative
    humidifier.wet_pressure_drop = max(0, humidifier.interpolate_wet_pressure_drop())
    humidifier.wet_air_pressure_out_Pa = humidifier.wet_air_pressure_in_Pa - humidifier.wet_pressure_drop

    # humidifier.inlet_flows = humidifier.calculate_dry_inlet_mass_flows()
    #
    # humidifier.m_dot_air_dry_in= humidifier.inlet_flows['m_dot_air_dry_in']
    # humidifier.m_dot_vap_dry_in = humidifier.inlet_flows['m_dot_vap_dry_in']
    #
    # # calculate wet out mass flows
    #
    # humidifier.m_dot_air_wet_out = humidifier.m_dot_air_wet_in


    humidifier.m_dot_vap_wet_out = humidifier.m_dot_vap_wet_in - humidifier.m_dot_water_trans
    print(f"DEBUG: humidifier.m_dot_vap_wet_out : {humidifier.m_dot_vap_wet_out*1000:.2f}")

    humidifier.m_dot_total_wet_out = humidifier.m_dot_air_wet_in+ humidifier.m_dot_vap_wet_out
    print(f"DEBUG:  humidifier.m_dot_total_wet_out : { humidifier.m_dot_total_wet_out*1000:.2f}")

    # Ensure wet pressure drop is not negative
    humidifier.wet_pressure_drop = max(0, humidifier.interpolate_wet_pressure_drop())
    humidifier.wet_air_pressure_out_Pa = humidifier.wet_air_pressure_in_Pa - humidifier.wet_pressure_drop
    # humidifier.condensed_water = humidifier.calculate_condensed_water_wet_out(humidifier.efficiency)
    #
    #
    # valve_VC310.pressure_drop_pa =valve_VC310.get_pressure_drop()
    # valve_VC310.opening = result['V1']
    #
    # valve_VC320.pressure_drop_pa =valve_VC320.get_pressure_drop()
    # valve_VC320.opening =result['V2']


    # valve_VC310.pressure_drop_pa =valve_VC310.get_pressure_drop()
    # valve_VC310.opening = valve_VC310.get_valve_opening_from_map()
    #
    # valve_VC320.pressure_drop_pa =valve_VC320.get_pressure_drop()
    # valve_VC320.opening = valve_VC320.get_valve_opening_from_map()
    valve_VC320.total_air_mass_flow_kg_s = 0
    humidifier.dry_air_temperature_out_K = humidifier.calculate_dry_out_temp(humidifier.dry_air_mass_flow_kg_s, valve_VC320.total_air_mass_flow_kg_s ,inputs.temperatures_K[current_idx]["TTC7"])
    # print(f"DEBUG:  humidifier.dry_air_temperature_out_K  : { humidifier.dry_air_temperature_out_K -273.15:.2f}")

    humidifier.wet_air_temperature_out_K = humidifier.solve_wet_out_temp()
    # print(f"DEBUG: humidifier.wet_air_temperature_out_K : {humidifier.wet_air_temperature_out_K - 273.15:.2f}")




    # Instantiate the valve VC520

    valve_VC520 = BypassValve(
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

    #Calculate mass flow of water vapor given temperature, pressure, RH_out, and total mass flow.
    water_separator.rh = inputs.humidity_rh[current_idx]["RH12"]/100

    # Calculate humidity ratio (Y)
    water_separator.humidity_ratio = basic_physics.calculate_humidity_ratio(water_separator.pressure_in_Pa,water_separator.rh, water_separator.temperature_in_K)

    # Calculate vapor mass flow (m_vapor)
    water_separator.m_vapor_kg_s = (water_separator.humidity_ratio * water_separator.air_mass_flow_kg_s) / (1 + water_separator.humidity_ratio )

    # Mass flow of liquid water from stack
    water_mass_flow_kg_s  = basic_physics.calculate_stack_water_mass_flow(current_A, cellcount=360)

    water_separator.water_mass_flow_kg_s = compressor.m_vapor_kg_s + water_mass_flow_kg_s - (
                0.2 * water_mass_flow_kg_s + 0.1 * water_mass_flow_kg_s) - water_separator.m_vapor_kg_s

    if water_separator.water_mass_flow_kg_s < 0:
        water_separator.water_mass_flow_kg_s = 0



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


    turbine_map = "Iris"
    # Consider the turbine map if provided
    turbine_map = getattr(_params_turbine, "turbine_map_" + turbine_map) if turbine_map else None
    # print(f"[DEBUG] Type: {type(intercooler_air_air.coolant_mdot_in_kg_s)}")
    humidifier.target_RH = inputs.humidity_rh[current_idx]["RH8"] / 100
    # Instantiate the turbine


    # Retrieve the dynamic isentropic efficiency for the current level
    turbine_isentropic_efficiency = inputs.turbine_efficiency[current_idx][
                                "Turbine Efficiency (%)"] / 100  # Convert to decimal

    turbine = Turbine(
        mass_estimator=_mass_estimator,
        isentropic_efficiency=turbine_isentropic_efficiency,  # Turbine isentropic efficiency
        temperature_in_K=intercooler_air_air.coolant_T_out_K,
        pressure_in_Pa=water_separator.pressure_out,  # Pressure from water separator outlet
        pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC14"],  # Turbine outlet pressure for current_A
        air_mass_flow_kg_s=intercooler_air_air.coolant_mdot_in_kg_s,
        real_rpm=compressor.real_rpm,
        turbine_map=None,
        reference_ambient_conditions=(_params_turbine.reference_pressure_Pa, _params_turbine.reference_temperature_K)
    )

    turbine.temperature_in_K = intercooler_air_air.coolant_T_out_K
    # Check if turbine_temp is negative and update the turbine's temperature_in_K attribute
    if turbine.temperature_in_K < 0:
        turbine.temperature_in_K = 273
    else:
        turbine.temperature_in_K = intercooler_air_air.coolant_T_out_K


    turbine.temperature_out_K = turbine.calculate_T_out()

    turbine.power_W = turbine.calculate_power()


    compressor.DC_power_W = (compressor.power_W - turbine.power_W)/ compressor.electric_efficiency

    # Dictionary to store the results with converted units
    results = {
        "Compressor Inlet Temperature (°C)": f"{compressor.temperature_in_K - 273.15:.2f}",
        "Compressor Outlet Temperature (°C)": f"{compressor.temperature_out_K - 273.15:.2f}",
        "Compressor Inlet Pressure (bara)": f"{compressor.pressure_in_Pa / 1e5:.4f}",
        "Compressor Outlet Pressure (bara)": f"{compressor.pressure_out_Pa / 1e5:.4f}",
        "Compressor Efficiency (%)": f"{compressor.isentropic_efficiency*100:.2f}",
        "Compressor Inlet Relative Humidity (%)": f"{compressor.RH_in:.2f}",
        "Compressor Outlet Relative Humidity (%)": f"{compressor.RH_out:.2f}",
        "Compressor Air Mass Flow Rate (g/s)": f"{compressor.air_mass_flow_kg_s * 1000:.2f}",
        "Compressor Power (kW)": f"{compressor.power_W / 1000:.2f}",
        "DC  Input Power (kW)": f"{compressor.DC_power_W / 1000:.2f}",

        "Intercooler Air-Air Primary(Warm) Inlet Temperature": f"{intercooler_air_air.primary_Temperature_in_K - 273.15:.2f} °C",
        "Intercooler Air-Air Primary(Warm) Outlet Temperature": f"{intercooler_air_air.primary_temperature_out_K - 273.15:.2f} °C",
        # "Intercooler Air-Air Primary(Warm) Temperature Difference": f"{intercooler_air_air.primary_deltaT:.2f} K",  # No conversion needed
        "Intercooler Air-Air Primary(Warm) Pressure Drop": f"{intercooler_air_air.primary_pressure_drop / 1e5:.4f} bara",
        "Intercooler Air-Air Primary(Warm) Outlet Pressure": f"{intercooler_air_air.primary_pressure_out_Pa / 1e5:.2f} bara",
        "Intercooler Air-Air Primary(Warm) Heat Transfer": f"{intercooler_air_air.primary_Qdot_W / 1000:.2f} kW",
        # "Intercooler Air-Air Primary(Warm) Mechanical Power Required(kW)": f"{intercooler_air_air.mechanical_power / 1000:.2f}",

        "Intercooler Air-Air Secondary(Cold) Inlet Temperature": f"{intercooler_air_air.coolant_T_in_K - 273.15:.2f} °C",
        "Intercooler Air-Air Secondary(Cold) Outlet Temperature": f"{intercooler_air_air.coolant_T_out_K- 273.15:.2f} °C",
        # "Intercooler Air-Air Secondary(Cold) Temperature Difference": f"{ intercooler_air_air.coolant_deltaT:.2f} K",  # No conversion needed
        "Intercooler Air-Air Secondary(Cold)  Pressure Drop": f"{intercooler_air_air.coolant_pressure_drop / 1e5:.4f} bara",
        "Intercooler Air-Air Secondary(Cold)  Outlet Pressure": f"{intercooler_air_air.coolant_p_out_Pa / 1e5:.2f} bara",
        "Intercooler Air-Air Secondary(Cold)  Heat Transfer": f"{intercooler_air_air.coolant_Qdot_W/ 1000:.2f} kW",

        "Intercooler Air-Liquid Secondary(Warm) Inlet Temperature (°C)": f"{intercooler_air_liquid.primary_Temperature_in_K - 273.15:.2f}",
        "Intercooler Air-Liquid Secondary(Warm) Outlet Temperature (°C)": f"{intercooler_air_liquid.primary_Temperature_out_K- 273.15:.2f}",
        # "Intercooler Air-Liquid Primary(Warm) Temperature Difference (K)": f"{intercooler_air_liquid.deltaT:.2f}",
        "Intercooler Air-Liquid Primary(Warm) Pressure Drop (bara)": f"{intercooler_air_liquid.pressure_drop / 1e5:.4f}",
        "Intercooler Air-Liquid Primary(Warm) Outlet Pressure (bara)": f"{intercooler_air_liquid.primary_pressure_out_Pa / 1e5:.2f}",
        "Intercooler Air-Liquid Primary(Warm) Heat Transfer (kW)": f"{intercooler_air_liquid.primary_Qdot_W / 1000:.2f}",
        "Intercooler Air-Liquid Primary(Warm) Outlet Relative Humidity (%)": f"{intercooler_air_liquid.RH:.2f}",
        # "Intercooler Air-Liquid Primary(Warm) Mechanical Power Required(kW)": f"{intercooler_air_liquid.mechanical_power / 1000:.2f}",

        "Air Filter Pressure Drop": f"{air_filter.pressure_drop / 1e5:.5f} bara",


        # "Humidifier Total Dry Inlet Mass Flow (g/s)": f"{humidifier.dry_air_mass_flow_kg_s * 1000:.2f}",
        # "Humidifier  Air Inlet Dry Mass Flow (g/s)": f"{humidifier.m_dot_air_dry_in * 1000:.2f}",
        # "Humidifier  Vapor Inlet Dry Mass Flow (g/s)": f"{humidifier.m_dot_vap_dry_in * 1000:.2f}",
        #
        # "Humidifier Total Dry Outlet Mass Flow (g/s)": f"{humidifier.m_dot_total_dry_out * 1000:.2f}",
        # "Humidifier  Dry Air Outlet Mass Flow (g/s)": f"{humidifier.m_dot_air_dry_in * 1000:.2f}",
        # "Humidifier  Vapor Outlet Mass Flow (g/s)": f"{humidifier.m_dot_vap_dry_out * 1000:.2f}",
        #
        # "Humidifier  Dry Air Inlet Temperature": f"{humidifier.dry_air_temperature_in_K - 273.15:.2f} °C",
        # "Humidifier  Dry Air Outlet Temperature": f"{humidifier.dry_air_temperature_out_K- 273.15:.2f} °C",
        # #
        # # "Humidifier Water Transfer (g/s)": f"{humidifier.m_dot_water_trans * 1000:.2f}",
        # # "Humidifier Efficiency (%)": f"{humidifier.efficiency * 100:.2f}",
        #
        # "Humidifier Total Wet Inlet Mass Flow (g/s)": f"{humidifier.m_dot_total_wet_in * 1000:.2f}",
        # "Humidifier  Air Inlet Wet Mass Flow (g/s)": f"{humidifier.m_dot_air_wet_in * 1000:.2f}",
        # "Humidifier  Vapor Inlet Wet Mass Flow (g/s)": f"{humidifier.m_dot_vap_wet_in * 1000:.2f}",
        #
        # "Humidifier Wet Air Outlet Pressure (bara)": f"{humidifier.wet_air_pressure_out_Pa / 1e5:.4f}",
        # "Humidifier Total Wet Outlet Mass Flow (g/s)": f"{humidifier.m_dot_total_wet_out * 1000:.2f}",
        #
        # "Humidifier  Wet Air Inlet Temperature": f"{humidifier.wet_air_temperature_in_K - 273.15:.2f} °C",
        # "Humidifier  Wet Air Outlet Temperature": f"{humidifier.wet_air_temperature_out_K - 273.15:.2f} °C",

        # "Bypass Valve VC320 Mass Flow (g/s)": f"{valve_VC320.total_air_mass_flow_kg_s* 1000:.2f}",
        # "Bypass Valve VC320 Pressure Drop (bara)": f"{valve_VC520.pressure_drop_pa / 1e5:.4f}",
        # "Bypass Valve VC320  %Opening": f"{valve_VC320.opening:.2f}",
        # "Block Valve VC310  %Opening": f"{valve_VC310.opening:.2f}",
        #
        # "Stack Inlet Desired Relative Humidity (%)": f"{humidifier.target_RH*100:.2f}",
        #
        # "Stack Inlet Actual Relative Humidity (%)": f"{humidifier.RH_achieved*100:.2f}",

        "Stack Inlet Dry Air Mass Flow (g/s)": f"{humidifier.m_dot_air_dry_in * 1000:.2f}",

        "Stack Inlet Vapor Mass Flow (g/s)": f"{humidifier.m_dot_vap_dry_out * 1000:.2f}",

        "Stack Inlet Total Mass Flow (g/s)": f"{humidifier.m_dot_total_dry_out * 1000:.2f}",

        "Stack depleted oxygen(g/s)": f"{depleted_o2*1000:.2f}",

        "Stack Outlet Dry Air Mass Flow (g/s)": f"{humidifier.m_dot_air_wet_in * 1000:.2f}",

        "Stack Outlet Vapor Mass Flow (g/s)": f"{humidifier.m_dot_vap_wet_in * 1000:.2f}",

        "Stack Outlet Total Mass Flow (g/s)": f"{humidifier.m_dot_total_wet_in * 1000:.2f}",

        "Stack Outlet RH (%)": f"{humidifier.wet_air_rh_in:.2f}",

        # "Valve VC520 Pressure Drop (bara)": f"{valve_VC520.pressure_drop_pa / 1e5:.4f}",
        # "Valve VC520  Outlet Pressure (bara)": f"{valve_VC520.pressure_output_pa / 1e5:.4f}",
        #
        # "Water Separator Inlet Liquid Water Mass Flow (g/s)": f"{water_separator.water_mass_flow_kg_s* 1000:.2f}",
        #
        # "Water Separator Pressure Drop (bara)": f"{water_separator.pressure_drop / 1e5:.4f}",
        # "Water Separator Outlet Pressure (bara)": f"{water_separator.pressure_out / 1e5:.4f}",
        # "Water Separator Mass Flow Rate (g/s)": f"{intercooler_air_air.coolant_mdot_in_kg_s * 1000:.2f}",

        "Turbine Inlet Temperature (°C)": f"{turbine.temperature_in_K - 273.15:.2f}",
        "Turbine Outlet Temperature (°C)": f"{turbine.temperature_out_K - 273.15:.2f}",
        "Turbine Inlet Pressure (bara)": f"{turbine.pressure_in_Pa / 1e5:.4f}",
        "Turbine Outlet Pressure (bara)": f"{turbine.pressure_out_Pa / 1e5:.4f}",
        "Turbine Efficiency (%)": f"{turbine.isentropic_efficiency * 100:.2f}",
        "Turbine Power (kW)": f"{turbine.power_W / 1000:.6f}",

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
    output_file = "HTEkpo_FL0_21Aug.xlsx"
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

# if __name__ == "__main__":
#     # Load inputs from cathode_model_run
#     inputs = cathode_model_run.Input()
#
#     # Specify the current level for the simulation (e.g., 50 A)
#     current_A =1000
#
# # Change this value to simulate for a specific current
#
#     # Run the simulation for the specified current level
#     results = simulate_cathode_architecture(flight_level=120, inputs=inputs, current_A=current_A)
#
#     # Add current_A to the results dictionary
#     results = {"Current (A)": f"{current_A} A", **results}
#
#     # Display results in column format
#     print("\nSimulation Results :")
#     print("-" * 50)
#     for key, value in results.items():
#         print(f"{key:<40}: {value}")
#     print("-" * 50)


