"""
Simulates the behavior of a cathode air supply system for a fuel cell at a given flight level.
The function models the performance of components like compressors, intercoolers, humidifiers,
and turbines, calculating key outputs such as temperature, pressure, humidity, and power.
"""

# System Architecture

# Import custom classes and functions
import pandas as pd
from Components.compressor import Compressor
from Components.heat_exchanger import Intercooler
from Components.filter import FuelCellAirFilter
from Components.moist_exchanger import Humidifier
from Components.valve import Valve
from Components.water_separator import WaterSeparator
from Components.turbine import Turbine
from basic_physics import compute_air_mass_flow, compute_reacted_o2_mass_flow_kg_s, icao_atmosphere
import cathode_model_run


# Function to simulate the architecture
def simulate_cathode_architecture(flight_level, inputs, current_A, cellcount=455, compressor_map = None, turbine_map = None):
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
    _params_compressor = cathode_model_run.CompressorParameters()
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
    # Calculate the oxygen mass flow rate consumed in the stack
    depleted_o2 = compute_reacted_o2_mass_flow_kg_s(current_A=current_A, cellcount=cellcount)

    current_idx = inputs.stack_current_levels.index(current_A)
    
    # Consider the compressor map if provided
    compressor_map = getattr(_params_compressor, "compressor_map_" + compressor_map) if compressor_map else None
    # Consider the compressor map if provided
    turbine_map = getattr(_params_turbine, "turbine_map_" + turbine_map) if turbine_map else None

    compressor = Compressor(
        mass_estimator=_mass_estimator,
        isentropic_efficiency=_params_compressor.isentropic_efficiency,
        electric_efficiency=_params_compressor.electric_efficiency,
        air_mass_flow_kg_s=dry_air_mass_flow_kg_s,
        temperature_in_K=inputs.temperatures_K[current_idx]["TTC1"],  # Use temperature for the current
        pressure_in_Pa=inputs.pressures_Pa[current_idx]["PTC1"],  # Use pressure for the current
        pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC2"],  # Use pressure for the current
        compressor_map=compressor_map # choose between "compressor_map_VSEC15,compressor_map_Scalable"
    )

    # Initialize iterative loop variables for convergence
    tolerance = 1e-3
    max_iterations = 50
    iteration = 0
    converged = False

    # Initial guess for intercooler outlet pressure
    intercooler_air_liquid_primary_p_out_Pa = inputs.pressures_Pa[current_idx]["PTC4"]
    air_filter_pressure_out_Pa = inputs.pressures_Pa[current_idx]["PTC4"]

    while not converged and iteration < max_iterations:
        iteration += 1

        # Step 1: Calculate compressor outlet temperature based on current outlet pressure
        compressor.temperature_out_K = compressor.calculate_T_out()
        # Instantiate the intercooler
        intercooler_air_liquid = Intercooler(
            efficiency=_params_intercooler.efficiency,
            effectiveness=_params_intercooler.effectiveness,
            primary_fluid="Air",
            coolant_fluid="INCOMP::MEG-50%",
            primary_p_in_Pa=compressor.pressure_out_Pa,  # Compressor outlet pressure
            primary_T_in_K=compressor.temperature_out_K,  # Compressor outlet temperature
            primary_T_out_K=inputs.temperatures_K[current_idx]["TTC4"],  # Temperature after air-liquid intercooler
            primary_mdot_in_kg_s=compressor.air_mass_flow_kg_s,  # Mass flow from compressor
            coolant_mdot_in_kg_s=_params_intercooler.coolant_mdot_in_kg_s,  # Coolant mass flow rate
            coolant_T_in_K=inputs.temperatures_K[current_idx]["TTC5"]  # Coolant inlet temperature (if defined as TTC5)
        )

        # Use the current estimate of pout to calculate mean pressure and temperature
        intercooler_air_liquid.primary_p_out_Pa = intercooler_air_liquid_primary_p_out_Pa

        intercooler_air_liquid.mean_p_in_Pa = (
                                                      intercooler_air_liquid.primary_p_in_Pa + intercooler_air_liquid.primary_p_out_Pa
                                              ) / 2
        intercooler_air_liquid.mean_T_in_K = (
                                                     intercooler_air_liquid.primary_T_in_K + intercooler_air_liquid.primary_T_out_K
                                             ) / 2

        # Calculate intercooler pressure drop
        intercooler_air_liquid.pressure_drop = intercooler_air_liquid.get_interpolated_pressure_drop(
            intercooler_air_liquid.mean_T_in_K, intercooler_air_liquid.mean_p_in_Pa
        )
        if intercooler_air_liquid.pressure_drop < 0:
            intercooler_air_liquid.pressure_drop = 0

        # Step 3: Set up the air filter with the latest calculated pressure out
        air_filter = FuelCellAirFilter(
            air_mass_flow_kg_s=intercooler_air_liquid.primary_mdot_in_kg_s,
            temperature_in_K=intercooler_air_liquid.primary_T_out_K,
            pressure_in_Pa=intercooler_air_liquid_primary_p_out_Pa,  # Set inlet pressure here
            temperature_out_K=intercooler_air_liquid.primary_T_out_K,
            relative_humidity=_params_humidifier.dry_air_rh_in,
            pressure_out_Pa=air_filter_pressure_out_Pa  # Initialize with current value
        )

        # Calculate and update the air filter pressure drop
        air_filter.pressure_drop = air_filter.get_pressure_drop()
        if air_filter.pressure_drop < 0:
            air_filter.pressure_drop = 0
        air_filter_pressure_out_Pa = air_filter.pressure_in_Pa - air_filter.pressure_drop

        # Determine the index for the current_A in stack_current_levels
        current_idx = inputs.stack_current_levels.index(current_A)

        # Determine the index for the current_A in stack_current_levels
        current_idx = inputs.stack_current_levels.index(current_A)

        # Instantiate the humidifier
        humidifier = Humidifier(
            dry_air_mass_flow_kg_s=intercooler_air_liquid.primary_mdot_in_kg_s,  # Mass flow from intercooler
            o2_mass_flow_rate=depleted_o2,  # Oxygen mass flow rate
            dry_air_temperature_in_K=intercooler_air_liquid.primary_T_out_K,  # Temperature after intercooler
            dry_air_rh_in=_params_humidifier.dry_air_rh_in,  # Relative humidity of dry air inlet
            dry_air_temperature_out_K=inputs.temperatures_K[current_idx]["TTC7"], # Dry air outlet temperature for current_A
            dry_air_pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC7"],  # Dry air pressure after humidifier
            wet_air_temperature_in_K=inputs.temperatures_K[current_idx]["TTC9"],# Wet air inlet temperature for current_A
            wet_air_pressure_in_Pa=inputs.pressures_Pa[current_idx]["PTC9"],  # Wet air inlet pressure for current_A
            wet_air_rh_in=_params_humidifier.dry_air_rh_in,  # Relative humidity of wet air inlet
            wet_air_temperature_out_K=inputs.temperatures_K[current_idx]["TTC10"]# Wet air outlet temperature for current_A
        )

        humidifier.dry_mass_flow_slpm = humidifier.convert_kg_s_to_slpm(humidifier.dry_air_mass_flow_kg_s)
        humidifier.wet_air_pressure_out_Pa = humidifier.wet_air_pressure_in_Pa - humidifier.interpolate_wet_pressure_drop()
        humidifier.dry_air_pressure_in_Pa = humidifier.dry_air_pressure_out_Pa + humidifier.interpolate_dry_pressure_drop()
        humidifier.efficiency = humidifier.get_efficiency()

        # Step 5: Calculate new compressor outlet pressure based on humidifier's dry air inlet pressure
        new_compressor_pressure_out_Pa = (
                humidifier.dry_air_pressure_out_Pa +
                humidifier.interpolate_dry_pressure_drop() +
                air_filter.pressure_drop +
                intercooler_air_liquid.pressure_drop
        )

        # Update intercooler outlet pressure and air filter outlet pressure
        intercooler_air_liquid_primary_p_out_Pa = humidifier.dry_air_pressure_in_Pa + air_filter.pressure_drop
        air_filter_pressure_out_Pa = humidifier.dry_air_pressure_in_Pa

        # Step 6: Check convergence
        if abs(compressor.pressure_out_Pa - new_compressor_pressure_out_Pa) < tolerance:
            converged = True
        else:
            compressor.pressure_out_Pa = new_compressor_pressure_out_Pa  # Update for next iteration

    if not converged:
        print("Warning: Solution did not converge within the maximum number of iterations")

    # Proceed with calculations using final conditions
    compressor_power_W = compressor.calculate_power()
    if compressor_map is None:
        compressor_rpm = 10000
        print("No compressor map provided. Set default turbine rpm=10000")
    else:
        compressor_rpm = round(compressor._interpolate_rpm())
        print("Compressor rpm:",compressor_rpm)

    # Instantiate the intercooler
    intercooler_air_liquid = Intercooler(
        efficiency=_params_intercooler.efficiency,
        effectiveness=_params_intercooler.effectiveness,
        primary_fluid="Air",
        coolant_fluid="INCOMP::MEG-50%",
        primary_p_in_Pa=compressor.pressure_out_Pa,  # Compressor outlet pressure
        primary_T_in_K=compressor.temperature_out_K,  # Compressor outlet temperature
        primary_T_out_K=inputs.temperatures_K[current_idx]["TTC4"],  # Temperature after air-liquid intercooler
        primary_mdot_in_kg_s=compressor.air_mass_flow_kg_s  # Mass flow rate from compressor
    )



    # Use the final stored outlet pressure from the iteration
    intercooler_air_liquid.primary_p_out_Pa = intercooler_air_liquid_primary_p_out_Pa


    intercooler_air_liquid.mean_p_in_Pa = (intercooler_air_liquid.primary_p_in_Pa + intercooler_air_liquid.primary_p_out_Pa) / 2
    intercooler_air_liquid.mean_T_in_K = (intercooler_air_liquid.primary_T_in_K + intercooler_air_liquid.primary_T_out_K) / 2

    # Calculate the pressure drop
    intercooler_air_liquid.pressure_drop = intercooler_air_liquid.get_interpolated_pressure_drop(intercooler_air_liquid.mean_T_in_K,
                                            intercooler_air_liquid.mean_p_in_Pa)
    if intercooler_air_liquid.pressure_drop < 0:
        intercooler_air_liquid.pressure_drop = 0

    intercooler_air_liquid.deltaT = intercooler_air_liquid.primary_T_in_K - intercooler_air_liquid.primary_T_out_K

    intercooler_air_liquid.coolant_temperature_in_K = intercooler_air_liquid.calculate_coolant_T_in()

    intercooler_air_liquid.primary_Qdot_W = intercooler_air_liquid.calculate_heat_flux()

    # Instantiate the air filter
    air_filter = FuelCellAirFilter(
        air_mass_flow_kg_s=intercooler_air_liquid.primary_mdot_in_kg_s,  # Mass flow rate from intercooler
        temperature_in_K=intercooler_air_liquid.primary_T_out_K,  # Temperature after intercooler
        temperature_out_K=inputs.temperatures_K[current_idx]["TTC5"],  # Temperature after air filter
        pressure_in_Pa=intercooler_air_liquid.primary_p_out_Pa,  # Pressure from intercooler outlet
        pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC5"],  # Pressure after air filter
        relative_humidity=_params_humidifier.dry_air_rh_in  # Relative humidity
    )

    # Calculate pressure drop based on initial or updated conditions
    air_filter.pressure_drop = air_filter.get_pressure_drop()
    if air_filter.pressure_drop < 0:
        air_filter.pressure_drop = 0

    # Instantiate the humidifier
    humidifier = Humidifier(
        dry_air_mass_flow_kg_s=intercooler_air_liquid.primary_mdot_in_kg_s,  # Mass flow rate from intercooler
        o2_mass_flow_rate=depleted_o2,  # Oxygen mass flow rate
        dry_air_temperature_in_K=intercooler_air_liquid.primary_T_out_K,  # Temperature after intercooler
        dry_air_rh_in=_params_humidifier.dry_air_rh_in,  # Relative humidity of dry air inlet
        dry_air_temperature_out_K=inputs.temperatures_K[current_idx]["TTC7"],  # Dry air outlet temperature
        dry_air_pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC7"],  # Dry air pressure after humidifier
        wet_air_temperature_in_K=inputs.temperatures_K[current_idx]["TTC9"],  # Wet air inlet temperature
        wet_air_pressure_in_Pa=inputs.pressures_Pa[current_idx]["PTC9"],  # Wet air inlet pressure
        wet_air_rh_in=_params_humidifier.dry_air_rh_in,  # Relative humidity of wet air inlet
        wet_air_temperature_out_K=inputs.temperatures_K[current_idx]["TTC10"]  # Wet air outlet temperature
    )

    # Convert dry air mass flow rate from kg/s to standard liters per minute
    humidifier.dry_mass_flow_slpm = humidifier.convert_kg_s_to_slpm(dry_air_mass_flow_kg_s)
    humidifier.wet_air_pressure_out_Pa = humidifier.wet_air_pressure_in_Pa - humidifier.interpolate_wet_pressure_drop()
    humidifier.dry_air_pressure_in_Pa = humidifier.dry_air_pressure_out_Pa + humidifier.interpolate_dry_pressure_drop()

    # Calculate the humidifier's dry and wet inlet mass flows
    humidifier.drymassin = humidifier.calculate_dry_inlet_mass_flows()
    humidifier.wetmassin = humidifier.calculate_wet_inlet_mass_flows()

    humidifier.initial_efficiency  = humidifier.get_efficiency()
    humidifier.target_RH = inputs.humidity_rh[current_idx]["RH8"]
    ##TODO change target rh to a variable
    # Calculate target vapor transfer to achieve desired RH at Point 8
    target_vapor_transfer_kg_s = humidifier.calculate_target_vapor_transfer(
        inputs.temperatures_K[current_idx]["TTC8"],  # Temperature corresponding to current_A
        humidifier.target_RH  # Target relative humidity
    )

    def iterate_for_mixed_RH():
        current_efficiency = 0.35  # Initial efficiency
        tolerance = 0.01  # Convergence tolerance for RH
        max_iterations = 50  # Limit to avoid infinite loops

        RH_mix = 0  # Default value for RH_mix
        efficiency_from_map = 0  # Default value for efficiency_from_map
        m_dot_vap_dry_out = 0  # Default value for vapor dry out
        updated_vapor_dry_out_kg_s = 0  # Default updated vapor dry out mass flow
        RH_vapor_dry_out = 0  # Default RH for vapor dry out
        Valve_vapor_out_kg_s = 0  # Default valve vapor mass flow
        Valve_air_flow_kg_s = 0  # Default valve air flow mass flow
        Valve_total_flow_kg_s = 0  # Default valve total flow mass flow

        for iteration in range(max_iterations):
            #Calculate vapor dry out based on current efficiency
            m_dot_vap_dry_out = current_efficiency * humidifier.wetmassin[
                'm_dot_vap_wet_in']  # Efficiency = vapor dry out / vapor wet in

            target_vapor_transfer_kg_s = humidifier.calculate_target_vapor_transfer(
                inputs.temperatures_K[current_idx]["TTC8"],  # Temperature corresponding to current_A
                humidifier.target_RH  # Target relative humidity
            )
            # Calculate Valve vapor mass flow using mass balance
            Valve_vapor_out_kg_s = max(0, target_vapor_transfer_kg_s - m_dot_vap_dry_out)  # Prevent negative valve vapor flow
            #print("Valve_vapor_out_kg_s:", Valve_vapor_out_kg_s)

            # Calculate Valve air mass flow (using RH, T, P, vapor mass flow)
            Valve_partial_pressure_vapor_Pa = humidifier.calculate_partial_pressure(
                humidifier.dry_air_temperature_out_K, humidifier.dry_air_rh_in)
            Valve_Y_out = (0.622 * Valve_partial_pressure_vapor_Pa) / (
                    humidifier.dry_air_pressure_out_Pa - Valve_partial_pressure_vapor_Pa)  # Specific humidity for Flow 2
            Valve_air_flow_kg_s = Valve_vapor_out_kg_s / Valve_Y_out  # Air mass flow for Flow 2

            #  Calculate total flow for Flow 2 (air + vapor)
            Valve_total_flow_kg_s = Valve_air_flow_kg_s + Valve_vapor_out_kg_s

            #  Update dry air mass flow for Dry In (given total mass flow for Dry In)
            humidifier.dry_air_mass_flow_kg_s = intercooler_air_liquid.primary_mdot_in_kg_s - Valve_total_flow_kg_s

            dryin_partial_pressure_vapor_Pa = humidifier.calculate_partial_pressure(
                humidifier.dry_air_temperature_in_K, humidifier.dry_air_rh_in)
            dryin_Y_out = (0.622 * dryin_partial_pressure_vapor_Pa) / (
                    humidifier.dry_air_pressure_in_Pa - dryin_partial_pressure_vapor_Pa)

            m_dot_vapor_dry_in = dryin_Y_out * humidifier.dry_air_mass_flow_kg_s

            m_dot_air_dry_in = humidifier.dry_air_mass_flow_kg_s - m_dot_vapor_dry_in

            # Step 7: Get updated efficiency from the map based on air flow
            efficiency_from_map = humidifier.get_efficiency() / 100  # Efficiency based on air flow
            updated_vapor_dry_out_kg_s = efficiency_from_map * humidifier.wetmassin['m_dot_vap_wet_in']

            # Step 8: Calculate RH for vapor dry out
            Y_vapor_dry_out = updated_vapor_dry_out_kg_s / m_dot_air_dry_in  # Specific humidity

            # Step 9: Calculate partial vapor pressure (P_vapor) for vapor dry out
            P_vapor_dry_out = (Y_vapor_dry_out * humidifier.dry_air_pressure_out_Pa) / (
                    0.622 + Y_vapor_dry_out)  # in Pa

            # Step 10: Calculate RH for vapor dry out
            P_sat = humidifier.calculate_saturation_pressure(humidifier.dry_air_temperature_out_K)
            RH_vapor_dry_out = (P_vapor_dry_out / P_sat) * 100  # RH for vapor dry out

            # Step 11: Update RH for the mix (mass balance of vapor and air)
            total_vapor_kg_s = m_dot_vap_dry_out + Valve_vapor_out_kg_s
            total_air_kg_s = m_dot_air_dry_in + Valve_air_flow_kg_s
            Y_mix = total_vapor_kg_s / total_air_kg_s
            P_vapor_mix = (Y_mix * humidifier.dry_air_pressure_out_Pa) / (0.622 + Y_mix)
            RH_mix = (P_vapor_mix / P_sat) * 100  # RH for the mix

            # Check if the mix RH is close enough to the target (convergence condition)
            if abs(RH_mix - humidifier.target_RH) < tolerance:
                print(f"Converged to target RH {humidifier.target_RH}% after {iteration + 1} iterations.")
                break

            # Update the efficiency for the next iteration
            current_efficiency = 0.5 * current_efficiency + 0.5 * efficiency_from_map


        # Return the calculated values, including updated humidifier parameters
        return RH_mix, efficiency_from_map, Valve_total_flow_kg_s, humidifier.dry_air_mass_flow_kg_s, RH_vapor_dry_out

    # Call the iterate_for_mixed_RH function to get the updated humidifier parameters and RH
    RH_mix, efficiency_from_map, Valve_vapor_out_kg_s, humidifier.dry_air_mass_flow_kg_s, RH_vapor_dry_out = iterate_for_mixed_RH()
    humidifier.efficiency = efficiency_from_map
    humidifier.dry_air_mass_flow_kg_s = humidifier.dry_air_mass_flow_kg_s  # Use updated dry air mass flow
    humidifier.m_dot_water_trans = humidifier.calculate_water_transfer_rate(humidifier.efficiency)
    humidifier.wetmassout = humidifier.calculate_wet_outlet_mass_flows(humidifier.efficiency)

    # Calculate bypass flow
    humidifier.total_mass_flow_dry_in_kg_s = humidifier.drymassin["total_mass_flow_dry_in"]
    #print("humidifier.total_mass_flow_dry_in_kg_s:", humidifier.total_mass_flow_dry_in_kg_s)
    humidifier.total_mass_flow_wet_out_kg_s = humidifier.wetmassout["total_mass_flow_wet_out"]
    bypass_mass_flow_kg_s = intercooler_air_liquid.primary_mdot_in_kg_s - humidifier.total_mass_flow_dry_in_kg_s

    # Instantiate the valve
    valve = Valve(
        total_air_mass_flow_kg_s=bypass_mass_flow_kg_s,  # Bypass air mass flow
        pressure_input_pa=humidifier.dry_air_pressure_in_Pa,  # Humidifier dry air inlet pressure
        pressure_output_pa=inputs.pressures_Pa[current_idx]["PTC8"]  # Valve outlet pressure for the current stack level
    )

    # Find the valve opening percentage for the desired bypass flow
    valve_position = valve.get_valve_opening_from_map()

    # Instantiate the water separator with the humidifier's wet outlet conditions
    # Instantiate the water separator
    water_separator = WaterSeparator(
        air_mass_flow_kg_s=humidifier.total_mass_flow_wet_out_kg_s,
        temperature_in_K=humidifier.wet_air_temperature_out_K,
        pressure_in_Pa=humidifier.wet_air_pressure_out_Pa,
        relative_humidity=humidifier.calculate_relative_humidity_outlet_wet(humidifier.efficiency)
    )
    water_separator.pressure_drop = water_separator.get_pressure_drop()
    water_separator.pressure_out = water_separator.pressure_in_Pa - water_separator.pressure_drop
    # Instantiate the turbine
    
    turbine = Turbine(
        mass_estimator=_mass_estimator,
        isentropic_efficiency=_params_turbine.isentropic_efficiency,  # Turbine isentropic efficiency
        temperature_in_K=inputs.temperatures_K[current_idx]["TTC10"],  # Turbine inlet temperature for current_A
        pressure_in_Pa=water_separator.pressure_out,  # Pressure from water separator outlet
        pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC14"],  # Turbine outlet pressure for current_A
        air_mass_flow_kg_s=humidifier.wetmassout["total_mass_flow_wet_out"],  # Wet outlet mass flow from humidifier
        turbine_krpm=compressor_rpm, turbine_map=turbine_map
    )

    # Calculate turbine output temperature, efficiency, and power
    turbine.temperature_out_K = turbine.calculate_T_out()
    print("Turbine ER:", turbine.pressure_in_Pa/inputs.pressures_Pa[current_idx]["PTC14"])
    #turbine_power_W = turbine.calculate_power()
    if turbine_map is not None:
        turbine_power_W,turbine_efficiency,turbine_nozzle = turbine.calculate_power_by_map()
        if turbine_nozzle == 0 or turbine_efficiency == 0:
            print("turbine operating point out of turbine map")
    else:
        turbine_power_W = turbine.calculate_power()
        turbine_efficiency = _params_turbine.isentropic_efficiency
        turbine_nozzle = 0
    # Dictionary to store the results with converted units
    results = {
        "Compressor Inlet Temperature": f"{compressor.temperature_in_K - 273.15:.2f} °C",
        "Compressor Outlet Temperature": f"{compressor.temperature_out_K - 273.15:.2f} °C",
        "Compressor Inlet Pressure": f"{compressor.pressure_in_Pa/ 1e5:.2f} bara",
        "Compressor Outlet Pressure": f"{compressor.pressure_out_Pa / 1e5:.2f} bara",
        "Compressor Power": f"{compressor_power_W / 1000:.2f} kW",
        "Compressor Air Mass Flow Rate": f"{compressor.air_mass_flow_kg_s * 1000:.2f} g/s",


        "Intercooler Air-Liquid Primary(Warm) Temperature Difference": f"{intercooler_air_liquid.deltaT:.2f} K",
        "Intercooler Air-Liquid Primary(Warm) Pressure Drop": f"{intercooler_air_liquid.pressure_drop / 1e5:.4f} bara",
        "Intercooler Air-Liquid Primary(Warm) Outlet Pressure": f"{intercooler_air_liquid.primary_p_out_Pa / 1e5:.2f} bara",
        "Intercooler Air-Liquid Primary(Warm) Heat Transfer": f"{intercooler_air_liquid.primary_Qdot_W/ 1000:.2f} kW",
        "Intercooler Air-Liquid Secondary(Cold) Inlet Temperature": f"{intercooler_air_liquid.coolant_temperature_in_K - 273.15:.2f} °C",

        "Air Filter Pressure Drop": f"{air_filter.pressure_drop / 1e5:.4f} bara",

        "Humidifier Dry Air Inlet Pressure": f"{humidifier.dry_air_pressure_in_Pa / 1e5:.2f} bara",
        "Humidifier Wet Air Outlet Pressure": f"{humidifier.wet_air_pressure_out_Pa / 1e5:.2f} bara",
        "Humidifier Total Dry Outlet Mass Flow": f"{humidifier.dry_air_mass_flow_kg_s * 1000:.2f} g/s",
        "Humidifier Water Transfer": f"{humidifier.m_dot_water_trans * 1000:.2f} g/s",
        "Humidifier Efficiency": f"{humidifier.efficiency*100:.2f} %",
        "Humidifier Total Wet Outlet Mass Flow": f"{humidifier.wetmassout['total_mass_flow_wet_out'] * 1000:.2f} g/s",
        "Valve Bypass Flow": f"{bypass_mass_flow_kg_s * 1000:.2f} g/s",
        "Valve Position": f"{valve_position:.2f} %",

        "Water Separator Pressure Drop": f"{water_separator.pressure_drop / 1e5:.4f} bara",
        "Water Separator Outlet Pressure": f"{water_separator.pressure_out / 1e5:.2f} bara",

        "Turbine Inlet Temperature": f"{turbine.temperature_in_K - 273.15:.2f} °C",
        "Turbine Outlet Temperature": f"{turbine.temperature_out_K - 273.15:.2f} °C",
        "Turbine Power": f"{turbine_power_W / 1000:.2f} kW",
        "Turbine Efficiency": f"{turbine_efficiency * 100:.2f} %",
        
        "Turbine Nozzle Position": f"{turbine_nozzle:.2f}",
        "Net Power": f"{(compressor_power_W - turbine_power_W) / 1000:.2f} kW",
    }

    # Return the results dictionary
    return results


if __name__ == "__main__":
    # Load inputs from cathode_model_run
    inputs = cathode_model_run.Input()

    # Initialize a list to store results for all current levels
    all_results = []

    # Loop over each stack current level
    for idx, current_A in enumerate(inputs.stack_current_levels):
        # Run the simulation for the current level
        #available Maps: None,VSEC15
        results = simulate_cathode_architecture(flight_level=0, inputs=inputs, current_A=current_A, compressor_map="VSEC15", turbine_map = "VSEC15")

        # Add current_A to the results dictionary and reorder to make it the first column
        results = {"Current (A)": current_A, **results}

        # Append to the list of results
        all_results.append(results)

    # Convert results to a DataFrame for better presentation
    df = pd.DataFrame(all_results)
    print(df)
    # Save results to Excel
    df.to_excel("simulation_results_all_currents.xlsx", index=False)
    print("Simulation results have been saved to 'simulation_results_all_currents.xlsx'")
