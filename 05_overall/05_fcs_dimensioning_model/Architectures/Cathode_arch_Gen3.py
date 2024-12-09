"""
Simulates the behavior of a cathode air supply system for a fuel cell at a given flight level.
The function models the performance of components like compressors, intercoolers, humidifiers,
and turbines, calculating key outputs such as temperature, pressure, humidity, and power.
"""

# System Architecture

# Import custom classes and functions
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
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
    # Initialize humidifier before the loop
    humidifier = None
    Valve_total_flow_kg_s = None  # Or 0.0 if that's appropriate for your logic

    while not converged and iteration < max_iterations:
        iteration += 1

        #Calculate compressor outlet temperature based on current outlet pressure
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

        #Set up the air filter with the latest calculated pressure out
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

        # Calculate the humidifier's dry and wet inlet mass flows
        humidifier.drymassin = humidifier.calculate_dry_inlet_mass_flows()
        humidifier.wetmassin = humidifier.calculate_wet_inlet_mass_flows()

        humidifier.initial_efficiency = humidifier.get_efficiency()
        humidifier.target_RH = inputs.humidity_rh[current_idx]["RH8"]
        # Target vapor transfer
        target_vapor_kg_s = humidifier.calculate_target_vapor_transfer(
            humidifier.dry_air_temperature_out_K, humidifier.target_RH)

        def iterate_for_mixed_RH(target_vapor):
            current_efficiency = 0.35
            tolerance = 0.05
            max_iterations = 50

            RH_mix = 0
            efficiency_from_map = 0
            m_dot_vap_dry_out = 0
            updated_vapor_dry_out_kg_s = 0
            RH_vapor_dry_out = 0
            Valve_vapor_out_kg_s = 0
            Valve_air_flow_kg_s = 0
            Valve_total_flow_kg_s = 0
            total_mass_flow_dry_out = 0  # Initialize here to avoid reference errors

            for iteration in range(max_iterations):

                # Calculate vapor dry out
                m_dot_vap_dry_out = current_efficiency * humidifier.wetmassin['m_dot_vap_wet_in']

                # Valve vapor flow
                Valve_vapor_out_kg_s = target_vapor_kg_s - m_dot_vap_dry_out

                # Valve air flow
                Valve_partial_pressure_vapor_Pa = humidifier.calculate_partial_pressure(
                    humidifier.dry_air_temperature_out_K, humidifier.dry_air_rh_in)
                Valve_Y_out = (0.622 * Valve_partial_pressure_vapor_Pa) / (
                        humidifier.dry_air_pressure_out_Pa - Valve_partial_pressure_vapor_Pa)
                Valve_air_flow_kg_s = Valve_vapor_out_kg_s / Valve_Y_out if Valve_Y_out > 0 else 0

                # Total valve flow
                Valve_total_flow_kg_s = Valve_air_flow_kg_s + Valve_vapor_out_kg_s

                # Update total mass flow through humidifier
                humidifier.dry_air_mass_flow_kg_s = intercooler_air_liquid.primary_mdot_in_kg_s - Valve_total_flow_kg_s

                # calculate mass flows
                Dry_In_mass_flows = humidifier.calculate_dry_inlet_mass_flows()

                # Extract the results
                m_dot_air_dry_in = Dry_In_mass_flows["m_dot_air_dry_in"]
                m_dot_vap_dry_in = Dry_In_mass_flows["m_dot_vap_dry_in"]
                total_mass_flow_dry_in = Dry_In_mass_flows["total_mass_flow_dry_in"]

                m_dot_air_dry_out= m_dot_air_dry_in
                total_mass_flow_dry_out = m_dot_air_dry_out + m_dot_vap_dry_out

                # Efficiency update
                efficiency_from_map = humidifier.get_efficiency() / 100

                # RH mix calculation
                total_vapor_kg_s = m_dot_vap_dry_out + Valve_vapor_out_kg_s
                total_air_kg_s = m_dot_air_dry_in + Valve_air_flow_kg_s
                Y_mix = total_vapor_kg_s / total_air_kg_s if total_air_kg_s > 0 else 0
                P_vapor_mix = (Y_mix * humidifier.dry_air_pressure_out_Pa) / (0.622 + Y_mix)
                P_sat = humidifier.calculate_saturation_pressure(humidifier.dry_air_temperature_out_K)
                RH_mix = (P_vapor_mix / P_sat)

                # Convergence check
                if abs(RH_mix - humidifier.target_RH) < tolerance:
                    # print(f"Converged to target RH {humidifier.target_RH}% after {iteration + 1} iterations.")
                    break

                # Update efficiency
                current_efficiency = efficiency_from_map

            # Place return and print outside the loop

            return efficiency_from_map, Valve_vapor_out_kg_s, Valve_total_flow_kg_s, total_mass_flow_dry_out,humidifier.dry_air_mass_flow_kg_s

        # Call the iterate_for_mixed_RH function to get the updated humidifier parameters and RH
        efficiency_from_map, Valve_vapor_out_kg_s, Valve_total_flow_kg_s, total_mass_flow_dry_out,humidifier.dry_air_mass_flow_kg_s = iterate_for_mixed_RH(target_vapor_kg_s)
        humidifier.efficiency = efficiency_from_map
        humidifier.dry_air_mass_flow_kg_s = humidifier.dry_air_mass_flow_kg_s  # Use updated dry air mass flow
        humidifier.dry_out_mass_flow_kg_s = total_mass_flow_dry_out

        # Convert dry air mass flow rate from kg/s to standard liters per minute
        humidifier.dry_mass_flow_slpm = humidifier.convert_kg_s_to_slpm(dry_air_mass_flow_kg_s)
        humidifier.wet_air_pressure_out_Pa = humidifier.wet_air_pressure_in_Pa - humidifier.interpolate_wet_pressure_drop()
        humidifier.dry_air_pressure_in_Pa = humidifier.dry_air_pressure_out_Pa + humidifier.interpolate_dry_pressure_drop()

        #Calculate new compressor outlet pressure based on humidifier's dry air inlet pressure
        new_compressor_pressure_out_Pa = (
                humidifier.dry_air_pressure_out_Pa +
                humidifier.interpolate_dry_pressure_drop() +
                air_filter.pressure_drop +
                intercooler_air_liquid.pressure_drop
        )

        # Update intercooler outlet pressure and air filter outlet pressure
        intercooler_air_liquid_primary_p_out_Pa = humidifier.dry_air_pressure_in_Pa + air_filter.pressure_drop
        air_filter_pressure_out_Pa = humidifier.dry_air_pressure_in_Pa

        #Check convergence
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


    # Re-instantiate components with final conditions for accuracy in outputs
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

    # Instantiate the air filter with an initial guess for pressure_out_Pa
    air_filter = FuelCellAirFilter(
        air_mass_flow_kg_s=intercooler_air_liquid.primary_mdot_in_kg_s,
        temperature_in_K=intercooler_air_liquid.primary_T_out_K,
        temperature_out_K=intercooler_air_liquid.primary_T_out_K,
        pressure_in_Pa=intercooler_air_liquid.primary_p_out_Pa,
        pressure_out_Pa=inputs.pressures_Pa[current_idx]["PTC4"] , # Provide an initial value for pressure_out_Pa
        relative_humidity=_params_humidifier.dry_air_rh_in
    )
    # Calculate pressure drop based on initial or updated conditions
    air_filter.pressure_drop = air_filter.get_pressure_drop()
    if air_filter.pressure_drop < 0:
        air_filter.pressure_drop = 0

    humidifier.m_dot_water_trans = humidifier.calculate_water_transfer_rate(humidifier.efficiency)
    humidifier.wetmassout = humidifier.calculate_wet_outlet_mass_flows(humidifier.efficiency)

    # calculate wet out mass flows
    humidifier.wetmassout= humidifier.calculate_wet_outlet_mass_flows(humidifier.efficiency)
    humidifier.total_mass_flow_wet_out = humidifier.wetmassout["total_mass_flow_wet_out"]
    condensed_water = humidifier.calculate_condensed_water_wet_out(humidifier.efficiency)

    # Instantiate the valve
    valve = Valve(
        total_air_mass_flow_kg_s=Valve_total_flow_kg_s,  # Bypass air mass flow
        pressure_input_pa=humidifier.dry_air_pressure_in_Pa,  # Humidifier dry air inlet pressure
        pressure_output_pa=inputs.pressures_Pa[current_idx]["PTC8"]  # Valve outlet pressure for the current stack level
    )

    # Find the valve opening percentage for the desired bypass flow
    valve_position = valve.get_valve_opening_from_map()


    # Instantiate the water separator with the humidifier's wet outlet conditions
    # Instantiate the water separator
    water_separator = WaterSeparator(
        air_mass_flow_kg_s=humidifier.total_mass_flow_wet_out,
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

        air_mass_flow_kg_s=humidifier.total_mass_flow_wet_out,  # Wet outlet mass flow from humidifier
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
        "Humidifier Total Dry Outlet Mass Flow": f"{humidifier.dry_out_mass_flow_kg_s * 1000:.2f} g/s",
        "Humidifier Water Transfer": f"{humidifier.m_dot_water_trans * 1000:.2f} g/s",
        "Humidifier Efficiency": f"{humidifier.efficiency*100:.2f} %",
        "Humidifier Total Wet Outlet Mass Flow": f"{humidifier.wetmassout['total_mass_flow_wet_out'] * 1000:.2f} g/s",
        "Valve Bypass Flow": f"{Valve_total_flow_kg_s * 1000:.2f} g/s",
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

    # Initialize a dictionary to store results for all current levels
    all_results = {}

    # Loop over each stack current level
    for idx, current_A in enumerate(inputs.stack_current_levels):
        # Run the simulation for the current level
        #available Maps: None,VSEC15
        results = simulate_cathode_architecture(flight_level=0, inputs=inputs, current_A=current_A, compressor_map="VSEC15", turbine_map = "VSEC15")

        # Store results in a dictionary where each key corresponds to a variable
        for key, value in results.items():
            if key not in all_results:
                all_results[key] = []
            all_results[key].append(value)

    # Convert results to a DataFrame with variables as rows
    df = pd.DataFrame.from_dict(all_results, orient="index")



    # Set the column headers to the current values
    df.columns = inputs.stack_current_levels

    # Drop the "Current (A)" row if it exists (just in case it was added previously)
    if "Current (A)" in df.index:
        df = df.drop("Current (A)")


    # Save results to Excel
    output_file = "simulation_results_all_currents_transposed.xlsx"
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

    print(f"Simulation results have been saved to '{output_file}' with adjusted column widths.")


# if __name__ == "__main__":
#     # Load inputs from cathode_model_run
#     inputs = cathode_model_run.Input()
#
#     # Specify the current level for the simulation (e.g., 50 A)
#     current_A = 600  # Change this value to simulate for a specific current
#
#     # Run the simulation for the specified current level
#     results = simulate_cathode_architecture(flight_level=120, inputs=inputs, current_A=current_A)
#
#     # Add current_A to the results dictionary and reorder to make it the first column
#     results = {"Current (A)": current_A, **results}
#
#     # Convert results to a DataFrame
#     df = pd.DataFrame([results])  # Wrap in a list to create a single-row DataFrame
#
#     # Save results to Excel
#     df.to_excel("simulation_results_single_current.xlsx", index=False)
#     print("Simulation results have been saved to 'simulation_results_single_current.xlsx'")
