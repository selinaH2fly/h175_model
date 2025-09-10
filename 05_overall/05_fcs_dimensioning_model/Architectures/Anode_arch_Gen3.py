"""
Simulates the behavior of an anode hydrogen supply system for a fuel cell at a given flight level.
The function models the performance of components like recirculation pumps,
water separators and purge valves, calculating key outputs such as temperature, pressure, humidity, and power.
"""
# This is the anode subsystem model for Gen3 Hydrogen Supply System
# Last updated:
#
# System Architecture

# Import custom classes and functions
import anode_model_run
import numpy as np
import basic_physics
import pandas as pd
import CoolProp.CoolProp as CP
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from Components.recirculation_pump import Recirculation_Pump
from Components.valve import PressureReducerValve, PressureRegulatedValve

import CoolProp.HumidAirProp as HAP  # Ensure this library is installed or replace with an alternative


# Function to simulate the anode architecture
def simulate_anode_architecture(flight_level, inputs, current_A, cellcount=450):
    """
    Simulates the anode hydrogen supply system for a given stack current.

    Arguments:
    - flight_level (int): Altitude in flight levels. Used to compute ambient conditions.
    - inputs: Input class instance containing pressures and temperatures for the system.
    - current_A: The electrical current in amperes drawn by the fuel cell stack.
    - cellcount: Number of individual cells in the fuel cell stack.
    """
    # Instantiate parameters for each component in the model
    _params_physics = anode_model_run.PhysicalParameters()
    _params_recirculation_pump = anode_model_run.RecirculationPumpParameters()
    _mass_estimator = anode_model_run.Mass_Parameters()
    _params_anode = anode_model_run.AnodeParameters()
    _params_shut_off_valve = anode_model_run.ShutOffValveParameters()




    # Calculate hydrogen mass flow based on stoich_anode and stack current
    consumed_hydrogen_mass_flow_kg_s = basic_physics.compute_h2_mass_flow(stoichiometry=_params_anode.lambda_consumed, current_A=current_A,
                                                                       cellcount=cellcount)

    supply_hydrogen_mass_flow_kg_s = basic_physics.compute_h2_mass_flow_from_volumetric_flow(current_A,_params_anode.lambda_supply, cellcount, _params_anode.hydrogen_concentration_supply)

    # Calculates the total H₂ flow entering the stack
    stack_inlet_hydrogen_mass_flow_kg_s = basic_physics.compute_h2_mass_flow_from_volumetric_flow(current_A, _params_anode.lambda_stack_in, cellcount, _params_anode.hydrogen_concentration_supply)

    # Calculates the unused H₂ exiting the stack
    stack_outlet_hydrogen_mass_flow_kg_s = stack_inlet_hydrogen_mass_flow_kg_s - consumed_hydrogen_mass_flow_kg_s

    # molar flow rate 
    supply_hydrogen_molar_flow_mol_s = supply_hydrogen_mass_flow_kg_s / _params_physics.M_H2 

    # Volumetric flow rate of hydrogen [m³/h]
    supply_hydrogen_density_kg_m3 = basic_physics.density_from_t_p('Hydrogen', shut_off_valve.temperature_in_K, shut_off_valve.pressure_in_pa)

    hydrogen_volumetric_flow_m3_h = supply_hydrogen_mass_flow_kg_s/ supply_hydrogen_density_kg_m3/ 1000 * 3600

    # Get the index of the current level
    current_idx = inputs.stack_current_levels.index(current_A)

    # Instantiate the shut-off valve
    shut_off_valve = PressureReducerValve(
        mass_flow_kg_s=supply_hydrogen_mass_flow_kg_s,
        pressure_in_pa=inputs.pressures_Pa[current_idx]["PTA1"],
        temperature_in_K = inputs.temperatures_K[current_idx]["TTA1"],
        temperature_out_K=inputs.temperatures_K[current_idx]["TTA1"],
        kv_sov = _params_shut_off_valve.kv_sov
    )

    shut_off_valve.volumetric_flow_m3_h = (shut_off_valve.mass_flow_kg_s / _params_physics.density_hydrogen) * 3600
    shut_off_valve.pressure_drop = max(0, shut_off_valve.calculate_pressure_drop(shut_off_valve.volumetric_flow_m3_h))
    shut_off_valve.pressure_out_Pa = shut_off_valve.pressure_in_pa - shut_off_valve.pressure_drop

    # Instantiate the pressure regulated valve
    pressure_regulated_valve = PressureRegulatedValve(
        mass_flow_kg_s =shut_off_valve.mass_flow_kg_s,
        pressure_in_pa =shut_off_valve.pressure_out_Pa,
        temperature_in_K = inputs.temperatures_K[current_idx]["TTA1"],
    )

    pressure_regulated_valve.pressure_drop = max(0, pressure_regulated_valve.calculate_pressure_drop())
    pressure_regulated_valve.pressure_out_Pa = pressure_regulated_valve.pressure_in_Pa - pressure_regulated_valve.pressure_drop

    pressure_regulated_valve.min_kv = pressure_regulated_valve.calculate_min_kv()
    pressure_regulated_valve.kv = pressure_regulated_valve.calculate_kv()

    pressure_regulated_valve.opening = pressure_regulated_valve.min_kv / pressure_regulated_valve.kv

    # Stack inlet
    # Calculate nitrogen mass flow at inlet
    stack_inlet_nitrogen_mass_flow_kg_s = stack_inlet_hydrogen_mass_flow_kg_s * (1 - inputs.mole_fraction_H2_stack_inlet[current_idx]["XH21"]) /inputs.mole_fraction_H2_stack_inlet[current_idx]["XH21"] * _params_physics.M_N2  / _params_physics.M_H2 
    
 
    # Stack outlet 
    
    # Nitrogen diffusion (simplified assumption)
    diffusion_nitrogen_mass_flow_kg_s = ((1.2578 + math.log([current_idx]) - 2.6091) * 10**(-9) * _params_physics.M_N2* 300 * 455 )/1000


    # Instantiate the pressure regulated valve
    reci_pump  = Recirculation_Pump(
        pressure_in_pa =inputs.pressures_Pa[current_idx]["PTA3"],
        temperature_in_K = inputs.temperatures_K[current_idx]["TTA3"],
    )

    reci_pump.hydrogen_mass_flow_kg_s = stack_outlet_hydrogen_mass_flow_kg_s

    reci_pump.nitrogen_mass_flow_kg_s  = stack_inlet_nitrogen_mass_flow_kg_s  + diffusion_nitrogen_mass_flow_kg_s

    ##TODO: rh in instantiate?

    reci_pump.wet_composition = reci_pump.calculate_wet_composition( reci_pump.rh_in,reci_pump.hydrogen_mass_flow_kg_s , reci_pump.nitrogen_mass_flow_kg_s)


    reci_pump.water_mass_flow_kg_s = reci_pump.wet_composition['water_mass_flow_kg_s']

    reci_pump.wet_molar_mass_kg_mol  = reci_pump.wet_composition['wet_molar_mass_kg_mol']

    
    ##TODO: separate from reci pump??

    reci_pump.mass_fraction_H2  = reci_pump.wet_composition['mass_fraction_H2']

    reci_pump.mass_fraction_N2  = reci_pump.wet_composition['mass_fraction_N2']

    reci_pump.mass_fraction_H2O  = reci_pump.wet_composition['mass_fraction_H2O']

    reci_pump.mixture_density_kg_m3  = reci_pump.wet_composition['mixture_density_kg_m3']


    # Total mass flow
    reci_pump.total_mass_flow_kg_s = reci_pump.water_mass_flow_kg_s + reci_pump.hydrogen_mass_flow_kg_s + reci_pump.nitrogen_mass_flow_kg_s 

    reci_pump.corrected_mass_flow_kg_s = reci_pump.calculate_corrected_mass_flow(reci_pump.total_mass_flow_kg_s)

    reci_pump.temperature_out_K = reci_pump.calculate_T_out()

    ##TODO: check input to following method

    cp_recirculated_gas = reci_pump.calculate_heat_capacity_gas_mix()

    # Mixing of fresh gas and recirculated gas before stack inlet

    cp_fresh_hydrogen = CP.PropsSI('C', 'T', inputs.temperatures_K[current_idx]["TTA1"], 'P', inputs.pressures_Pa[current_idx]["PTA1"], 'Hydrogen')


    numerator = (supply_hydrogen_mass_flow_kg_s  * cp_fresh_hydrogen * inputs.temperatures_K[current_idx]["TTA1"] + 
                reci_pump.total_mass_flow_kg_s * C_p_2 * reci_pump.temperature_out_K)
    
    denominator = (supply_hydrogen_mass_flow_kg_s * cp_fresh_hydrogen + reci_pump.total_mass_flow_kg_s * C_p_2)
    
    stack_inlet_temperature_in_K = numerator / denominator

    # Water content after mixing (dry basis)
    stack_inlet_water_content = reci_pump.water_mass_flow_kg_s  / (stack_inlet_nitrogen_mass_flow_kg_s + stack_inlet_hydrogen_mass_flow_kg_s)

    ##TODO: function: molar flow rate method??


    # Molar flow rates
    stack_inlet_hydrogen_molar_flow_mol_s = stack_inlet_hydrogen_mass_flow_kg_s /  _params_physics.M_H2
    stack_inlet_nitrogen_molar_flow_mol_s = stack_inlet_nitrogen_mass_flow_kg_s /  _params_physics.M_N2
    stack_inlet_water_molar_flow_mol_s = reci_pump.water_mass_flow_kg_s /  _params_physics.M_H2O
    stack_inlet_total_molar_flow_mol_s = stack_inlet_hydrogen_molar_flow_mol_s+stack_inlet_nitrogen_molar_flow_mol_s+stack_inlet_water_molar_flow_mol_s

    # Dry mass fractions 
    stack_inlet_dry_mass_flow_kg_s = stack_inlet_hydrogen_mass_flow_kg_s  + stack_inlet_nitrogen_mass_flow_kg_s
    stack_inlet_hydrogen_mass_fraction = stack_inlet_hydrogen_mass_flow_kg_s / stack_inlet_dry_mass_flow_kg_s
    stack_inlet_nitrogen_mass_fraction = stack_inlet_nitrogen_mass_flow_kg_s / stack_inlet_dry_mass_flow_kg_s

    # Average dry molar mass 
    stack_inlet_dry_molar_mass_kg_mol  = 1 / (stack_inlet_hydrogen_mass_fraction / _params_physics.M_H2 + stack_inlet_nitrogen_mass_fraction / _params_physics.M_N2)
    
    # Mole fraction of water vapor 
    stack_inlet_water_mole_fraction = stack_inlet_water_molar_flow_mol_s / stack_inlet_total_molar_flow_mol_s
    
    # saturation pressure and rh
    stack_inlet_sat_pressure_pa = basic_physics.calculate_saturation_pressure_antoine(stack_inlet_temperature_in_K)

    ##TODO: check input idx for pressure

    stack_inlet_partial_pressure_pa = stack_inlet_water_mole_fraction * inputs.pressures_Pa[current_idx]["PTA2"]

    stack_inlet_rh = stack_inlet_partial_pressure_pa / stack_inlet_sat_pressure_pa

    # Stack outlet 
    stack_outlet_mixture_density_kg_m3  = reci_pump.mixture_density_kg_m3 


    # Instantiate the shut-off valve
    purge_valve = PressureReducerValve(
        mass_flow_kg_s=supply_hydrogen_mass_flow_kg_s,
        pressure_in_pa =inputs.pressures_Pa[current_idx]["PTA1"],
        temperature_in_K = inputs.temperatures_K[current_idx]["TTA1"],
        pressure_out_pa=inputs.pressures_Pa[current_idx]["PTA1"],
        temperature_out_K =inputs.temperatures_K[current_idx]["TTA1"],
        kv_sov = _params_shut_off_valve.kv_sov
        t_on_s = inputs.time_on[current_idx]["ton1"],
    )

    # Mixture density using ideal gas law
    purge_valve.mixture_density_kg_m3 = purge_valve.pressure_out_pa * reci_pump.wet_molar_mass_kg_mol / (_params_physics.R * purge_valve.temperature_out_K)

    purge_flow = purge_valve.calculate_purged_flow(purge_valve.t_on_s, purge_valve.mixture_density_kg_m3)

    purge_valve.purged_volume_m3 = purge_flow['purged_volume_m3']

    purge_valve.total_purged_mass_kg = purge_flow['total_purged_mass_kg']

    purge_valve.purged_H2_mass_kg = purge_valve.total_purged_mass_kg * reci_pump.mass_fraction_H2 

    purge_valve.purged_N2_mass_kg = purge_valve.total_purged_mass_kg * reci_pump.mass_fraction_N2  

    purge_valve.purged_H2O_mass_kg = purge_valve.total_purged_mass_kg * reci_pump.mass_fraction_H2O

    volume_anode_m3 = inputs.volume_anode_m3 

    ##TODO: is it purge valve or stack outlet??
    # Pre-Purge


    purge_valve.total_pre_purged_mass_kg = volume_anode_m3 * stack_outlet_mixture_density_kg_m3
        
    purge_valve.pre_purged_H2_mass_kg = purge_valve.total_pre_purged_mass_kg * reci_pump.mass_fraction_H2 

    purge_valve.pre_purged_N2_mass_kg = purge_valve.total_pre_purged_mass_kg* reci_pump.mass_fraction_N2  

    purge_valve.pre_purged_H2O_mass_kg = purge_valve.total_pre_purged_mass_kg * reci_pump.mass_fraction_H2O

    purge_valve.fresh_hydrogen_kg = purge_valve.pressure_in_pa * purge_valve.purged_volume_m3  *  _params_physics.M_H2  / ( _params_physics.R * purge_valve.temperature_in_K)

    # Post-Purge
    purge_valve.post_purged_H2_mass_kg = purge_valve.pre_purged_H2_mass_kg - purge_valve.purged_H2_mass_kg + purge_valve.fresh_hydrogen_kg

    purge_valve.post_purged_N2_mass_kg = purge_valve.pre_purged_N2_mass_kg - purge_valve.purged_N2_mass_kg

    purge_valve.post_purged_H2O_mass_kg = purge_valve.pre_purged_H2O_mass_kg - purge_valve.purged_H2O_mass_kg

    purge_valve.total_post_purged_mass_kg = purge_valve.post_purged_H2_mass_kg + purge_valve.post_purged_N2_mass_k + purge_valve.post_purged_H2O_mass_kg