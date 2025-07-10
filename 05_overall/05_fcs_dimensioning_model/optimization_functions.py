# Import libraries
import torch
import gpytorch
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, NonlinearConstraint
from scipy.spatial import ConvexHull, Delaunay
import CoolProp.CoolProp as CP
from scipy.constants import physical_constants
from pathlib import Path
from functools import partial
import time

"""
PRESSURE CONVENTION:
===================
This module follows a consistent pressure convention:

1. INPUT: Pressure bounds are always provided in barg (gauge pressure) in parameters.py
2. PROCESSING: Optimization functions convert pressure bounds to bara (absolute pressure) 
   by adding ambient pressure and renaming variables from "*_barg" to "*_bara"
3. INTERNAL: All model calculations and optimization use bara values
4. DISPLAY: Output functions show bara values to users (no conversion back to barg)

This ensures consistency across the entire optimization framework while maintaining
intuitive input/output interfaces.
"""

# Import custom classes and functions
import parameters
from parameters import VariableContainer
import data_processing
from Components.compressor import Compressor
from Components.turbine import Turbine
from Components.recirculation_pump import Recirculation_Pump
from Components.coolant_pump import Coolant_Pump
from Components.radiator import Radiator
from Components.stack import Stack, calculate_pressure_drop_cathode, calculate_pressure_drop_anode
from Components.tank import Tank
from Components.heat_exchanger import Intercooler, Evaporator
from Components.heat_exchanger_ntu import Recuperator
from Components.bop_surrogate import calculate_quadratic_pressure_drop
from basic_physics import compute_air_mass_flow, icao_atmosphere, convert, convert2NLPM
from mass_estimation import sum_fixed_mass
from constraints import (nonlinear_constraint_Power, 
                         #nonlinear_constraint_Temperature,
                         nlc_pressure_delta_anodeIn_cathodeOut,
                         nlc_pressure_delta_anodeOut_cathodeIn,
                         )

# Define a global variable to track iterations
current_iteration = 0
last_time = time.time()  # Initialize the timer

def optimize_inputs_evolutionary(cell_voltage_model, cathode_pressure_drop_model, anode_pressure_drop_model, flight_level_100ft, cellcount=275,
                                 power_constraint_kW=None, consider_turbine=True, consider_recup=False, compressor_map=None, end_of_life=False,
                                 multiobjective_weighting=0, constraint=True):
    """
    Optimize system variables using differential evolution with complete decoupling of optimization variables from GPR model features.
    
    KEY FEATURES:
    1. COMPLETE DECOUPLING: Optimization variables are completely independent of GPR model features
    2. FLEXIBLE VARIABLES: Can optimize variables that are NOT GPR model inputs (e.g., component efficiencies, size factors)
    3. SUBSET OPTIMIZATION: Can optimize only a subset of GPR model features while keeping others fixed
    4. EASY CONFIGURATION: Configure optimization variables via parameters.Optimization_Parameters.optimization_variables dict
    
    HOW IT WORKS:
    - Optimization variables are defined in parameters.Optimization_Parameters.optimization_variables
    - These variables are mapped to GPR model features via optimization_vars_to_model_features()
    - Variables not used by GPR models can still be used for other component calculations
    - Fixed GPR model features are defined in parameters.Optimization_Parameters.fixed_model_features
    
    EXAMPLES:
    1. Optimize subset of GPR features:
       optimization_variables = {"current_A": (400, 1000), "stoich_cathode_": (1.6, 5.0)}
       
    2. Include non-GPR variables:
       optimization_variables = {"current_A": (400, 1000), "compressor_efficiency": (0.7, 0.9)}
       
    3. Fix some GPR features:
       fixed_model_features = {"h2_concentration_perc": 99.0, "temp_coolant_inlet_degC": 80.0}

    Parameters:
    - cell_voltage_model: The trained GPyTorch model (alongside likelihood and input/target data statistics).
    - cathode_pressure_drop_model: The trained GPyTorch model for the cathode pressure drop. (alongside likelihood and input/target data statistics).
    - flight_level_100ft: Flight level in 100 feet units.
    - cellcount: Number of cells.
    - power_constraint_kW: Power constraint in kilowatts.
    - consider_turbine: Whether to consider power recuperation in the optimization.
    - consider_recup: Whether to consider power recuperation by an air-air IC after Turbo-Compressor assembly in the optimization.
    - compressor_map: The compressor map to be used in the optimization.
    - end_of_life: Whether to consider the end of life derating factor.

    Returns:
    - optimal_input: The optimal input values in the original scale (full feature vector).
    - hydrogen_mass_flow_g_s: The minimized target.
    - compressor_power: The power of the compressor.
    
    Configuration:
    - Modify parameters.Optimization_Parameters.optimization_variables to change what gets optimized
    - Modify parameters.Optimization_Parameters.fixed_model_features to set fixed GPR model inputs
    - See example_usage.py for detailed examples
    """
    
    # Load parameters
    _params_optimization = parameters.Optimization_Parameters()
    _params_assumptions = parameters.Assumptions()
    _params_compressor = parameters.Compressor_Parameters()
    _params_compressor.compressor_map = compressor_map
    _params_turbine = parameters.Turbine_Parameters()
    _params_recirculation_pump = parameters.Recirculation_Pump_Parameters()
    _params_coolant_pump = parameters.Coolant_Pump_Parameters()
    _params_radiator = parameters.Radiator_Parameters()
    _params_stack = parameters.Stack_Parameters()
    _params_bop_surrogate = parameters.BoP_Surrogate_Parameters() 
    _params_EoL = parameters.EoL_Parameters()
    _params_physics = parameters.Physical_Parameters()
    _params_intercooler = parameters.Intercooler_Parameters()
    _params_evaporator = parameters.Evaporator_Parameters()
    _params_recuperator = parameters.Recuperator_Parameters()
    _params_tank = parameters.Tank_Parameters()
    _params_mass = parameters.Mass_Parameters()
    _params_assumptions = parameters.Assumptions()
    _params_GPR = parameters.GPR_Parameters()
    
    # Evaluate ambient conditions
    ambient_temperature_K, ambient_pressure_Pa = icao_atmosphere(flight_level_100ft)
    
    # Pressure Convention: Input bounds are always in barg, but optimization processing uses bara
    # Convert pressure bounds from barg to bara by adding ambient pressure
    ambient_pressure_bar = convert(ambient_pressure_Pa, 'Pa', 'bar')
    
    # Convert cathode pressure bounds from barg to bara
    if "pressure_cathode_in_barg" in _params_optimization.optimization_variables:
        min_p, max_p = _params_optimization.optimization_variables["pressure_cathode_in_barg"]
        _params_optimization.optimization_variables["pressure_cathode_in_bara"] = (min_p + ambient_pressure_bar, max_p + ambient_pressure_bar)
        del _params_optimization.optimization_variables["pressure_cathode_in_barg"]
    
    # Convert anode pressure bounds from barg to bara
    if "pressure_anode_in_barg" in _params_optimization.optimization_variables:
        min_p, max_p = _params_optimization.optimization_variables["pressure_anode_in_barg"]
        _params_optimization.optimization_variables["pressure_anode_in_bara"] = (min_p + ambient_pressure_bar, max_p + ambient_pressure_bar)
        del _params_optimization.optimization_variables["pressure_anode_in_barg"]
    
    # Update optimization bounds after pressure conversion
    _params_optimization.optimization_bounds = list(_params_optimization.optimization_variables.values())
    _params_optimization.optimization_bounds_names = list(_params_optimization.optimization_variables.keys())
        
    # Consider the compressor map if provided
    compressor_map = getattr(_params_compressor, "compressor_map_" + compressor_map) if compressor_map else None

    # Instantiate components
    compressor      =   Compressor(mass_estimator=_params_mass, isentropic_efficiency=_params_compressor.isentropic_efficiency,
                                   electric_efficiency=_params_compressor.electric_efficiency, temperature_in_K=ambient_temperature_K, pressure_in_Pa=ambient_pressure_Pa,
                                   compressor_map=compressor_map, reference_ambient_conditions=(_params_compressor.reference_pressure_Pa, _params_compressor.reference_temperature_K))
    turbine         =   Turbine(mass_estimator=_params_mass, isentropic_efficiency=_params_turbine.isentropic_efficiency, pressure_out_Pa=ambient_pressure_Pa)
    reci_pump       =   Recirculation_Pump(mass_estimator=_params_mass, isentropic_efficiency=_params_recirculation_pump.isentropic_efficiency,
                                           electric_efficiency=_params_recirculation_pump.electric_efficiency,
                                           n_cell=cellcount, cell_area_m2=_params_stack.cell_area_m2,
                                           fixed_recirculation_ratio=_params_recirculation_pump.fixed_recirculation_ratio,
                                           nominal_BoP_pressure_drop_Pa=_params_recirculation_pump.nominal_BoP_pressure_drop_Pa)
    coolant_pump_ht =   Coolant_Pump(isentropic_efficiency=_params_coolant_pump.isentropic_efficiency,
                                     electric_efficiency=_params_coolant_pump.electric_efficiency)
    coolant_pump_lt =   Coolant_Pump(isentropic_efficiency=_params_coolant_pump.isentropic_efficiency,
                                     electric_efficiency=_params_coolant_pump.electric_efficiency) # virtual LT coolant pump for straight-forward power computation
    radiator        =   Radiator(nominal_pressure_drop_Pa=_params_radiator.nominal_pressure_drop_Pa,
                                 nominal_coolant_flow_m3_s=_params_radiator.nominal_coolant_flow_m3_s)
    stack           =   Stack(cellcount=cellcount, cooling_pressure_drop_coefficients=_params_stack.cooling_pressure_drop_coefficients)
    intercooler     =   Intercooler(effectiveness=_params_intercooler.effectiveness, primary_fluid = _params_intercooler.primary_fluid,
                                    coolant_fluid=_params_intercooler.primary_fluid , ALLOWED_FLUIDS=_params_intercooler.ALLOWED_FLUIDS)
    evaporator      =   Evaporator(effectiveness=_params_evaporator.effectiveness, primary_p_in_Pa = _params_evaporator.primary_p_in_Pa,
                                   primary_fluid = _params_evaporator.primary_fluid , coolant_fluid=_params_evaporator.primary_fluid , ALLOWED_FLUIDS=_params_evaporator.ALLOWED_FLUIDS)
    tank            =   Tank(massfraction=_params_tank.massfraction , H2_mass_kg=0 , fixed_mass_kg=_params_tank.fixed_mass_kg,
                             pressure_bar=_params_tank.pressure_bar)
    if consider_recup:
        recuperator =   Recuperator(effectiveness=_params_recuperator.effectiveness, primary_fluid = _params_recuperator.primary_fluid, coolant_fluid=_params_recuperator.coolant_fluid,
                                        primary_nominal_pressure_drop_Pa = _params_recuperator.primary_nominal_pressure_drop_Pa, primary_nominal_flow_rate_kg_s = _params_recuperator.primary_nominal_flow_rate_kg_s,
                                        coolant_nominal_pressure_drop_Pa = _params_recuperator.coolant_nominal_pressure_drop_Pa, coolant_nominal_flow_rate_kg_s = _params_recuperator.coolant_nominal_flow_rate_kg_s)
    
    # Model evaluation: This is the core of the TOS
   
    def evaluate_models(x, final_bool=False):
        """
        Evaluate models and compute system values from optimization variables.

        Parameters:
        - x: Optimization variables (can include variables that are not model features)
        - final_bool: Whether this is the final evaluation (affects return detail level)

        Returns:
        - ResultModels: Container with all computed values
        - components: Dictionary of component objects
        """

        # Create result container
        ResultModels = VariableContainer()
        
        # Extract model features from optimization variables
        cell_voltage_features = _params_GPR.optimization_vars_to_model_features(x, model="CellVoltage")
        
        # Extract non-model optimization variables for other calculations
        non_model_vars = _params_optimization.get_non_model_variables(x, model="CellVoltage")
        
        # Use non-model optimization variables
        compressor_efficiency_override = non_model_vars.get("compressor_efficiency", None)
        radiator_size_factor = non_model_vars.get("radiator_size_factor", 1.0)
        
        # %% Cell Voltage Model

        # Evaluate the cell voltage model
        x_tensor = torch.tensor(cell_voltage_features, dtype=torch.float).unsqueeze(0)

        cell_voltage_model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            cell_voltage = cell_voltage_model.model(x_tensor).mean.item()
            cell_voltage_std = cell_voltage_model.model(x_tensor).stddev.item()
            
        # Denormalize
        optimized_input = _params_GPR.denormalize_features(cell_voltage_features, cell_voltage_model)
        # optimized_input = list(optimized_input) + [x[7]]  # Append anode pressure as a new entry        
        
        optimized_cell_voltage_V = (cell_voltage * cell_voltage_model.target_data_std + cell_voltage_model.target_data_mean).numpy()
        optimized_cell_voltage_std_V = (cell_voltage_std * cell_voltage_model.target_data_std).numpy()
        
        # %% Stack
        
        stack.current_A                 = optimized_input[0]
        stack.h2_concentration_perc     = optimized_input[1] 
        stack.stoich_anode              = optimized_input[2]
        stack.stoich_cathode            = optimized_input[3]
        stack.pressure_anode_in_bara    = optimized_input[4]
        stack.pressure_cathode_in_bara  = optimized_input[5]
        stack.dew_point_anode_degC      = optimized_input[6]
        stack.dew_point_cathode_degC    = optimized_input[7]   
        stack.temp_coolant_inlet_degC   = optimized_input[8]
        stack.temp_coolant_outlet_degC  = optimized_input[9]

        # Consider the end of life derating factor which is linearly dependent on the current density
        if end_of_life:
            current_density_A_m2 = stack.current_A / _params_stack.cell_area_m2
            derating_factor = 1 - (1 - _params_EoL.reference_derating_factor)/_params_EoL.reference_current_density_A_m2 * current_density_A_m2
            optimized_cell_voltage_V *= derating_factor

        # Set stack attributes:
        stack.cell_voltage_V = optimized_cell_voltage_V
        stack.cell_voltage_V_std = optimized_cell_voltage_std_V
        stack.power_W = stack.calculate_power()
        stack.temp_coolant_in_K = convert(stack.temp_coolant_inlet_degC, "degC", "K")
        stack.temp_coolant_out_K = convert(stack.temp_coolant_outlet_degC, "degC", "K")
        
        # Compute the coolant flow rate
        stack.coolant_flow_m3_s = stack.calculate_coolant_flow(ambient_pressure_Pa)
        
        # Compute the cooling pressure drop across the stack
        stack_coolant_pressure_drop_Pa = stack.calculate_pressure_drop_cooling() # TODO: include stack pressure drop GPR model; caution: High-Amp DoE s.t. water as a coolant!
            
        # Compute heat produced by the stack:
        stack.heat_flux_W = stack.calculate_heat_flux()
        
        # Calculate the needed cathode air mass flow under consideration of the needed stoichiometry, current and cellcount
        cathode_airflow_kg_s   = compute_air_mass_flow(stoichiometry=stack.stoich_cathode, current_A=stack.current_A, cellcount=cellcount)
        stack.cathode_flow_g_s = 1e3*cathode_airflow_kg_s
        
        # Calculate air density at the cathode inlet
        air_density_kg_m3 = CP.PropsSI("D", "T", stack.temp_coolant_in_K, "P", convert(stack.pressure_cathode_in_bara,"bar","Pa"), "Air")
        
        # Calculate volumetric flow rate in cathode
        cathode_stack_flow_in_lpm = cathode_airflow_kg_s/air_density_kg_m3*60000
        
        # Convert flow rate to normal conditions at Stack inlet
        stack.cathode_flow_NLPM = convert2NLPM(cathode_stack_flow_in_lpm, stack.temp_coolant_in_K, stack.pressure_cathode_in_bara)
        
        # Compute the stack cathode pressure drop
        cathode_pressure_drop_features = [stack.current_A, stack.stoich_cathode, stack.temp_coolant_inlet_degC, stack.temp_coolant_outlet_degC,  convert(stack.pressure_cathode_in_bara, "bara", "barg")]
        stack.cathode_pressure_drop_bar = calculate_pressure_drop_cathode(cathode_pressure_drop_features, cathode_pressure_drop_model)
        
        # Compute the cathode stack outlet pressure        
        stack.pressure_cathode_out_bara = stack.pressure_cathode_in_bara - stack.cathode_pressure_drop_bar
        
        # %% Compressor and Turbine

        # Get number of parallel single compressors
        factor_parallel_compressor = _params_compressor.factor_parallel_compressor 
        compressor.factor_parallel_compressor = factor_parallel_compressor  
        compressor.compressor_map = compressor_map
        if _params_compressor.compressor_map == None:
            compressor.compressor_map_name = "No map selected"
        else:
            compressor.compressor_map_name  = _params_compressor.compressor_map
   

        # Set compressor attributes
        cathode_airflow_kg_s = compute_air_mass_flow(stoichiometry=stack.stoich_cathode, current_A=stack.current_A, cellcount=cellcount)

        if consider_recup:
            recuperator.primary_mdot_in_kg_s = cathode_airflow_kg_s
            recuperator_primary_pressure_drop_Pa = recuperator.calculate_pressure_drop("primary") if consider_recup else 0

            bop_pressure_drop_cathode_in_Pa =   recuperator_primary_pressure_drop_Pa \
                                                + calculate_quadratic_pressure_drop(
                                                        flow_rate_kg_s=cathode_airflow_kg_s,
                                                        reference_flow_rate_kg_s=_params_bop_surrogate.nominal_cathode_in_bop_airflow_kg_s,
                                                        reference_pressure_drop_Pa=_params_bop_surrogate.nominal_cathode_in_bop_pressure_drop_Pa)
        else:
            bop_pressure_drop_cathode_in_Pa =   0 \
                                                + calculate_quadratic_pressure_drop(
                                                        flow_rate_kg_s=cathode_airflow_kg_s,
                                                        reference_flow_rate_kg_s=_params_bop_surrogate.nominal_cathode_in_bop_airflow_kg_s,
                                                        reference_pressure_drop_Pa=_params_bop_surrogate.nominal_cathode_in_bop_pressure_drop_Pa)
            
        
        compressor.pressure_out_Pa = convert(stack.pressure_cathode_in_bara, "bara", "Pa") + bop_pressure_drop_cathode_in_Pa
        compressor.air_mass_flow_kg_s = cathode_airflow_kg_s / factor_parallel_compressor
        compressor.temperature_out_K = compressor.calculate_T_out()
        
        # Calculate compressor power
        compressor_shaft_power_W =  compressor.calculate_power()
        
        # NEW: Example of using non-model optimization variables
        # Apply compressor efficiency override if it's an optimization variable
        if compressor_efficiency_override is not None:
            # Modify compressor efficiency based on optimization variable
            original_efficiency = compressor.electric_efficiency
            compressor.electric_efficiency = compressor_efficiency_override
            # Recalculate power with new efficiency
            compressor_shaft_power_W = compressor.calculate_power()
            # You could also log this change for debugging
            # print(f"Compressor efficiency modified from {original_efficiency} to {compressor_efficiency_override}")
        
        compressor.shaft_power_W = compressor_shaft_power_W
        
        # Compute the pressure after surrogate cathode out BoP components
        pressure_cathode_out_bop_Pa = convert(stack.pressure_cathode_out_bara, "bar", "Pa") \
            - calculate_quadratic_pressure_drop(flow_rate_kg_s=cathode_airflow_kg_s, \
                                                    reference_flow_rate_kg_s=_params_bop_surrogate.nominal_cathode_out_bop_airflow_kg_s, \
                                                        reference_pressure_drop_Pa=_params_bop_surrogate.nominal_cathode_out_bop_pressure_drop_Pa)

        # %% Recuperator
        if consider_recup:
            # primary
            recuperator.primary_T_in_K = compressor.temperature_out_K
            recuperator.primary_p_in_Pa = max(compressor.pressure_out_Pa, ambient_pressure_Pa)
            
            #coolant
            recuperator.coolant_T_in_K = max(convert(stack.temp_coolant_outlet_degC, "degC", "K"), 273.15) 
            recuperator.coolant_mdot_in_kg_s = cathode_airflow_kg_s
            recuperator.coolant_p_in_Pa = max(pressure_cathode_out_bop_Pa, ambient_pressure_Pa)
            recuperator.calculate_outlet_temperature("primary")
            recuperator.calculate_outlet_temperature("coolant")
            recuperator.calculate_pressure_out("primary")
            recuperator.calculate_pressure_out("coolant")
            recuperator.heat_flux_W = recuperator.calculate_heat_flux()

        else:
            recuperator.heat_flux_W = 0 # set heatflux to 0 for csv export later, to not make the export more complicated...
            
        # TODO: Move the turbine computations to a separate function
        if consider_turbine:
            if consider_recup:
                # Set turbine attributes
                turbine_total_massflow_kg_s = recuperator.coolant_mdot_in_kg_s        
                turbine.air_mass_flow_kg_s  = turbine_total_massflow_kg_s/factor_parallel_compressor
                turbine.pressure_in_Pa      = max(recuperator.coolant_p_out_Pa, ambient_pressure_Pa)
                turbine.temperature_in_K    = recuperator.coolant_T_out_K
            else:
                turbine_total_massflow_kg_s =  cathode_airflow_kg_s
                turbine.air_mass_flow_kg_s  =  turbine_total_massflow_kg_s/factor_parallel_compressor
                turbine.pressure_in_Pa      =  max(pressure_cathode_out_bop_Pa, ambient_pressure_Pa)
                turbine.temperature_in_K    =  max(convert(stack.temp_coolant_outlet_degC, "degC", "K"), ambient_temperature_K) 

            # Compute the turbine power        
            turbine_shaft_power_W = turbine.calculate_power()
            
            # Limit the turbine power to not exceed the compressor power
            turbine.turbine_shaft_power_W = min(turbine_shaft_power_W, compressor.compressor_shaft_power_W)
        else:
            turbine.turbine_shaft_power_W = 0
    
        compressor_single_assembly_shaft_power_W = (compressor.compressor_shaft_power_W - turbine_shaft_power_W)
        
        # Calculate compressor torque and RPM for one assembly
        compressor._interpolate_rpm()
        compressor.torque_Nm = compressor.calculate_torque(compressor_single_assembly_shaft_power_W)
        #compressor.RPM = compressor.get_compressor_rpm()
        
        # Calculate electrical powers
        compressor_single_assembly_electrical_power_W = compressor_single_assembly_shaft_power_W/_params_compressor.electric_efficiency
        compressor_total_assemblies_electrical_power_W = factor_parallel_compressor * compressor_single_assembly_shaft_power_W/_params_compressor.electric_efficiency
        compressor.totalassemblies_electrical_power_W = compressor_total_assemblies_electrical_power_W
        # %% Recirculation Pump

        # Set recirculation pump attributes
        reci_pump.current_A = stack.current_A
        reci_pump.temperature_in_K = convert(stack.temp_coolant_outlet_degC,"degC","K")
        reci_pump.pressure_out_Pa = convert(stack.pressure_anode_in_bara,"bara",'Pa')    # reci_out == anode_in \approx: cathode_in + 0.2 bar (cf. PowerLayout); TODO: include p_anode_in in cell voltage model
        reci_pump.stoich_anode = stack.stoich_anode                                                 # TODO: include anode stoichiometry in cell voltage model
        #reci_pump.fixed_recirculation_ratio=reci_pump.fixed_recirculation_ratio

        # Compute the hydrogen mass flow rate (supply = const. * consumption)
        hydrogen_consumption_rate_stack_g_s = stack.current_A * stack.cellcount * CP.PropsSI('M', 'Hydrogen') / \
            (2 * (physical_constants['Faraday constant'][0])) * 1000 # specific stack consupmtion for lambda=1
        
        hydrogen_supply_by_lambda_g_s = hydrogen_consumption_rate_stack_g_s*stack.stoich_anode # hydrogen supply by optimized lambda value

        # Calculate reci pump volume flow in liter per minute
        if reci_pump.fixed_recirculation_ratio is None:
            hydrogen_recirculated_mol_s, nitrogen_recirculated_mol_s = reci_pump.calculate_flows()
        else:
            hydrogen_recirculated_mol_s, nitrogen_recirculated_mol_s = reci_pump.calculate_flows_fixed_recirculation_ratio(reci_pump.fixed_recirculation_ratio)
        
        # Transform reci gas in g_s --> PropsSI delivers in kg/Mol
        hydrogen_reci_g_s = hydrogen_recirculated_mol_s * CP.PropsSI('M', 'Hydrogen') * 1000

        # Calculate hydrogen supply rate delivered by tank
        hydrogen_supply_rate_g_s = hydrogen_supply_by_lambda_g_s - hydrogen_reci_g_s
        hydrogen_supply_by_lambda = hydrogen_supply_rate_g_s/hydrogen_consumption_rate_stack_g_s
        
        # Transform mol_s in g/s
        hydrogen_recirculated_g_s = hydrogen_recirculated_mol_s * CP.PropsSI('M', 'H2') * 1e3
        
        nitrogen_recirculated_g_s = nitrogen_recirculated_mol_s * CP.PropsSI('M', 'N2') * 1e3  
        
        # Define total reci-pump volume flow at Stack inlet
        reci_pump_anode_volume_flow_in_g_s = hydrogen_recirculated_g_s + nitrogen_recirculated_g_s
        
        # Calculate total anode stack flow: H2 reci + N2 reci + H2 feed
        stack.anode_flow_g_s = hydrogen_recirculated_g_s + nitrogen_recirculated_g_s + hydrogen_supply_rate_g_s
        
        # Compute the anode pressure drop 
        # Assign input features, sequence is important:
        anode_pressure_drop_features = [stack.current_A, 
                                        _params_stack.H2_concentration_fix_perc*1e-2, #H2_concentration_fix
                                        stack.temp_coolant_inlet_degC, 
                                        stack.temp_coolant_outlet_degC, 
                                        convert(stack.pressure_anode_in_bara, "bara", "barg"),
                                        stack.stoich_anode]
             
        stack.anode_pressure_drop_bar = calculate_pressure_drop_anode(anode_pressure_drop_features, anode_pressure_drop_model)
        #anode_pressure_drop_bar = convert(stack.anode_pressure_drop_Pa, "Pa", "bara")  
        
        # Compute the anode pressure out
        stack.pressure_anode_out_bara= stack.pressure_anode_in_bara - stack.anode_pressure_drop_bar
        
        # Estimate the BoP pressure drop in the recirculation loop

        # Compute the pressure at the anode outlet
        reci_pump.pressure_in_Pa = max(convert(stack.pressure_anode_out_bara, "bara", "Pa") ,1e-9) #max(reci_pump.pressure_out_Pa -
                                       #stack.anode_pressure_drop_Pa -
                                       #anode_BoP_pressure_drop_Pa, 1e-9) # reci_in == anode_out \approx: anode_in - dp_anode; TODO: include DoE data-based GPR anode pressure drop model
        
        # Compute the recirculation pump power
        reci_pump_power_W = reci_pump.calculate_power()
        reci_pump.power_W = reci_pump_power_W
        
        # %% Coolant Pump

        # Compute the pressure drop across the radiator        
        radiator.coolant_flow_m3_s = stack.coolant_flow_m3_s # TODO: This ignores the TCV split between radiator and stack. Improve.
        radiator_pressure_drop_Pa = radiator.calculate_pressure_drop()
        radiator.radiator_pressure_drop_Pa = radiator_pressure_drop_Pa

        # Compute the coolant pump power for the HT circuit
        coolant_pump_ht.coolant_flow_m3_s = stack.coolant_flow_m3_s
        coolant_pump_ht.head_Pa = stack_coolant_pressure_drop_Pa + radiator_pressure_drop_Pa # coolant_pump.head_Pa = stack_pressure_drop + radiator_pressure_drop (including 0.1 bar additional HT pressure drop)
        coolant_pump_ht.component_name = "Coolant_Pump_HT"
        # Compute the (virtual) coolant pump power for the LT circuit (assuming a constant flow rate)
        coolant_pump_lt.coolant_flow_m3_s = _params_coolant_pump.nominal_coolant_flow_lt_m3_s
        coolant_pump_lt.head_Pa = _params_coolant_pump.nominal_pressure_drop_lt_Pa
        coolant_pump_lt.component_name = "Coolant_Pump_LT"

        # Compute the actual coolant pump power
       # coolant_pump_power_W = coolant_pump_ht.calculate_power() + coolant_pump_lt.calculate_power()
        coolant_pump_lt_power_W = coolant_pump_lt.calculate_power()
        coolant_pump_ht_power_W = coolant_pump_ht.calculate_power()
        coolant_pump_power_W = coolant_pump_lt_power_W + coolant_pump_ht_power_W
        #coolant_pump_lt.coolant_pump_power_W = coolant_pump_power_W 
        coolant_pump_lt.coolant_pump_power_W = coolant_pump_lt_power_W
        coolant_pump_ht.coolant_pump_power_W = coolant_pump_ht_power_W
        # %% Intercooler
        # Set T, p and m_dots here
        if consider_recup:
            intercooler.primary_T_in_K = recuperator.primary_T_out_K
            intercooler.primary_T_out_K = convert(stack.temp_coolant_inlet_degC,"degC",  "K")
            intercooler.primary_mdot_in_kg_s = recuperator.primary_mdot_in_kg_s
            intercooler.primary_p_in_Pa = recuperator.primary_p_out_Pa
        else: 
            intercooler.primary_T_in_K = compressor.temperature_out_K
            intercooler.primary_T_out_K = convert(stack.temp_coolant_inlet_degC,"degC",  "K")
            intercooler.primary_mdot_in_kg_s = compressor.air_mass_flow_kg_s * factor_parallel_compressor
            intercooler.primary_p_in_Pa = compressor.pressure_out_Pa
              
        # Compute heat flux of intercooler
        intercooler_heat_flux_W = intercooler.calculate_heat_flux("primary")
        intercooler.heat_flux_W = intercooler_heat_flux_W        
        # %% Evaporator:
        evaporator.primary_T_in_K = _params_evaporator.primary_T_in_K
        evaporator.primary_T_out_K = _params_evaporator.primary_T_out_K
        evaporator.primary_mdot_in_kg_s = hydrogen_supply_rate_g_s/1000 #g -> kg
        _evaporator_cp = evaporator.calculate_specific_heat(evaporator.primary_fluid, evaporator.primary_T_in_K, evaporator.primary_T_out_K, evaporator.primary_p_in_Pa, 10)
        evaporator_heat_flux_W = evaporator.calculate_heat_flux("primary", _evaporator_cp, _params_physics.evaporation_enthalpy_J_kg)
        evaporator.heat_flux_W = evaporator_heat_flux_W
        # %% Radiator
        radiator.thermal_power_W = (stack.heat_flux_W + intercooler_heat_flux_W + evaporator_heat_flux_W)
        radiator_heat_flux_W = radiator.thermal_power_W
        radiator_mass_kg = radiator.calculate_mass(stack.temp_coolant_out_K - 273.15) * 2 #Suggestion from Chris as safety factor for mass TODO: remove this asap
        
        # NEW: Example of using radiator size factor optimization variable
        # Apply radiator size factor if it's an optimization variable
        radiator_mass_kg *= radiator_size_factor  # Scale radiator mass based on optimization variable
        
        radiator.mass_kg = radiator_mass_kg
        # %% Tank:
        flightduration_h = _params_assumptions.flightduration_h #X h Flight time, e.g. 4 h
        tank.H2_mass_kg = tank.calculate_H2_mass(flightduration_h, hydrogen_supply_rate_g_s) 
        _, tank_mass_wet_kg = tank.calculate_mass() # We only need wet mass atm
            
        # %% Compute System Mass
        # fixed or constant masses:
        fixed_mass, _ = sum_fixed_mass(_params_mass.masses_FCM_constants)
        #masses which depend on Power:
        #compressor_mass_kg = factor_parallel_compressor * compressor.calculate_mass()["mean"]
        #compressor.mass_kg = compressor_mass_kg
        #rezi_pump_mass_kg = reci_pump.calculate_mass()["mean"]
        #reci_pump.mass_kg = rezi_pump_mass_kg
        #coolant_pump_mass_kg = coolant_pump_ht.calculate_mass()["mean"]
        #coolant_pump_ht.mass_kg = coolant_pump_mass_kg
        #coolant_pump_lt_mass_kg = coolant_pump_lt.calculate_mass()["mean"]
        #coolant_pump_lt.mass_kg = coolant_pump_lt_mass_kg
        #power_dependent_mass = sum([compressor_mass_kg, #Compressor + Turbine
        #                        rezi_pump_mass_kg, 
        #                        coolant_pump_mass_kg,
        #                        #incluce_tank_and_radiator_mass is set in parameters file
        #                        radiator_mass_kg if _params_assumptions.incluce_tank_and_radiator_mass else 0 
        #                        ])
        
        #Other dependend masses:
        cellcount_dependent_mass = stack.calculate_mass()
        H2_dependend_mass = tank_mass_wet_kg
        #incluce_tank_and_radiator_mass is set in parameters file to ex\include Tank and Radiator into system_mass_kg
        system_mass_kg = fixed_mass + cellcount_dependent_mass + (H2_dependend_mass if _params_assumptions.incluce_tank_and_radiator_mass else 0) #+ power_dependent_mass 
        module_mass_kg = fixed_mass + cellcount_dependent_mass #+ sum([compressor_mass_kg, rezi_pump_mass_kg, coolant_pump_mass_kg])
        
        thermal_pressure_drop_Pa = stack_coolant_pressure_drop_Pa #+ radiator_pressure_drop_Pa
        thermal_pressure_drop_bar = convert(thermal_pressure_drop_Pa, "Pa", "bar")

        # %% Return
        if final_bool:
            ResultModels.update(optimized_input=optimized_input,
                                optimized_cell_voltage_V=optimized_cell_voltage_V,
                                cell_voltage_V=stack.cell_voltage_V,
                                hydrogen_supply_rate_g_s=hydrogen_supply_rate_g_s,
                                hydrogen_supply_by_lambda = hydrogen_supply_by_lambda,
                                cathode_airflow_g_s = stack.cathode_flow_g_s,
                                anode_flow_g_s = stack.anode_flow_g_s,
                                stack_out_pressure_bara = stack.pressure_cathode_out_bara,
                                # power numbers
                                stack_power_W = stack.power_W,
                                compressor_shaft_power_W = compressor.shaft_power_W,
                                #compressor_electrical_power_W = compressor_electrical_power_W,
                                turbine_shaft_power_W=turbine_shaft_power_W,
                                #turbine_electrical_power_W = turbine_electrical_power_W,
                                compressor_single_assembly_shaft_power_W = compressor_single_assembly_shaft_power_W,
                                compressor_single_assembly_electrical_power_W = compressor_single_assembly_electrical_power_W,
                                compressor_total_assemblies_electrical_power_W = compressor_total_assemblies_electrical_power_W,
                                
                                reci_pump_power_W=reci_pump_power_W,
                                coolant_pump_power_W=coolant_pump_power_W,
                                # heat fluxes
                                stack_heat_flux_W=stack.heat_flux_W,
                                intercooler_heat_flux_W=intercooler_heat_flux_W,
                                recuperator_heat_flux_W = recuperator.heat_flux_W,
                                evaporator_heat_flux_W=evaporator_heat_flux_W,
                                radiator_heat_flux_W=radiator_heat_flux_W,
                                # masses
                                system_mass_kg=system_mass_kg,
                                module_mass_kg=module_mass_kg,
                                fixed_mass=fixed_mass, 
                                #power_dependent_mass=power_dependent_mass,
                                #compressor_mass_kg=compressor_mass_kg, 
                                #rezi_pump_mass_kg=rezi_pump_mass_kg, 
                                #coolant_pump_mass_kg=coolant_pump_mass_kg, 
                                radiator_mass_kg=radiator_mass_kg,
                                cellcount_dependent_mass=cellcount_dependent_mass, 
                                H2_dependend_mass=H2_dependend_mass,
                                # pressure drops
                                cathode_pressure_drop_bar = stack.cathode_pressure_drop_bar,
                                anode_pressure_drop_bar = stack.anode_pressure_drop_bar,
                                thermal_pressure_drop_bar = thermal_pressure_drop_bar,
                                # compressor
                                compressor_cor_mass_flow_g_s = 1e3*compressor.calculate_corrected_mass_flow(),
                                compressor_pressure_ratio =  compressor.pressure_out_Pa/compressor.pressure_in_Pa,
                                compressor_pressure_out_bara = convert(compressor.pressure_out_Pa, "Pa", "bar"),
                                compressor_torque_Nm = compressor.torque_Nm, 
                                compressor_RPM = compressor.RPM
                                )
        else:
            ResultModels.update(optimized_input=optimized_input,
                                optimized_cell_voltage_V=optimized_cell_voltage_V,
                                cell_voltage_V=stack.cell_voltage_V,
                                hydrogen_supply_rate_g_s=hydrogen_supply_rate_g_s,
                                system_mass_kg=system_mass_kg,
                                # power numbers
                                compressor_shaft_power_W = compressor.shaft_power_W,
                                turbine_shaft_power_W=turbine_shaft_power_W,
                                compressor_single_assembly_shaft_power_W = compressor_single_assembly_shaft_power_W,
                                compressor_single_assembly_electrical_power_W = compressor_single_assembly_electrical_power_W,
                                compressor_total_assemblies_electrical_power_W = compressor_total_assemblies_electrical_power_W,
                                reci_pump_power_W=reci_pump_power_W,
                                coolant_pump_power_W=coolant_pump_power_W,
                                # pressure drops
                                cathode_pressure_drop_bar = stack.cathode_pressure_drop_bar,
                                anode_pressure_drop_bar = stack.anode_pressure_drop_bar,
                                thermal_pressure_drop_bar = thermal_pressure_drop_bar,
                                )
        
        components = {
            "compressor": compressor,
            "turbine": turbine,
            "reci_pump": reci_pump,
            "coolant_pump_ht": coolant_pump_ht,
            "coolant_pump_lt": coolant_pump_lt,
            "radiator": radiator,
            "stack": stack,
            "intercooler": intercooler,
            "evaporator": evaporator,
            "tank": tank,
        }
        
        # Conditionally add the recuperator if the flag is True
        if consider_recup:
            components["recuperator"] = recuperator
        
        return ResultModels.result, components
    
    # Define constraint wrapper functions
    wrapper_nonlinear_constraint_Power              = partial(nonlinear_constraint_Power, evaluate_models = evaluate_models, power_constraint_kW = power_constraint_kW) 
    #wrapper_nonlinear_constraint_Temperature        = partial(nonlinear_constraint_Temperature, cell_voltage_model = cell_voltage_model)
    wrapper_nlc_pressure_delta_anodeIn_cathodeOut   = partial(nlc_pressure_delta_anodeIn_cathodeOut, cathode_pressure_drop_model=cathode_pressure_drop_model, cell_voltage_model = cell_voltage_model)
    wrapper_nlc_pressure_delta_anodeOut_cathodeIn   = partial(nlc_pressure_delta_anodeOut_cathodeIn, anode_pressure_drop_model = anode_pressure_drop_model, cell_voltage_model = cell_voltage_model)
    
    # Define the nonlinear constraints via wrapper functions
    nlc_power = NonlinearConstraint(wrapper_nonlinear_constraint_Power, 0, 1000)
    #nlc_temp = NonlinearConstraint(wrapper_nonlinear_constraint_Temperature, 1e-3, 15)
    nlc_anodeIn_cathodeOut = NonlinearConstraint(wrapper_nlc_pressure_delta_anodeIn_cathodeOut, _params_assumptions.min_stack_pressure_delta_bar, _params_assumptions.max_stack_pressure_delta_bar)
    nlc_anodeOut_cathodeIn = NonlinearConstraint(wrapper_nlc_pressure_delta_anodeOut_cathodeIn, _params_assumptions.min_stack_pressure_delta_bar, _params_assumptions.max_stack_pressure_delta_bar)
    
    # Basic constraints
    nlc = [nlc_power, #nlc_temp, 
           nlc_anodeIn_cathodeOut, nlc_anodeOut_cathodeIn]
    
    # Get optimization bounds and prepare normalization
    optimization_bounds = _params_optimization.optimization_bounds
    
    # Get normalization parameters for optimization variables that map to model features
    optimization_means = cell_voltage_model.input_data_mean.numpy()
    optimization_stds = cell_voltage_model.input_data_std.numpy()
    
    # Model feature mapping for normalization
    # Pressure Convention: Features use "barg" names, but optimization variables are "bara" after conversion
    feature_to_opt_var = [
        "current_A",                      # Feature 0: current_A
        None,                             # Feature 1: h2_concentration_perc (fixed)
        "stoich_anode_",                  # Feature 2: stoich_anode_
        "stoich_cathode_",                # Feature 3: stoich_cathode_
        "pressure_anode_in_barg",         # Feature 4: pressure_anode_in_barg (maps to bara variable)
        "pressure_cathode_in_barg",       # Feature 5: pressure_cathode_in_barg (maps to bara variable)
        "dew_point_anode_degC",           # Feature 6: dew_point_anode_degC
        "dew_point_cathode_degC",         # Feature 7: dew_point_cathode_degC
        "temp_coolant_inlet_degC",        # Feature 8: temp_coolant_inlet_degC
        "temp_coolant_outlet_degC",       # Feature 9: temp_coolant_outlet_degC
    ]
    
    # Create normalized bounds for all optimization variables
    normalized_bounds = []
    for i, opt_var_name in enumerate(_params_optimization.optimization_bounds_names):
        min_val, max_val = _params_optimization.optimization_bounds[i]
        
        # Map optimization variable to model feature for normalization
        # Pressure variables: "bara" optimization vars map to "barg" model features
        feature_name = opt_var_name
        if opt_var_name.endswith("_bara"):
            feature_name = opt_var_name.replace("_bara", "_barg")
        
        if feature_name in feature_to_opt_var:
            # Get normalization parameters from model
            feature_idx = feature_to_opt_var.index(feature_name)
            mean = optimization_means[feature_idx]
            std = optimization_stds[feature_idx]
            
            # Normalize the bounds
            normalized_min = (min_val - mean) / std
            normalized_max = (max_val - mean) / std
            normalized_bounds.append((normalized_min, normalized_max))
        else:
            # This optimization variable doesn't correspond to a model feature
            # Keep original bounds (no normalization)
            normalized_bounds.append((min_val, max_val))
    
    # Define the objective function for optimization
    def objective_function(x):
        """
        Objective function for the optimization.
        
        Parameters:
        - x: Optimization variables (subset of all model features)
        
        Returns:
        - objective: Objective value to minimize
        """
        # Evaluate the models with the optimization variables
        result_models, _ = evaluate_models(x)
        hydrogen_supply_rate_g_s =result_models.hydrogen_supply_rate_g_s  
        system_mass_kg = result_models.system_mass_kg

        # Scale the system mass such that 2 g/s hydrogen supply rate is equivalent to 100 kg system mass
        system_mass_equivalent = system_mass_kg / 100 * 2

        # Compute the objective function
        # objective = hydrogen_supply_rate_g_s * (1 - multiobjective_weighting) + system_mass_equivalent * multiobjective_weighting
        objective = (hydrogen_supply_rate_g_s - 2.0)/1

        return objective
    
    def callback_fn(xk, convergence):
        global current_iteration, last_time
        
        # Calculate time taken for the last iteration
        current_time = time.time()
        iteration_time = current_time - last_time
        last_time = current_time  # Update last_time for the next iteration
        
        print(f"Iteration: {current_iteration}, Time Taken: {iteration_time:.4f} sec, Convergence: {convergence}")
        
        current_iteration += 1
    
    # Perform the optimization using differential evolution
    result = differential_evolution(objective_function, normalized_bounds, constraints=nlc, callback=callback_fn,
                                    maxiter=_params_optimization.maxiter, popsize=_params_optimization.popsize,
                                    seed=_params_optimization.seed, recombination=_params_optimization.recombination, strategy=_params_optimization.strategy, 
                                    tol=_params_optimization.tol, polish=False, init="sobol", disp=False)
    optimization_converged = result.success
    print(f'\n{result.message} Within {current_iteration} Iterations.\n')
   
    # Evaluate the models with the optimal input
    results, components = evaluate_models(result.x, final_bool=True)
    
    # Update results
    results = results._replace(
        optimization_converged = optimization_converged,
        ambient_pressure_Pa = float(round(ambient_pressure_Pa,2)),
        ambient_temperature_K = float(round(ambient_temperature_K,2)),
        iteration = current_iteration
        )
    
    # Plot the compressor map with the optimized operating point highlighted
    compressor.plot_compressor_map()
    
    return results, components