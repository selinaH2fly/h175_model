# Import libraries
import torch
import gpytorch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import differential_evolution, NonlinearConstraint
from scipy.spatial import ConvexHull, Delaunay
import CoolProp.CoolProp as CP
from scipy.constants import physical_constants
from pathlib import Path
#
from functools import partial, partialmethod
from constraints import (nonlinear_constraint_Power, 
                         nonlinear_constraint_Temperature,
                         nonlinear_constraint_Temperature_delta,
                         nlc_pressure_delta_anodeIn_cathodeOut,
                         nlc_pressure_delta_anodeOut_cathodeIn,
                         nlc_DoE_cathode_rh,
                         nlc_DoE_cathode_stoich,
                         nlc_DoE_pressure_stack,
                         nlc_DoE_coolant,
                         nlc_DoE_anode_stoich,
                         alphashape_function, pop_init#,
                         #, ConvergenceTracker
                         )

# Import custom classes and functions
import parameters
from parameters import VariableContainer
import data_processing
from Components.compressor import Compressor
from Components.turbine import Turbine
from Components.recirculation_pump import Recirculation_Pump
from Components.coolant_pump import Coolant_Pump
from Components.radiator import Radiator
from Components.stack import Stack
from Components.tank import Tank
from Components.heat_exchanger import Intercooler, Evaporator
from Components.heat_exchanger_ntu import Recuperator
from Components.bop_surrogate import calculate_quadratic_pressure_drop
from basic_physics import compute_air_mass_flow, icao_atmosphere, convert, convert2NLPM, convert_NLPM_2_g_s
from mass_estimation import sum_fixed_mass, sum_power_dependent_mass, sum_cellcount_dependent_mass
from shapely.geometry import Point
import os
import time
# Define a global variable to track iterations
current_iteration = 0
last_time = time.time()  # Initialize the timer

def optimize_inputs_evolutionary(cell_voltage_model, cathode_pressure_drop_model, anode_pressure_drop_model, flight_level_100ft, cellcount=275,
                                 power_constraint_kW=None, consider_turbine=True, consider_recup=False, compressor_map=None, end_of_life=False,
                                 multiobjective_weighting=0, constraint=True):
    """
    Optimize the (cell) voltage predicted by the GPyTorch model with a (cell) power constraint using differential evolution.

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
    - optimal_input: The optimal input values in the original scale.
    - hydrogen_mass_flow_g_s: The minimized target.
    - compressor_power: The power of the compressor.
    """
    
    # Load parameters
    _params_optimization = parameters.Optimization_Parameters()
    _params_assumptions = parameters.Assumptions()
    _params_compressor = parameters.Compressor_Parameters()
    _params_compressor.compressor_map = compressor_map # Set the compressor map into the parameters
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
    
    # Evaluate ambient conditions
    ambient_temperature_K, ambient_pressure_Pa = icao_atmosphere(flight_level_100ft)
    #_, pressure_ambient_FL0_Pa = icao_atmosphere(0)
    
    # Adjust pressures of bounds to altitude
    _params_optimization.bounds[3] = (np.array(_params_optimization.bounds[3]) + convert(ambient_pressure_Pa, 'Pa','bar')).tolist()# - convert(pressure_ambient_FL0_Pa, 'Pa','bar')
    _params_optimization.bounds[7] = (np.array(_params_optimization.bounds[7]) + convert(ambient_pressure_Pa, 'Pa','bar')).tolist()#- convert(pressure_ambient_FL0_Pa, 'Pa','bar')
    
    # Load DoE-Data
    path = Path("../../../03_stack/02_doe_data/01_p10_doe_basic_files/02_TV500106_750A/FC-P10-275C-H0C-SN0014 - H2Fly DOE averaged.xlsx")
    DoE_data, _ = data_processing.load_high_amp_doe_data(path)

    # Reduce DoE-Data to optimized parameters
    Optimized_DoE_data_variables = data_processing.voltage_input_data_dict(DoE_data,_params_physics)
    Optimized_DoE_data_variables = pd.DataFrame(Optimized_DoE_data_variables)
    columns_list = Optimized_DoE_data_variables.columns.tolist()

    # Cut DoE data at upper bounds
    #for i in range((len(_params_optimization.bounds))):
    #    if i != 0:
    #        Optimized_DoE_data_variables.loc[Optimized_DoE_data_variables[columns_list[i]]>_params_optimization.bounds[i][1], columns_list[i]] = _params_optimization.bounds[i][1]

    # Define alpha shape function
    plot_alphashapes = False # Set True if alpha shapes of DOE data should be plotted.
    alphashape_cathode_rh = alphashape_function(Optimized_DoE_data_variables[["current_A","cathode_rh_in_perc"]], 0.01, plot_alphashapes)
    alphashape_stoich_cathode = alphashape_function(Optimized_DoE_data_variables[["current_A","stoich_cathode"]], 0.001, plot_alphashapes)
    alphashape_pressure_cathode = alphashape_function(Optimized_DoE_data_variables[["current_A","pressure_cathode_in_bara"]], 0.001, plot_alphashapes)
    alphashape_temp_coolant_in = alphashape_function(Optimized_DoE_data_variables[["current_A","temp_coolant_inlet_degC"]], 0.005, plot_alphashapes)
    alphashape_temp_coolant_out = alphashape_function(Optimized_DoE_data_variables[["current_A","temp_coolant_outlet_degC"]], 0.005, plot_alphashapes)
    alphashape_stoich_anode = alphashape_function(Optimized_DoE_data_variables[["current_A","stoich_anode"]], 0.001, plot_alphashapes)
    alphashape_pressure_anode = alphashape_function(Optimized_DoE_data_variables[["current_A","pressure_anode_in_bara"]],0, plot_alphashapes)

    # Cut data and build convex hull of DoE parameters for init population
    Optimized_DoE_data_variables_cut = Optimized_DoE_data_variables[::5]
    DoE_envelope = ConvexHull(Optimized_DoE_data_variables_cut.values)
    DoE_envelope_Delaunay = Delaunay(Optimized_DoE_data_variables_cut.values[DoE_envelope.vertices])

    # Consider the compressor map if provided
    compressor_map = getattr(_params_compressor, "compressor_map_" + compressor_map) if compressor_map else None


    # Instantiate components
    compressor      =   Compressor(mass_estimator=_params_mass, isentropic_efficiency=_params_compressor.isentropic_efficiency,
                                   electric_efficiency=_params_compressor.electric_efficiency,
                                   temperature_in_K=ambient_temperature_K, pressure_in_Pa=ambient_pressure_Pa,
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
    
    stack           =   Stack(cellcount=cellcount, #anode_pressure_drop_coefficients=_params_stack.anode_pressure_drop_coefficients,
                              cooling_pressure_drop_coefficients=_params_stack.cooling_pressure_drop_coefficients)
    
    intercooler     =   Intercooler(effectiveness=_params_intercooler.effectiveness, primary_fluid = _params_intercooler.primary_fluid,
                                    coolant_fluid=_params_intercooler.primary_fluid , ALLOWED_FLUIDS=_params_intercooler.ALLOWED_FLUIDS)
    
    evaporator      =   Evaporator(effectiveness=_params_evaporator.effectiveness, primary_p_in_Pa = _params_evaporator.primary_p_in_Pa,
                                   primary_fluid = _params_evaporator.primary_fluid , coolant_fluid=_params_evaporator.primary_fluid , ALLOWED_FLUIDS=_params_evaporator.ALLOWED_FLUIDS)
    if consider_recup:
        recuperator     =   Recuperator(effectiveness=_params_recuperator.effectiveness, primary_fluid = _params_recuperator.primary_fluid, coolant_fluid=_params_recuperator.coolant_fluid,
                                        primary_nominal_pressure_drop_Pa = _params_recuperator.primary_nominal_pressure_drop_Pa, primary_nominal_flow_rate_kg_s = _params_recuperator.primary_nominal_flow_rate_kg_s,
                                        coolant_nominal_pressure_drop_Pa = _params_recuperator.coolant_nominal_pressure_drop_Pa, coolant_nominal_flow_rate_kg_s = _params_recuperator.coolant_nominal_flow_rate_kg_s)
    
    tank            =   Tank(massfraction=_params_tank.massfraction , H2_mass_kg=0 , fixed_mass_kg=_params_tank.fixed_mass_kg,
                             pressure_bar=_params_tank.pressure_bar)
    
    def evaluate_models(x, final_bool=False): # TODO: refactor this function that became too long and complex
        """
        Helper function to evaluate models and compute necessary values.

        Parameters:
        - x: Normalized input variables.
        - final_bool: Boolean to indicate whether the function is called in the final iteration.

        Returns:
        - optimal_input: Denormalized optimal input variables.
        - cell_voltage: Denormalized cell voltage.
        - compressor_power_W: Computed compressor power.
        - turbine_shaft_power_W: Computed turbine power.
        - reci_pump_power_W: Computed recirculation pump power.
        - coolant_pump_power_W: Computed coolant pump power.
        - hydrogen_mass_flow_g_s: Computed hydrogen mass flow rate.
        ...
        """

        # Directly use the namedtuple to create instances
        ResultModels = VariableContainer()
        
        # %% Cell Voltage Model

        # Evaluate the cell voltage model
        x_tensor = torch.tensor(x, dtype=torch.float).unsqueeze(0)

        cell_voltage_model.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            cell_voltage = cell_voltage_model.model(x_tensor).mean.item()

        # Denormalize
        optimized_input = x * np.array(cell_voltage_model.input_data_std) + np.array(cell_voltage_model.input_data_mean)
        optimized_cell_voltage_V = (cell_voltage * cell_voltage_model.target_data_std + cell_voltage_model.target_data_mean).numpy()
        
        # %% Stack
        stack.current_A = optimized_input[0]
        stack.cathode_rh_in_perc = optimized_input[1]
        stack.stoich_cathode = optimized_input[2]
        stack.pressure_cathode_in_bara = optimized_input[3]
        stack.temp_coolant_inlet_degC = optimized_input[4]
        stack.temp_coolant_outlet_degC = optimized_input[5]
        stack.stoich_anode = optimized_input[6]
        stack.pressure_anode_in_bara = optimized_input[7]

        # Consider the end of life derating factor which is linearly dependent on the current density
        if end_of_life:
            current_density_A_m2 = stack.current_A / _params_stack.cell_area_m2
            derating_factor = 1 - (1 - _params_EoL.reference_derating_factor)/_params_EoL.reference_current_density_A_m2 * current_density_A_m2
            optimized_cell_voltage_V *= derating_factor

        # Set stack attributes:
        stack.cell_voltage_V = optimized_cell_voltage_V
        stack.power_W = stack.calculate_power()
        stack.temp_coolant_in_K = convert(stack.temp_coolant_inlet_degC, "degC", "K")
        stack.temp_coolant_out_K = convert(stack.temp_coolant_outlet_degC, "degC", "K")
        
        # Compute the coolant flow rate
        stack.coolant_flow_m3_s = stack.calculate_coolant_flow(ambient_pressure_Pa)
        
        # Compute the cooling pressure drop across the stack
        stack_pressure_drop_Pa = stack.calculate_pressure_drop_cooling() # TODO: include stack pressure drop GPR model; caution: High-Amp DoE s.t. water as a coolant!
            
        # Compute heat produced by the stack:
        stack.heat_flux_W = stack.calculate_heat_flux()
        
        # Calculate the needed cathode air mass flow under consideration of the needed stoichiometry, current and cellcount
        cathode_airflow_kg_s = compute_air_mass_flow(stoichiometry=stack.stoich_cathode, current_A=stack.current_A, cellcount=cellcount)
        
        # Calculate air density at the cathode inlet
        air_density_kg_m3 = CP.PropsSI("D", "T", stack.temp_coolant_in_K, "P", convert(stack.pressure_cathode_in_bara,"bar","Pa"), "Air")
        
        # Calculate volumetric flow rate in cathode
        cathode_stack_flow_in_lpm = cathode_airflow_kg_s/air_density_kg_m3*60000
        
        # Convert flow rate to normal conditions at Stack inlet
        cathode_stack_flow_in_NLPM = convert2NLPM(cathode_stack_flow_in_lpm, stack.temp_coolant_in_K, stack.pressure_cathode_in_bara)# * (stack.pressure_cathode_in_bara/_params_physics.sea_level_ambient_pressure_bar) * (_params_physics.norm_temperature_K/stack.temp_coolant_in_K) 
        
        # Compute the stack cathode pressure drop
        cathode_pressure_drop_bar = stack.calculate_pressure_drop_cathode(cathode_pressure_drop_model, stack.current_A, cathode_stack_flow_in_NLPM)
        
        # Compute the cathode stack outlet pressure        
        stack.pressure_cathode_out_bara = stack.pressure_cathode_in_bara - cathode_pressure_drop_bar
        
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
        compressor.torque_Nm = compressor.calculate_torque(compressor_single_assembly_shaft_power_W)
        compressor.RPM = compressor.get_compressor_rpm()
        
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
        reci_pump.fixed_recirculation_ratio=70/30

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
        hydrogen_reci_g_s = hydrogen_recirculated_mol_s*CP.PropsSI('M', 'Hydrogen')*1000

        # Calculate hydrogen supply rate delivered by tank
        hydrogen_supply_rate_g_s = hydrogen_supply_by_lambda_g_s-hydrogen_reci_g_s
        hydrogen_supply_by_lambda = hydrogen_supply_rate_g_s/hydrogen_consumption_rate_stack_g_s
        
        # Transform mol_s in liter_per_minute (lpm)
        hydrogen_recirculated_NLPM = hydrogen_recirculated_mol_s*_params_physics.norm_volume*60000 # hydrogen_reci_g_s/(H2_density*1000)*60000
        hydrogen_recirculated_g_s = convert_NLPM_2_g_s(hydrogen_recirculated_NLPM, "H2", stack.temp_coolant_in_K, stack.pressure_anode_in_bara)
        
        nitrogen_recirculated_NLPM = nitrogen_recirculated_mol_s*_params_physics.norm_volume*60000  # nitrogen_reci_g_s/(N2_density*1000)*60000
        nitrogen_recirculated_g_s = convert_NLPM_2_g_s(nitrogen_recirculated_NLPM, "N2", stack.temp_coolant_in_K, stack.pressure_anode_in_bara)
        
        # Define total reci-pump volume flow at Stack inlet
        reci_pump_anode_volume_flow_in_NLPM=hydrogen_recirculated_NLPM + nitrogen_recirculated_NLPM

        
        # Define densities for H2 at normal conditions
        H2_density = CP.PropsSI("D", "T", stack.temp_coolant_in_K, "P", stack.pressure_anode_in_bara, "Hydrogen")#273.15, 101325
        
        # Calculate volume flow from tank in liter per minute at anode inlet for H2 
        tank_anode_volume_flow_in_lpm = hydrogen_supply_rate_g_s/(H2_density*1000)*60000
        #tank_anode_volume_flow_in_NLPM = convert2NLPM(tank_anode_volume_flow_in_nlpm, stack.temp_coolant_in_K, stack.pressure_anode_in_bara)

        # Calculate total anode stack flow in nlpm
        #total_anode_stack_flow_in_nlpm = reci_pump_anode_volume_flow_in_lpm+tank_anode_volume_flow_in_nlpm
        total_anode_stack_flow_in_NLPM = reci_pump_anode_volume_flow_in_NLPM + convert2NLPM(tank_anode_volume_flow_in_lpm, stack.temp_coolant_in_K, stack.pressure_anode_in_bara)
        total_anode_stack_flow_g_s = hydrogen_recirculated_g_s + nitrogen_recirculated_g_s + hydrogen_supply_rate_g_s
        
        # Compute the anode pressure out
        stack.anode_pressure_drop_Pa = stack.calculate_pressure_drop_anode(anode_pressure_drop_model, stack.current_A, total_anode_stack_flow_in_NLPM) # TODO: compute based on bop surrogate method
        anode_pressure_drop_bar = convert(stack.anode_pressure_drop_Pa, "Pa", "bara")  
    
        stack.pressure_anode_out_bara= stack.pressure_anode_in_bara - anode_pressure_drop_bar
        
        # Estimate the BoP pressure drop in the recirculation loop
        #anode_BoP_pressure_drop_Pa = reci_pump.calculate_BoP_pressure_drop()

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
        coolant_pump_ht.head_Pa = stack_pressure_drop_Pa + radiator_pressure_drop_Pa # coolant_pump.head_Pa = stack_pressure_drop + radiator_pressure_drop (including 0.1 bar additional HT pressure drop)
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
        radiator.mass_kg = radiator_mass_kg
        # %% Tank:
        flightduration_h = _params_assumptions.flightduration_h #X h Flight time, e.g. 4 h
        tank.H2_mass_kg = tank.calculate_H2_mass(flightduration_h, hydrogen_supply_rate_g_s) 
        _, tank_mass_wet_kg = tank.calculate_mass() # We only need wet mass atm
            
        # %% Compute System Mass
        # fixed or constant masses:
        fixed_mass, _ = sum_fixed_mass(_params_mass.masses_FCM_constants)
        #masses which depend on Power:
        compressor_mass_kg = factor_parallel_compressor * compressor.calculate_mass()["mean"]
        compressor.mass_kg = compressor_mass_kg
        rezi_pump_mass_kg = reci_pump.calculate_mass()["mean"]
        reci_pump.mass_kg = rezi_pump_mass_kg
        coolant_pump_mass_kg = coolant_pump_ht.calculate_mass()["mean"]
        coolant_pump_ht.mass_kg = coolant_pump_mass_kg
        coolant_pump_lt_mass_kg = coolant_pump_lt.calculate_mass()["mean"]
        coolant_pump_lt.mass_kg = coolant_pump_lt_mass_kg
        power_dependent_mass = sum([compressor_mass_kg, #Compressor + Turbine
                                rezi_pump_mass_kg, 
                                coolant_pump_mass_kg,
                                #incluce_tank_and_radiator_mass is set in parameters file
                                radiator_mass_kg if _params_assumptions.incluce_tank_and_radiator_mass else 0 
                                ])
        
        #Other dependend masses:
        cellcount_dependent_mass = stack.calculate_mass()
        H2_dependend_mass = tank_mass_wet_kg
        #incluce_tank_and_radiator_mass is set in parameters file to ex\include Tank and Radiator into system_mass_kg
        system_mass_kg = fixed_mass + power_dependent_mass + cellcount_dependent_mass + (H2_dependend_mass if _params_assumptions.incluce_tank_and_radiator_mass else 0)
        module_mass_kg = fixed_mass + sum([compressor_mass_kg, rezi_pump_mass_kg, coolant_pump_mass_kg]) + cellcount_dependent_mass
        
        thermal_pressure_drop_Pa = stack_pressure_drop_Pa #+ radiator_pressure_drop_Pa
        thermal_pressure_drop_bar = convert(thermal_pressure_drop_Pa, "Pa", "bar")

        # %% Return
        if final_bool:
            ResultModels.update(optimized_input=optimized_input,
                                optimized_cell_voltage_V=optimized_cell_voltage_V,
                                cell_voltage_V=stack.cell_voltage_V,
                                hydrogen_supply_rate_g_s=hydrogen_supply_rate_g_s,
                                hydrogen_supply_by_lambda = hydrogen_supply_by_lambda,
                                cathode_airflow_g_s = 1e3*cathode_airflow_kg_s,
                                anode_flow_g_s = total_anode_stack_flow_g_s,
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
                                power_dependent_mass=power_dependent_mass,
                                compressor_mass_kg=compressor_mass_kg, 
                                rezi_pump_mass_kg=rezi_pump_mass_kg, 
                                coolant_pump_mass_kg=coolant_pump_mass_kg, 
                                radiator_mass_kg=radiator_mass_kg,
                                cellcount_dependent_mass=cellcount_dependent_mass, 
                                H2_dependend_mass=H2_dependend_mass,
                                # pressure drops
                                cathode_pressure_drop_bar = cathode_pressure_drop_bar,
                                anode_pressure_drop_bar = anode_pressure_drop_bar,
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
                                cathode_pressure_drop_bar = cathode_pressure_drop_bar,
                                anode_pressure_drop_bar = anode_pressure_drop_bar,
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
    
    wrapper_nonlinear_constraint_Power = partial(nonlinear_constraint_Power, 
                                                 evaluate_models = evaluate_models, 
                                                 power_constraint_kW = power_constraint_kW)
    
    wrapper_nonlinear_constraint_Temperature = partial(nonlinear_constraint_Temperature, 
                                                       cell_voltage_model = cell_voltage_model)
    
    wrapper_nonlinear_constraint_Temperature_delta = partial(nonlinear_constraint_Temperature_delta, 
                                                       cell_voltage_model = cell_voltage_model)
    
    wrapper_nlc_pressure_delta_anodeIn_cathodeOut = partial(nlc_pressure_delta_anodeIn_cathodeOut, 
                                                 evaluate_models = evaluate_models, 
                                                 cell_voltage_model = cell_voltage_model)
    
    wrapper_nlc_pressure_delta_anodeOut_cathodeIn = partial(nlc_pressure_delta_anodeOut_cathodeIn, 
                                                 evaluate_models = evaluate_models, 
                                                 cell_voltage_model = cell_voltage_model)
    
    wrapper_nlc_DoE_cathode_rh = partial(nlc_DoE_cathode_rh, 
                                             cell_voltage_model = cell_voltage_model,
                                             alphashape_cathode_rh= alphashape_cathode_rh)
    
    wrapper_nlc_DoE_cathode_stoich = partial(nlc_DoE_cathode_stoich, 
                                             cell_voltage_model = cell_voltage_model,
                                             alphashape_stoich_cathode= alphashape_stoich_cathode)
    
    wrapper_nlc_DoE_pressure_stack = partial(nlc_DoE_pressure_stack,
                                             cell_voltage_model = cell_voltage_model,
                                             alphashape_pressure_cathode = alphashape_pressure_cathode,
                                             alphashape_pressure_anode = alphashape_pressure_anode)
    
    wrapper_nlc_DoE_coolant     = partial(nlc_DoE_coolant, 
                                             cell_voltage_model = cell_voltage_model, 
                                             alphashape_temp_coolant_in = alphashape_temp_coolant_in,
                                             alphashape_temp_coolant_out = alphashape_temp_coolant_out)
    
    wrapper_nlc_DoE_anode_stoich = partial(nlc_DoE_anode_stoich,
                                           cell_voltage_model = cell_voltage_model,
                                           alphashape_stoich_anode = alphashape_stoich_anode)
    
    # Check for DoE constraint setting and define the nonlinear constraints
    nlc_power = NonlinearConstraint(wrapper_nonlinear_constraint_Power, 0, 1000)
    nlc_temp = NonlinearConstraint(wrapper_nonlinear_constraint_Temperature, 1, np.inf)
    nlc_temp_delta = NonlinearConstraint(wrapper_nonlinear_constraint_Temperature_delta, 0, np.inf)
    nlc_anodeIn_cathodeOut = NonlinearConstraint(wrapper_nlc_pressure_delta_anodeIn_cathodeOut, _params_assumptions.min_stack_pressure_delta_bar, _params_assumptions.max_stack_pressure_delta_bar)
    nlc_anodeOut_cathodeIn = NonlinearConstraint(wrapper_nlc_pressure_delta_anodeOut_cathodeIn, _params_assumptions.min_stack_pressure_delta_bar, _params_assumptions.max_stack_pressure_delta_bar)
    nlc_DoE_rh = NonlinearConstraint(wrapper_nlc_DoE_cathode_rh,0, np.inf)
    nlc_DoE_cath_stoich = NonlinearConstraint(wrapper_nlc_DoE_cathode_stoich,0, np.inf)
    nlc_DoE_stack_pressure = NonlinearConstraint(wrapper_nlc_DoE_pressure_stack,0, np.inf)
    nlc_DoE_coolantPump = NonlinearConstraint(wrapper_nlc_DoE_coolant,0, np.inf)
    nlc_DoE_an_stoich = NonlinearConstraint(wrapper_nlc_DoE_anode_stoich,0, np.inf)
    
    if constraint:            
        nlc = [nlc_power, nlc_DoE_rh, nlc_DoE_cath_stoich, nlc_DoE_stack_pressure, nlc_DoE_coolantPump, nlc_DoE_an_stoich, nlc_anodeIn_cathodeOut, nlc_anodeOut_cathodeIn, nlc_temp_delta]
    else:
        nlc = [nlc_power, nlc_temp, nlc_anodeIn_cathodeOut, nlc_anodeOut_cathodeIn, nlc_temp_delta]

    # Normalize the bounds
    normalized_bounds = [((min_val - mean) / std, (max_val - mean) / std ) for (min_val, max_val), mean, std in \
                         zip(_params_optimization.bounds, cell_voltage_model.input_data_mean.numpy(), cell_voltage_model.input_data_std.numpy())]    

    
    # Set up initial population to speed up differential evolution 
    #callback = ConvergenceTracker(tolerance=1e-5, window_size=40) #activate if you need some convergence information
    initial_population = pop_init(Optimized_DoE_data_variables, 
                                    DoE_envelope_Delaunay,
                                    cell_voltage_model, 
                                    _params_optimization, 
                                    power_constraint_kW,
                                    cellcount)
    
    # Define the objective function for optimization
    def objective_function(x):

        # Evaluate the models with the normalized input
        result_models, _ = evaluate_models(x)
        hydrogen_supply_rate_g_s =result_models.hydrogen_supply_rate_g_s  
        system_mass_kg = result_models.system_mass_kg

        # Scale the system mass such that 2 g/s hydrogen supply rate is equivalent to 100 kg system mass
        system_mass_equivalent = system_mass_kg / 100 * 2

        # Compute the objective function
        objective = hydrogen_supply_rate_g_s * (1 - multiobjective_weighting) + system_mass_equivalent * multiobjective_weighting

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
                                    tol=_params_optimization.tol, polish=False, init=initial_population, disp=False)#, , workers=-1
    
    optimization_converged = result.success
    print(f'\n{result.message}\n')
    
    # DoE_constraint = np.array([nlc_DoE_cathode_rh(result.x, cell_voltage_model = cell_voltage_model, alphashape_cathode_rh = alphashape_cathode_rh), 
    #                            nlc_DoE_cathode_stoich(result.x, cell_voltage_model = cell_voltage_model, alphashape_stoich_cathode = alphashape_stoich_cathode),
    #                            nlc_DoE_pressure_stack(result.x, evaluate_models = evaluate_models, 
    #                                                   cell_voltage_model = cell_voltage_model, 
    #                                                   alphashape_pressure_cathode = alphashape_pressure_cathode, 
    #                                                   alphashape_pressure_anode = alphashape_pressure_anode),
    #                            nlc_DoE_coolant(result.x, cell_voltage_model = cell_voltage_model, 
    #                                            alphashape_temp_coolant_in = alphashape_temp_coolant_in, 
    #                                            alphashape_temp_coolant_out = alphashape_temp_coolant_out),
    #                            nlc_DoE_anode_stoich(result.x, cell_voltage_model = cell_voltage_model, alphashape_stoich_anode = alphashape_stoich_anode)])
    
    #check convergence criteria #TODO kill it
    #if optimization_converged:
    #    if constraint and all(x > 0 for x in DoE_constraint) and 0<= wrapper_nonlinear_constraint_Power(result.x) <=1000:
    #        optimization_converged="True"
    #        print("\n solution converged \n")
    #    elif constraint and (nonlinear_constraint_Power(result.x)<0 or nonlinear_constraint_Power(result.x)>1000 or any(x < 0 for x in DoE_constraint)):
    #        optimization_converged= "False"
    #        print("\n DoE constraint not converged \n")
    #    elif nonlinear_constraint_Power(result.x)<0 or nonlinear_constraint_Power(result.x)>1000 or nonlinear_constraint_Anode_Pressure(result.x)<0.05 or wrapper_nonlinear_constraint_Temperature(result.x)<0:
    #        optimization_converged= "False"
    #        print("\n DoE constraint not converged \n")
    #    else:
    #        optimization_converged="True"
    #        print("\n solution converged \n")
    #else:
    #    optimization_converged="False"
    #    print("\n solution not converged \n")
   
    # Evaluate the models with the optimal input
    results, components = evaluate_models(result.x, final_bool=True)
    
    # Update results
    results = results._replace(
        #stack_power_W = stack_power_W,
        optimization_converged = optimization_converged,
        ambient_pressure_Pa = round(ambient_pressure_Pa,2),
        ambient_temperature_K = round(ambient_temperature_K,2),
        )
    
    # Plot the compressor map with the optimized operating point highlighted
    compressor.plot_compressor_map()
    
    return results, components