"""
Refactored anode hydrogen supply system simulation with systematic mass balance equations.
Udes descriptive variable names with units for clarity.
"""

import numpy as np
import math
import pandas as pd
import CoolProp.CoolProp as CP
from dataclasses import dataclass, field
from typing import Tuple, Dict, List, Optional
import CoolProp.HumidAirProp as HAP
import anode_model_run
from Components.recirculation_pump import Recirculation_Pump
from Components.valve import PressureReducerValve, PressureRegulatedValve,PurgeValve



# Constants with units
MOLAR_MASS_HYDROGEN_KG_PER_MOL = 2.016e-3
MOLAR_MASS_NITROGEN_KG_PER_MOL = 28.014e-3
FARADAY_CONSTANT_C_PER_MOL = 96485
UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K = 8.314
STANDARD_GRAVITY_M_PER_S2 = 9.80665

@dataclass
class MassBalanceResults:
    """Results from mass balance calculations with explicit units"""
    # Hydrogen mass flows [kg/s]
    consumed_hydrogen_mass_flow_kg_s: float
    inlet_hydrogen_mass_flow_kg_s: float
    supply_hydrogen_mass_flow_kg_s: float
    outlet_hydrogen_mass_flow_kg_s: float
    recirculated_hydrogen_mass_flow_kg_s: float
    
    # Nitrogen mass flows [kg/s]
    inlet_nitrogen_mass_flow_kg_s: float
    outlet_nitrogen_mass_flow_kg_s: float
    recirculated_nitrogen_mass_flow_kg_s: float
    diffusion_nitrogen_mass_flow_kg_s: float
    
    # Ratios and concentrations
    recirculation_ratio: float
    purge_fraction: float
    hydrogen_mole_fraction_inlet: float
    anode_stoichiometry: float
    
    # Derived properties
    total_inlet_mass_flow_kg_s: float = field(init=False)
    total_outlet_mass_flow_kg_s: float = field(init=False)
    
    def __post_init__(self):
        """Calculate derived properties after initialization"""
        self.total_inlet_mass_flow_kg_s = (
            self.inlet_hydrogen_mass_flow_kg_s + 
            self.inlet_nitrogen_mass_flow_kg_s
        )
        self.total_outlet_mass_flow_kg_s = (
            self.outlet_hydrogen_mass_flow_kg_s + 
            self.outlet_nitrogen_mass_flow_kg_s
        )

@dataclass
class AnodeSystemState:
    """Complete anode system state with explicit units"""
    mass_balance: MassBalanceResults
    temperatures_k: Dict[str, float]          # K
    pressures_pa: Dict[str, float]            # Pa
    compositions: Dict[str, float]            # mass or mole fractions
    power_consumption_w: float                # W
    current_a: float                          # A
    cell_count: int


def calculate_mass_balance(
    current_a: float, 
    cell_count: int,
    lambda_anode: float,
    h2_concentration_target: float,
    diffusion_nitrogen_mass_flow_kg_s: float
) -> MassBalanceResults:
    """
    Calculate steady-state mass balance using the 8-equation system
    
    Parameters:
    -----------
    current_a : float
        Stack current [A]
    cell_count : int
        Number of cells
    diffusion_nitrogen_mass_flow_kg_s : float
        N2 crossover rate [kg/s]
    
    Returns:
    --------
    MassBalanceResults with all flow rates
    """
    
    # Calculate H2 consumption from electrochemistry
    # I = n*F*N_dot_H2, so N_dot_H2 = I/(2*F) for H2 → 2H+ + 2e-
    hydrogen_molar_consumption_mol_per_s = current_a * cell_count / (2 * FARADAY_CONSTANT_C_PER_MOL)
    consumed_hydrogen_mass_flow_kg_s = hydrogen_molar_consumption_mol_per_s * MOLAR_MASS_HYDROGEN_KG_PER_MOL

    # Equation: Mdot H2,in = lambda * Mdot H2,consumed
    inlet_hydrogen_mass_flow_kg_s =  lambda_anode * consumed_hydrogen_mass_flow_kg_s
    
    # From concentration requirement: 
    # CH2 = n_H2/(n_H2 + n_N2) = (mdot_H2/M_H2)/((mdot_H2/M_H2) + (mdot_N2/M_N2))
    # Solving for mdot_N2_inlet:
    
    inlet_nitrogen_mass_flow_kg_s = inlet_hydrogen_mass_flow_kg_s *  (1 - h2_concentration_target) *MOLAR_MASS_NITROGEN_KG_PER_MOL / (h2_concentration_target * MOLAR_MASS_HYDROGEN_KG_PER_MOL)

    # N2 outlet flow (accumulation due to diffusion)
    outlet_nitrogen_mass_flow_kg_s = inlet_nitrogen_mass_flow_kg_s + diffusion_nitrogen_mass_flow_kg_s
    
    # Recirculation ratio from N2 balance
    if outlet_nitrogen_mass_flow_kg_s > 0:
        recirculation_ratio = inlet_nitrogen_mass_flow_kg_s / outlet_nitrogen_mass_flow_kg_s
    else:
        recirculation_ratio = 0.0
    
    # H2 flows
    outlet_hydrogen_mass_flow_kg_s = inlet_hydrogen_mass_flow_kg_s - consumed_hydrogen_mass_flow_kg_s
    recirculated_hydrogen_mass_flow_kg_s = recirculation_ratio * outlet_hydrogen_mass_flow_kg_s
    supply_hydrogen_mass_flow_kg_s = inlet_hydrogen_mass_flow_kg_s - recirculated_hydrogen_mass_flow_kg_s
    
    # N2 recirculated flow
    recirculated_nitrogen_mass_flow_kg_s = recirculation_ratio * outlet_nitrogen_mass_flow_kg_s
    
    # Purge fraction
    purge_fraction = 1 - recirculation_ratio
    
    return MassBalanceResults(
        consumed_hydrogen_mass_flow_kg_s=consumed_hydrogen_mass_flow_kg_s,
        inlet_hydrogen_mass_flow_kg_s=inlet_hydrogen_mass_flow_kg_s,
        supply_hydrogen_mass_flow_kg_s=supply_hydrogen_mass_flow_kg_s,
        outlet_hydrogen_mass_flow_kg_s=outlet_hydrogen_mass_flow_kg_s,
        recirculated_hydrogen_mass_flow_kg_s=recirculated_hydrogen_mass_flow_kg_s,
        inlet_nitrogen_mass_flow_kg_s=inlet_nitrogen_mass_flow_kg_s,
        outlet_nitrogen_mass_flow_kg_s=outlet_nitrogen_mass_flow_kg_s,
        recirculated_nitrogen_mass_flow_kg_s=recirculated_nitrogen_mass_flow_kg_s,
        diffusion_nitrogen_mass_flow_kg_s=diffusion_nitrogen_mass_flow_kg_s,
        recirculation_ratio=recirculation_ratio,
        purge_fraction=purge_fraction,
        hydrogen_mole_fraction_inlet=h2_concentration_target,
        anode_stoichiometry=lambda_anode
    )

def calculate_nitrogen_diffusion_rate(current_A: float, cellcount: int) -> float:
    """
    Calculate nitrogen diffusion rate based on current
    Using correlation from original code with improvements
    """
    # Improved correlation (original had syntax error)
    if current_A > 0:
        # Base diffusion rate correlation
        base_rate = (1.2578 + math.log(current_A) - 2.6091) * 1e-9
        # Scale by cell count and convert to kg/s
        M_N2 = 28.014e-3  # kg/mol
        diffusion_rate = base_rate * M_N2 * cellcount / 1000
    else:
        diffusion_rate = 1e-12  # Minimal diffusion at zero current
    
    return max(diffusion_rate, 1e-12)  # Ensure positive

def simulate_anode_system(
    flight_level: int,
    inputs,
    current_a: float,
    cell_count: int = 455,
) -> Dict:
    """
    Enhanced anode simulation incorporating systematic mass balance
    
    Arguments:
    ----------
    flight_level : int
        Altitude in flight levels
    inputs : object
        Input class instance with system parameters
    current_a : float
        Stack current [A]
    cell_count : int
        Number of cells in stack
    system_params : SystemParameters, optional
        System configuration parameters
    
    Returns:
    --------
    Dict with system state and component information
    """
    
    # Get current index for input arrays
    current_idx = inputs.stack_current_levels.index(current_a)
    
    # Import parameters (keeping original structure)
    _params_physics = anode_model_run.PhysicalParameters()
    _params_recirculation_pump = anode_model_run.RecirculationPumpParameters()
    _params_anode = anode_model_run.AnodeParameters()
    _params_shut_off_valve = anode_model_run.ShutOffValveParameters()
    

    # Calculate nitrogen diffusion rate
    diffusion_nitrogen_mass_flow_kg_s = calculate_nitrogen_diffusion_rate(current_a, cell_count)
    
    # Solve mass balance equations
    mass_balance = calculate_mass_balance(
        current_a=current_a,
        cell_count=cell_count,
        lambda_anode=_params_anode.lambda_supply,  
        h2_concentration_target=_params_anode.hydrogen_concentration_supply,
        diffusion_nitrogen_mass_flow_kg_s=diffusion_nitrogen_mass_flow_kg_s
    )
    
    print(f"Mass Balance Results for {current_a}A:")
    print(f"  H2 supply: {mass_balance.supply_hydrogen_mass_flow_kg_s*1e6:.3f} mg/s")
    print(f"  H2 inlet: {mass_balance.inlet_hydrogen_mass_flow_kg_s*1e6:.3f} mg/s")
    print(f"  Recirculation ratio: {mass_balance.recirculation_ratio:.3f}")
    print(f"  H2 concentration: {mass_balance.hydrogen_mole_fraction_inlet:.3f}")
    
   
    # Shut-off valve (fresh H2 supply)
    shut_off_valve = PressureReducerValve(
        mass_flow_kg_s=mass_balance.mdot_h2_supply,  # Use calculated supply flow
        pressure_in_pa=inputs.pressures_Pa[current_idx]["PTA1"],
        temperature_in_K=inputs.temperatures_K[current_idx]["TTA1"],
        temperature_out_K=inputs.temperatures_K[current_idx]["TTA1"],
        kv_sov=_params_shut_off_valve.kv_sov
    )
    shut_off_valve.temperature_out_K=shut_off_valve.temperature_in_K

    # Calculate valve performance
    shut_off_valve.volumetric_flow_m3_h = (shut_off_valve.mass_flow_kg_s / _params_physics.density_hydrogen) * 3600
    shut_off_valve.pressure_drop = max(0, shut_off_valve. get_pressure_drop)
    shut_off_valve.pressure_out_Pa = shut_off_valve.pressure_in_pa - shut_off_valve.pressure_drop
    
    # Pressure regulated valve
    pressure_regulated_valve = PressureRegulatedValve(
        mass_flow_kg_s=shut_off_valve.mass_flow_kg_s,
        pressure_in_pa=shut_off_valve.pressure_out_Pa,
        temperature_in_K= shut_off_valve.temperature_out_K,
    )
    
    pressure_regulated_valve.pressure_drop = max(0, pressure_regulated_valve.get_pressure_drop())
    pressure_regulated_valve.pressure_out_Pa = pressure_regulated_valve.pressure_in_Pa - pressure_regulated_valve.pressure_drop
    pressure_regulated_valve.min_kv = pressure_regulated_valve.calculate_min_kv()
    pressure_regulated_valve.kv = pressure_regulated_valve.calculate_kv_value()
    pressure_regulated_valve.opening = pressure_regulated_valve.min_kv / pressure_regulated_valve.kv
    
    # Recirculation pump with mass balance flows
    reci_pump = Recirculation_Pump(
        pressure_in_pa=inputs.pressures_Pa[current_idx]["PTA3"],
        temperature_in_K=inputs.temperatures_K[current_idx]["TTA3"],
    )
    
    # Set flows from mass balance calculations
    reci_pump.hydrogen_mass_flow_kg_s = mass_balance.mdot_h2_recirculated
    reci_pump.nitrogen_mass_flow_kg_s = mass_balance.mdot_n2_recirculated
    
    # Calculate wet composition (including water)
    reci_pump.wet_composition = reci_pump.calculate_wet_composition(
        reci_pump.rh_in, 
        reci_pump.hydrogen_mass_flow_kg_s, 
        reci_pump.nitrogen_mass_flow_kg_s
    )
    
    # Extract composition properties
    reci_pump.water_mass_flow_kg_s = reci_pump.wet_composition['water_mass_flow_kg_s']
    reci_pump.wet_molar_mass_kg_mol = reci_pump.wet_composition['wet_molar_mass_kg_mol']
    reci_pump.mass_fraction_H2 = reci_pump.wet_composition['mass_fraction_H2']
    reci_pump.mass_fraction_N2 = reci_pump.wet_composition['mass_fraction_N2']
    reci_pump.mass_fraction_H2O = reci_pump.wet_composition['mass_fraction_H2O']
    reci_pump.mixture_density_kg_m3 = reci_pump.wet_composition['mixture_density_kg_m3']
    
    # Total mass flow including water
    reci_pump.total_mass_flow_kg_s = (reci_pump.water_mass_flow_kg_s + 
                                     reci_pump.hydrogen_mass_flow_kg_s + 
                                     reci_pump.nitrogen_mass_flow_kg_s)
    
    # Pump performance calculations
    reci_pump.corrected_mass_flow_kg_s = reci_pump.calculate_corrected_mass_flow(reci_pump.total_mass_flow_kg_s)
    reci_pump.temperature_out_K = reci_pump.calculate_T_out()
    
    # Mixing calculations at stack inlet
    cp_recirculated_gas = reci_pump.calculate_heat_capacity_gas_mix()
    cp_fresh_hydrogen = CP.PropsSI('C', 'T', inputs.temperatures_K[current_idx]["TTA1"], 
                                  'P', inputs.pressures_Pa[current_idx]["PTA1"], 'Hydrogen')
    
    # Energy balance for mixing
    numerator = (mass_balance.mdot_h2_supply * cp_fresh_hydrogen * inputs.temperatures_K[current_idx]["TTA1"] + 
                reci_pump.total_mass_flow_kg_s * cp_recirculated_gas * reci_pump.temperature_out_K)
    denominator = (mass_balance.mdot_h2_supply * cp_fresh_hydrogen + 
                  reci_pump.total_mass_flow_kg_s * cp_recirculated_gas)
    
    stack_inlet_temperature_K = numerator / denominator
    
    # Stack inlet composition verification
    stack_inlet_h2_mass_flow = mass_balance.mdot_h2_inlet
    stack_inlet_n2_mass_flow = mass_balance.mdot_n2_inlet
    stack_inlet_water_content = reci_pump.water_mass_flow_kg_s / (stack_inlet_n2_mass_flow + stack_inlet_h2_mass_flow)
    
    # Verify H2 concentration
    M_H2, M_N2 = 2.016e-3, 28.014e-3
    calculated_h2_mole_fraction = (stack_inlet_h2_mass_flow/M_H2) / (
        stack_inlet_h2_mass_flow/M_H2 + stack_inlet_n2_mass_flow/M_N2
    )
    
    print(f"  Verification - H2 mole fraction: {calculated_h2_mole_fraction:.4f} "
          f"(target: {mass_balance.h2_concentration_inlet:.4f})")
    
    # Purge valve calculations
    purge_valve = PressureReducerValve(
        mass_flow_kg_s=mass_balance.purge_fraction * reci_pump.total_mass_flow_kg_s,
        pressure_in_pa=inputs.pressures_Pa[current_idx]["PTA3"],
        temperature_in_K=inputs.temperatures_K[current_idx]["TTA3"],
        pressure_out_pa=inputs.pressures_Pa[current_idx]["PTA1"],  # Atmospheric discharge
        temperature_out_K=inputs.temperatures_K[current_idx]["TTA3"],
        kv_sov=_params_shut_off_valve.kv_sov,
        t_on_s=inputs.time_on[current_idx]["ton1"] if hasattr(inputs, 'time_on') else 1.0,
    )
    
    # Calculate purge flows
    purge_valve.mixture_density_kg_m3 = (purge_valve.pressure_out_pa * reci_pump.wet_molar_mass_kg_mol / 
                                        (_params_physics.R * purge_valve.temperature_out_K))
    
    
    # Create system state output
    system_state = AnodeSystemState(
        mass_balance=mass_balance,
        temperatures={
            'supply': inputs.temperatures_K[current_idx]["TTA1"],
            'stack_inlet': stack_inlet_temperature_K,
            'stack_outlet': inputs.temperatures_K[current_idx]["TTA3"],
            'recirculation_outlet': reci_pump.temperature_out_K
        },
        pressures={
            'supply': inputs.pressures_Pa[current_idx]["PTA1"],
            'regulated': pressure_regulated_valve.pressure_out_Pa,
            'stack_inlet': inputs.pressures_Pa[current_idx]["PTA2"],
            'stack_outlet': inputs.pressures_Pa[current_idx]["PTA3"]
        },
        compositions={
            'h2_mass_fraction': reci_pump.mass_fraction_H2,
            'n2_mass_fraction': reci_pump.mass_fraction_N2,
            'h2o_mass_fraction': reci_pump.mass_fraction_H2O,
            'h2_mole_fraction_inlet': calculated_h2_mole_fraction
        },
        power_consumption=reci_pump.power_W if hasattr(reci_pump, 'power_W') else 0.0
    )
    
    
    return {
        'system_state': system_state,
        'components': {
            'shut_off_valve': shut_off_valve,
            'pressure_regulated_valve': pressure_regulated_valve,
            'recirculation_pump': reci_pump,
            'purge_valve': purge_valve
        }
    }


def analyze_system_performance(flight_level, inputs, current_range, cellcount=455):
    """
    Analyze system performance across current range using mass balance approach
    """
    results = []
    
    for current_A in current_range:
        try:
            result = simulate_anode_system(
                flight_level, inputs, current_A, cellcount
            )
            
            # Extract key metrics
            mb = result['system_state'].mass_balance
            results.append({
                'current_a': current_a,
                'supply_hydrogen_mass_flow_mg_per_s': mb.supply_hydrogen_mass_flow_kg_s * 1e6,
                'inlet_hydrogen_mass_flow_mg_per_s': mb.inlet_hydrogen_mass_flow_kg_s * 1e6,
                'consumed_hydrogen_mass_flow_mg_per_s': mb.consumed_hydrogen_mass_flow_kg_s * 1e6,
                'recirculation_ratio': mb.recirculation_ratio,
                'purge_fraction': mb.purge_fraction,
                'hydrogen_mole_fraction_inlet': mb.hydrogen_mole_fraction_inlet,
                'anode_stoichiometry': mb.anode_stoichiometry,
                'power_consumption_w': result['system_state'].power_consumption_w
            })
            
        except Exception as e:
            print(f"Error at {current_A}A: {e}")
            
    return pd.DataFrame(results)


# Example usage and validation
if __name__ == "__main__":
    # Test mass balance calculations
    test_current = 100  # A
    test_cellcount = 450
    test_lambda = 1.5
    test_h2_conc = 0.95
    test_n2_diff = 0.1e-6  # kg/s
    
    test_current_a = 100.0
    test_cell_count = 450
    test_diffusion_nitrogen_mass_flow_kg_s = 0.1e-6
    
    mass_balance = calculate_mass_balance(
        current_a=test_current_a,
        cell_count=test_cell_count,
        diffusion_nitrogen_mass_flow_kg_s=test_diffusion_nitrogen_mass_flow_kg_s
    )
    
    print("\nTest Mass Balance Results:")
    print(f"Consumed H2: {mass_balance.consumed_hydrogen_mass_flow_kg_s*1e6:.3f} mg/s")
    print(f"Supply H2: {mass_balance.supply_hydrogen_mass_flow_kg_s*1e6:.3f} mg/s")
    print(f"Inlet H2: {mass_balance.inlet_hydrogen_mass_flow_kg_s*1e6:.3f} mg/s")
    print(f"Recirculation ratio: {mass_balance.recirculation_ratio:.3f}")
    print(f"H2 concentration: {mass_balance.hydrogen_mole_fraction_inlet:.3f}")
    print(f"Total inlet mass flow: {mass_balance.total_inlet_mass_flow_kg_s*1e6:.3f} mg/s")
    
