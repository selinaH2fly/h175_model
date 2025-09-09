import CoolProp.CoolProp as CP
import math
from scipy.constants import physical_constants
from parameters import Mass_Parameters
import basic_physics
import anode_model_run

_params_physics = anode_model_run.PhysicalParameters()

class Recirculation_Pump:
    
    def __init__(self, mass_estimator: Mass_Parameters, isentropic_efficiency=0.75, electric_efficiency=0.95, 
                 current_A=100, temperature_in_K=293.15, pressure_in_Pa=1e5, pressure_out_Pa=1e5,
                 n_cell=455, cell_area_m2=300*1e-4, stoich_anode=1.5, nominal_BoP_pressure_drop_Pa=0.1*1e5,
                 fixed_recirculation_ratio=None):
        """
        Initialize the recirculation pump with a given efficiency and operating conditions.

       Args:
        - mass_estimator: calls dict from parameters
        - isentropic_efficiency: Efficiency of the pump (default is 0.75)
        - electric_efficiency: Electric efficiency of the pump (default is 0.95)
        - current_A: Current in Amperes (default is 100)
        - temperature_in_K: Inlet temperature in Kelvin (default is 293.15)
        - pressure_in_Pa: Inlet pressure in Pascals (default is 1e5)
        - pressure_out_Pa: Outlet pressure in Pascals (default is 1e5)
        - n_cell: Number of cells in the stack (default is 455)
        - stoich_anode: Stoichiometry at the anode (default is 1.5)
        - fixed_recirculation_ratio: Fixed volumetric ratio of recirculated hydrogen/nitrogen (default is None)

        Returns:
        - reci_electric_power_W: Electrical power consumed by the recirculation pump in Watts.
        """
        
        self.isentropic_efficiency = isentropic_efficiency
        self.electric_efficiency = electric_efficiency
        self.current_A = current_A
        self.temperature_in_K = temperature_in_K
        self.pressure_in_Pa = pressure_in_Pa
        self.pressure_out_Pa = pressure_out_Pa
        self.n_cell = n_cell
        self.cell_area_m2 = cell_area_m2
        self.stoich_anode = stoich_anode
        self.nominal_BoP_pressure_drop = nominal_BoP_pressure_drop_Pa
        self.fixed_recirculation_ratio = fixed_recirculation_ratio

        # TODO: No constant parameters in the class definition. Move to parameters.py
        self.stoich_0 = 1.05                            # stoich_0 1.02-1.05 "lost als H2 aus system = ~5%" TODO: rather specify the recirculation ratio!
        self.hydrogen_concentration_supply = 1          # H2 concentration in tank

        # Ensure the component is available in masses_FCM_depended; raise error if missing
        if 'Recirculation_Pump' not in mass_estimator.masses_FCM_depended:
            raise ValueError("Component 'Recirculation Pump' not found in mass estimator's dependent masses.")

        # Retrieve mass data from the mass_estimator instance
        self.mass_by_power_kg_kW = mass_estimator.masses_FCM_depended['Recirculation_Pump']

    def calculate_power(self)->float:
        """
        Calculate the electrical power consumed by the recirculation pump.
        
        Returns:
        - reci_electric_power_W: Electrical power consumed by the recirculation pump in Watts.
        """

        # Calculate the recirculated flows (either based on fixed recirculation ratio or based on nitrogen and hydrogen flow balances)
        if self.fixed_recirculation_ratio is None:
            hydrogen_recirculated_mol_s, nitrogen_recirculated_mol_s = self.calculate_flows()
        else:
            hydrogen_recirculated_mol_s, nitrogen_recirculated_mol_s = self.calculate_flows_fixed_recirculation_ratio(self.fixed_recirculation_ratio)

        # Compute the mass flows
        hydrogen_recirculated_kg_s = hydrogen_recirculated_mol_s*CP.PropsSI('M', 'Hydrogen')
        nitrogen_recirculated_kg_s = nitrogen_recirculated_mol_s*CP.PropsSI('M', 'Nitrogen')

        # Compute the isentropic outlet temperature
        
        cp_h =  CP.PropsSI('Cpmass', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Hydrogen')
        cv_h =  CP.PropsSI('Cvmass', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Hydrogen')

        cp_n =  CP.PropsSI('Cpmass', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Nitrogen')
        cv_n =  CP.PropsSI('Cvmass', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Nitrogen')

        kappa_h = cp_h/cv_h 
        kappa_n = cp_n/cv_n

        # compute kappa 
        isentropic_outlet_temperature_K_h = self.temperature_in_K * (self.pressure_out_Pa/self.pressure_in_Pa)**((kappa_h-1)/kappa_h)
        isentropic_outlet_temperature_K_n = self.temperature_in_K * (self.pressure_out_Pa/self.pressure_in_Pa)**((kappa_n-1)/kappa_n)
        
        # Compute the specific enthalpies of the species before and after the recirculation pump
        specific_enthalpy_hydrogen_in_J_kg = CP.PropsSI('H', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Hydrogen')
        specific_enthalpy_nitrogen_in_J_kg = CP.PropsSI('H', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Nitrogen')
        specific_enthalpy_hydrogen_out_J_kg = CP.PropsSI('H', 'T', isentropic_outlet_temperature_K_h, 'P', self.pressure_out_Pa, 'Hydrogen')
        specific_enthalpy_nitrogen_out_J_kg = CP.PropsSI('H', 'T', isentropic_outlet_temperature_K_n, 'P', self.pressure_out_Pa, 'Nitrogen')

        # Compute the isentropic power
        reci_isentropic_power_W = hydrogen_recirculated_kg_s*(specific_enthalpy_hydrogen_out_J_kg - specific_enthalpy_hydrogen_in_J_kg) + \
            nitrogen_recirculated_kg_s*(specific_enthalpy_nitrogen_out_J_kg - specific_enthalpy_nitrogen_in_J_kg)        

        # Compute the electric power
        reci_shaft_power_W = reci_isentropic_power_W/self.isentropic_efficiency
        reci_electric_power_W = reci_shaft_power_W/self.electric_efficiency

        return reci_electric_power_W
        
    def calculate_flows(self):
        """
        Calculate the mass flows of hydrogen and nitrogen in the recirculation pump based on nitrogen and hydrogen flow balances.
        """

        hydrogen_consumption_mol_s = self.current_A*self.n_cell/(2*(physical_constants['Faraday constant'][0]))         # consumed hydrogen in stack; mol/s
        hydrogen_recirculated_mol_s = (self.stoich_anode - self.stoich_0)*hydrogen_consumption_mol_s    # recirculated hydrogen; mol/s

        # Nitrogen diffusion flow in stack; TODO: check the formula as it gives very low values
        nitrogen_diffusion_mol_s = (1.2578 + math.log(self.current_A) - 2.6091)* \
            self.cell_area_m2*1e4*self.n_cell*(10**(-9))                                                # Stephan Voss' magic formulat for diffusion flow of nitrogen in stack; mol/s

        stack_flow_ratio = nitrogen_diffusion_mol_s/hydrogen_consumption_mol_s                          # ratio of stack flows (helper variable)

        # Concentrations (established by StRudolph; double checked by SteNo)
        hydrogen_concentration_in = (self.hydrogen_concentration_supply*self.stoich_anode*(self.stoich_0 - 1))/ \
            (self.stoich_0*(self.stoich_anode - 1) + self.hydrogen_concentration_supply*(self.stoich_anode - self.stoich_0)*(stack_flow_ratio - 1))
        hydrogen_concentration_out = hydrogen_concentration_in*(self.stoich_anode - 1)/ \
            (self.stoich_anode + hydrogen_concentration_in*(stack_flow_ratio - 1))
        
        # Recirculated nitrogen flow (established by StRudolph; double checked by SteNo)
        nitrogen_recirculated_mol_s = hydrogen_recirculated_mol_s*(1 - hydrogen_concentration_out)/hydrogen_concentration_out

        return hydrogen_recirculated_mol_s, nitrogen_recirculated_mol_s
    
    def calculate_flows_fixed_recirculation_ratio(self, recirculation_ratio=70/30):
        """
        Calculate the mass flows of hydrogen and nitrogen in the recirculation pump for a fixed recirculation ratio.
        
        Args:
        - recirculation_ratio: Fixed volumetric ratio of recirculated hydrogen/nitrogen."""

        hydrogen_consumption_mol_s = self.current_A*self.n_cell/(2*(physical_constants['Faraday constant'][0]))         # consumed hydrogen in stack; mol/s
        hydrogen_recirculated_mol_s = (self.stoich_anode - self.stoich_0)*hydrogen_consumption_mol_s    # recirculated hydrogen; mol/s

        nitrogen_recirculated_mol_s = hydrogen_recirculated_mol_s/recirculation_ratio

        return hydrogen_recirculated_mol_s, nitrogen_recirculated_mol_s
    
    def calculate_BoP_pressure_drop(self):
        """
        Calculate the pressure drop across the BoP components in the recirculation loop.
        """

        # # TODO: refactor as this a largely copy-paste from calculate_power
        # recirculation_ratio = 70/30
        # hydrogen_recirculated_mol_s, nitrogen_recirculated_mol_s = self.calculate_flows_fixed_recirculation_ratio(recirculation_ratio)
        # reci_total_flow_mol_s = hydrogen_recirculated_mol_s + nitrogen_recirculated_mol_s

        # # Ideal gas law to calculate the total flow rate
        # temperature_out_K = self.calculate_outlet_temperature()
        # reci_total_flow_m3_s = reci_total_flow_mol_s*self.params_physics.ideal_gas_constant*temperature_out_K/self.pressure_out_Pa # expectation: \dot{m} = 15...20 g/s (!) (@450 cells, 600 Amps, 70/30 ratio at stack outlet)

        # pressure_drop_coefficient = self.nominal_BoP_pressure_drop / (self.nominal_flow_m3_s**2)
        # pressure_drop_Pa = pressure_drop_coefficient * reci_total_flow_m3_s**2

        # Constant pressure drop assumed since, for whatever reason, the shit above doesn't give meaningful results :-(
        pressure_drop_Pa = self.nominal_BoP_pressure_drop

        return pressure_drop_Pa
    
    def calculate_dry_gas_composition(self, hydrogen_mass_flow_kg_s, nitrogen_mass_flow_kg_s):
        """
        Calculate dry gas composition from hydrogen and nitrogen mass flows
        
        Parameters:
        hydrogen_mass_flow_kg_s: Hydrogen mass flow rate [kg/s]
        nitrogen_mass_flow_kg_s: Nitrogen mass flow rate [kg/s]
        
        Returns:
        Dictionary with all dry gas composition properties
        """
        # Molar flow rates
        hydrogen_molar_flow_mol_s = hydrogen_mass_flow_kg_s /  _params_physics.M_H2
        nitrogen_molar_flow_mol_s = nitrogen_mass_flow_kg_s /  _params_physics.M_N2
        
        # Total dry molar flow rate
        total_dry_molar_flow_mol_s = hydrogen_molar_flow_mol_s + nitrogen_molar_flow_mol_s
        
        # Mole fractions (dry)
        hydrogen_dry_mole_fraction = hydrogen_molar_flow_mol_s / total_dry_molar_flow_mol_s
        nitrogen_dry_mole_fraction = nitrogen_molar_flow_mol_s / total_dry_molar_flow_mol_s
        
        # Average dry molar mass
        dry_molar_mass_kg_mol = (nitrogen_dry_mole_fraction * _params_physics.M_N2 + 
                            hydrogen_dry_mole_fraction *  _params_physics.M_H2)
        
        return {
            'hydrogen_molar_flow_mol_s': hydrogen_molar_flow_mol_s,
            'nitrogen_molar_flow_mol_s': nitrogen_molar_flow_mol_s,
            'total_dry_molar_flow_mol_s': total_dry_molar_flow_mol_s,
            'hydrogen_dry_mole_fraction': hydrogen_dry_mole_fraction,
            'nitrogen_dry_mole_fraction': nitrogen_dry_mole_fraction,
            'dry_molar_mass_kg_mol': dry_molar_mass_kg_mol
        }

    
def calculate_wet_composition(self, rh, hydrogen_mass_flow_kg_s, nitrogen_mass_flow_kg_s, temperature_K, pressure_Pa):
    """
    Calculate wet gas composition from dry mass flows and humidity
    
    Parameters:
    rh: Relative humidity [0-1]
    hydrogen_mass_flow_kg_s: Hydrogen mass flow rate [kg/s]
    nitrogen_mass_flow_kg_s: Nitrogen mass flow rate [kg/s]
    temperature_K: Temperature [K]
    pressure_Pa: Pressure [Pa]
    
    Returns:
    Dictionary with wet gas composition properties
    """
    # Calculate dry composition first
    dry_composition = self.calculate_dry_gas_composition(hydrogen_mass_flow_kg_s, nitrogen_mass_flow_kg_s)
    
    # Extract dry composition values
    hydrogen_molar_flow_mol_s = dry_composition['hydrogen_molar_flow_mol_s']
    nitrogen_molar_flow_mol_s = dry_composition['nitrogen_molar_flow_mol_s']
    dry_molar_mass_kg_mol = dry_composition['dry_molar_mass_kg_mol']
    
    # Saturation pressure
    saturation_pressure_pa = basic_physics.calculate_saturation_pressure_antoine(temperature_K)
    
    # Water content [kg water/kg dry gas mixture]
    water_molar_mass_kg_mol = _params_physics.M_H2O
    water_content_kg_kg = (water_molar_mass_kg_mol * rh * saturation_pressure_pa) / \
                         (dry_molar_mass_kg_mol * (pressure_Pa - rh * saturation_pressure_pa))
    
    # Water mass flow
    water_mass_flow_kg_s = water_content_kg_kg * (nitrogen_mass_flow_kg_s + hydrogen_mass_flow_kg_s)
    
    # NEW: Wet molar flow rates
    water_molar_flow_mol_s = water_mass_flow_kg_s / _params_physics.M_H2O
    
    # Total molar flow rate (wet)
    total_wet_molar_flow_mol_s = (hydrogen_molar_flow_mol_s + 
                                 nitrogen_molar_flow_mol_s + 
                                 water_molar_flow_mol_s)
    
    # Wet mole fractions
    hydrogen_wet_mole_fraction = hydrogen_molar_flow_mol_s / total_wet_molar_flow_mol_s
    nitrogen_wet_mole_fraction = nitrogen_molar_flow_mol_s / total_wet_molar_flow_mol_s
    water_wet_mole_fraction = water_molar_flow_mol_s / total_wet_molar_flow_mol_s
    
    # Wet molar mass
    wet_molar_mass_kg_mol = (nitrogen_wet_mole_fraction * _params_physics.M_N2 + 
                            hydrogen_wet_mole_fraction * _params_physics.M_H2 + 
                            water_wet_mole_fraction * _params_physics.M_H2O)
    
    # Mixture density using ideal gas law
    mixture_density_kg_m3 = pressure_Pa * wet_molar_mass_kg_mol / (_params_physics.R * temperature_K)
    
    # Total mass flow
    total_mass_flow_kg_s = hydrogen_mass_flow_kg_s + nitrogen_mass_flow_kg_s + water_mass_flow_kg_s
    
    # Mass fractions
    mass_fraction_H2 = hydrogen_mass_flow_kg_s / total_mass_flow_kg_s
    mass_fraction_N2 = nitrogen_mass_flow_kg_s / total_mass_flow_kg_s
    mass_fraction_H2O = water_mass_flow_kg_s / total_mass_flow_kg_s
    
    return {
        # Water properties
        'water_content_kg_kg': water_content_kg_kg,
        'water_mass_flow_kg_s': water_mass_flow_kg_s,
        
        # Molar flow rates
        'hydrogen_molar_flow_mol_s': hydrogen_molar_flow_mol_s,
        'nitrogen_molar_flow_mol_s': nitrogen_molar_flow_mol_s,
        'water_molar_flow_mol_s': water_molar_flow_mol_s,
        'total_wet_molar_flow_mol_s': total_wet_molar_flow_mol_s,
        
        # Mole fractions (wet)
        'hydrogen_wet_mole_fraction': hydrogen_wet_mole_fraction,
        'nitrogen_wet_mole_fraction': nitrogen_wet_mole_fraction,
        'water_wet_mole_fraction': water_wet_mole_fraction,
        
        # Molar mass
        'wet_molar_mass_kg_mol': wet_molar_mass_kg_mol,
        
        # Density
        'mixture_density_kg_m3': mixture_density_kg_m3,
        
        # Mass properties
        'total_mass_flow_kg_s': total_mass_flow_kg_s,
        'mass_fraction_H2': mass_fraction_H2,
        'mass_fraction_N2': mass_fraction_N2,
        'mass_fraction_H2O': mass_fraction_H2O,
        
        # Dry composition for reference
        'dry_molar_mass_kg_mol': dry_molar_mass_kg_mol,
        'hydrogen_dry_mole_fraction': dry_composition['hydrogen_dry_mole_fraction'],
        'nitrogen_dry_mole_fraction': dry_composition['nitrogen_dry_mole_fraction']
    }


    def calculate_heat_capacity_gas_mix(self):
        """
        Calculate the heat capacity of a gas mixture from partial pressures of species
        
        Parameters:
        m_dot_H2_2: mass flow rate of Hydrogen [kg/s]
        m_dot_N2_2: mass flow rate of Nitrogen [kg/s]
        m_dot_H2O_2: mass flow rate of Water [kg/s]
        T_2: temperature [K]
        p_H2_2: partial pressure of Hydrogen [Pa]
        p_N2_2: partial pressure of Nitrogen [Pa]
        p_H2O_2: partial pressure of Water [Pa]
        cp_function: function that calculates specific heat capacity (cp(species, T, P))
        
        Returns:
        C_p_mix: heat capacity of the gas mixture [J/(kg·K)] at reci pump outlet
        """
        
        # Calculate total mass flow rate
        m_dot_ges_2 = m_dot_H2_2 + m_dot_N2_2 + m_dot_H2O_2
        
        # Calculate mass fractions
        w_H2 = m_dot_H2_2 / m_dot_ges_2
        w_N2 = m_dot_N2_2 / m_dot_ges_2
        w_H2O = m_dot_H2O_2 / m_dot_ges_2
        

        ##TODO:Add partial pressure calculation


        # Individual specific heat capacities at respective partial pressures
        try:
            cp_H2 = CP.PropsSI('C', 'T', T_K, 'P', p_H2_Pa, 'Hydrogen')
        except:
            cp_H2 = 14300  # Fallback value [J/kgK] for hydrogen
            
        try:
            cp_N2 = CP.PropsSI('C', 'T', T_K, 'P', p_N2_Pa, 'Nitrogen')
        except:
            cp_N2 = 1040   # Fallback value [J/kgK] for nitrogen
            
        try:
            cp_H2O = CP.PropsSI('C', 'T', T_K, 'P', p_H2O_Pa, 'Water')
        except:
            cp_H2O = 1860  # Fallback value [J/kgK] for water vapor
        
        # Mixture specific heat capacity (mass-weighted average)
        C_p_mix = w_H2 * cp_H2 + w_N2 * cp_N2 + w_H2O * cp_H2O
        
        return C_p_mix


    def calculate_T_out(self) -> float:
        """
        Calculate the outlet Temperature of the recirculation pump

        Returns:
        - temperature_out_K: T in K at the recirculation pump outlet

        """
        # Compute the specific heat ratio of air
        specific_heat_ratio = CP.PropsSI('C', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air') / \
            CP.PropsSI('O', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air')


        temperature_out_K = self.temperature_in_K * (((self.pressure_out_Pa/self.pressure_in_Pa)**((specific_heat_ratio-1)/specific_heat_ratio)-1)/(self.isentropic_efficiency) + 1)
        self.temperature_out_K = temperature_out_K

        return temperature_out_K
    
    
    def calculate_corrected_mass_flow(self,total_mass_flow_kg_s)->float:
        """
        Calculate the corrected mass flow rate of the pump based on the reference ambient conditions.

        Returns:
        - corrected_mass_flow_g_s: The corrected mass flow rate in kg/s.
        """
        corrected_mass_flow_kg_s = total_mass_flow_kg_s * (self.reference_pressure_Pa / self.pressure_in_Pa) \
            * (self.temperature_in_K / self.reference_temperature_K)**0.5
        
        return corrected_mass_flow_kg_s
    

    
    def calculate_mass(self)->dict:
        """
        Calculate predicted mass of the pump utilizing the mass_by_power_kg_kW dict of the class.
        
        Returns:
        - result: A dictionary containing:
            - "mean": Pump mass in kg based on the mean value of mass_by_power_kg_kW.
            - "sd": Pump mass in kg based on the standard deviation of mass_by_power_kg_kW.


        """
        pump_el_power_W = self.calculate_power()
        pump_mass_mean_kg = self.mass_by_power_kg_kW["mean"] * pump_el_power_W / 1000
        pump_mass_sd_kg = self.mass_by_power_kg_kW["sd"] * pump_el_power_W / 1000
        return {
        "mean": pump_mass_mean_kg,
        "sd": pump_mass_sd_kg
        }
 
""" # %% Example Usage:
mass_estimator = Mass_Parameters()

R1 = Recirculation_Pump(mass_estimator, current_A=200,temperature_in_K=343.15, pressure_in_Pa=2.1*1e5, pressure_out_Pa=2.5*1e5, n_cell=455,
                        cell_area_m2=300*1e-4, stoich_anode = 2.4)

R2 = Recirculation_Pump(mass_estimator, current_A=200,temperature_in_K=343.15, pressure_in_Pa=2.1*1e5, pressure_out_Pa=2.5*1e5, n_cell=455,
                        cell_area_m2=300*1e-4, stoich_anode = 2.4, fixed_recirculation_ratio=70/30)

# Calculate electrical power
electrical_power_W_smart = R1.calculate_power()
electrical_power_W_fixed_ratio = R2.calculate_power()

# Calculate mass
pump_mass = R1.calculate_mass() """