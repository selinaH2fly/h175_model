import CoolProp.CoolProp as CP
import math
from scipy.constants import physical_constants
from parameters import Mass_Parameters
from parameters import Assumptions
class Recirculation_Pump:
    
    def __init__(self, mass_estimator: Mass_Parameters, isentropic_efficiency=0.75, electric_efficiency=0.95, 
                 temperature_in_K=293.15, pressure_in_Pa=1e5, pressure_out_Pa=1e5, nominal_BoP_pressure_drop_Pa=0.1*1e5):
        """
        Recirculation pump with a given efficiency and operating conditions.

       Args:
        - mass_estimator: calls dict from parameters
        - isentropic_efficiency: Efficiency of the pump (default is 0.75)
        - electric_efficiency: Electric efficiency of the pump (default is 0.95)
        - temperature_in_K: Inlet temperature in Kelvin (default is 293.15)
        - pressure_in_Pa: Inlet pressure in Pascals (default is 1e5)
        - pressure_out_Pa: Outlet pressure in Pascals (default is 1e5)
        """
        
        self.isentropic_efficiency = isentropic_efficiency
        self.electric_efficiency = electric_efficiency
        self.temperature_in_K = temperature_in_K
        self.pressure_in_Pa = pressure_in_Pa
        self.pressure_out_Pa = pressure_out_Pa
        
        self.nominal_BoP_pressure_drop = nominal_BoP_pressure_drop_Pa


        self.hydrogen_recirculated_lpm = None
        self.nitrogen_recirculated_lpm = None
        self.reci_pump_anode_volume_flow_in_lpm = None
        self.power_W = None
        self.mass_kg = None

    def calculate_power(self, hydrogen_recirculated_mol_s, nitrogen_recirculated_mol_s)->float:
        """
        Calculate the electrical power consumed by the recirculation pump.
        
        Returns:
        - reci_electric_power_W: Electrical power consumed by the recirculation pump in Watts.
        """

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
    
    # def calculate_mass(self)->dict:
    #     """
    #     Calculate predicted mass of the pump utilizing the mass_by_power_kg_kW dict of the class.
        
    #     Returns:
    #     - result: A dictionary containing:
    #         - "mean": Pump mass in kg based on the mean value of mass_by_power_kg_kW.
    #         - "sd": Pump mass in kg based on the standard deviation of mass_by_power_kg_kW.


    #     """
    #     pump_el_power_W = self.calculate_power()
    #     pump_mass_mean_kg = self.mass_by_power_kg_kW["mean"] * pump_el_power_W / 1000
    #     pump_mass_sd_kg = self.mass_by_power_kg_kW["sd"] * pump_el_power_W / 1000
    #     return {
    #     "mean": pump_mass_mean_kg,
    #     "sd": pump_mass_sd_kg
    #     }