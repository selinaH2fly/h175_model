import CoolProp.HumidAirProp as HAP
import CoolProp.CoolProp as CP
import numpy as np
from CoolProp.CoolProp import HAPropsSI
from scipy.interpolate import interp1d
from cathode_model_run import PhysicalParameters, HumidifierParameters
import math
import basic_physics
from scipy.optimize import fsolve
import scipy.optimize as opt


class MoistExchanger:
    def __init__(self, dry_air_mass_flow_kg_s=0.166, wet_air_mass_flow_kg_s=0.176,
                 dry_air_temperature_in_K=399, dry_air_pressure_in_Pa=314878, dry_air_rh_in=0.30,
                 dry_air_temperature_out_K=402, dry_air_pressure_out_Pa=300000, dry_air_rh_out=0.88,
                 wet_air_temperature_in_K=355, wet_air_pressure_in_Pa=270000, wet_air_rh_in=0.99,
                 wet_air_pressure_out_Pa=253112, wet_air_temperature_out_K=350,humidifier_map=None,
                 o2_mass_flow_rate=0.0052,stack_dry_air_mass_flow_kg_s=0.166):

        # Initialize all given parameters
        self.stack_dry_air_mass_flow_kg_s = stack_dry_air_mass_flow_kg_s
        self.o2_mass_flow_rate = o2_mass_flow_rate
        self.dry_air_mass_flow_kg_s = dry_air_mass_flow_kg_s
        self.dry_air_temperature_in_K = dry_air_temperature_in_K
        self.dry_air_pressure_in_Pa = dry_air_pressure_in_Pa
        self.dry_air_rh_in = dry_air_rh_in
        self.dry_air_temperature_out_K = dry_air_temperature_out_K
        self.dry_air_pressure_out_Pa = dry_air_pressure_out_Pa
        self.dry_air_rh_out = dry_air_rh_out
        self.wet_air_mass_flow_kg_s = wet_air_mass_flow_kg_s
        self.wet_air_temperature_in_K = wet_air_temperature_in_K
        self.wet_air_pressure_in_Pa = wet_air_pressure_in_Pa
        self.wet_air_rh_in = wet_air_rh_in
        self.wet_air_temperature_out_K = wet_air_temperature_out_K
        self.wet_air_pressure_out_Pa = wet_air_pressure_out_Pa

        # Physical constants
        params_physics = PhysicalParameters()
        self.R_Air = params_physics.R_air
        self.R_Vap = params_physics.R_water_vapor
        self.P_std = params_physics.P_std
        self.T_std = params_physics.T_std
        self.M_air = params_physics.M_air
        self.R = params_physics.R

        # Humidifier parameters
        humidifier_params = HumidifierParameters()
        self.humidifier_efficiency_map = humidifier_params.humidifier_efficiency_map
        self.pressure_drop_map = humidifier_params.pressure_drop_map





    def calculate_relative_humidity(self, m_dot_vap, m_dot_air, pressure, temperature):
        """
        Calculates RH from mass flows, pressure and temperature
        """
        # Calculate mole fractions
        M_air = 28.97e-3  # kg/mol
        M_vapor = 18.015e-3  # kg/mol

        n_air = m_dot_air / M_air
        n_vapor = m_dot_vap / M_vapor
        n_total = n_air + n_vapor

        # Partial pressures
        P_vapor = pressure * (n_vapor / n_total)

        # Saturation pressure
        P_sat = self.calculate_saturation_pressure(temperature)

        return P_vapor / P_sat

    def calculate_dewpoint(self, t, p, rh):
        dew_point_temp = HAP.HAPropsSI('DewPoint', 'T', t, 'P', p, 'R', rh)
        return dew_point_temp

    def calculate_RH_from_dewpoint(self, t, p, dew_point_temp):
        if dew_point_temp > t:
            raise ValueError("Dew point temperature cannot be higher than dry bulb temperature.")
        rh = HAP.HAPropsSI('R', 'T', t, 'P', p, 'Tdp', dew_point_temp)
        return rh

    def calculate_relative_humidity_dp(self, t, p, dew_point_temp):
        # Convert temperatures from K to °C
        t_c = t - 273.15
        t_dp_c = dew_point_temp - 273.15

        numerator = math.exp((17.625 * t_dp_c) / (243.04 + t_dp_c))
        denominator = math.exp((17.625 * t_c) / (243.04 + t_c))

        rh = numerator / denominator
        return rh  # Returns as a fraction (0–1)


    def convert_kg_s_to_slpm(self, kg_s):
        """
        Convert mass flow rate from kg/s to SLPM (standard liters per minute) using density.

        Parameters:
        - mass_flow_kg_s: float, mass flow rate in kg/s

        Returns:
        - flow_rate_slpm: float, volume flow rate in SLPM
        """
        density_std = 1.185  # kg/m³, standard density of air at 20°C and 101325 Pa

        # Calculate the volume flow rate at standard conditions in m³/s
        volume_flow_m3_s = kg_s / density_std

        # Convert m³/s to SLPM
        flow_rate_slpm = volume_flow_m3_s * 1000 * 60

        return flow_rate_slpm

    def interpolate_dry_pressure_drop(self):
        # Convert dry mass flow rate from kg/s to SLPM
        mass_flow_slpm = self.convert_kg_s_to_slpm(self.dry_air_mass_flow_kg_s)

        # Extract flow rates and corresponding dry pressure drops
        flow_rates = list(self.pressure_drop_map.keys())
        dry_pressure_drops = [self.pressure_drop_map[flow]["dry_side"] for flow in flow_rates]

        # Interpolate the dry pressure drop
        interpolator = interp1d(flow_rates, dry_pressure_drops, kind='linear', fill_value="extrapolate")
        dry_pressure_drop = interpolator(mass_flow_slpm) * 1000  # Convert from kPa to Pa
        return dry_pressure_drop

    def interpolate_wet_pressure_drop(self):
        # Convert wet mass flow rate from kg/s to SLPM
        mass_flow_slpm = self.convert_kg_s_to_slpm(self.wet_air_mass_flow_kg_s)

        # Extract flow rates and corresponding wet pressure drops
        flow_rates = list(self.pressure_drop_map.keys())
        wet_pressure_drops = [self.pressure_drop_map[flow]["wet_side"] for flow in flow_rates]

        # Interpolate the wet pressure drop
        interpolator = interp1d(flow_rates, wet_pressure_drops, kind='linear', fill_value="extrapolate")
        wet_pressure_drop = interpolator(mass_flow_slpm) * 1000  # Convert from kPa to Pa
        return wet_pressure_drop

    def calculate_saturation_pressure(self, t):
        """
         Calculate the saturation pressure of water vapor at a given temperature.

         This function uses the August-Roche-Magnus (or Magnus-Tetens or Magnus) equation to calculate
         the saturation pressure in pascals (Pa).

         Args:
             t (float): Temperature in Kelvin at which to calculate the saturation pressure.
                        Note: The input temperature is expected to be in Kelvin.

         Returns:
             float: The saturation pressure of water vapor at the specified temperature in pascals (Pa).
         """

        A = 6.1094
        B = 17.625
        C = 243.04

        p_sat= A * np.exp((B * (t - 273.15)) / ((t - 273.15) + C)) * 100

        return p_sat

    def calculate_partial_pressure(self, t, rh):
        """
        Calculate the water vapor partial pressure for a given temperature and relative humidity.

        Args:
            t: Temperature in Kelvin.
            rh: Relative humidity as a fraction (0-1).

        Returns:
            float: Vapor pressure in Pascals.
        """
        # Calculate saturation pressure for the given temperature
        p_sat = self.calculate_saturation_pressure(t)

        # Calculate partial pressure using saturation pressure and relative humidity
        p_vap = p_sat * rh
        return p_vap

    def calculate_partial_pressure_with_mass_flows(self, m_dot_total, m_dot_vapor, total_pressure_pa):
        """
        Calculate the partial pressure of water vapor using mass flow rates and total conditions.
        """
        # Use the instance variables directly
        R_air = self.R_Air
        R_vapor = self.R_Vap

        # Calculate humidity ratio
        x = m_dot_vapor / (m_dot_total - m_dot_vapor)
        partial_pressure_vapor = (x * total_pressure_pa) / (x + (R_vapor / R_air))

        return partial_pressure_vapor

    def enthalpy_moist_air(self,T, P, RH=None, omega=None):
        """
        Calculate enthalpy of moist air given T, P, and either RH or omega

        Parameters:
        -----------
        T : float
            Temperature [K]
        P : float
            Pressure [Pa]
        RH : float, optional
            Relative humidity [fraction, 0-1]
        omega : float, optional
            Humidity ratio [kg vapor/kg dry air]

        Returns:
        --------
        h : float
            Specific enthalpy [J/kg dry air]

        Notes:
        ------
        Must provide exactly one of RH or omega.
        If RH is provided, omega will be calculated.
        """
        # Input validation
        if RH is None and omega is None:
            raise ValueError("Must provide either RH or omega")
        if RH is not None and omega is not None:
            raise ValueError("Cannot provide both RH and omega - choose one")

        # Calculate omega from RH if needed
        if RH is not None:
            # Calculate partial pressure of vapor using existing method
            P_v = self.calculate_partial_pressure(T, RH)
            # Humidity ratio
            omega = 0.622 * P_v / (P - P_v)

        # Calculate enthalpy using omega
        # Specific heat of dry air
        cp_air = 1005  # J/kg·K

        # Enthalpy of dry air (reference at 0°C)
        h_air = cp_air * (T - 273.15)

        # Enthalpy of water vapor
        # Simplified correlation for water vapor enthalpy
        # h = hfg @ 0°C + cp_vapor * (T - 273.15)
        h_fg_0 = 2501000  # Latent heat at 0°C [J/kg]
        cp_vapor = 1860  # Specific heat of water vapor [J/kg·K]

        h_vapor = h_fg_0 + cp_vapor * (T - 273.15)

        # Total enthalpy per kg dry air
        h_total = h_air + omega * h_vapor

        return h_total

    def enthalpy_water_vapor(self, T, P):
        """
        Calculate enthalpy of water vapor

        Parameters:
        -----------
        T : float
            Temperature [K]
        P : float
            Pressure [Pa]

        Returns:
        --------
        h : float
            Specific enthalpy [J/kg]
        """
        # NIST-style approximation (valid for 273K < T < 500K)
        h_fg = 2501000 - 2400 * (T - 273.15)  # Linear approximation of h_fg(T)
        cp_vapor = 1880 + 0.53 * (T - 373.15)  # T-dependent cp
        h = h_fg + cp_vapor * (T - 273.15)
        return h

    def calculate_mdot_vapor_from_total(self, m_dot_air, p, t ):
        """
        Calculate water vapor mass flow rate from total mass flow rate, temperature, total pressure, and partial pressure.

        Returns:
            float: Water vapor mass flow rate (kg/s)
        """
        R_air = self.R_Air
        R_vapor = self.R_Vap
        p_total = p
        p_sat = self.calculate_saturation_pressure(t)
        omega_sat = 0.622 * (p_sat) / (p_total - p_sat)

        # Compute maximum vapor mass flow rate
        mdot_vapor_max = omega_sat * m_dot_air

        return mdot_vapor_max

    def calculate_dry_inlet_mass_flows(self):
        """
        Calculate the mass flows of air and vapor for the dry air at the inlet,
        and return the total mass flow as well.

        Returns:
            Dictionary with dry inlet air and vapor mass flow rates, and total dry inlet mass flow rate.
        """

        # Calculate partial vapor pressure (in Pa)
        partial_pressure_vapor_Pa = self.calculate_partial_pressure(self.dry_air_temperature_in_K, self.dry_air_rh_in)

        #  Calculate specific humidity (Y)
        specific_humidity_Y = 0.622 * partial_pressure_vapor_Pa / (self.dry_air_pressure_in_Pa - partial_pressure_vapor_Pa)

        # Calculate vapor mass flow rate (in g/s)
        m_dot_vap_dry_in = (specific_humidity_Y / (1 + specific_humidity_Y)) * self.dry_air_mass_flow_kg_s

        #  Calculate dry air mass flow rate (in g/s)
        m_dot_air_dry_in = self.dry_air_mass_flow_kg_s- m_dot_vap_dry_in


        # Calculate total dry inlet mass flow
        total_mass_flow_dry_in = m_dot_air_dry_in + m_dot_vap_dry_in

        return {
            "m_dot_air_dry_in": m_dot_air_dry_in,
            "m_dot_vap_dry_in": m_dot_vap_dry_in,
            "total_mass_flow_dry_in": total_mass_flow_dry_in
        }

    def calculate_dry_outlet_mass_flows(self):
        """
        Calculate the mass flows of air and vapor for the dry air at the outlet.
        """
        dry_inlet_flows = self.calculate_dry_inlet_mass_flows()
        m_dot_air_dry_in = dry_inlet_flows["m_dot_air_dry_in"]
        m_dot_air_vap_in = dry_inlet_flows["m_dot_vap_dry_in"]

        wet_inlet_flows = self.calculate_wet_inlet_mass_flows()
        m_dot_vap_wet_in = wet_inlet_flows["m_dot_vap_wet_in"]

        efficiency = self.get_efficiency() / 100

        m_dot_air_dry_out = m_dot_air_dry_in

        m_dot_vap_dry_out = m_dot_vap_wet_in * efficiency

        total_mass_flow_dry_out = m_dot_vap_dry_out + m_dot_air_dry_out

        return {
            "m_dot_air_dry_out": m_dot_air_dry_out,
            "m_dot_vap_dry_out": m_dot_vap_dry_out,
            "total_mass_flow_dry_out": total_mass_flow_dry_out
        }

    def calculate_vapor_mass_flow(self,t,p,rh, air_mass_flow):
        """
        Calculate the mass flow rate of water vapor in a humid air mixture.

        Parameters:
        - temperature (float): Temperature in Kelvin
        - pressure (float): Pressure in Pascal
        - relative_humidity (float): Relative humidity as a fraction (0.0 - 1.0)
        - dry_air_mass_flow (float): Mass flow rate of dry air in kg/s

        Returns:
        - vapor_mass_flow (float): Mass flow rate of water vapor in kg/s
        """
        # Calculate specific humidity (omega) using CoolProp
        specific_humidity = HAPropsSI('HumRat', 'T', t, 'P', p, 'RH_out', rh)

        # Calculate the mass flow rate of water vapor
        vapor_mass_flow = specific_humidity * air_mass_flow
        return vapor_mass_flow


    def calculate_wet_inlet_mass_flows(self):
        """
        Calculate the wet inlet mass flow based on the stack inlet air mass flow,
        the reacted O2 mass flow, and the relative humidity at the wet inlet
        (99% RH_out).
        """
        # Use stack inlet air mass flow directly
        dry_inlet_flows = self.calculate_dry_inlet_mass_flows()
        m_dot_air_dry_in = dry_inlet_flows["m_dot_air_dry_in"]

        m_dot_air_stack_in = self.stack_dry_air_mass_flow_kg_s

        # Adjust for depleted O2 at the wet inlet
        m_dot_air_wet_in = m_dot_air_stack_in - self.o2_mass_flow_rate
        # print(f"me_self.o2_mass_flow_rate: {self.o2_mass_flow_rate*1000:.2f} ")


        # print(f"self.wet_air_temperature: {self.wet_air_temperature_in_K-273.15:.2f} ")

        # Target partial pressure of vapor for 99% RH_out at the wet inlet
        P_vapor = self.calculate_partial_pressure(self.wet_air_temperature_in_K, self.wet_air_rh_in)
        # print(f"partial pressure of water vapor : {P_vapor/ 1e5 :.2f} ")

        # Calculate partial pressure of dry air
        P_air_wet = self.wet_air_pressure_in_Pa - P_vapor
        # print(f"self.wet_air_pressure : {self.wet_air_pressure_in_Pa / 1e5:.2f} ")

        # Calculate specific humidity (vapor mass per unit dry air mass) at wet inlet
        specific_humidity_wet_in = 0.622 * (P_vapor / P_air_wet)

        # Calculate vapor mass flow at 99% RH_out
        m_dot_vap_wet_in = m_dot_air_wet_in * specific_humidity_wet_in
        # print(f"me_m_dot_vap_wet_in: {m_dot_vap_wet_in*1000:.2f} ")

        # Calculate the total wet inlet mass flow
        total_mass_flow_wet_in = m_dot_air_wet_in + m_dot_vap_wet_in

        return {
            "m_dot_air_wet_in": m_dot_air_wet_in,
            "m_dot_vap_wet_in": m_dot_vap_wet_in,
            "total_mass_flow_wet_in": total_mass_flow_wet_in
        }


    def calculate_wet_outlet_mass_flows(self,eta):
        """
        Calculate the wet outlet mass flow based on the wet inlet mass flows and
        the water transfer mass flow.
        """
        wet_inlet_flows = self.calculate_wet_inlet_mass_flows()

        m_dot_air_wet_in = wet_inlet_flows["m_dot_air_wet_in"]

        m_dot_vap_wet_in = wet_inlet_flows["m_dot_vap_wet_in"]

        m_dot_water_trans = self.calculate_water_transfer_rate(eta)

        m_dot_vap_wet_out = m_dot_vap_wet_in - m_dot_water_trans

        m_dot_air_wet_out = m_dot_air_wet_in

        total_mass_flow_wet_out = m_dot_air_wet_out + m_dot_vap_wet_out

        return {
            "m_dot_air_wet_out": m_dot_air_wet_out,
            "m_dot_vap_wet_out": m_dot_vap_wet_out,
            "total_mass_flow_wet_out": total_mass_flow_wet_out
        }
    def get_efficiency(self):
        """
        Interpolate the efficiency based on the dry air mass flow rate in sLPM using the humidifier efficiency map.
        Clamps the interpolated efficiency to a maximum of 100 and a minimum of 0.

        Returns:
            float: Interpolated and clamped efficiency.
        """
        # Convert dry mass flow rate from kg/s to SLPM
        mass_flow_slpm = self.convert_kg_s_to_slpm(self.dry_air_mass_flow_kg_s)
        # print(f"Dry Mass Flow Rate: {mass_flow_slpm:.2f} sLPM")

        # Extract the flow rates and efficiencies for interpolation
        flow_rates = list(self.humidifier_efficiency_map.keys())
        efficiencies = list(self.humidifier_efficiency_map.values())

        # Interpolate efficiency based on the converted flow rate
        interpolator = interp1d(flow_rates, efficiencies, kind='linear', fill_value="extrapolate")
        efficiency = interpolator(mass_flow_slpm)

        # Clamp efficiency to be between 0 and 100
        efficiency = max(0, min(efficiency, 100))

        return efficiency

    def calculate_water_transfer_rate(self,eta):
        """
        Calculate the water transfer rate from the wet side to the dry side in a humidifier.

        Returns:
        - water_transfer_rate: Water transfer rate from wet side to dry side (kg/s)
        """
        # Set efficiency
        efficiency = self.get_efficiency() / 100
        # Calculate dry inlet flows
        dry_inlet_flows = self.calculate_dry_inlet_mass_flows()
        m_dot_air_dry_in = dry_inlet_flows["m_dot_air_dry_in"]
        m_dot_vap_dry_in = dry_inlet_flows["m_dot_vap_dry_in"]

        # Calculate wet inlet flows
        wet_inlet_flows = self.calculate_wet_inlet_mass_flows()
        m_dot_air_wet_in = wet_inlet_flows["m_dot_air_wet_in"]
        m_dot_vap_wet_in = wet_inlet_flows["m_dot_vap_wet_in"]


        # Calculate partial pressures of water vapor
        P_vapor_dry = self.calculate_partial_pressure(self.dry_air_temperature_in_K, self.dry_air_rh_in)
        P_vapor_wet = self.calculate_partial_pressure(self.wet_air_temperature_in_K, self.wet_air_rh_in)


        # Calculate specific humidity on dry and wet sides
        Y_dry_in = 0.622 * P_vapor_dry / (self.dry_air_pressure_in_Pa - P_vapor_dry)
        Y_wet_in = 0.622 * P_vapor_wet / (self.wet_air_pressure_in_Pa - P_vapor_wet)

        # Calculate water transfer rate
        # water_transfer_rate = efficiency * (m_dot_air_wet_in * Y_wet_in - m_dot_air_dry_in * Y_dry_in)

        water_transfer_rate = efficiency * m_dot_vap_wet_in  - m_dot_vap_dry_in

        # Ensure the water transfer rate is not negative
        water_transfer_rate = max(0, water_transfer_rate)

        # Return the non-negative water transfer rate
        return water_transfer_rate

    def calculate_target_vapor_transfer(self, t, target_rh):
        """
        Calculate the target vapor transfer rate required to achieve a specified RH_out at a given
        temperature and pressure.

        Parameters:
        - target_rh: Target relative humidity as a fraction (e.g., 0.50 for 50% RH_out)

        Returns:
        - target_vapor_transfer_kg_s: Required vapor transfer rate in kg/s to achieve the target RH_out
        """
        dry_inlet_flows = self.calculate_dry_inlet_mass_flows()
        m_dot_air_dry_in = dry_inlet_flows["m_dot_air_dry_in"]

        # Calculate the partial pressure of water vapor for the target RH_out
        p_vapor_target_Pa = self.calculate_partial_pressure(t,target_rh)

        specific_humidity_Y = 0.622 * p_vapor_target_Pa / (self.dry_air_pressure_out_Pa  - p_vapor_target_Pa)
        total_mass_flow_kg_s = m_dot_air_dry_in / (1 - specific_humidity_Y)
        vapor_mass_flow_kg_s = specific_humidity_Y * m_dot_air_dry_in

        return vapor_mass_flow_kg_s

    def calculate_heat_transfer(self):
        """
        Calculate the total heat transfer in the humidifier, including sensible and latent components.

        Returns:
        - dict: Dictionary containing:
            - q_dry_air: Sensible heat from dry air (W)
            - q_vapor: Sensible heat from water vapor (W)
            - q_latent: Latent heat from phase change (W)
            - total_heat_transfer: Sum of all heat components (W)
        """
        # Constants
        #TODO: transfer to parameetr
        latent_heat_vaporization = 2257e3  # J/kg (more accurate value for typical HVAC conditions)

        # Calculate mass flows once (more efficient)
        dry_inlet_flows = self.calculate_dry_inlet_mass_flows()
        dry_outlet_flows = self.calculate_dry_outlet_mass_flows()

        # Extract mass flow rates
        m_dot_air_dry_in = dry_inlet_flows["m_dot_air_dry_in"]
        m_dot_vap_dry_in = dry_inlet_flows["m_dot_vap_dry_in"]
        m_dot_vap_dry_out = dry_outlet_flows["m_dot_vap_dry_out"]

        # Temperature difference (calculate once)
        delta_T = self.dry_air_temperature_out_K - self.dry_air_temperature_in_K

        # Calculate specific heats (using consistent method)
        # Note: Should use proper psychrometric calculations for air-vapor mixtures
        cp_dry_air = basic_physics.calculate_specific_heat(
            (self.dry_air_temperature_in_K + self.dry_air_temperature_out_K) / 2,  # Average temp
            (self.dry_air_pressure_in_Pa + self.dry_air_pressure_out_Pa) / 2,  # Average pressure
            0  # RH=0 for dry air calculation
        )

        cp_vapor = basic_physics.calculate_specific_heat(
            (self.dry_air_temperature_in_K + self.dry_air_temperature_out_K) / 2,
            (self.dry_air_pressure_in_Pa + self.dry_air_pressure_out_Pa) / 2,
            100  # RH=100% for pure vapor calculation
        )

        # Sensible heat calculations
        q_dry_air = m_dot_air_dry_in * cp_dry_air * delta_T
        q_vapor = m_dot_vap_dry_in * cp_vapor * delta_T

        # Latent heat calculation - corrected sign convention
        delta_m_vapor = m_dot_vap_dry_out - m_dot_vap_dry_in
        q_latent = delta_m_vapor * latent_heat_vaporization

        # Total heat transfer
        total_heat_transfer = q_dry_air + q_vapor + q_latent

        return {
            "q_dry_air": q_dry_air,
            "q_vapor": q_vapor,
            "q_latent": q_latent,
            "total_heat_transfer": total_heat_transfer
        }

    def calculate_dry_out_temp(self,dry_air_mass_flow_kg_s,bypass_flow_kg_s ,mixed_temperature_K ):
        """Calculate dry outlet temperature considering bypass mixing"""
        bypass_ratio = bypass_flow_kg_s / dry_air_mass_flow_kg_s
        self.dry_air_temperature_out_K = (mixed_temperature_K - bypass_ratio * self.dry_air_temperature_in_K) / (1 - bypass_ratio)
        return self.dry_air_temperature_out_K


    def check_condensation(self):
        """
        Check if condensation occurs in the humidifier.

        Returns:
        - dict: A dictionary indicating if condensation has occurred at the dry and wet outlets.
        """
        # Calculate partial pressure and saturation pressure at the dry outlet
        p_vapor_dry_out = self.calculate_partial_pressure(self.dry_air_temperature_out_K,
                                                          self.calculate_relative_humidity_outlet_dry())
        p_sat_dry_out = self.calculate_saturation_pressure(self.dry_air_temperature_out_K)
        condensation_dry_out = p_vapor_dry_out > p_sat_dry_out

        # Calculate partial pressure and saturation pressure at the wet outlet
        p_vapor_wet_out = self.calculate_partial_pressure(self.wet_air_temperature_out_K,
                                                          self.calculate_relative_humidity_outlet_wet())
        p_sat_wet_out = self.calculate_saturation_pressure(self.wet_air_temperature_out_K)
        condensation_wet_out = p_vapor_wet_out > p_sat_wet_out

        return {
            "condensation_dry_out": condensation_dry_out,
            "condensation_wet_out": condensation_wet_out
        }

    def calculate_relative_humidity_outlet_dry(self):
        """
        Calculate the relative humidity at the dry outlet of a humidifier.

        Returns:
        - RH_dry_out: Relative humidity at the dry outlet (as a decimal, e.g., 0.636 for 63.6%)
        """
        # Calculate dry outlet mass flows
        dry_outlet_flows = self.calculate_dry_outlet_mass_flows()
        m_dot_air_dry_out = dry_outlet_flows["m_dot_air_dry_out"]
        m_dot_vap_dry_out = dry_outlet_flows["m_dot_vap_dry_out"]
        m_dot_total_dry_out = dry_outlet_flows["total_mass_flow_dry_out"]

        # Calculate specific humidity at the dry outlet
        Y_dry_out = m_dot_vap_dry_out/ m_dot_air_dry_out

        # Calculate the partial pressure of water vapor at the dry outlet
        p_vapor_dry_out = Y_dry_out * self.dry_air_pressure_out_Pa / (0.622 + Y_dry_out)

        R_air = self.R_Air
        R_vapor = self.R_Vap

        # Calculate humidity ratio
        x_out = m_dot_vap_dry_out / (m_dot_total_dry_out - m_dot_vap_dry_out)
        partial_pressure_vapor = (x_out  * self.dry_air_pressure_out_Pa) / (x_out + (R_vapor / R_air))


        # Calculate the saturation vapor pressure at the dry outlet temperature
        p_sat_dry_out = self.calculate_saturation_pressure(self.dry_air_temperature_out_K)

        # Calculate relative humidity at the dry outlet
        RH_dry_out = p_vapor_dry_out / p_sat_dry_out

        return RH_dry_out

    def calculate_relative_humidity_outlet_wet(self,eta):
        """
        Calculate the relative humidity at the wet outlet of a humidifier.

        Returns:
        - RH_wet_out: Relative humidity at the wet outlet (as a decimal, e.g., 0.636 for 63.6%)
        """
        # Calculate wet outlet mass flows
        wet_outlet_flows = self.calculate_wet_outlet_mass_flows(eta)
        m_dot_air_wet_out = wet_outlet_flows["m_dot_air_wet_out"]
        m_dot_vap_wet_out = wet_outlet_flows["m_dot_vap_wet_out"]

        # Calculate specific humidity at the wet outlet
        Y_wet_out = m_dot_vap_wet_out / m_dot_air_wet_out

        # Calculate the partial pressure of water vapor at the wet outlet
        p_vapor_wet_out = Y_wet_out * self.wet_air_pressure_out_Pa / (0.622 + Y_wet_out)

        # Calculate the saturation vapor pressure at the wet outlet temperature
        p_sat_wet_out = self.calculate_saturation_pressure(self.wet_air_temperature_out_K)

        # Calculate relative humidity at the wet outlet
        RH_wet_out = p_vapor_wet_out / p_sat_wet_out

        return RH_wet_out

    def calculate_condensed_water_wet_out(self, eta):
        """
        Calculate the condensed water at the wet outlet of the humidifier.

        Parameters:
        - eta: Efficiency of the humidifier (fraction, e.g., 0.85 for 85%).

        Returns:
        - condensed_water_kg_s: The mass flow rate of condensed water at the wet outlet (kg/s).
        """
        # Calculate wet outlet mass flows
        wet_outlet_flows = self.calculate_wet_outlet_mass_flows(eta)
        m_dot_air_wet_out = wet_outlet_flows["m_dot_air_wet_out"]
        m_dot_vap_wet_out = wet_outlet_flows["m_dot_vap_wet_out"]

        # Calculate the saturation vapor pressure at the wet outlet temperature
        p_sat_wet_out = self.calculate_saturation_pressure(self.wet_air_temperature_out_K)

        # Calculate the maximum specific humidity (Y) for saturated air
        Y_max_wet_out = 0.622 * p_sat_wet_out / (self.wet_air_pressure_out_Pa - p_sat_wet_out)

        # Calculate the maximum vapor mass flow rate for saturated air
        m_dot_vap_max_wet_out = m_dot_air_wet_out * Y_max_wet_out

        # Calculate the condensed water mass flow rate
        condensed_water_kg_s = max(0, m_dot_vap_wet_out - m_dot_vap_max_wet_out)

        return condensed_water_kg_s

    import CoolProp.CoolProp as CP

    def calculate_wet_out_temp(self):
        """
        Calculate the wet outlet temperature of a humidifier using mass and energy balances.
        Uses CoolProp for psychrometric properties.

        Returns:
            T_wet_out (K): Wet outlet temperature
        """

        efficiency = self.get_efficiency() / 100

        m_dot_vap_transferred = self.calculate_water_transfer_rate(efficiency)

        dry_inlet_flows= self.calculate_dry_inlet_mass_flows()

        m_dot_total_dry_in = dry_inlet_flows["total_mass_flow_dry_in"]

        dry_outlet_flows= self.calculate_dry_outlet_mass_flows()

        m_dot_total_dry_out = dry_outlet_flows["total_mass_flow_dry_out"]


        wet_inlet_flows = self.calculate_wet_inlet_mass_flows()

        m_dot_air_wet_in = wet_inlet_flows["m_dot_air_wet_in"]

        m_dot_vap_wet_in = wet_inlet_flows["m_dot_vap_wet_in"]

        m_dot_total_wet_in = wet_inlet_flows["total_mass_flow_wet_in"]

        wet_outlet_flows = self.calculate_wet_outlet_mass_flows(efficiency)

        m_dot_air_wet_out = wet_outlet_flows["m_dot_air_wet_out"]

        m_dot_vap_wet_out = wet_outlet_flows["m_dot_vap_wet_out"]

        m_dot_total_wet_out = wet_outlet_flows["total_mass_flow_wet_out"]

        # Calculate humidity ratios
        omega_wet_in = m_dot_vap_wet_in / m_dot_air_wet_in

        omega_wet_out = m_dot_vap_wet_out / m_dot_air_wet_out

        P_vap_wet_in= self.calculate_partial_pressure(self.wet_air_temperature_in_K, self.wet_air_rh_in)

        #Energy balance (adiabatic)

        # Enthalpy of dry inlet (pure air)
        h_dry_in = CP.PropsSI('H', 'T', self.dry_air_temperature_in_K , 'P', self.dry_air_pressure_in_Pa , 'Air')

        # Enthalpy of wet inlet (air + vapor)
        h_air_wet_in = CP.PropsSI('H', 'T',  self.wet_air_temperature_in_K , 'P', self.wet_air_pressure_in_Pa  - P_vap_wet_in, 'Air')
        h_vap_wet_in = CP.PropsSI('H', 'T',  self.wet_air_temperature_in_K , 'Q', 1, 'Water')
        h_wet_in = (h_air_wet_in + omega_wet_in * h_vap_wet_in) / (1 + omega_wet_in)

        # Enthalpy of dry outlet (air + vapor)
        h_dry_out = CP.PropsSI('H', 'T',  self.dry_air_temperature_out_K, 'P',  self.wet_air_pressure_out_Pa, 'Air')  # Approximate (needs ω_dry_out)

        # Solve for wet outlet enthalpy (h_wet_out)
        h_wet_out = (m_dot_total_dry_in * h_dry_in + m_dot_total_wet_in  * h_wet_in - m_dot_total_dry_out * h_dry_out) / m_dot_total_wet_out

        # Step 5: Find T_wet_out using ω_wet_out and h_wet_out
        # Iterative solution (since h_wet_out depends on T_wet_out and ω_wet_out)
        def enthalpy_residual(T_guess):
            P_vap_wet_out = omega_wet_out *  self.wet_air_pressure_out_Pa / (0.622 + omega_wet_out)
            h_air = CP.PropsSI('H', 'T', T_guess, 'P', self.wet_air_pressure_out_Pa - P_vap_wet_out, 'Air')
            h_vap = CP.PropsSI('H', 'T', T_guess, 'Q', 1, 'Water')
            h_mix = (h_air + omega_wet_out * h_vap) / (1 + omega_wet_out)
            return h_mix - h_wet_out

        # Use a root-finding method (e.g., Newton-Raphson or Brentq)
        from scipy.optimize import fsolve
        T_wet_out_guess =  self.wet_air_temperature_in_K   # Initial guess (wet outlet close to wet inlet)
        T_wet_out = fsolve(enthalpy_residual, T_wet_out_guess)[0]

        return T_wet_out


    def calculate_wet_outlet_temp(self ):
        """
        Calculates the wet side outlet temperature of a humidifier.
        """
        # Constants
        Cp_air = 1005  # J/kg.K
        Cp_vapor = 1850  # J/kg.K
        Lv = 2.26e6  # J/kg (latent heat of vaporization)

        efficiency = self.get_efficiency() / 100

        m_dot_vap_transferred = self.calculate_water_transfer_rate(efficiency)

        wet_inlet_flows = self.calculate_wet_inlet_mass_flows()

        m_dot_air_wet_in = wet_inlet_flows["m_dot_air_wet_in"]

        m_dot_vap_wet_in = wet_inlet_flows["m_dot_vap_wet_in"]

        m_dot_total_wet_in = wet_inlet_flows["total_mass_flow_wet_in"]

        wet_outlet_flows = self.calculate_wet_outlet_mass_flows(efficiency)

        m_dot_air_wet_out = wet_outlet_flows["m_dot_air_wet_out"]

        m_dot_vap_wet_out = wet_outlet_flows["m_dot_vap_wet_out"]

        m_dot_total_wet_out = wet_outlet_flows["total_mass_flow_wet_out"]

        # Calculate humidity ratios
        omega_wet_out = m_dot_vap_wet_out / m_dot_air_wet_out

        # Calculate inlet enthalpy
        h_wet_in = self.enthalpy_moist_air(self.wet_air_temperature_in_K, self.wet_air_pressure_in_Pa , RH=self.wet_air_rh_in )

        # Estimate transfer vapor enthalpy (assume it transfers at wet in conditions)
        # Could be refined if dry stream conditions are known

        if self.dry_air_temperature_in_K is not None:
            # More accurate: vapor transfers at some intermediate condition
            T_transfer = ( self.wet_air_temperature_in_K+ self.dry_air_temperature_in_K) / 2  # Simple approximation
            h_vap_transfer = self.enthalpy_water_vapor(T_transfer, self.wet_air_pressure_in_Pa)
        else:
            h_vap_transfer = self.enthalpy_water_vapor( self.wet_air_temperature_in_K, self.wet_air_pressure_in_Pa)

        def energy_balance_residual(T_wet_out):
            """Residual function for energy balance equation"""
            try:
                # Calculate outlet enthalpy
                h_wet_out = self.enthalpy_moist_air(T_wet_out,  self.wet_air_pressure_out_Pa , omega=omega_wet_out)

                # Energy balance: Ein = Eout
                energy_in = m_dot_total_wet_in * h_wet_in
                energy_out = (m_dot_total_wet_out * h_wet_out +
                              m_dot_vap_transferred * h_vap_transfer)

                return energy_in - energy_out
            except:
                return 1e6  # Return large value if calculation fails

        # Initial guess for outlet temperature
        T_guess = self.wet_air_temperature_in_K  - 10  # Assume some cooling due to evaporation

        # Solve for outlet temperature
        try:
            T_wet_out = fsolve(energy_balance_residual, T_guess)[0]

            # Sanity check
            if T_wet_out < 200 or T_wet_out > 400:  # Reasonable range in K
                raise ValueError("Solution outside reasonable temperature range")

            return T_wet_out
        except:
            raise ValueError("Failed to converge to a solution")

    def mix_streams(self, dry_out, wet_out, bypass_out, m_dot_humid, m_dot_bypass):
        """
        Mixes all three streams at point 8:
        - dry_out: Humidifier dry outlet (point 7)
        - wet_out: Humidifier wet outlet (point 10)
        - bypass_out: Bypass path outlet
        """
        total_flow = m_dot_humid + m_dot_bypass

        # Mix air components
        mixed_air = (
                dry_out['m_dot_air_dry_out'] +
                wet_out['m_dot_air_wet_out'] +
                bypass_out['m_dot_air']
        )

        # Mix vapor components
        mixed_vapor = (
                dry_out['m_dot_vap_dry_out'] +
                wet_out['m_dot_vap_wet_out'] +
                bypass_out['m_dot_vap']
        )

        # Mix temperatures (energy balance)
        mixed_temp = self.dry_air_temperature_out_K

        wet_pressure_drop = max(0, self.interpolate_wet_pressure_drop())
        self.wet_air_pressure_out_Pa = self.wet_air_pressure_in_Pa - wet_pressure_drop


        # Mix pressures (momentum balance)
        mixed_pressure = self.dry_air_pressure_out_Pa

        return {
            'm_dot_air': mixed_air,
            'm_dot_vap': mixed_vapor,
            'temperature': mixed_temp,
            'pressure': mixed_pressure
        }



    def simulate_flow_split(self,target_RH, tolerance=0.01, max_iterations=1000):
        result = {
            'converged': False,
            'iterations': 0,
            'split_ratio': 0.5,
            'humidifier_flow_kg_s': 0.0,
            'bypass_flow_kg_s': 0.0,
            'valve_opening_percent': 0.0,
            'achieved_RH': 0.0,
            'efficiency_used': 0.0
        }

        try:
            # Safely get total flow with validation
            total_flow = max(0.01, self.dry_air_mass_flow_kg_s)  # Prevent any near-zero values
            # print(f"total_flow (validated): {total_flow:.6f}")
            min_humid_flow = max(0.005, total_flow * 0.2)  # At least 20% to humidifier
            max_humid_flow = min(total_flow * 0.9, 0.05)  # Max 90% or 50g/s

            # Calculate dry inlet properties
            dry_inlet = self.calculate_dry_inlet_mass_flows()
            total_dry_inlet = dry_inlet['m_dot_air_dry_in'] + dry_inlet['m_dot_vap_dry_in']
            dry_inlet_air_mass_fraction = dry_inlet['m_dot_air_dry_in'] / max(1e-10, total_dry_inlet)
            # print(f"Mass fraction: {dry_inlet_air_mass_fraction:.6f}")

            # Initialize with numerical safeguards
            # 2. More aggressive bisection parameters
            split_ratio = 0.7  # Start with more flow to humidifier
            low_split = min_humid_flow / total_flow
            high_split = max_humid_flow / total_flow

            for iteration in range(max_iterations):
                # Numerically stable split ratio
                m_dot_humidifier  = np.clip(split_ratio * total_flow, min_humid_flow, max_humid_flow)
                m_dot_bypass  = total_flow - m_dot_humidifier


                # Enforce conservation of mass
                total_check = m_dot_humidifier + m_dot_bypass
                if abs(total_check - total_flow) > 1e-6:
                    m_dot_bypass = total_flow - m_dot_humidifier

                # print(f"Iter {iteration}: Humid={m_dot_humidifier:.6f}, Bypass={m_dot_bypass:.6f}")

                # Set flow with validation
                self.dry_air_mass_flow_kg_s = m_dot_humidifier
                if self.dry_air_mass_flow_kg_s <= 1e-10:
                    raise ValueError(f"Invalid humidifier flow: {self.dry_air_mass_flow_kg_s}")

                # Get efficiency with safeguard
                try:
                    eta = max(0.0, min(1.0, self.get_efficiency() / 100.0))
                except Exception as e:
                    print(f"Efficiency calc warning: {str(e)}")
                    eta = 0.5  # Fallback value

                # Calculate outlets with validation
                dry_out = self.calculate_dry_outlet_mass_flows()
                if dry_out['m_dot_air_dry_out'] <= 0 or dry_out['m_dot_vap_dry_out'] < 0:
                    raise ValueError("Invalid dry outlet flows")

                wet_out = self.calculate_wet_outlet_mass_flows(eta)

                # Bypass path with validation
                bypass_air = m_dot_bypass * dry_inlet_air_mass_fraction
                bypass_vap = m_dot_bypass * (1 -dry_inlet_air_mass_fraction)
                if bypass_air <= 0 or bypass_vap < 0:
                    raise ValueError("Invalid bypass flow split")

                # Bypass path calculations
                bypass_out = {
                    'm_dot_air': m_dot_bypass * dry_inlet_air_mass_fraction,
                    'm_dot_vap': m_dot_bypass * (1 - dry_inlet_air_mass_fraction),
                    'temperature': self.dry_air_temperature_in_K,
                    'pressure': self.dry_air_pressure_out_Pa
                }

                # Mix streams and calculate RH
                mixed = self.mix_streams(dry_out, wet_out, bypass_out, m_dot_humidifier, m_dot_bypass)
                current_RH = self.calculate_relative_humidity(
                    mixed['m_dot_vap'],
                    mixed['m_dot_air'],
                    mixed['pressure'],
                    mixed['temperature']
                )

                # Update result dictionary
                result.update({
                    'iterations': iteration + 1,
                    'split_ratio': split_ratio,
                    'humidifier_flow_kg_s': m_dot_humidifier,
                    'bypass_flow_kg_s': m_dot_bypass,
                    'achieved_RH': current_RH,
                    'efficiency_used': eta * 100
                })

                # Check convergence
                if abs(current_RH - target_RH) < tolerance:
                    result.update({
                        'converged': True,
                        # 'valve_opening_percent':valve_VC420.get_valve_opening_from_map
                    })
                    return result

                # Update search bounds
                if current_RH > target_RH:  # RH too high, need more bypass
                    high_split = split_ratio
                else:  # RH too low, need less bypass
                    low_split = split_ratio
                split_ratio = (low_split + high_split) / 2


            # Max iterations reached
            # result['valve_opening_percent'] = valve_VC420.get_valve_opening_from_map
            return result

        except Exception as e:
            print(f"Error in simulation: {str(e)}")
            return result

class Humidifier(MoistExchanger):
    def __init__(self, **kwargs):
        """
        Initialize the Humidifier class and pass any relevant arguments to the parent class.
        """
        super().__init__(**kwargs)

# # #TODO check the numerical value of heat transfer again!
#
#Initialize a Humidifier instance with specific parameters
humidifier = Humidifier(
    dry_air_mass_flow_kg_s= 160/1000,  # Dry air mass flow rate in kg/s
    o2_mass_flow_rate=23.92/1000,       # Oxygen mass flow rate in kg/s
    dry_air_temperature_in_K=273+97,   # Dry air inlet temperature in Kelvin (75°C)
    dry_air_pressure_in_Pa=270000,  # Dry air inlet pressure in Pa
    dry_air_rh_in=0.3,              # Dry air relative humidity at inlet
    dry_air_temperature_out_K=273+105,  # Dry air outlet temperature in Kelvin (78°C)
    dry_air_pressure_out_Pa=280000, # Dry air outlet pressure in Pa
    wet_air_temperature_in_K=115+273.15,   # Wet air inlet temperature in Kelvin (82°C)
    wet_air_pressure_in_Pa=234000,  # Wet air inlet pressure in Pa
    wet_air_rh_in=0.99,             # Wet air relative humidity at inlet
)

print(f"wet in pressure: {humidifier.wet_air_pressure_in_Pa/ 1e5:.2f} ")
print(f"wet in temperature: {humidifier.wet_air_temperature_in_K - 273.15:.2f} ")

wet_inlet_flows = humidifier.calculate_wet_inlet_mass_flows()
humidifier.m_dot_air_wet_in = wet_inlet_flows["m_dot_air_wet_in"]
humidifier.m_dot_vap_wet_in = wet_inlet_flows["m_dot_vap_wet_in"]
print(f"humidifier.m_dot_air_wet_in: {humidifier.m_dot_air_wet_in * 1000:.2f} ")
print(f"humidifier.m_dot_vap_wet_in : {humidifier.m_dot_vap_wet_in * 1000:.2f} ")

efficiency = humidifier.get_efficiency() / 100
print(f"efficiency: {efficiency * 100:.2f} ")

wet_outlet_flows = humidifier.calculate_wet_outlet_mass_flows(efficiency )

humidifier.m_dot_air_wet_out = wet_outlet_flows["m_dot_air_wet_out"]

humidifier.m_dot_vap_wet_out = wet_outlet_flows["m_dot_vap_wet_out"]

print(f"humidifier.m_dot_air_wet_out: {humidifier.m_dot_air_wet_out  * 1000:.2f} ")
print(f"humidifier.m_dot_vap_wet_out : {humidifier.m_dot_vap_wet_out * 1000:.2f} ")



m_dot_vap_transferred = humidifier.calculate_water_transfer_rate(efficiency)
print(f"m_dot_vap_transferred: {m_dot_vap_transferred* 1000:.2f} ")

# humidifier.wet_temp = humidifier.calculate_wet_outlet_temp()
#
# print(f"wet out temperature: {humidifier.wet_temp - 273.15:.2f} ")

humidifier.wet_temp1 = humidifier.calculate_wet_out_temp()

print(f"wet out temperature: {humidifier.wet_temp1 - 273.15:.2f} ")

