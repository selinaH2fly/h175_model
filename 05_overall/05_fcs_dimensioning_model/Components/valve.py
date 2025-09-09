import numpy as np
import math
from scipy.interpolate import interp1d
from cathode_model_run import ValveParameters
from anode_model_run import PhysicalParameters

from CoolProp.CoolProp import PropsSI


class Valve:
    """Base class for all valve types with core properties and methods."""

    def __init__(self, total_air_mass_flow_kg_s, pressure_input_pa=0, pressure_output_pa=0):
        """
        Args:
            total_air_mass_flow_kg_s: Mass flow rate (kg/s, >=0)
            pressure_input_pa: Upstream pressure (Pa)
            pressure_output_pa: Downstream pressure (Pa)
        """
        if total_air_mass_flow_kg_s < 0:
            raise ValueError("Mass flow rate must be non-negative")

        self.total_air_mass_flow_kg_s = total_air_mass_flow_kg_s
        self.pressure_input_pa = pressure_input_pa
        self.pressure_output_pa = pressure_output_pa
        self.valve_parameters = ValveParameters()  # Shared valve map data

    def get_pressure_drop(self):
        """Base method (override in subclasses if needed)."""
        raise NotImplementedError("Subclasses must implement this method")


class BypassValve(Valve):
    """General-purpose valve for manual flow control."""

    def __init__(self, total_air_mass_flow_kg_s, valve_position_percent=0, pressure_input_pa=0, pressure_output_pa=0):
        """
        Initializes the Valve with total air mass flow rate, valve position, and pressures.

        Args:
            total_air_mass_flow_kg_s : total mass flow of air before valve entrance.
            valve_position_percent: The valve position in percentage (0-100%) where 0% is fully closed
                                    and 100% is fully open.
            pressure_input_pa: The input pressure to the valve in Pa.
            pressure_output_pa: The output pressure from the valve in Pa.
        """
        self.total_air_mass_flow_kg_s = total_air_mass_flow_kg_s
        self.valve_position_percent = valve_position_percent
        self.valve_parameters = ValveParameters()  # Access valve map data
        self.pressure_input_pa = pressure_input_pa
        self.pressure_output_pa = pressure_output_pa
      # shut-off feature flag
        self.shut_off_enabled = False

    def get_valve_position(self):
        """Returns the current valve position in percentage."""
        return self.valve_position_percent

    def set_valve_position(self, new_valve_position):
        """Update the valve position."""
        if not 0 <= new_valve_position <= 100:
            raise ValueError("Valve position must be between 0-100%")
        self.valve_position_percent = new_valve_position

    def get_pressure_drop(self):
        """
        Calculate pressure drop (Pa) given mass flow (kg/s).
        Returns:
            float: Pressure drop in Pascals
        Raises:
            ValueError: If flow rate is outside measurable range
        """
        mass_flow_g_s  = self.total_air_mass_flow_kg_s * 1000

        flows = np.array(list(self.valve_parameters.flow_to_t50.keys()))
        pressure_drops = np.array(list(self.valve_parameters.flow_to_t50.values()))

        # Create an interpolation function inside the method
        interpolate_pressure_drop = interp1d(flows, pressure_drops, kind='linear', fill_value="extrapolate")

        # Get the pressure drop using the interpolation function
        pressure_drop = interpolate_pressure_drop(mass_flow_g_s)

        return pressure_drop*1000

    def get_valve_opening_from_map(self):
        """
        Determines the valve opening percentage and mechanical angle based on the input mass flow rate
        and the pressure drop across the valve.

        Returns:
            tuple: Estimated valve opening percentage (rounded up to the nearest integer) and the
                   corresponding mechanical angle.
        """
        # Convert mass flow to g/s
        mass_flow_g_s = self.total_air_mass_flow_kg_s * 1000  # Convert kg/s to g/s

        # Calculate pressure drop in kPa
        pressure_drop_kpa = (self.pressure_input_pa - self.pressure_output_pa) / 1000

        # Select the appropriate pressure drop data array from ValveParameters
        if pressure_drop_kpa <= 1:
            pressure_data = self.valve_parameters.pressure_1kpa
        elif pressure_drop_kpa <= 2:
            pressure_data = self.valve_parameters.pressure_2kpa
        elif pressure_drop_kpa <= 5:
            pressure_data = self.valve_parameters.pressure_5kpa
        elif pressure_drop_kpa <= 10:
            pressure_data = self.valve_parameters.pressure_10kpa
        elif pressure_drop_kpa <= 20:
            pressure_data = self.valve_parameters.pressure_20kpa
        else:
            pressure_data = self.valve_parameters.pressure_30kpa

        # Interpolate the valve opening (PWM) based on mass flow and selected pressure drop data
        opening_percentage = np.interp(mass_flow_g_s, pressure_data, self.valve_parameters.pwm)

        # Round up to the next highest integer for valve opening percentage
        opening_percentage_rounded = int(np.ceil(opening_percentage))

        # Interpolate the mechanical angle based on the rounded opening percentage
        mechanical_angle = np.interp(opening_percentage_rounded, self.valve_parameters.pwm,
                                     self.valve_parameters.mechanical_angle)

        return opening_percentage_rounded


class ShutOffValve(Valve):
    """Binary valve (fully open or closed)."""

    def __init__(self, total_air_mass_flow_kg_s, is_open=False, **kwargs):
        super().__init__(total_air_mass_flow_kg_s, **kwargs)
        self.is_open = is_open

    def open(self):
        """Fully open the valve."""
        self.is_open = True

    def close(self):
        """Fully close the valve."""
        self.is_open = False

    def toggle(self):
        """Switch between open/closed states."""
        self.is_open = not self.is_open

    def get_pressure_drop(self):
        """Returns zero pressure drop when open, max when closed."""
        return 0 if self.is_open else float('inf')  # Simplified model

    @property
    def status(self):
        """Return 'OPEN' or 'CLOSED'."""
        return "OPEN" if self.is_open else "CLOSED"




class PressureRegulatedValve(Valve):
    """Maintains target pressure via PID control."""

    def __init__(self, total_air_mass_flow_kg_s, setpoint_pa,
                 control_mode="downstream", kp=0.5, ki=0.1, kd=0.01, **kwargs):
        """
        Args:
            setpoint_pa: Target pressure (Pa)
            control_mode: "upstream"|"downstream"
            kp, ki, kd: PID tuning gains
        """
        super().__init__(total_air_mass_flow_kg_s, **kwargs)
        self.setpoint_pa = setpoint_pa
        self.control_mode = control_mode
        self.kp, self.ki, self.kd = kp, ki, kd
        self.valve_position_percent = 0  # Start closed
        self._pid_reset()

    def _pid_reset(self):
        """Reset PID controller memory."""
        self.integral_error = 0
        self.last_error = 0

    def regulate(self, current_pressure_pa, dt=0.1):
        """
        Adjust valve position using PID control.

        Args:
            current_pressure_pa: Measured pressure (Pa)
            dt: Time step (s)
        Returns:
            New valve position (%)
        """
        error = self.setpoint_pa - current_pressure_pa
        self.integral_error += error * dt
        derivative_error = (error - self.last_error) / dt

        delta = self.kp * error + self.ki * self.integral_error + self.kd * derivative_error
        self.valve_position_percent = np.clip(
            self.valve_position_percent + delta, 0, 100
        )
        self.last_error = error
        return self.valve_position_percent

    def calculate_kv(self, m_dot_kg_s, T_K, pressure_upstream_Pa, pressure_downstream_Pa):
        """
        Calculate Kv value for hydrogen pressure relief valve

        Parameters:
        m_dot_kg_s: Mass flow rate [kg/s]
        rho_H2_std_kg_m3: Standard density of hydrogen [kg/m³]
        T_K: Temperature [K]
        pressure_upstream_Pa: Upstream pressure [Pa]
        pressure_downstream_Pa: Downstream pressure [Pa]

        Returns:
        Kv value
        """
        params = PhysicalParameters()

        # Convert pressures from Pa to kPa for the calculation
        pressure_upstream_kPa = pressure_upstream_Pa / 1000
        pressure_downstream_kPa = pressure_downstream_Pa / 1000

        # Convert mass flow rate (kg/s) to normal volumetric flow rate (m³/h)
        V_dot_N = (m_dot_kg_s * 3600) / params.density_hydrogen

        # Pressure difference in kPa
        dp_kPa = pressure_upstream_kPa - pressure_downstream_kPa

        if pressure_downstream_kPa  >= (pressure_upstream_kPa/ 2):
            Kv_H2 = (V_dot_N / 514) * math.sqrt((T_K * params.density_hydrogen) / (pressure_downstream_kPa  * dp_kPa))
        else:
            Kv_H2 = (V_dot_N / (257 * pressure_upstream_kPa)) * math.sqrt(T_K * params.density_hydrogen)

        return Kv_H2

    import CoolProp.CoolProp as CP
    import math

    def calculate_kv_prv_min(self, Q_N_H2_0,T_H2_0, p_H2_SOV, p_1):
        """
        Calculate the minimum Kv for a pressure regulating valve (PRV).

        Parameters:
        Q_N_H2_0 : float
            Nominal hydrogen flow rate [Nm³/h]
        T_N : float
            Normal reference temperature [°C]
        P_N : float
            Normal reference pressure [kPa]
        T_H2_0 : float
            Hydrogen inlet temperature [°C]
        p_H2_SOV : float
            Hydrogen shut-off valve pressure [kPa]
        p_1 : float
            Downstream pressure [kPa]

        Returns:
        float
            Minimum Kv value
        """
        params = PhysicalParameters()
        if p_1 > p_H2_SOV / 2.0:
            kv = (Q_N_H2_0 / 514.0) * math.sqrt(
                params.density_hydrogen* T_H2_K /
                ((p_H2_SOV * convert_kPa_to_bar(1) - p_1 * convert_kPa_to_bar(1)) *
                 p_1 * convert_kPa_to_bar(1))
            )
        else:
            kv = (Q_N_H2_0 / (257.0 * p_H2_SOV * convert_kPa_to_bar(1))) * math.sqrt(params.density_hydrogen * T_H2_K)

        return kv_min

    def calculate_min_kv(self, normal_volumetric_flow_m3h: float,
                         gas_temp_c: float, upstream_pressure_kpa: float,
                         gas_type: str = "hydrogen") -> float:
        """
        Calculate minimum required Kv value for the PRV (pressure regulating valve).

        Args:
            normal_volumetric_flow_m3h: Volumetric flow rate at normal conditions [m³/h]
            gas_temp_c: Gas temperature [°C]
            upstream_pressure_kpa: Upstream pressure [kPa]
            gas_type: Gas type for density calculation

        Returns:
            Minimum required Kv value
        """
        # Convert pressures from kPa to bar for calculations
        upstream_pressure_bar = upstream_pressure_kpa / 100
        setpoint_bar = self.setpoint_pa / 100000  # Pa to bar

        # Get gas density at normal conditions (0°C, 101.3 kPa)
        gas_density = self._get_gas_density(gas_type, 0, 101.3)  # kg/m³

        if setpoint_bar > upstream_pressure_bar / 2:
            numerator = gas_density * (gas_temp_c + 273.15)  # Convert °C to K
            denominator = (upstream_pressure_bar - setpoint_bar) * setpoint_bar
            return normal_volumetric_flow_m3h / 514 * math.sqrt(numerator / denominator)
        else:
            return (normal_volumetric_flow_m3h / (257 * upstream_pressure_bar) *
                    math.sqrt(gas_density * (gas_temp_c + 273.15)))


    def get_pressure_drop(self):
        """Approximate pressure drop based on current position."""
        # Simplified model: Linear drop from max (closed) to min (open)
        max_drop = self.pressure_input_pa  # Worst case


class PressureReducerValve:
    """Model for a pressure reducing valve with flow calculations """

    def __init__(self, mass_flow_kg_s, pressure_in_pa=0, pressure_out_pa=0,
                 temperature_in_K=293.15, temperature_out_K=293.15,
                 kv_sov=0.8):
        """
        Initialize pressure reducer valve

        Args:
            mass_flow_kg_s: Total hydrogen mass flow rate [kg/s]
            pressure_in_pa: Input pressure [Pa]
            pressure_out_pa: Output pressure [Pa]
            temperature_in_K: Inlet temperature [K]
            temperature_out_K: Outlet temperature [K]
            kv_sov: Flow coefficient of SOV

        """
        self.mass_flow_kg_s = mass_flow_kg_s
        self.pressure_in_pa = pressure_in_pa
        self.pressure_out_pa = pressure_out_pa
        self.temperature_in_K = temperature_in_K
        self.temperature_out_K = temperature_out_K
        self.kv_sov = kv_sov

    def calculate_pressure_drop(self,volumetric_flow_m3_h):
        params = PhysicalParameters()
        rho_h2 = params.density_hydrogen

        const_term = (volumetric_flow_m3_h / (514.0 * self.kv_sov))**2 * 1.0e10 * rho_h2 * self.temperature_in_K

        def sov_equation(delta_p):
            return (delta_p**2
                    - self.pressure_in_pa * delta_p
                    + const_term)

        delta_p_solution = fsolve(sov_equation, 1000.0)[0]
        p_H2_SOV =self.pressure_in_pa- delta_p_solution
        return delta_p_solution, p_H2_SOV

    def calculate_flow(self, T_in_K):
        """
        Calculate flow through the valve

        Args:
            T_in_K: Inlet temperature [K]

        Returns:
            dict: {
                'volumetric_flow_lpm': Volumetric flow rate [LPM],
                'mass_flow_g_s': Mass flow rate [g/s],
                'opening_percent': Required valve opening [%],
                'actual_output_pressure': Achieved output pressure [Pa],
                'pressure_drop': Actual pressure drop [Pa]
            }
        """
        if self.p_in <= 0 or self.p_out_set <= 0:
            raise ValueError("Input and output pressures must be set before calculation")

        dp = self.p_in - self.p_out_set

        # Get hydrogen density at inlet conditions [kg/m³]
        rho_in = PropsSI('D', 'T', T_in_K, 'P', self.p_in, self.fluid)

        # Determine flow characteristics based on pressure ratio
        if self.p_out_set / self.p_in > 0.5:
            # Subsonic flow
            V_dot_std_cmph = self.Kv * 514 * np.sqrt((self.p_out_set * dp) / (T_in_K * self.rho_std))
        else:
            # Sonic flow (choked flow)
            V_dot_std_cmph = self.Kv * 257 * self.p_in * np.sqrt(1 / (T_in_K * self.rho_std))

        # Mass flow calculation [g/s]
        m_dot = V_dot_std_cmph * self.rho_std * (1000 / 3600)

        # Calculate actual volumetric flow at outlet conditions [LPM]
        rho_out = PropsSI('D', 'T', T_in_K, 'P', self.p_out_set, self.fluid)
        V_dot = (m_dot / 1000) / rho_out * 1000 * 60

        # Calculate required opening percentage
        max_flow_at_full_open = self.Kv * 257 * self.p_in * np.sqrt(1 / (T_in_K * self.rho_std)) * self.rho_std * (
                    1000 / 3600)
        opening = min(100, max(0, (m_dot / max_flow_at_full_open) * 100)) if max_flow_at_full_open > 0 else 0

        # Calculate actual achieved pressure (accounts for valve characteristics)
        actual_p_out = self.p_in - (dp * (opening / 100))

        return {
            'volumetric_flow_lpm': V_dot,
            'mass_flow_g_s': m_dot,
            'opening_percent': opening,
            'actual_output_pressure': actual_p_out,
            'pressure_drop': self.p_in - actual_p_out,
            'valve_coefficient': self.Kv,
            'fluid': self.fluid
        }

    def get_current_state(self):
        """Return current valve state"""
        return {
            'input_pressure_pa': self.p_in,
            'set_output_pressure_pa': self.p_out_set,
            'current_opening_percent': self.current_opening,
            'valve_coefficient_kv': self.Kv,
            'total_air_mass_flow_kg_s': self.total_air_mass_flow
        }


class PurgeValve:
    """Model for a pressure reducing valve with flow calculations """

    def __init__(self, mass_flow_kg_s, pressure_in_pa=0, pressure_out_pa=0,
                 temperature_in_K=293.15, temperature_out_K=293.15,
                 kv=0.8):
        """
        Initialize pressure reducer valve

        Args:
            mass_flow_kg_s: Total hydrogen mass flow rate [kg/s]
            pressure_in_pa: Input pressure [Pa]
            pressure_out_pa: Output pressure [Pa]
            temperature_in_K: Inlet temperature [K]
            temperature_out_K: Outlet temperature [K]
            kv: Flow coefficient 

        """
        self.mass_flow_kg_s = mass_flow_kg_s
        self.pressure_in_pa = pressure_in_pa
        self.pressure_out_pa = pressure_out_pa
        self.temperature_in_K = temperature_in_K
        self.temperature_out_K = temperature_out_K
        self.kv = kv

        self.params = PhysicalParameters()

    def calculate_volumetric_flow(self,t_on_s, rho_mix_N_kg_m3):
        """
        Calculate volumetric flow through purge valve
          
        Returns:
        Volumetric flow rate [m³/h]
        """
        # Convert pressures from Pa to bar for Kv calculation
        pressure_input_bar = self.pressure_input_pa/ 100000
        pressure_output_bar = self.pressure_output_pa / 100000
        
        if pressure_input_bar > pressure_output_bar/ 2:
            V_dot_Purge = self.kv * 514 * math.sqrt(
                pressure_input_bar * (pressure_output_bar - pressure_input_bar) / (rho_mix_N_kg_m3 * self.temperature_in_K)
            )
        else:
            V_dot_Purge = self.kv * 257 * pressure_output_bar / math.sqrt(rho_mix_N_kg_m3 * self.temperature_in_K)

        # Calculate purged volume [m³]
        V_Purged_m3= V_dot_Purge/ 3600 * t_on_s
        
        # Calculate total purged mass [kg]
        m_Purged_kg = V_Purged_m3 * rho_mix_N_kg_m3
           
        return {
            'purged_volume_m3': V_Purged_m3,
            'total_purged_mass_kg': m_Purged_kg,

        }



# if __name__ == "__main__":
#     # Test cases
#     test_cases = [
#         (0.160, 314878, 300000),  # Your original case
#         (0.001, 101325, 100000),  # Very small flow
#         (0.3, 500000, 400000),  # High flow
#         (0.2, 200000, 150000)  # Medium flow
#     ]
#
#     for flow, p_in, p_out in test_cases:
#         print(f"\nTesting with flow={flow}kg/s, ΔP={(p_in - p_out) / 1000:.1f}kPa")
#         valve = Valve(flow, pressure_input_pa=p_in, pressure_output_pa=p_out)
#
#         try:
#             dp = valve.get_pressure_drop()
#             pos = valve.get_valve_opening_from_map()
#             print(f"Pressure drop: {dp / 1000:.2f} kPa")
#             print(f"Recommended position: {pos}%")
#
#         except ValueError as e:
#             print(f"Error: {e}")
