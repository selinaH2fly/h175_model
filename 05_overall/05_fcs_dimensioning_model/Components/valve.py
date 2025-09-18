import numpy as np
import math
from scipy.interpolate import interp1d
from scipy.optimize import fsolve
from cathode_model_run import ValveParameters
from anode_model_run import PhysicalParameters
from CoolProp.CoolProp import PropsSI
from enum import Enum, auto


class ValveType(Enum):
    BYPASS = auto()           # Manual proportional control
    SHUT_OFF = auto()         # Binary open/close
    PRESSURE_REGULATOR = auto()  # PID-controlled proportional
    PRESSURE_REDUCER = auto()    # Pressure reduction with flow calc
    PURGE = auto()            # Purge flow calculation


class PIDController:
    """Simple PID controller implementation."""
    
    def __init__(self, kp=0.5, ki=0.1, kd=0.01):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.reset()
        
    def reset(self):
        """Reset controller state."""
        self.integral = 0.0
        self.previous_error = 0.0
        
    def compute(self, error, dt):
        """Compute PID output."""
        self.integral += error * dt
        derivative = (error - self.previous_error) / dt
        
        output = (self.kp * error + self.ki * self.integral + self.kd * derivative)
        self.previous_error = error
        
        return output


class BinaryValve:
    """Base class for binary (open/close) valves."""
    
    def __init__(self, mass_flow_kg_s=0.0, pressure_input_pa=0.0, 
                 pressure_output_pa=0.0, is_open=False):
        """
        Args:
            mass_flow_kg_s: Mass flow rate through valve (kg/s)
            pressure_input_pa: Upstream pressure (Pa)
            pressure_output_pa: Downstream pressure (Pa)
            is_open: Initial valve state
        """
        if mass_flow_kg_s < 0:
            raise ValueError("Mass flow rate must be non-negative")

        self.mass_flow_kg_s = mass_flow_kg_s
        self.pressure_input_pa = pressure_input_pa
        self.pressure_output_pa = pressure_output_pa
        self.is_open = is_open
        self.valve_type = ValveType.SHUT_OFF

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
        return 0.0 if self.is_open else float('inf')

    def update_flow_rate(self, new_mass_flow_kg_s):
        """Update the mass flow rate through the valve."""
        if new_mass_flow_kg_s < 0:
            raise ValueError("Mass flow rate must be non-negative")
        self.mass_flow_kg_s = new_mass_flow_kg_s

    def update_pressures(self, pressure_input_pa, pressure_output_pa):
        """Update the input and output pressures."""
        self.pressure_input_pa = pressure_input_pa
        self.pressure_output_pa = pressure_output_pa

    @property
    def status(self):
        """Return valve status."""
        return "OPEN" if self.is_open else "CLOSED"


class ProportionalValve:
    """Base class for valves with proportional control (0-100% opening)."""
    
    def __init__(self, valve_type, mass_flow_kg_s=0.0, pressure_input_pa=0.0, 
                 pressure_output_pa=0.0, temperature_in_K=293.15, kv=0.8, 
                 valve_position_percent=0.0):
        """
        Args:
            valve_type: Type of proportional valve
            mass_flow_kg_s: Mass flow rate through valve (kg/s)
            pressure_input_pa: Upstream pressure (Pa)
            pressure_output_pa: Downstream pressure (Pa)
            temperature_in_k: Temperature (K)
            kv: Flow coefficient
            valve_position_percent: Initial valve position (0-100%)
        """
        if mass_flow_kg_s < 0:
            raise ValueError("Mass flow rate must be non-negative")
        if not 0 <= valve_position_percent <= 100:
            raise ValueError("Valve position must be between 0-100%")

        self.valve_type = valve_type
        self.mass_flow_kg_s = mass_flow_kg_s
        self.pressure_input_pa = pressure_input_pa
        self.pressure_output_pa = pressure_output_pa
        self.temperature_in_K = temperature_in_K
        self.kv = kv
        self.valve_position_percent = valve_position_percent
        
        self.valve_parameters = ValveParameters()
        self.physical_params = PhysicalParameters()

    def set_valve_position(self, position_percent):
        """Set valve position (0-100%)."""
        if not 0 <= position_percent <= 100:
            raise ValueError("Valve position must be between 0-100%")
        self.valve_position_percent = position_percent

    def update_flow_rate(self, new_mass_flow_kg_s):
        """Update the mass flow rate through the valve."""
        if new_mass_flow_kg_s < 0:
            raise ValueError("Mass flow rate must be non-negative")
        self.mass_flow_kg_s = new_mass_flow_kg_s

    def update_pressures(self, pressure_input_pa, pressure_output_pa):
        """Update the input and output pressures."""
        self.pressure_input_pa = pressure_input_pa
        self.pressure_output_pa = pressure_output_pa

    @property
    def status(self):
        """Return valve status with position."""
        return f"{self.valve_position_percent:.1f}% open"


class BypassValve(ProportionalValve):
    """Manual flow control valve with characteristic map."""
    
    def __init__(self, mass_flow_kg_s=0.0, pressure_input_pa=0.0, 
                 pressure_output_pa=0.0, valve_position_percent=0.0):
        super().__init__(ValveType.BYPASS, mass_flow_kg_s, pressure_input_pa, 
                        pressure_output_pa, valve_position_percent=valve_position_percent)
        self.shut_off_enabled = False

    def get_pressure_drop(self):
        """Calculate pressure drop using interpolation from valve map data."""
        mass_flow_g_s = self.mass_flow_kg_s * 1000

        flows = np.array(list(self.valve_parameters.flow_to_t50.keys()))
        pressure_drops = np.array(list(self.valve_parameters.flow_to_t50.values()))

        interpolator = interp1d(flows, pressure_drops, kind='linear', 
                               fill_value="extrapolate")
        pressure_drop_kpa = interpolator(mass_flow_g_s)
        
        return pressure_drop_kpa * 1000  # Convert kPa to Pa

    def get_valve_opening_from_map(self):
        """Determine valve opening percentage based on flow and pressure drop."""
        mass_flow_g_s = self.mass_flow_kg_s * 1000
        pressure_drop_kpa = (self.pressure_input_pa - self.pressure_output_pa) / 1000

        # Select appropriate pressure data
        pressure_data = self._select_pressure_data(pressure_drop_kpa)
        
        # Interpolate valve opening
        opening_percentage = np.interp(mass_flow_g_s, pressure_data, 
                                     self.valve_parameters.pwm)
        
        return int(np.ceil(opening_percentage))

    def _select_pressure_data(self, pressure_drop_kpa):
        """Select the appropriate pressure data based on pressure drop."""
        if pressure_drop_kpa <= 1:
            return self.valve_parameters.pressure_1kpa
        elif pressure_drop_kpa <= 2:
            return self.valve_parameters.pressure_2kpa
        elif pressure_drop_kpa <= 5:
            return self.valve_parameters.pressure_5kpa
        elif pressure_drop_kpa <= 10:
            return self.valve_parameters.pressure_10kpa
        elif pressure_drop_kpa <= 20:
            return self.valve_parameters.pressure_20kpa
        else:
            return self.valve_parameters.pressure_30kpa


class PressureRegulatorValve(ProportionalValve):
    """PID-controlled pressure regulating valve."""
    
    def __init__(self, mass_flow_kg_s=0.0, pressure_input_pa=0.0, 
                 pressure_output_pa=0.0, temperature_in_K=293.15, kv=0.8, 
                 setpoint_pa=0.0, kp=0.5, ki=0.1, kd=0.01):
        super().__init__(ValveType.PRESSURE_REGULATOR, mass_flow_kg_s, 
                        pressure_input_pa, pressure_output_pa, temperature_in_K, kv)
        self.setpoint_pa = setpoint_pa
        self.pid = PIDController(kp, ki, kd)

    def regulate(self, current_pressure_pa, dt=0.1):
        """Adjust valve position using PID control."""
        error = self.setpoint_pa - current_pressure_pa
        delta = self.pid.compute(error, dt)
        
        new_position = np.clip(self.valve_position_percent + delta, 0.0, 100.0)
        self.set_valve_position(new_position)
        
        return new_position
    
    def calculate_kv_prv_min(self):
        """
        Calculate the minimum Kv for a pressure regulating valve (PRV).

        Returns:
        float
            Minimum Kv value
        """

        pressure_upstream_kpa = self.pressure_input_pa / 1000
        pressure_downstream_kpa = self.pressure_output_pa / 1000
        
        V_dot_N = (self.mass_flow_kg_s * 3600) / self.physical_params.density_hydrogen

        dp_kpa = pressure_upstream_kpa - pressure_downstream_kpa


        if pressure_downstream_kpa > (pressure_upstream_kpa / 2):
            return (V_dot_N / 514) * math.sqrt(
                (self.temperature_in_K * self.physical_params.density_hydrogen) / 
                (pressure_downstream_kpa * dp_kpa)
            )
        else:
            return (V_dot_N / (257 * pressure_upstream_kpa)) * math.sqrt(
                self.temperature_in_K* self.physical_params.density_hydrogen
            )

    def calculate_kv_value(self):
        """Calculate Kv value for hydrogen flow."""
        pressure_upstream_kpa = self.pressure_input_pa / 1000
        pressure_downstream_kpa = self.pressure_output_pa / 1000
        
        V_dot_N = (self.mass_flow_kg_s * 3600) / self.physical_params.density_hydrogen
        dp_kpa = pressure_upstream_kpa - pressure_downstream_kpa

        if pressure_downstream_kpa >= (pressure_upstream_kpa / 2):
            return (V_dot_N / 514) * math.sqrt(
                (self.temperature_k * self.physical_params.density_hydrogen) / 
                (pressure_downstream_kpa * dp_kpa)
            )
        else:
            return (V_dot_N / (257 * pressure_upstream_kpa)) * math.sqrt(
                self.temperature_k * self.physical_params.density_hydrogen
            )

    def get_pressure_drop(self):
        """Calculate pressure drop across the valve."""
        volumetric_flow_m3_h = (self.mass_flow_kg_s * 3600) / self.physical_params.density_hydrogen
        
        const_term = (volumetric_flow_m3_h / (514.0 * self.kv))**2 * 1.0e10 * \
                    self.physical_params.density_hydrogen * self.temperature_k

        def prv_equation(delta_p):
            return delta_p**2 - self.pressure_input_pa * delta_p + const_term

        delta_p_solution = fsolve(prv_equation, 1000.0)[0]
        return delta_p_solution
        

        


class PressureReducerValve(ProportionalValve):
    """Pressure reducing valve with flow calculations."""
    
    def __init__(self, mass_flow_kg_s=0.0, pressure_input_pa=0.0, 
                 pressure_output_pa=0.0, temperature_k=293.15, kv=0.8):
        super().__init__(ValveType.PRESSURE_REDUCER, mass_flow_kg_s, 
                        pressure_input_pa, pressure_output_pa, temperature_k, kv)

    def get_pressure_drop(self):
        """Calculate pressure drop across the valve."""
        volumetric_flow_m3_h = (self.mass_flow_kg_s * 3600) / self.physical_params.density_hydrogen
        
        const_term = (volumetric_flow_m3_h / (514.0 * self.kv))**2 * 1.0e10 * \
                    self.physical_params.density_hydrogen * self.temperature_k

        def sov_equation(delta_p):
            return delta_p**2 - self.pressure_input_pa * delta_p + const_term

        delta_p_solution = fsolve(sov_equation, 1000.0)[0]
        return delta_p_solution

    def calculate_flow_characteristics(self):
        """Calculate detailed flow characteristics."""
        dp = self.pressure_input_pa - self.pressure_output_pa
        rho_in = PropsSI('D', 'T', self.temperature_k, 'P', self.pressure_input_pa, "hydrogen")

        # Determine flow regime
        if self.pressure_output_pa / self.pressure_input_pa > 0.5:
            # Subsonic flow
            V_dot_std = self.kv * 514 * math.sqrt(
                (self.pressure_output_pa * dp) / 
                (self.temperature_k * self.physical_params.density_hydrogen)
            )
        else:
            # Sonic flow
            V_dot_std = self.kv * 257 * self.pressure_input_pa * math.sqrt(
                1 / (self.temperature_k * self.physical_params.density_hydrogen)
            )

        m_dot = V_dot_std * self.physical_params.density_hydrogen * (1000 / 3600)
        rho_out = PropsSI('D', 'T', self.temperature_k, 'P', self.pressure_output_pa, "hydrogen")
        V_dot = (m_dot / 1000) / rho_out * 1000 * 60

        return {
            'volumetric_flow_lpm': V_dot,
            'mass_flow_g_s': m_dot,
            'valve_coefficient': self.kv
        }


class PurgeValve(ProportionalValve):
    """Purge valve with flow calculations."""
    
    def __init__(self, mass_flow_kg_s=0.0, pressure_input_pa=0.0, 
                 pressure_output_pa=0.0, temperature_k=293.15, kv=0.8):
        super().__init__(ValveType.PURGE, mass_flow_kg_s, pressure_input_pa, 
                        pressure_output_pa, temperature_k, kv)

    def get_pressure_drop(self):
        """Return actual pressure drop."""
        return self.pressure_input_pa - self.pressure_output_pa

    def calculate_purge_flow(self, purge_time_s, mixture_density_kg_m3):
        """Calculate purge flow characteristics."""
        p_in_bar = self.pressure_input_pa / 100000
        p_out_bar = self.pressure_output_pa / 100000

        if p_in_bar > p_out_bar / 2:
            V_dot = self.kv * 514 * math.sqrt(
                p_in_bar * (p_out_bar - p_in_bar) / 
                (mixture_density_kg_m3 * self.temperature_k)
            )
        else:
            V_dot = self.kv * 257 * p_out_bar / math.sqrt(
                mixture_density_kg_m3 * self.temperature_k
            )

        V_purged_m3 = V_dot / 3600 * purge_time_s
        m_purged_kg = V_purged_m3 * mixture_density_kg_m3

        return {
            'purged_volume_m3': V_purged_m3,
            'total_purged_mass_kg': m_purged_kg,
            'volumetric_flow_rate_m3h': V_dot
        }

""" 
# Example usage
if __name__ == "__main__":
    # Binary valve (open/close only)
    shutoff_valve = BinaryValve(is_open=False)
    shutoff_valve.open()
    print(f"Shutoff valve status: {shutoff_valve.status}")
    print(f"Pressure drop: {shutoff_valve.get_pressure_drop()} Pa")

    # Proportional valve (manual control)
    bypass_valve = BypassValve(mass_flow_kg_s=0.16, 
                              pressure_input_pa=314878, 
                              pressure_output_pa=300000)
    bypass_valve.set_valve_position(50.0)
    print(f"Bypass valve position: {bypass_valve.status}")
    print(f"Recommended opening: {bypass_valve.get_valve_opening_from_map()}%")

    # PID-controlled valve
    pressure_valve = PressureRegulatorValve(setpoint_pa=300000, 
                                           mass_flow_kg_s=0.1, 
                                           pressure_input_pa=400000)
    new_position = pressure_valve.regulate(310000, dt=0.1)
    print(f"Pressure valve new position: {new_position:.1f}%") """