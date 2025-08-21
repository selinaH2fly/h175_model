import numpy as np
from scipy.interpolate import interp1d
from cathode_model_run import ValveParameters
from scipy import interpolate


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
        super().__init__(total_air_mass_flow_kg_s, pressure_input_pa, pressure_output_pa)
        self.total_air_mass_flow_kg_s = total_air_mass_flow_kg_s
        self.valve_position_percent = valve_position_percent
        self.valve_parameters = ValveParameters()  # Access valve map data
        self.pressure_input_pa = pressure_input_pa
        self.pressure_output_pa = pressure_output_pa
      # shut-off feature flag
        self.shut_off_enabled = False

        # Pre-create interpolation functions for each pressure drop
        self._create_interpolation_functions()

    def get_pressure_drop(self):
        """
        Calculate pressure drop (Pa) given mass flow (kg/s).
        Returns minimum pressure drop for low flows, maximum for high flows.
        """
        mass_flow_g_s = self.total_air_mass_flow_kg_s * 1000

        flows = np.array(list(self.valve_parameters.flow_to_t50.keys()))
        pressure_drops = np.array(list(self.valve_parameters.flow_to_t50.values()))

        # Get min and max values
        min_flow, max_flow = min(flows), max(flows)
        min_pressure = pressure_drops[np.argmin(flows)]
        max_pressure = pressure_drops[np.argmax(flows)]

        # Handle out-of-range flows
        if mass_flow_g_s < min_flow:
            return min_pressure * 1000
        elif mass_flow_g_s > max_flow:
            return max_pressure * 1000

        # Interpolate for flows within range
        interpolate_pressure_drop = interp1d(flows, pressure_drops, kind='linear')
        pressure_drop = interpolate_pressure_drop(mass_flow_g_s)

        return pressure_drop * 1000

    def _create_interpolation_functions(self):
        """Create interpolation functions for all pressure ranges"""
        self.flow_to_opening_funcs = {}
        self.opening_to_flow_funcs = {}

        pressure_data = {
            1: self.valve_parameters.pressure_1kpa,
            2: self.valve_parameters.pressure_2kpa,
            5: self.valve_parameters.pressure_5kpa,
            10: self.valve_parameters.pressure_10kpa,
            20: self.valve_parameters.pressure_20kpa,
            30: self.valve_parameters.pressure_30kpa
        }

        pwm = self.valve_parameters.pwm

        for pressure_kpa, flow_data in pressure_data.items():
            # Convert to numpy arrays and remove NaN values
            flow_array = np.array(flow_data)
            pwm_array = np.array(pwm)

            # Find valid (non-NaN) indices
            valid_indices = ~np.isnan(flow_array)

            if np.sum(valid_indices) < 2:
                print(f"Warning: Not enough valid data points for {pressure_kpa}kpa pressure range")
                continue

            valid_flow = flow_array[valid_indices]
            valid_pwm = pwm_array[valid_indices]

            try:
                # Flow → Opening interpolation
                self.flow_to_opening_funcs[pressure_kpa] = interpolate.interp1d(
                    valid_flow, valid_pwm,
                    bounds_error=False,
                    fill_value=(valid_pwm[0], valid_pwm[-1])
                )

                # Opening → Flow interpolation
                self.opening_to_flow_funcs[pressure_kpa] = interpolate.interp1d(
                    valid_pwm, valid_flow,
                    bounds_error=False,
                    fill_value=(valid_flow[0], valid_flow[-1])
                )

            except Exception as e:
                print(f"Error creating interpolation functions for {pressure_kpa}kpa: {e}")

    def get_pressure_range(self, pressure_drop_kpa):
        """Determine which pressure range to use"""
        if pressure_drop_kpa <= 1:
            return 1
        elif pressure_drop_kpa <= 2:
            return 2
        elif pressure_drop_kpa <= 5:
            return 5
        elif pressure_drop_kpa <= 10:
            return 10
        elif pressure_drop_kpa <= 20:
            return 20
        else:
            return 30

    def flow_to_opening(self, mass_flow_kg_s):
        """Calculate opening percentage needed for given flow"""
        mass_flow_g_s = mass_flow_kg_s * 1000
        pressure_drop_kpa = (self.pressure_input_pa - self.pressure_output_pa) / 1000
        pressure_range = self.get_pressure_range(pressure_drop_kpa)

        if pressure_range in self.flow_to_opening_funcs:
            opening = float(self.flow_to_opening_funcs[pressure_range](mass_flow_g_s))
            return max(0, min(100, opening))  # Clamp to 0-100%
        else:
            # Fallback: linear approximation
            return (mass_flow_g_s / self.valve_parameters.pressure_30kpa[-1]) * 100

    def opening_to_flow(self, opening_percentage):
        """Calculate flow for given opening percentage"""
        pressure_drop_kpa = (self.pressure_input_pa - self.pressure_output_pa) / 1000
        pressure_range = self.get_pressure_range(pressure_drop_kpa)

        if pressure_range in self.opening_to_flow_funcs:
            flow_g_s = float(self.opening_to_flow_funcs[pressure_range](opening_percentage))
            return max(0, flow_g_s / 1000)  # Convert to kg/s and ensure non-negative
        else:
            # Fallback: linear approximation
            return (opening_percentage / 100) * (self.valve_parameters.pressure_30kpa[-1] / 1000)

    def set_opening(self, opening_percent):
        """Set the valve opening percentage"""
        self.valve_position_percent = max(0, min(100, opening_percent))

    def get_opening(self):
        """Get the current valve opening percentage"""
        return self.valve_position_percent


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

    def get_pressure_drop(self):
        """Approximate pressure drop based on current position."""
        # Simplified model: Linear drop from max (closed) to min (open)
        max_drop = self.pressure_input_pa  # Worst case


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
