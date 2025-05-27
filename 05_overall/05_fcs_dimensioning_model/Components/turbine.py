import CoolProp.CoolProp as CP
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from scipy.interpolate import griddata
import numpy as np

from parameters import Mass_Parameters
class Turbine:

    def __init__(self, mass_estimator: Mass_Parameters, isentropic_efficiency=0.85,
                 air_mass_flow_kg_s=1, temperature_in_K=293.15, pressure_in_Pa=1.013e5, pressure_out_Pa=1.013e5, temperature_out_K=293.15,
                 nominal_BoP_pressure_drop_Pa=0.15*1e5, nominal_air_flow_kg_s=0.130, reference_ambient_conditions=(1.01325 * 1e5, 25 + 273.15),
                 turbine_map = None, real_rpm=None,turbine_max_corrected_air_mass_flow_kg_s=0.028):

        self.isentropic_efficiency = isentropic_efficiency
        self.air_mass_flow_kg_s = air_mass_flow_kg_s
        self.pressure_in_Pa = pressure_in_Pa
        self.temperature_in_K = temperature_in_K
        self.pressure_out_Pa = pressure_out_Pa
        self.temperature_out_K = temperature_out_K
        self.nominal_pressure_drop_Pa = nominal_BoP_pressure_drop_Pa
        self.nominal_air_flow_kg_s = nominal_air_flow_kg_s
        self.turbine_map = turbine_map
        # New RPM attributes
        self.real_rpm = real_rpm          # Shared with compressor (coupled shaft)

        # Assign the reference ambient conditions
        self.reference_pressure_Pa, self.reference_temperature_K = reference_ambient_conditions \
            if turbine_map is None else (self.turbine_map['reference_pressure_Pa'], self.turbine_map['reference_temperature_K'])

        self.turbine_max_corrected_air_mass_flow_kg_s = turbine_max_corrected_air_mass_flow_kg_s
        self.mass_by_power_kg_kW = mass_estimator.masses_FCM_power_depended['Turbine'] # Retrieve mass data from the mass_estimator instance

        # Ensure the component is available in masses_FCM_depended; raise error if missing
        if 'Turbine' not in mass_estimator.masses_FCM_power_depended:
            raise ValueError("Component 'Turbine' not found in mass estimator's dependent masses.")



    def calculate_corrected_rpm(self) -> float:
        """
        Calculate corrected RPM using the turbine's current real RPM (self.rpm) and inlet temperature.

        Returns:
            Corrected RPM (float)

          Raises:
            ValueError: If self.real_rpm is not set
        """
        if self.real_rpm is None:  # Changed from self.rpm to self.real_rpm
            raise ValueError("Real RPM (self.real_rpm) must be set before calculating corrected RPM")

        corrected_rpm = self.real_rpm / (self.temperature_in_K / self.reference_temperature_K)**0.5

        return corrected_rpm

##TODO: all mass flow calculation shift to basic physics??

    def calculate_corrected_mass_flow(self)->float:
        """
        Calculate the corrected mass flow rate of the compressor based on the reference ambient conditions.

        Returns:
        - corrected_mass_flow_g_s: The corrected mass flow rate in kg/s.
        """
        corrected_mass_flow_kg_s = self.air_mass_flow_kg_s * (self.reference_pressure_Pa / self.pressure_in_Pa) \
            * (self.temperature_in_K / self.reference_temperature_K)**0.5
        return corrected_mass_flow_kg_s

    def calculate_physical_mass_flow(self, corrected_mass_flow_kg_s: float) -> float:
        """
        Convert corrected mass flow to actual (physical) mass flow based on current operating conditions.

        Parameters:
        - corrected_mass_flow_kg_s: The corrected mass flow rate (in kg/s)

        Returns:
        - actual_mass_flow_kg_s: The physical (actual) mass flow rate in kg/s
        """
        actual_mass_flow_kg_s = corrected_mass_flow_kg_s * (self.pressure_in_Pa / self.reference_pressure_Pa) \
                                * (self.reference_temperature_K / self.temperature_in_K) ** 0.5
        return actual_mass_flow_kg_s

    def _interpolate_efficiency(self) -> float:
        """
        Interpolate turbine efficiency from map using:
        - Pressure ratio
        - Corrected mass flow
        - Corrected RPM
        """
        pressure_ratio = self.pressure_out_Pa / self.pressure_in_Pa
        corrected_mass_flow_g_s = self.calculate_corrected_mass_flow() * 1000
        corrected_rpm = self.calculate_corrected_rpm()

        # Prepare interpolation points
        points = np.column_stack([
            self.turbine_map["corrected_massflow_g_s"],
            self.turbine_map["pressure_ratio"],
            self.turbine_map["corrected_rpm"]
        ])

        values = self.turbine_map["efficiency"]

        efficiency = griddata(
            points,
            values,
            (corrected_mass_flow_g_s, pressure_ratio, corrected_rpm),
            method='linear',
            fill_value=self.turbine_map['efficiency'].min()  # Fallback to min efficiency
        )

        return float(efficiency)

    def is_operating_in_map(self) -> bool:
        """
        Check if current operating conditions fall within turbine map boundaries.

        Returns:
            bool: True if within map bounds, False otherwise
        """
        if self.turbine_map is None:
            return True  # Assume valid if no map exists

        # Calculate current operating point
        corrected_mass_flow_g_s = self.calculate_corrected_mass_flow() * 1000  # kg/s to g/s
        pressure_ratio = self.pressure_in_Pa / self.pressure_out_Pa
        corrected_rpm = self.calculate_corrected_rpm()

        # Get map boundaries
        min_mass = np.min(self.turbine_map["corrected_massflow_g_s"])
        max_mass = np.max(self.turbine_map["corrected_massflow_g_s"])
        min_pr = np.min(self.turbine_map["pressure_ratio"])
        max_pr = np.max(self.turbine_map["pressure_ratio"])
        min_rpm = np.min(self.turbine_map["corrected_rpm"])
        max_rpm = np.max(self.turbine_map["corrected_rpm"])

        # Check all boundaries
        mass_ok = min_mass <= corrected_mass_flow_g_s <= max_mass
        pr_ok = min_pr <= pressure_ratio <= max_pr
        rpm_ok = min_rpm <= corrected_rpm <= max_rpm

        return mass_ok

    def plot_turbine_map(self):
        """Visualize turbine map with current operating point (mass flow on Y-axis)"""
        if self.turbine_map is None:
            raise ValueError("No turbine map available for plotting")

        plt.figure(figsize=(10, 6))

        # Plot map data - note swapped X/Y vs compressor
        scatter = plt.scatter(
            self.turbine_map['pressure_ratio'],  # X-axis
            self.turbine_map['corrected_massflow_g_s'],  # Y-axis
            c=self.turbine_map['corrected_rpm'],
            cmap='viridis',
            alpha=0.7,
            label='Turbine Map Data'
        )

        # Add current operating point (convert kg/s to g/s)
        current_pr = self.pressure_in_Pa / self.pressure_out_Pa  # Turbine PR is inverse of compressor
        current_mf = self.calculate_corrected_mass_flow() * 1000  # kg/s → g/s

        plt.scatter(
            current_pr,
            current_mf,
            c='red',
            marker='X',
            s=200,
            label=f'Operating Point ({current_mf:.1f}g/s, {current_pr:.2f}PR)'
        )

        # Formatting
        cbar = plt.colorbar(scatter)
        cbar.set_label('Corrected RPM (x1000)')
        plt.xlabel('Pressure Ratio (P_in/P_out)')
        plt.ylabel('Corrected Mass Flow [g/s]')  # Mass flow on Y-axis
        plt.title('Turbine Map Visualization')
        plt.grid(True)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()

    def plot_map_with_efficiency(self):
        """2D density plot of efficiency"""
        from scipy import stats

        x = self.turbine_map['pressure_ratio']
        y = self.turbine_map['corrected_massflow_g_s']
        z = self.turbine_map['efficiency']

        # Grid the data
        xi = np.linspace(x.min(), x.max(), 100)
        yi = np.linspace(y.min(), y.max(), 100)
        zi = stats.binned_statistic_2d(x, y, z, bins=50)[0]

        plt.figure(figsize=(10, 6))
        plt.contourf(xi, yi, zi.T, 15, cmap=plt.cm.viridis)
        plt.colorbar(label='Efficiency')

        # Current OP
        plt.plot(self.pressure_in_Pa / self.pressure_out_Pa,
                 self.calculate_corrected_mass_flow() * 1000,
                 'ro', markersize=10)

        plt.xlabel('Pressure Ratio')
        plt.ylabel('Corrected Mass Flow (g/s)')
        plt.title('Turbine Efficiency Map')
        plt.grid(True)

    def calculate_power(self) -> float:
        """
        Calculate the mechanical power generated by the turbine.

        Returns:
        - turbine_power_W: The mechanical power generated by the turbine in Watts.
        """

        # Calculate the specific enthalpy before and after the turbine
        specific_enthalpy_in_J_kg = CP.PropsSI('H', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air')
        specific_enthalpy_out_J_kg = CP.PropsSI('H', 'T', self.temperature_out_K, 'P', self.pressure_out_Pa, 'Air')

        # Compute the isentropic power
        turbine_isentopic_power_W = self.air_mass_flow_kg_s * (specific_enthalpy_in_J_kg - specific_enthalpy_out_J_kg)

        # Get efficiency (from map or fixed)
        if self.turbine_map is not None:
            efficiency = self._interpolate_efficiency()  # Single value returned
        else:
            efficiency = self.isentropic_efficiency

        # Multiply by the flow rate to get the total power output
        turbine_shaft_power_W = turbine_isentopic_power_W * efficiency

        return turbine_shaft_power_W

    def calculate_BoP_pressure_drop(self)->float:
        """
        Calculate the pressure drop across the BoP components upstream the turbine for a given air mass flow rate.
        The "model" is a simple quadratic relationship between pressure drop and air mass flow rate.

        :param air_flow_kg_s: Air mass flow rate in [kg/s]
        :return: Pressure drop across the BoP components (cathode out -> turbine in) in [Pa]
        """

        pressure_drop_coefficient = self.nominal_pressure_drop_Pa / (self.nominal_air_flow_kg_s**2)
        pressure_drop_Pa = pressure_drop_coefficient * self.air_mass_flow_kg_s**2

        return pressure_drop_Pa

    def calculate_mass(self)->dict:
        """
        Calculate predicted mass of the tubine utilizing the mass_by_power_kg_kW dict of the class.

        Returns:
        - result: A dictionary containing:
            - "mean": Turbine mass in kg based on the mean value of mass_by_power_kg_kW.
            - "sd": Turbine mass in kg based on the standard deviation of mass_by_power_kg_kW.


        """
        turbine_el_power_W = self.calculate_power()
        turbine_mass_mean_kg = self.mass_by_power_kg_kW["mean"] * turbine_el_power_W / 1000
        turbine_mass_sd_kg = self.mass_by_power_kg_kW["sd"] * turbine_el_power_W / 1000
        return {
        "mean": turbine_mass_mean_kg,
        "sd": turbine_mass_sd_kg
        }

    def calculate_T_out(self) -> float:
        """
        Calculate the outlet Temperature of the isentropic relaxation by the turbine

        Returns:
        - temperature_out_K: T in K at the turbine outlet
        """

        # Compute the specific heat ratio of air
        specific_heat_ratio = CP.PropsSI('C', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air') / \
                              CP.PropsSI('O', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air')

        # Get efficiency (from map or fixed)
        if self.turbine_map is not None:
            efficiency = self._interpolate_efficiency()  # Single value returned
        else:
            efficiency = self.isentropic_efficiency


        temperature_out_K = self.temperature_in_K * (((self.pressure_out_Pa / self.pressure_in_Pa) ** (
                    (specific_heat_ratio - 1) / specific_heat_ratio) - 1) * (efficiency ) + 1)
        # self.temperature_out_K = temperature_out_K

        return temperature_out_K
#
