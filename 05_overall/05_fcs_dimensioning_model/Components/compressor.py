import CoolProp.CoolProp as CP
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull
import numpy as np
import matplotlib.pyplot as plt
from parameters import Mass_Parameters

class Compressor:

    def __init__(self, mass_estimator: Mass_Parameters, isentropic_efficiency=0.75, electric_efficiency=0.95,
                 air_mass_flow_kg_s=1, temperature_in_K=293.15, pressure_in_Pa=1.013e5, pressure_out_Pa=1.013e5,
                 reference_ambient_conditions=(1.01325 * 1e5, 25 + 273.15),
                 compressor_map=None):

        self.isentropic_efficiency = isentropic_efficiency
        self.electric_efficiency = electric_efficiency
        self.air_mass_flow_kg_s = air_mass_flow_kg_s
        self.temperature_in_K = temperature_in_K
        self.temperature_out_K = None
        self.pressure_in_Pa = pressure_in_Pa
        self.pressure_out_Pa = pressure_out_Pa
        self.compressor_map_name = "None"
        
        if compressor_map == None:
            self.compressor_map = "None"
        else:
            self.compressor_map = compressor_map

        self.shaft_power_W = None
        self.torque_Nm = None
        self.RPM = 0 
        self.totalassemblies_electrical_power_W = None
        self.factor_parallel_compressor = None
        self.mass_kg = None

        # Assign the reference ambient conditions
        self.reference_pressure_Pa, self.reference_temperature_K = reference_ambient_conditions \
            if compressor_map is None else (self.compressor_map['reference_pressure_Pa'], self.compressor_map['reference_temperature_K'])

        # Ensure the component is available in masses_FCM_depended; raise error if missing
        #if 'Compressor' not in mass_estimator.masses_FCM_power_depended:
        #    raise ValueError("Component 'Compressor' not found in mass estimator's dependent masses.")

        # Retrieve mass data from the mass_estimator instance
        #self.mass_by_power_kg_kW = mass_estimator.masses_FCM_power_depended['Compressor']
    
    def calculate_T_out(self) -> float:
        """
        Calculate the outlet Temperature of the isentropic compression by the compressor

        Returns:
        - temperature_out_K: T in K at the compressor outlet

        """
        # Compute the specific heat ratio of air
        specific_heat_ratio = CP.PropsSI('C', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air') / \
            CP.PropsSI('O', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air')
            
        # Determine the operating point if a real-world compressor map is provided
        if self.compressor_map is not None:
            efficiency, _ = self._interpolate_efficiency()
        else:
            efficiency = self.isentropic_efficiency
        
        # Calculate outlet temperature
        temperature_out_K = self.temperature_in_K * (((self.pressure_out_Pa/self.pressure_in_Pa)**((specific_heat_ratio-1)/specific_heat_ratio)-1)/(efficiency) + 1)
        
        # Limit temperature to reasonable values (in [T_in, 1000] K)
        temperature_out_K = min(max(temperature_out_K, self.temperature_in_K), 1e3)

        return temperature_out_K
    
    def calculate_power(self) -> float:
        """
        Calculate the electrical power consumed by the compressor using a real-world compressor map.

        Returns:
        - compressor_el_power_W: The electrical power required for the compressor in Watts.
        """

        # Compute the specific heat ratio of air
        #specific_heat_ratio = CP.PropsSI('C', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air') / \
         #   CP.PropsSI('O', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air')

        # Compute the isentropic outlet temperature
            #isentropic_outlet_temperature_K = self.temperature_in_K * (self.pressure_out_Pa/self.pressure_in_Pa)**((specific_heat_ratio-1)/specific_heat_ratio)
        
        # Compute the specific enthalpies before and after the compressor
        specific_enthalpy_in_J_kg = CP.PropsSI('H', 'T', self.temperature_in_K, 'P', self.pressure_in_Pa, 'Air')
        specific_enthalpy_out_J_kg = CP.PropsSI('H', 'T', self.temperature_out_K, 'P', self.pressure_out_Pa, 'Air')

        # Compute the mechanical power
        compressor_shaft_power_W = self.air_mass_flow_kg_s * (specific_enthalpy_out_J_kg - specific_enthalpy_in_J_kg)
        self.compressor_shaft_power_W = compressor_shaft_power_W
        # # Determine the operating point if a real-world compressor map is provided
        # if self.compressor_map is not None:
        #     efficiency, _ = self._interpolate_efficiency()
        #     compressor_shaft_power_W = compressor_isentropic_power_W #/ efficiency
        # else:
        #     compressor_shaft_power_W = compressor_isentropic_power_W #/ self.isentropic_efficiency

        # Compute the electric power
       # compressor_electric_power_W = compressor_shaft_power_W / self.electric_efficiency

        return compressor_shaft_power_W
    
    def calculate_torque(self,compressor_assambly_shaft_power_W) -> float:
        
        # some colmpressor maps have no rpm data, we added a 0 column as rpms: check for 0 to avoid div by 0 error.
        if self.RPM and self.RPM != 0: 
            compressor_torque_Nm = compressor_assambly_shaft_power_W / (self.RPM*(2*np.pi/60))
        else:
            compressor_torque_Nm = 0
        self.torque_Nm = compressor_torque_Nm
        
        return compressor_torque_Nm
    
    def get_compressor_rpm(self) -> float:
        """
        Retrieves the interpolated compressor RPM.
    
        Returns:
        - Interpolated RPM value (float) if available.
        - None if the compressor map is missing or lacks 'rpm' data.
        """
        if self.compressor_map is None:
            # Compressor map is not set. Returning None.
            return 0
    
        if 'rpm' not in self.compressor_map:
            # Warning: 'rpm' key is missing in compressor_map. Returning None.
            return 0
    
        return self._interpolate_rpm()
    

    def _interpolate_efficiency(self) -> float:
        """
        Interpolates the efficiency from the compressor map based on the current operating point.

        Returns:
        - Efficiency at the given operating point.
        """

        # Get pressure ratio and corrected massflow (g/s)
        pressure_ratio = self.pressure_out_Pa / self.pressure_in_Pa
        corrected_mass_flow_g_s = self.calculate_corrected_mass_flow() * 1000

        # Assign the compressor map arrays and flatten to 1D
        map_pressure_ratio = self.compressor_map['pressure_ratio'].flatten()
        map_mass_flow_g_s= self.compressor_map['corrected_massflow_g_s'].flatten()
        map_efficiency = self.compressor_map['efficiency'].flatten()

        # Interpolate the efficiency at the target pressure ratio and corrected mass flow
        efficiency = griddata(np.array([map_mass_flow_g_s, map_pressure_ratio]).T, map_efficiency,
                                (corrected_mass_flow_g_s, pressure_ratio), method='linear', rescale=True, fill_value=1e-3)

        
        return efficiency.item(), [pressure_ratio, corrected_mass_flow_g_s]
    
    def _interpolate_rpm(self) -> float:
        """
        Interpolates the compressor rpm from the compressor map based on the current operating point.
    
        Returns:
        - RPM in thousand at the given operating point, or None if 'rpm' data is unavailable.
        """
        
        if self.compressor_map is not None:            
            pressure_ratio = self.pressure_out_Pa / self.pressure_in_Pa
            corrected_mass_flow_g_s = self.calculate_corrected_mass_flow() * 1000
        
            # Assign the compressor map arrays and flatten to 1D
            map_pressure_ratio = self.compressor_map['pressure_ratio'].flatten()
            map_mass_flow_g_s = self.compressor_map['corrected_massflow_g_s'].flatten()
            map_rpm = self.compressor_map['rpm'].flatten()
            
            # Interpolate RPM at the target pressure ratio and mass flow
            rpm = griddata(
                np.array([map_mass_flow_g_s, map_pressure_ratio]).T,
                map_rpm,
                (corrected_mass_flow_g_s, pressure_ratio),
                method='linear',
                rescale=True,
                fill_value=1e-3
            )
        
            return self.RPM#.item()
        else:
            return self.RPM

    
    def plot_compressor_map(self):
        """
        Plots the compressor map with efficiency contours and highlights the specified operating point
        using the original unevenly spaced grid.
        """
        # Create the plot
        plt.figure(figsize=(10, 8))
        
        if self.compressor_map is not None:
            # Interpolate the efficiency at the target pressure ratio and mass flow
            efficiency_interp, [operating_point_pressure_ratio, operating_point_corrected_massflow_g_s] = self._interpolate_efficiency()
    
            # Map to convex hull
            massflow_convex_hull, pressure_ratio_convex_hull, efficiency_convex_hull, convex_hull, flattened_map = self._map_to_convex_hull()
    
            
    
             # Plot the convex hull edges
            for simplex in convex_hull.simplices:
                plt.plot(flattened_map[simplex, 0], flattened_map[simplex, 1], 'gray', linestyle='--', linewidth=2)
    
            # Contour plot for efficiency over pressure ratio and corrected mass flow
            contours = plt.contourf(massflow_convex_hull, pressure_ratio_convex_hull, efficiency_convex_hull, levels=30, cmap="viridis")
            plt.colorbar(contours, label="Efficiency")
    
            # Contour lines for efficiency
            contour_lines = plt.contour(massflow_convex_hull, pressure_ratio_convex_hull, efficiency_convex_hull, levels=30, colors='black', linestyles='--')
            plt.clabel(contour_lines, inline=True, fontsize=10, fmt="%.2f")
            text_label = f'Optimized Operating Point\nPR={operating_point_pressure_ratio:.2f}, Corrected Massflow={operating_point_corrected_massflow_g_s:.1f} g/s, Efficiency: {efficiency_interp:.2f}'
        else:
            # Get pressure ratio and corrected massflow (g/s)
            operating_point_pressure_ratio = self.pressure_out_Pa / self.pressure_in_Pa
            operating_point_corrected_massflow_g_s = self.calculate_corrected_mass_flow() * 1000
            text_label = f'Optimized Operating Point\nPR={operating_point_pressure_ratio:.2f}, Corrected Massflow={operating_point_corrected_massflow_g_s:.1f} g/s, Efficiency: None'

        # Highlight the operating point
        
        plt.plot(operating_point_corrected_massflow_g_s, operating_point_pressure_ratio, 'ro', markersize=10,
                label=text_label)
        
        plt.grid(True)

        # Labels and title
        plt.title("Compressor Map: Pressure Ratio vs Corrected Mass Flow")

        plt.xlabel("Corrected Mass Flow (g/s)")
        plt.ylabel("Pressure Ratio")
        legend_text = f"""{text_label}\nT_in: {self.temperature_in_K:.0f} K, T_out: {self.temperature_out_K:.0f} K\np_in: {self.pressure_in_Pa/1e5:.2f} bara, p_out: {self.pressure_out_Pa/1e5:.2f} bara"""
        # Add legend with custom formatted text
        plt.legend([legend_text], loc='upper left', framealpha=1.0)
        plt.savefig('compressor_map_operating_point.png', bbox_inches='tight')

    def _map_to_convex_hull(self):

        # Extract the original grid points and efficiency values
        corrected_massflows = self.compressor_map["corrected_massflow_g_s"]
        pressure_ratios = self.compressor_map["pressure_ratio"]
        efficiencies = self.compressor_map["efficiency"]

        # Flatten the input arrays
        flattened_massflow = corrected_massflows.flatten()
        flattened_pressure_ratio = pressure_ratios.flatten()
        flattened_efficiency = efficiencies.flatten()

        # Combine massflow and pressure_ratio into points
        points = np.array([flattened_massflow, flattened_pressure_ratio]).T

        # Compute the convex hull
        hull = ConvexHull(points)

        # Get the points that define the convex hull
        hull_points = points[hull.vertices]

        # Generate a grid that spans the convex hull
        grid_massflow, grid_pressure_ratio = np.meshgrid(
            np.linspace(hull_points[:, 0].min(), hull_points[:, 0].max(), 100),
            np.linspace(hull_points[:, 1].min(), hull_points[:, 1].max(), 100)
        )

        # Interpolate efficiency values over the grid
        grid_efficiency = griddata(points, flattened_efficiency, (grid_massflow, grid_pressure_ratio), method='linear', rescale=True)

        return grid_massflow, grid_pressure_ratio, grid_efficiency, hull, points

    
    def calculate_corrected_mass_flow(self)->float:
        """
        Calculate the corrected mass flow rate of the compressor based on the reference ambient conditions.

        Returns:
        - corrected_mass_flow_g_s: The corrected mass flow rate in kg/s.
        """

        corrected_mass_flow_kg_s = self.air_mass_flow_kg_s * (self.reference_pressure_Pa / self.pressure_in_Pa) \
            * (self.temperature_in_K / self.reference_temperature_K)**0.5
        
        return corrected_mass_flow_kg_s

    # def calculate_mass(self)->dict:
    #     """
    #     Calculate predicted mass of the compressor utilizing the mass_by_power_kg_kW dict of the class

    #     Returns:
    #     - result: A dictionary containing:
    #         - "mean": Compressor mass in kg based on the mean value of mass_by_power_kg_kW.
    #         - "sd": Compressor mass in kg based on the standard deviation of mass_by_power_kg_kW.

    #     """
    #     compressor_el_power_W = self.calculate_power()
    #     compressor_mass_mean_kg = self.mass_by_power_kg_kW["mean"] * compressor_el_power_W / 1000
    #     compressor_mass_sd_kg = self.mass_by_power_kg_kW["sd"] * compressor_el_power_W / 1000
        
    #     return {
    #     "mean": compressor_mass_mean_kg,
    #     "sd": compressor_mass_sd_kg
    #     }

# %% Example Usage:

#mass_estimator = Mass_Parameters()
#C1 = Compressor(mass_estimator, isentropic_efficiency=0.75, electric_efficiency=0.95, air_mass_flow_kg_s=1.2,
#                temperature_in_K=293.15, pressure_in_Pa=1.013e5, pressure_out_Pa=2.013e5)

#power_el,_ = C1.calculate_power()
#mass = C1.calculate_mass()