#%% Imports
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re
#%% define functions:
def filter_data(df,FL,recup):
    filtered_df = df[(df['converged (t/f)'] == True)& 
                     (df["recuperator_(t/f)"] == recup) & 
                     (df["Flight Level (100x ft)"] == FL)]
    # Remove columns with boolean data type
    filtered_df = filtered_df.loc[:, ~filtered_df.dtypes.eq(bool)]
    # filter for power consttrain above 10 kW:
    filtered_df = filtered_df[filtered_df["Power Constraint (kW)"] >= 20]
    # add columns to df which can be generated:
    filtered_df["pressure_cathode_out_bara"] = filtered_df["pressure_cathode_in_bara (Value)"] - filtered_df["cathode_pressure_drop_bar"]
    filtered_df["pressure_anode_out_bara"] = filtered_df["pressure_anode_in_bara (Value)"] - filtered_df["anode_pressure_drop_bar"]    
    filtered_df["pressure_Ain_Cout"] = filtered_df["pressure_anode_in_bara (Value)"] - filtered_df["pressure_cathode_out_bara"]
    filtered_df["pressure_Aout_Cin"] = filtered_df["pressure_anode_out_bara"] - filtered_df["pressure_cathode_in_bara (Value)"]
    filtered_df = filtered_df.rename(columns={'Hydrogen Supply Rate (g/s)': 'Hydrogen Supply Rate g/s'})
    filtered_df = filtered_df.rename(columns={'System Power (kW)': 'System Power kW'})
    filtered_df = filtered_df.rename(columns={'Cell Voltage (V)': 'Cell Voltage V'})
    filtered_df = filtered_df.rename(columns={'Radiator Heat Flux (kW)': 'Radiator Heat Flux kW'})
    filtered_df = filtered_df.rename(columns={'Stack Heat Flux (kW)': 'Stack Heat Flux kW'})
    
     
    return filtered_df.sort_values(by="Power Constraint (kW)")

def annotate_data(ax, x, y, system_power, color, edge_color, flip=1):
    """
    Annotates scatter points with 'System Power (kW)' values.

    Parameters:
        ax (matplotlib.axes.Axes): The plot axis to annotate.
        x (pandas.Series): X-values (current in A).
        y (pandas.Series): Y-values (pressure drop in bar).
        system_power (pandas.Series): System power values (for annotation).
        color (str): Text and arrow color.
        edge_color (str): Box edge color.
        flip (int): 1 for annotation above points, -1 for below.
    """
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.0f}"  # Format to 1 decimal place
        y_offset = flip * 0.1 * (y.max() - y.min())  # Dynamic vertical offset

        ax.annotate(power_val, 
                    (x.iloc[i], y.iloc[i] + y_offset),
                    textcoords="offset points", xytext=(0, flip * 10), ha='center', 
                    fontsize=10, color=color,
                    bbox=dict(facecolor='white', edgecolor=edge_color, boxstyle='round,pad=0.3'),
                    arrowprops=dict(arrowstyle='-', color=color, linewidth=0.8))

def condense_data_median_IQR(df, use=True):
    if not use:
        return df, pd.DataFrame()

    grouped = df.groupby("Power Constraint (kW)")
    mean_df_list = []
    iqr25 = []
    iqr75 = []
    
    for group_val, group in grouped:
        # Calculate the median for the group
        mean_row = group.median(numeric_only=True)
        mean_row["Power Constraint (kW)"] = group_val  # Re-attach group label
        mean_df_list.append(mean_row)

        # Calculate Q1 (25th percentile) and Q3 (75th percentile) for the group
        if len(group) > 1:
            q75 = group.quantile(0.75, numeric_only=True)
            q25 = group.quantile(0.25, numeric_only=True)
        else:
            q75 = pd.Series(0.0, index=group.select_dtypes(include='number').columns)
            q25 = pd.Series(0.0, index=group.select_dtypes(include='number').columns)

        # Add the group label to Q1 and Q3
        q25["Power Constraint (kW)"] = group_val
        q75["Power Constraint (kW)"] = group_val

        # Append Q1 and Q3 to their respective lists
        iqr25.append(q25)
        iqr75.append(q75)
    
    # Create DataFrames from the lists
    condensed_mean_df = pd.DataFrame(mean_df_list).set_index("Power Constraint (kW)")
    condensed_iqr25 = pd.DataFrame(iqr25).set_index("Power Constraint (kW)")
    condensed_iqr75 = pd.DataFrame(iqr75).set_index("Power Constraint (kW)")
    
    return condensed_mean_df, condensed_iqr25, condensed_iqr75

def add_errorbars(ax, df_median, df_iqr25, df_iqr75, x_col, y_col, orientation="vertical", **kwargs):
    """
    Adds error bars to a plot using median, Q1 (25th percentile), and Q3 (75th percentile).

    Parameters:
        ax (matplotlib.axes.Axes): The plot axis to annotate.
        df_median (pandas.DataFrame): DataFrame containing median values.
        df_iqr25 (pandas.DataFrame): DataFrame containing Q1 (25th percentile) values.
        df_iqr75 (pandas.DataFrame): DataFrame containing Q3 (75th percentile) values.
        x_col (str): Column name for x-axis values.
        y_col (str): Column name for y-axis values.
        orientation (str): "vertical", "horizontal", or "both" for error bars.
        **kwargs: Additional keyword arguments for `ax.errorbar`.
    """
    x = df_median[x_col]
    y = df_median[y_col]

    # Calculate lower and upper errors for y-axis
    y_lower_error = abs(y - df_iqr25[y_col])  # Distance from median to Q1
    y_upper_error = abs(df_iqr75[y_col] - y)  # Distance from median to Q3

    # Calculate lower and upper errors for x-axis
    x_lower_error = abs(x - df_iqr25[x_col])  # Distance from median to Q1
    x_upper_error = abs(df_iqr75[x_col] - x)  # Distance from median to Q3

    if orientation == "vertical":
        ax.errorbar(x, y, yerr=[y_lower_error, y_upper_error], fmt='none', ecolor='k', alpha=1, capsize=4, zorder=2, **kwargs)
    elif orientation == "horizontal":
        ax.errorbar(x, y, xerr=[x_lower_error, x_upper_error], fmt='none', ecolor='k', alpha=1, capsize=4, zorder=2, **kwargs)
    elif orientation == "both":
        ax.errorbar(
            x, y,
            xerr=[x_lower_error, x_upper_error],
            yerr=[y_lower_error, y_upper_error],
            fmt='none', ecolor='k', alpha=1, capsize=4, zorder=2, **kwargs
        )

def cluster_analysis(dg, Col_list, cluster_specs, title_name =""):
    import pandas as pd
    import numpy as np
    from sklearn.cluster import KMeans
    import matplotlib.pyplot as plt
    from statsmodels import robust  # For MAD calculation

    df = dg.copy()
    
    # === Configurable variables ===
    X_col = Col_list[0]
    Y_col = Col_list[1]
    Z_col = Col_list[2]

    # List of (Z_value, n_clusters)
    cluster_specs = [#FL0
        #(20, 1),
        #(40, 1),
        #(60, 1),
        #(80, 2),
        #(100, 2),
        #(110, 2),
        #(120, 1),
        (130, 1),
        (135, 1),
        (140, 1),
        (145, 1),
        (150, 1),
        (155, 1),
        (160, 1),
        (165, 1),
        (170, 1),
        (175, 1)
    ]

    # === Results container ===
    all_results = []
    global_cluster_id = 0  # for unique cluster numbering

    # === Plot setup ===
    fig, ax = plt.subplots(figsize=(10, 8))

    # === Loop through Z values ===
    for z_val, n_clusters in cluster_specs:
        df_subset = df[df[Z_col] == z_val][[X_col, Y_col]].copy()

        if df_subset.empty:
            print(f"No data for Z = {z_val}, skipping...")
            continue

        # Apply clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        df_subset['cluster'] = kmeans.fit_predict(df_subset[[X_col, Y_col]])

        # Process each cluster
        for local_cluster_id in sorted(df_subset['cluster'].unique()):
            cluster_data = df_subset[df_subset['cluster'] == local_cluster_id]
            median = cluster_data.median(numeric_only=True)
            madX = robust.mad(cluster_data[X_col], axis=0)  # Calculate MAD
            madY = robust.mad(cluster_data[Y_col], axis=0)  # Calculate MAD
            
            # Record results with global cluster id
            all_results.append({
                'Net Power': z_val,
                'cluster': global_cluster_id,
                'median_X': median[X_col],
                'median_Y': median[Y_col],
                'MAD_X': madX,
                'MAD_Y': madY,
                'n_points': len(cluster_data)
            })

            # Plot the cluster
            ax.scatter(
                cluster_data[X_col], cluster_data[Y_col],
                label=f'{global_cluster_id}: {z_val} kW',
                s=40, alpha=0.7
            )

            # Annotate the median point
            ax.scatter(median[X_col], median[Y_col], color='k', marker='x', s=100)
            ax.annotate(f'Median {z_val} kW',
                        (median[X_col], median[Y_col]),
                        textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8, color='k')

            global_cluster_id += 1

    # === Finalize plot ===
    flight_level = df["Flight Level (100x ft)"].iloc[0]
    ax.set_title(f"Cluster-Analysis {title_name}-TOS Data at FL {flight_level}")
    ax.set_xlabel(X_col)
    ax.set_ylabel(Y_col)
    #ax.set_ylim([2.0, 3.0])
    #ax.set_xlim([1.6, 2.0])

    ax.grid(True)
    ax.legend(loc='right', fontsize='small', bbox_to_anchor=(1.15, 0.5))
    fig.tight_layout()
    plt.show()

    # === Convert results to DataFrame and display ===
    results_df = pd.DataFrame(all_results)
    print(results_df)
    
# %% ETL

#HT mea daten after constraint fix 15.05:
csv_file_path_HT = r"S:\01_Python\01_TOS\16_HTconsolidated_130-175kW_455-455_0-120ft__4_adjusted_dT_constraint\HT\optimized_parameters_HT.csv"

# Process the data:
df = pd.read_csv(csv_file_path_HT)    
filtered_di = filter_data(df,0, True)
filtered_dh = filter_data(df,120, True)
di_mean, di_std25, di_std75 = condense_data_median_IQR(filtered_di)
dh_mean, dh_std25, dh_std75 = condense_data_median_IQR(filtered_dh)
datasetHT = [[di_mean, di_std25, di_std75],
           [dh_mean, dh_std25, dh_std75],
           ]

#LT mea daten after constraint fix 15.05:
csv_file_path_LT = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\LTconsolidated_130-175kW_455-455_0-120ft__3\optimized_parameters_130-175kW_455-455_0-120ft.csv"
# Process the data:
dm = pd.read_csv(csv_file_path_LT)    
filtered_dn = filter_data(dm,0, True)
filtered_do = filter_data(dm,120, True)
dn_mean, dn_std25, dn_std75 = condense_data_median_IQR(filtered_dn)
do_mean, do_std25, do_std75 = condense_data_median_IQR(filtered_do)
datasetLT = [[dn_mean, dn_std25, dn_std75],
           [do_mean, do_std25, do_std75],
           ]

# %% check overall data:
cluster_specs = [#FL0
    #(20, 1),
    #(40, 1),
    #(60, 1),
    #(80, 2),
    #(100, 2),
    #(110, 2),
    #(120, 1),
    (130, 1),
    (135, 1),
    (140, 1),
    (145, 1),
    (150, 1),
    (155, 1),
    (160, 1),
    (165, 1),
    (170, 1),
    (175, 1)
]
Col_list = ["pressure_cathode_in_bara (Value)","stoich_cathode (Value)", "System Power kW"]
#HT
cluster_analysis(filtered_di, Col_list, cluster_specs, title_name="HT-MEA")
cluster_analysis(filtered_dh, Col_list, cluster_specs, title_name="HT-MEA")

#LT
cluster_analysis(filtered_dn, Col_list, cluster_specs, title_name="LT-MEA")
cluster_analysis(filtered_do, Col_list, cluster_specs, title_name="LT-MEA")

# %% Plot the data:
use_error_bars = False
xmax = 730
xmin = 380
cmap_vmin = 130
cmap_vmax = 175

output_folder = r"S:\01_Python\01_TOS\16_HTconsolidated_130-175kW_455-455_0-120ft__4_adjusted_dT_constraint\Plots"
graphs = [# [x column name,      y column name,       [min y lim, max y lim]]
            # ["current_A (Value)", "Cell Voltage V", [xmin,xmax], [0.4,0.8]],
            
            # ["current_A (Value)", "pressure_anode_in_bara (Value)", [xmin,xmax], [1.0,3.2]],
            # ["current_A (Value)", "pressure_anode_out_bara", [xmin,xmax], [1.0,3.2]],
            # ["current_A (Value)", "pressure_cathode_in_bara (Value)", [xmin,xmax], [1.0,3.2]],
            # ["current_A (Value)", "pressure_cathode_out_bara", [xmin,xmax], [1.0,3.2]],
            
            # ["current_A (Value)", "temp_coolant_inlet_degC (Value)", [xmin,xmax], [50,100]],
            # ["current_A (Value)", "temp_coolant_outlet_degC (Value)", [xmin,xmax], [50,100]],
            
            # ["current_A (Value)", "stoich_anode (Value)", [xmin,xmax], [1.4,1.6]],
            # ["current_A (Value)", "stoich_cathode (Value)", [xmin,xmax], [1.5,2.0]],
            
            # ["current_A (Value)", "anode_pressure_drop_bar", [xmin,xmax], [0,0.3]],
            # ["current_A (Value)", "cathode_pressure_drop_bar", [xmin,xmax], [0.0,0.3]],
            
            # ["System Power kW", "compressor_shaft_power_kW",[125,180], [10,25]],
            # ["System Power kW", "turbine_shaft_power_kW",[125,180], [0,10]],

            # ["System Power kW", "Stack Heat Flux kW", [125,180], [100,230]],
            # ["current_A (Value)", "Stack Heat Flux kW", [xmin,xmax], [100,230]],

            # ["System Power kW", 'Radiator Heat Flux kW', [125,180], [100,220]],
            # ["current_A (Value)", 'Radiator Heat Flux kW', [xmin,xmax], [100,220]],
            
            # ["System Power kW", "system_efficiency",[125,180], [0.4,0.6]],
            # ["System Power kW", "Hydrogen Supply Rate g/s", [125,180], [1.4,4.0]],
            
                  
]

for idx, graph in enumerate(graphs, 1):

    x_name = graph[0]
    y_name = graph[1]
    xlim = graph[2]
    ylim = graph[3]

    x_name_formated = f"{' '.join(x_name.replace('(', '').replace(')', '').replace(' (Value)', '').replace('_', ' ').split()[:-1])} ({x_name.replace(' (Value)', '').replace('_', ' ').split()[-1]})"
    y_name_formated = f"{' '.join(y_name.replace('(', '').replace(')', '').replace(' (Value)', '').replace('_', ' ').split()[:-1])} ({y_name.replace(' (Value)', '').replace('_', ' ').split()[-1]})"

    for (data_LT, IQR25_LT, IQR75_LT), (data_HT, IQR25_HT, IQR75_HT) in zip(datasetLT, datasetHT):

        title_name = f"{y_name_formated} vs {x_name_formated}"
        
        x_LT = data_LT[x_name]
        y_LT = data_LT[y_name]
        x_HT = data_HT[x_name]
        y_HT = data_HT[y_name]

        # Create the figure and axes
        fig, ax1 = plt.subplots(figsize=(12, 8))

        # Plot
        ax1.plot(x_LT, y_LT, label=f'LT-MEA: {y_name_formated}', color='tab:blue', linewidth=2, zorder=0)
        sc1 = ax1.scatter(x_LT, y_LT, 
                    linewidth=1, zorder=1,
                    c=data_LT['System Power kW'],
                    cmap='jet', s=120, edgecolor='black',
                    vmin=cmap_vmin, vmax=cmap_vmax)
        
        annotate_data(ax1, x_LT, y_LT, 
                    data_LT['System Power kW'], "tab:blue", "tab:blue", -1)
        
        
        ax1.plot(x_HT, y_HT, label=f'HT-MEA: {y_name_formated}', color='tab:red', linewidth=2, zorder=0, linestyle = "--")
        ax1.scatter(x_HT, y_HT, 
                    linewidth=1, zorder=1,
                    c=data_HT['System Power kW'],
                    cmap='jet', s=120, edgecolor='black',
                    vmin=cmap_vmin, vmax=cmap_vmax)
        
        annotate_data(ax1, x_HT, y_HT, 
                    data_HT['System Power kW'],"tab:red", "tab:red", 1)
        
        if use_error_bars:
            add_errorbars(ax1, data_LT, IQR25_LT, IQR75_LT, x_name, y_name, orientation="vertical")
            add_errorbars(ax1, data_HT, IQR25_HT, IQR75_HT, x_name, y_name, orientation="vertical")
            
        # Add colorbar
        cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
        cbar.ax.tick_params(labelsize=12)
        #sc1.set_clim(20, 140)
        
        plt.locator_params(axis='x', nbins=16)
        plt.locator_params(axis='y', nbins=24)
        flight_level = data_LT["Flight Level (100x ft)"].iloc[0]
        #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
        plt.title(f"{title_name}, at FL {int(flight_level)}")
        #ax1.set_xlim([0,650])
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.set_xlabel(f"{' '.join(x_name.replace(' (Value)', '').replace('_', ' ').split()[:-1])} ({x_name.replace(' (Value)', '').replace('_', ' ').split()[-1]})")
        ax1.set_ylabel(f"{' '.join(y_name.replace(' (Value)', '').replace('_', ' ').split()[:-1])} ({y_name.replace(' (Value)', '').replace('_', ' ').split()[-1]})")
        
        # Add legend, locate it outside the plot centered in the south middle
        ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=12)
        #ax1.legend(loc='upper left', fontsize=12)
        ax1.set_ylim(ylim[0],ylim[1])
        ax1.set_xlim(xlim[0],xlim[1])

        plt.show()
        # Save the figure
        fig_number = f"{idx:02d}"
        filename = f"{fig_number}_{int(flight_level)}_{y_name_formated.replace('/', '_')}.png"
        save_path = os.path.join(output_folder, filename)
        #fig.savefig(save_path, bbox_inches='tight', dpi=300)

        
        plt.close(fig)


# %% Plot the compressor MAP 

import os
from scipy.spatial import ConvexHull
from scipy.interpolate import griddata

# Define the Compressor_Parameters class
class Compressor_Parameters:
    def __init__(self):
        path = os.getcwd()
        compressor_map_Iris = pd.read_csv(r'../Components/20211113_Verdichterkennfeld_Iris.csv')

        self.compressor_map = {
            "corrected_massflow_g_s": np.array(compressor_map_Iris["corrected_massflow_g_s"]),
            "pressure_ratio": np.array(compressor_map_Iris["pressure_ratio"]),
            "efficiency": np.array(compressor_map_Iris["efficiency"]),
        }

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

    def plot_compressor_map_with_operating_points(self, operating_points1, operating_points2, title, use_error_bars=True):
        
        details = [["tab:red", "HT-MEA", operating_points1,1],["tab:blue", "LT-MEA", operating_points2,-1]]
        
        # Compute the convex hull and efficiency grid
        grid_massflow, grid_pressure_ratio, grid_efficiency, hull, points = self._map_to_convex_hull()

        # Create the compressor map plot
        fig, ax1 = plt.subplots(figsize=(12, 10))

        # Plot the convex hull edges
        for simplex in hull.simplices:
            ax1.plot(points[simplex, 0], points[simplex, 1], 'gray', linestyle='--', linewidth=2)

        # Contour plot for efficiency over pressure ratio and corrected mass flow
        contours = ax1.contourf(grid_massflow, grid_pressure_ratio, grid_efficiency, levels=30, cmap="viridis")
        plt.colorbar(contours, label="Efficiency")
        
        # Add efficiency contour lines and labels
        contour_lines = ax1.contour(
            grid_massflow,
            grid_pressure_ratio,
            grid_efficiency,
            levels=10,  # Adjust number of contour lines
            colors='black',
            linestyles='--'
        )
        ax1.clabel(contour_lines, inline=True, fontsize=10, fmt="%.2f")
        
        # Sort the operating points by 'Compressor Corrected Air Flow (g/s)'
        #operating_points = operating_points.sort_values(by='Compressor Corrected Air Flow (g/s)')
        #std = std.sort_values(by='Compressor Corrected Air Flow (g/s)')
        
        for datail in details:
            color = datail[0]
            title_name = datail[1]
            operating_points = datail[2]
            factor = datail[3]
            
            # Add a line plot connecting the operating points
            ax1.plot(
                operating_points['Compressor Corrected Air Flow (g/s)'],
                operating_points['Compressor Pressure Ratio (-)'],
                color=color,
                linewidth=2,
                linestyle='-',
                zorder = 1
                #label=title_name
            )
            
            # Plot the operating points
            scatter = ax1.scatter(
                operating_points['Compressor Corrected Air Flow (g/s)'],
                operating_points['Compressor Pressure Ratio (-)'],
                c=color,#operating_points['System Power kW'],
                #cmap='jet',
                edgecolor='black',
                s=120,
                alpha=1,
                label=f'Operating Points: {title_name}',
                zorder = 2
            )
            
            
            # Add annotations with connecting lines dynamically
            x = operating_points['Compressor Corrected Air Flow (g/s)']
            y_1 = operating_points['Compressor Pressure Ratio (-)']
            
            # if use_error_bars:
            #     add_errorbars(ax1, operating_points, std25,std75,'Compressor Corrected Air Flow (g/s)','Compressor Pressure Ratio (-)', orientation="vertical")
            #     add_errorbars(ax1, operating_points, std25,std75,'Compressor Corrected Air Flow (g/s)','Compressor Pressure Ratio (-)', orientation="horizontal")
            #     #add_errorbars(ax1, operating_points, std,'Compressor Corrected Air Flow (g/s)','Compressor Pressure Ratio (-)',orientation="horizontal")
                
            system_power = operating_points['System Power kW']
            for i in range(len(x)):
                power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
                y_offset = 0.5  # Scaled offset for better spacing
            
                # y1 annotation
                plt.annotate(power_val, (x.iloc[i], y_1.iloc[i] + factor*y_offset),
                            textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                            bbox=dict(facecolor='white', edgecolor=color, boxstyle='round,pad=0.3'),
                            arrowprops=dict(arrowstyle='-', color='tab:blue', linewidth=0.8))
        
        #plt.colorbar(scatter, label="System Power kW", ticks=np.linspace(10, 150, 15))
        # Increase the number of ticks on the x-axis
        plt.locator_params(axis='x', nbins=16)
        
        # Labels and title
        #plt.title("Compressor Map: Pressure Ratio vs Corrected Mass Flow at FL 120", fontsize=16)
        ax1.set_xlabel("Corrected Mass Flow (g/s)", fontsize=14)
        ax1.set_ylabel("Pressure Ratio (-)", fontsize=14)
        plt.legend(loc='upper left')
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.set_xlim([0,140])
        ax1.set_ylim([0,7])
        #recup = "w/o recuperator" if operating_points["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
        flight_level = int(operating_points["Flight Level (100x ft)"].iloc[0])
        plt.title(f"{title} Compressor Map at FL {flight_level}")
        plt.tight_layout()
        plt.legend(loc='upper left', fontsize=12)
        # Display the plot
        plt.show()
        # Save the figure
        #fig_number = f"{idx:02d}"
        filename = f"00_{title}_{int(flight_level)}_Compressormap.png"
        save_path = os.path.join(output_folder, filename)
        fig.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close(fig)

# Instantiate the Compressor_Parameters class
compressor_params = Compressor_Parameters()

# Plot the compressor map with the filtered operating points

compressor_params.plot_compressor_map_with_operating_points(di_mean,dn_mean, "", use_error_bars=False)
compressor_params.plot_compressor_map_with_operating_points(dh_mean,do_mean, "", use_error_bars=False)

#compressor_params.plot_compressor_map_with_operating_points(dn_mean, dn_std25, dn_std75, "HT-MEA", use_error_bars=False)
#compressor_params.plot_compressor_map_with_operating_points(do_mean, do_std25, do_std75, "HT-MEA", use_error_bars=False)

# %% Benefit plot:

for (data_LT, IQR25_LT, IQR75_LT), (data_HT, IQR25_HT, IQR75_HT) in zip(datasetLT, datasetHT):

    title_name = f"{y_name_formated} vs {x_name_formated}"
    
    #x_LT = data_LT[x_name]
    #y_LT = data_LT[y_name]
    #x_HT = data_HT[x_name]
    #y_HT = data_HT[y_name]

    #define benefit as fraction from H2supply rate:
    
    benefit_HT = (data_HT['Hydrogen Supply Rate g/s'] / data_LT['Hydrogen Supply Rate g/s'] *100)-100
    x = data_HT['System Power kW']
    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot
    ax1.plot(x, benefit_HT, label=f'LT-MEA: {y_name_formated}', color='tab:blue', linewidth=2, zorder=0)
    sc1 = ax1.scatter(x, benefit_HT, 
                linewidth=1, zorder=1,
                c=data_LT['System Power kW'],
                cmap='jet', s=120, edgecolor='black',
                vmin=cmap_vmin, vmax=cmap_vmax)
    
    annotate_data(ax1, x, benefit_HT, 
                data_LT['System Power kW'], "tab:blue", "tab:blue", -1)
    
    
    # ax1.plot(x_HT, y_HT, label=f'HT-MEA: {y_name_formated}', color='tab:red', linewidth=2, zorder=0, linestyle = "--")
    # ax1.scatter(x_HT, y_HT, 
    #             linewidth=1, zorder=1,
    #             c=data_HT['System Power kW'],
    #             cmap='jet', s=120, edgecolor='black',
    #             vmin=cmap_vmin, vmax=cmap_vmax)
    
    # annotate_data(ax1, x_HT, y_HT, 
    #             data_HT['System Power kW'],"tab:red", "tab:red", 1)
    
    if use_error_bars:
        add_errorbars(ax1, data_LT, IQR25_LT, IQR75_LT, x_name, y_name, orientation="vertical")
        add_errorbars(ax1, data_HT, IQR25_HT, IQR75_HT, x_name, y_name, orientation="vertical")
        
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    #sc1.set_clim(20, 140)
    
    plt.locator_params(axis='x', nbins=16)
    plt.locator_params(axis='y', nbins=24)
    flight_level = data_LT["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"{title_name}, at FL {int(flight_level)}")
    #ax1.set_xlim([0,650])
    ax1.grid(True, linestyle='--', alpha=0.6)
    # ax1.set_xlabel(f"{' '.join(x_name.replace(' (Value)', '').replace('_', ' ').split()[:-1])} ({x_name.replace(' (Value)', '').replace('_', ' ').split()[-1]})")
    # ax1.set_ylabel(f"{' '.join(y_name.replace(' (Value)', '').replace('_', ' ').split()[:-1])} ({y_name.replace(' (Value)', '').replace('_', ' ').split()[-1]})")
    
    # Add legend, locate it outside the plot centered in the south middle
    ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=12)
    #ax1.legend(loc='upper left', fontsize=12)
    ax1.set_ylim(ylim[0],ylim[1])
    ax1.set_xlim(xlim[0],xlim[1])

    plt.show()
    # Save the figure
    fig_number = f"{idx:02d}"
    filename = f"{fig_number}_{int(flight_level)}_{y_name_formated.replace('/', '_')}.png"
    save_path = os.path.join(output_folder, filename)
    #fig.savefig(save_path, bbox_inches='tight', dpi=300)

    
    plt.close(fig)
# %% Benefit plot HT vs LT

# Align both DataFrames on 'System Power kW'
data_HT_sorted = datasetHT[0][0].sort_values('System Power kW')
data_LT_sorted = datasetLT[0][0].sort_values('System Power kW')

merged = pd.merge_asof(
    data_HT_sorted[['System Power kW', 'Hydrogen Supply Rate g/s']],
    data_LT_sorted[['System Power kW', 'Hydrogen Supply Rate g/s']],
    on='System Power kW',
    direction='nearest',
    suffixes=('_HT', '_LT')
)

# Calculate benefit_HT
benefit_HT = (merged['Hydrogen Supply Rate g/s_LT'] / merged['Hydrogen Supply Rate g/s_HT'] * 100) - 100
x = merged['System Power kW']

# Plot
fig, ax1 = plt.subplots(figsize=(12, 8))
ax1.plot(x, benefit_HT, label='Benefit HT vs LT', color='k', linewidth=2, zorder=0)
sc1 = ax1.scatter(x, benefit_HT, c=x, cmap='jet', s=120, edgecolor='black', vmin=cmap_vmin, vmax=cmap_vmax, zorder=1)

# annotate_data(ax1, x, benefit_HT, 
#                     merged['System Power kW'],"k", "k", -1)
ax1.set_ylim(0,5.5)
ax1.set_xlabel("System Power (kW)")
ax1.set_ylabel("Benefit HT [%]")
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=12)
plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
plt.title("Benefit HT- vs LT-MEA at FL 0")
plt.tight_layout()
plt.show()
plt.close(fig)
        
#  %% Violine plot of anode & cathode pressure and cathode stoich:
# import seaborn as sns
# import matplotlib.pyplot as plt

# # Function to create violin plots for anode or cathode pressure
# def plot_violin_pressure(df, y_col, title, ylabel):
#     # Filter the data for 80 kW and 100 kW points
#     filtered_80kW = df[df["Power Constraint (kW)"] == 160]
#     filtered_100kW = df[df["Power Constraint (kW)"] == 170]

#     # Combine the filtered data for plotting
#     filtered_data = pd.concat([filtered_80kW, filtered_100kW])
#     filtered_data["Power Constraint (kW)"] = filtered_data["Power Constraint (kW)"].astype(str)  # Convert to string for grouping

#     # Create the violin plot
#     fig, ax = plt.subplots(figsize=(12, 8))

#     sns.violinplot(
#         data=filtered_data,
#         x="Power Constraint (kW)",
#         y=y_col,
#         inner="stick",  # Show quartiles inside the violin
#         scale="width",  # Scale violins by width
#         palette=["tab:blue", "tab:orange"],  # Different colors for violins
#         ax=ax,
#         density_norm="count"
#     )

#     # Add scatter points for individual data points
#     sns.stripplot(
#         data=filtered_data,
#         x="Power Constraint (kW)",
#         y=y_col,
#         color="black",
#         size=4,
#         jitter=False,  # Add jitter for better visibility
#         ax=ax
#     )

#     # Add mean points as red X
#     mean_values = filtered_data.groupby("Power Constraint (kW)")[y_col].mean()
#     for power, mean in mean_values.items():
#         ax.scatter(
#             [power],  # Use the power constraint as the x-coordinate
#             [mean],  # Use the mean value as the y-coordinate
#             color="red",  # Red color for mean points
#             s=100,
#             label=f"{power} kW: Mean: {mean:.2f}",  # Include power and mean value in the legend
#             marker="X",
#             zorder=3
#         )

#     # Add median points as green X
#     median_values = filtered_data.groupby("Power Constraint (kW)")[y_col].median()
#     for power, median in median_values.items():
#         ax.scatter(
#             [power],  # Use the power constraint as the x-coordinate
#             [median],  # Use the median value as the y-coordinate
#             color="green",  # Green color for median points
#             s=100,
#             label=f"{power} kW: Median: {median:.2f}",  # Include power and median value in the legend
#             marker="X",
#             zorder=3
#         )

#     # Titles and labels
#     ax.set_title(title, fontsize=14)
#     ax.set_xlabel("Power Constraint [kW]", fontsize=12)
#     ax.set_ylabel(ylabel, fontsize=12)

#     # Add legend
#     ax.legend(title="Legend", fontsize=12, title_fontsize=12, loc="upper right")

#     # Grid and layout
#     ax.grid(True, linestyle="--", alpha=0.6)
#     fig.tight_layout()

#     # Show the plot
#     plt.show()

# # Define flight levels
# flight_levels = [0,120]

# # Loop over flight levels and generate violin plots
# for flight_level in flight_levels:
#     # Filter the data for the current flight level
#     filtered_df = df[df["Flight Level (100x ft)"] == flight_level]

#     # Plot for anode pressure
#     plot_violin_pressure(
#         filtered_df,
#         y_col="pressure_anode_in_bara (Value)",
#         title=f"Anode Pressure Distribution at FL {flight_level}",
#         ylabel="Anode Pressure [bara]"
#     )

#     # Plot for cathode pressure
#     plot_violin_pressure(
#         filtered_df,
#         y_col="pressure_cathode_in_bara (Value)",
#         title=f"Cathode Pressure Distribution at FL {flight_level}",
#         ylabel="Cathode Pressure [bara]"
#     )
    
#     # Plot for cathode pressure
#     plot_violin_pressure(
#         filtered_df,
#         y_col="stoich_cathode (Value)",
#         title=f"Cathode Stoichometry Distribution at FL {flight_level}",
#         ylabel="Cathode Stoichometry [-]"
#     )
 
 
 
 # %%