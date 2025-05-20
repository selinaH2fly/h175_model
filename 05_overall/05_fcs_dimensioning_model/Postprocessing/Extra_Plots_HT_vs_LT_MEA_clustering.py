#%% Imports
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

#%% define functions:
def filter_data(df,FL,recup):
    filtered_df = df[(df['converged (t/f)'] == True)& 
                     (df["recuperator_(t/f)"] == recup) & 
                     (df["Flight Level (100x ft)"] == FL)]
    # Remove columns with boolean data type
    filtered_df = filtered_df.loc[:, ~filtered_df.dtypes.eq(bool)]
    # filter for power consttrain above 10 kW:
    filtered_df = filtered_df[filtered_df["Power Constraint (kW)"] >= 20]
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
        y_offset = flip * 0.02 * (y.max() - y.min())  # Dynamic vertical offset

        ax.annotate(power_val, 
                    (x.iloc[i], y.iloc[i] + y_offset),
                    textcoords="offset points", xytext=(0, flip * 10), ha='center', 
                    fontsize=10, color=color,
                    bbox=dict(facecolor='white', edgecolor=edge_color, boxstyle='round,pad=0.3'),
                    arrowprops=dict(arrowstyle='-', color=color, linewidth=0.8))
 
# Refine data and calculate mean for each Power Constraint (kW) in the dataset
def condense_data_median(dataset):
    dataset_condensed = []
    
    for df in dataset:
        # Group by "Power Constraint (kW)" and calculate the mean for each group
        grouped = df.groupby("Power Constraint (kW)")
        median_df_list = []
    
        for group_val, group in grouped:
            # Calculate the median for the group
            median_row = group.median(numeric_only=True)
            median_row["Power Constraint (kW)"] = group_val  # Re-attach group label
            median_df_list.append(median_row)
            # Create DataFrames from the lists
            condensed_median_df = pd.DataFrame(median_df_list).set_index("Power Constraint (kW)")

        #append the condensed DataFrame to the list
        dataset_condensed.append(condensed_median_df)
            
    return dataset_condensed 
        
#%% ETL
#old csv file with wrong doe constraint:
#csv_file_path_HT = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-170kW_455-455_0-120ft__1\optimized_parameters_20-170kW_455-455_0-120ft.csv"
#New csv file with correct doe constraint:
csv_file_path_HT = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_120-200kW_455-455_0-120ft__1\optimized_parameters_120-200kW_455-455_0-120ft.csv"
#Adjusted run over weekend 12.05
csv_file_path_HT = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_130-175kW_455-455_0-120ft__1\optimized_parameters_130-175kW_455-455_0-120ft.csv"
csv_file_path_LT = r"S:\01_Python\01_TOS\14_ Refined_Stack_Operating_Limits_Crossflow\optimized_parameters_10-60kW_455-455_0-120ft_median_4.csv"
# Process the data:
df = pd.read_csv(csv_file_path_HT)
df["pressure_cathode_out_bara"] = df["pressure_cathode_in_bara (Value)"] - df["cathode_pressure_drop_bar"]
df["pressure_anode_out_bara"] = df["pressure_anode_in_bara (Value)"] - df["anode_pressure_drop_bar"]    
df["pressure_Ain_Cout"] = df["pressure_anode_in_bara (Value)"] - df["pressure_cathode_out_bara"]
df["pressure_Aout_Cin"] = df["pressure_anode_out_bara"] - df["pressure_cathode_in_bara (Value)"]

filtered_di = filter_data(df,0, True)
#filtered_dj = filter_data(df,40, True)
#filtered_df = filter_data(df,80, True)
#filtered_dg = filter_data(df,100, True)
filtered_dh = filter_data(df,120, True)
    
dLT = pd.read_csv(csv_file_path_LT)
dLT["pressure_cathode_out_bara"] = dLT["pressure_cathode_in_bara (Value)"] - dLT["cathode_pressure_drop_bar"]
dLT["pressure_anode_out_bara"] = dLT["pressure_anode_in_bara (Value)"] - dLT["anode_pressure_drop_bar"]
dLT["pressure_Ain_Cout"] = dLT["pressure_anode_in_bara (Value)"] - dLT["pressure_cathode_out_bara"]
dLT["pressure_Aout_Cin"] = dLT["pressure_anode_out_bara"] - dLT["pressure_cathode_in_bara (Value)"]

#filtered_dLT0 = filter_data(dLT,0, True)
filtered_dLT120 = filter_data(dLT,120, True)

xmax = 680

# %% All clusters in one plot:
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from statsmodels import robust  # For MAD calculation

# === Configurable variables ===
Z_col = "Power Constraint (kW)"
X_col = "stoich_cathode (Value)"#"temp_coolant_inlet_degC (Value)"
Y_col = "pressure_cathode_in_bara (Value)"#"temp_coolant_outlet_degC (Value)"#"pressure_cathode_in_bara (Value)"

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
# cluster_specs = [#FL120
#     (20, 1),
#     (40, 1),
#     (60, 2),
#     (80, 2),
#     (100, 2),
#     (110, 2),
#     (120, 1),
#     (130, 1),
#     (140, 1),
#     (150, 1),
#     (160, 1),
#     (170, 1)
# ]

# Use your actual DataFrame
df = filtered_di.copy() # FL0
#df = filtered_dh.copy() # FL120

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
ax.set_title("Cluster-Analysis on HT MEA TOS Data at FL120")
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

# %% Subsample df by the clusters and define lower and upper df
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from statsmodels import robust  # For MAD calculation

# === Configurable variables ===
Z_col = "Power Constraint (kW)"
X_col = "stoich_cathode (Value)"
Y_col = "pressure_cathode_in_bara (Value)"

# === Results container ===
all_results = []
global_cluster_id = 0  # for unique cluster numbering

# === DataFrames for lower and upper clusters ===
df_lower = pd.DataFrame(columns=df.columns)
df_upper = pd.DataFrame(columns=df.columns)

# === Loop through Z values ===
for z_val, n_clusters in cluster_specs:
    df_subset = df[df[Z_col] == z_val].copy()

    if df_subset.empty:
        print(f"No data for Z = {z_val}, skipping...")
        continue

    # Apply clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df_subset['cluster'] = kmeans.fit_predict(df_subset[[X_col, Y_col]])

    # Calculate cluster means for X_col
    cluster_means = df_subset.groupby('cluster')[X_col].mean()

    if n_clusters == 1:
        # If only 1 cluster, include all data in both df_lower and df_upper
        df_lower = pd.concat([df_lower, df_subset], ignore_index=True)
        df_upper = pd.concat([df_upper, df_subset], ignore_index=True)
    elif n_clusters == 2:
        # If 2 clusters, split based on the mean of X_col
        lower_cluster = cluster_means.idxmin()  # Cluster with the lower mean
        upper_cluster = cluster_means.idxmax()  # Cluster with the higher mean

        df_lower = pd.concat([df_lower, df_subset[df_subset['cluster'] == lower_cluster]], ignore_index=True)
        df_upper = pd.concat([df_upper, df_subset[df_subset['cluster'] == upper_cluster]], ignore_index=True)
    else:
        print(f"Unexpected number of clusters ({n_clusters}) for Z = {z_val}, skipping...")

dataset = [
            df_lower,
            #df_upper
            ] 
#now run some Plot script based in dataset and keep in mind that it is only for one FL.


# %% Plot whatever vs current:
# pressure_anode_in_bara (Value)	
# pressure_cathode_in_bara (Value)
# temp_coolant_inlet_degC (Value)	
# temp_coolant_outlet_degC (Value)	
# stoich_cathode (Value)
# stoich_anode (Value)
#anode_pressure_drop_bar
#cathode_pressure_drop_bar
#column_name_y="Hydrogen Supply Rate (g/s)"
#column_name_y ="system_efficiency"
#column_name_x ='System Power (kW)'
#column_name_y= "Cell Voltage (V)"
#column_name_y= "pressure_cathode_in_bara (Value)"
#column_name_y= "pressure_anode_in_bara (Value)"
#column_name_y = "stoich_cathode (Value)"
#column_name_y = "stoich_anode (Value)"
column_name_y = "temp_coolant_inlet_degC (Value)"
#column_name_x = "temp_coolant_outlet_degC (Value)"
column_name_x = "current_A (Value)"

dataset = condense_data_median(dataset)
LT_data = filtered_dLT120
for data in dataset:
    flight_level = 120

    x = data[column_name_x]
    y = data[column_name_y]

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot
    ax1.plot(x, y, color='k', label = "HT-MEA", linewidth=2, zorder=0)
    sc1 = ax1.scatter(x, y, 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    
    annotate_data(ax1, x, y, 
                   data['System Power (kW)'], "k", "k", 1)
    
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    #sc1.set_clim(20, 170)
    
    x_LT = LT_data[column_name_x]
    y_LT = LT_data[column_name_y]
    # Plot LT data
    ax1.plot(x_LT, y_LT, label = "LT-MEA", color='gray',linestyle = "--", linewidth=2, zorder=0)
    ax1.scatter(x_LT, y_LT,
                linewidth=1, zorder=1,
                c=LT_data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black', alpha=0.5)
    
    
    
    
    plt.locator_params(axis='x', nbins=16)
    plt.locator_params(axis='y', nbins=24)
    
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"at FL {flight_level}")
    #ax1.set_xlim([0,650])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_xlabel(column_name_x)
    ax1.set_ylabel(column_name_y)

    # Add legends for both axes
    ax1.legend(loc='upper left', fontsize=12)
    #ax1.set_ylim([0,105])
    #ax1.set_xlim([0,xmax])
    #vertical line at 600 A
    #ax1.axvline(x=600, color='tab:red', linestyle='--', linewidth=2, label='600 A')
    #red shaded area starting at 600 A
    #ax1.fill_betweenx(ax1.get_ylim(), 600, xmax, color='tab:red', alpha=0.2, label='600 A limit')
    # Title and layout adjustments
    #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
    #fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
    #fig.subplots_adjust(right=1.2)
    plt.show()
    plt.close(fig)

# %% Plot für temperaturen

column_name_y = "temp_coolant_inlet_degC (Value)"
column_name_y2 = "temp_coolant_outlet_degC (Value)"
column_name_x = "current_A (Value)"

dataset = condense_data_median(dataset)
LT_data = filtered_dLT120
for data in dataset:
    flight_level = 120

    x = data[column_name_x]
    y = data[column_name_y]
    y2 = data[column_name_y2]
    
    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot
    ax1.plot(x, y, color='tab:blue', label = "HT-MEA Inlet", linewidth=2, zorder=0)
    sc1 = ax1.scatter(x, y, 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    
    annotate_data(ax1, x, y, 
                   data['System Power (kW)'], "k", "k", 1)
    ax1.plot(x, y2, color='tab:red', label = "HT-MEA Outlet", linewidth=2, zorder=0)
    sc1 = ax1.scatter(x, y2, 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    
    annotate_data(ax1, x, y2, 
                   data['System Power (kW)'], "k", "k", -1)
    
    
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    #sc1.set_clim(20, 170)
    
    x_LT = LT_data[column_name_x]
    y_LT = LT_data[column_name_y]
    y_LT2 = LT_data[column_name_y2]
    # Plot LT data
    ax1.plot(x_LT, y_LT, label = "LT-MEA Inlet", color='tab:blue',linestyle = "--", linewidth=2, zorder=0, alpha=0.5)
    ax1.scatter(x_LT, y_LT,
                linewidth=1, zorder=1,
                c=LT_data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black', alpha=0.5)
    
    ax1.plot(x_LT, y_LT2, label = "LT-MEA Outlet", color='tab:red',linestyle = "--", linewidth=2, zorder=0, alpha=0.5)
    ax1.scatter(x_LT, y_LT2,
                linewidth=1, zorder=1,
                c=LT_data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black', alpha=0.5)
    
    
    plt.locator_params(axis='x', nbins=16)
    plt.locator_params(axis='y', nbins=24)
    
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"at FL {flight_level}")
    #ax1.set_xlim([0,650])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_xlabel(column_name_x)
    ax1.set_ylabel("Temperature Coolant (°C)")

    # Add legends for both axes
    ax1.legend(loc='upper left', fontsize=12)
    #ax1.set_ylim([0,105])
    #ax1.set_xlim([0,xmax])
    #vertical line at 600 A
    #ax1.axvline(x=600, color='tab:red', linestyle='--', linewidth=2, label='600 A')
    #red shaded area starting at 600 A
    #ax1.fill_betweenx(ax1.get_ylim(), 600, xmax, color='tab:red', alpha=0.2, label='600 A limit')
    # Title and layout adjustments
    #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
    #fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
    #fig.subplots_adjust(right=1.2)
    plt.show()
    plt.close(fig)
# %%  this can be deleted later, just for testing
# plot vor herve in slack of old data
# filtered_dLT80 = filter_data(dLT,80, True)
# filtered_dLT100 = filter_data(dLT,100, True)
# filtered_dLT120 = filter_data(dLT,120, True)
# dataset = [
#             filtered_dLT80,
#             filtered_dLT100,
#             filtered_dLT120,
#             ]
# colors = ['tab:blue', 'tab:orange', 'tab:red']
# names = ['FL80', 'FL100', 'FL120']

# # Create the figure and axes
# fig, ax1 = plt.subplots(figsize=(12, 8))
# for data, color, name in zip(dataset,colors,names):
#         # pressure_anode_in_bara (Value)	
#     # pressure_cathode_in_bara (Value)
#     # temp_coolant_inlet_degC (Value)	
#     # temp_coolant_outlet_degC (Value)	
#     # stoich_cathode (Value)
#     # stoich_anode (Value)
#     #anode_pressure_drop_bar
#     #cathode_pressure_drop_bar
#     column_name_y="Hydrogen Supply Rate (g/s)"
#     #column_name_y ="system_efficiency"
#     column_name_x ='System Power (kW)'
#     #column_name_y= "Cell Voltage (V)"
#     #column_name_y= "pressure_cathode_in_bara (Value)"
#     #column_name_y= "pressure_anode_in_bara (Value)"
#     #column_name_y = "stoich_cathode (Value)"
#     #column_name_y = "stoich_anode (Value)"
#     #column_name_y = "temp_coolant_inlet_degC (Value)"
#     #column_name_y = "temp_coolant_outlet_degC (Value)"
#     #column_name_x = "current_A (Value)"


        
#     #dataset = condense_data_median(dataset)
#     #LT_data = filtered_dLT0

#     flight_level = name

#     x = data[column_name_x]
#     y = data[column_name_y]
    
#     # Plot
#     ax1.plot(x, y, color=color, label = name , linewidth=2, zorder=0)
#     sc1 = ax1.scatter(x, y, 
#                 linewidth=1, zorder=1,
#                 c=data['System Power (kW)'],
#                 cmap='jet', s=120, edgecolor='black')
    
#     annotate_data(ax1, x, y, 
#                 data['System Power (kW)'], "k", "k", 1)
    

    
#     #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
#     #plt.title(f"at FL {flight_level}")
#     #ax1.set_xlim([0,650])
#     ax1.grid(True, linestyle='--', alpha=0.6)
#     ax1.set_xlabel(column_name_x)
#     ax1.set_ylabel(column_name_y)

#     # Add legends for both axes
#     ax1.legend(loc='upper left', fontsize=12)
#     ax1.set_ylim([2.5,3.3])
#     ax1.set_xlim([139,161])
#     #vertical line at 600 A
#     #ax1.axvline(x=600, color='tab:red', linestyle='--', linewidth=2, label='600 A')
#     #red shaded area starting at 600 A
#     #ax1.fill_betweenx(ax1.get_ylim(), 600, xmax, color='tab:red', alpha=0.2, label='600 A limit')
#     # Title and layout adjustments
#     #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
#     #fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
#     #fig.subplots_adjust(right=1.2)
#     # Add colorbar
# cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
# cbar.ax.tick_params(labelsize=12)
# #sc1.set_clim(20, 170)

# plt.locator_params(axis='x', nbins=16)
# plt.locator_params(axis='y', nbins=24)
# plt.show()
# plt.close(fig)


# %%
