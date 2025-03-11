import pandas as pd
import matplotlib.pyplot as plt
import numpy as np



# File path to the CSV file
csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-145kW_455-455_100-120ft__1\optimized_parameters_20-145kW_455-455_100-120ft.csv"
save_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-145kW_455-455_100-120ft__1\00_Plots\detailed_evaluation"
# Read the CSV file into a pandas DataFrame
df = pd.read_csv(csv_file_path)

#%% define functions:
def filter_data(FL,recup):
    filtered_df = df[(df['converged (t/f)'] == True) & (df["recuperator_(t/f)"] == recup) & (df["Flight Level (100x ft)"] == FL)]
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
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = flip * 0.032 * (y.max() - y.min())  # Dynamic vertical offset

        ax.annotate(power_val, 
                    (x.iloc[i], y.iloc[i] + y_offset),
                    textcoords="offset points", xytext=(0, flip * 10), ha='center', 
                    fontsize=10, color=color,
                    bbox=dict(facecolor='white', edgecolor=edge_color, boxstyle='round,pad=0.3'),
                    arrowprops=dict(arrowstyle='-', color=color, linewidth=0.8))



# %% Plot the anode pressure in and outs
filtered_df = filter_data(120,True)
filtered_dg = filter_data(120,False)

filtered_dh = filter_data(100,True)
filtered_di = filter_data(100,False)

dataset = [filtered_df,filtered_dg,filtered_dh,filtered_di]#


for data in dataset:
    # Extract relevant columns from the filtered data
    x = data['current_A (Value)']
    y = data[["pressure_cathode_in_bara (Value)",
              "cathode_pressure_drop_bar",
              "anode_pressure_drop_bar",
              "pressure_anode_in_bara (Value)"]]

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot
    ax1.plot(x, y["pressure_anode_in_bara (Value)"], label='Anode in', color='k', linewidth=2, zorder=0)
    sc1 = ax1.scatter(x, y["pressure_anode_in_bara (Value)"], 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    
    annotate_data(ax1, x, y["pressure_anode_in_bara (Value)"], 
                  data['System Power (kW)'], "k", "k", 1)
    
    
    ax1.plot(x, y["pressure_anode_in_bara (Value)"]-y["anode_pressure_drop_bar"], label='Anode out', color='tab:blue', linewidth=2, zorder=0)
    ax1.scatter(x, y["pressure_anode_in_bara (Value)"]-y["anode_pressure_drop_bar"], 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    annotate_data(ax1, x, y["pressure_anode_in_bara (Value)"]-y["anode_pressure_drop_bar"], 
                  data['System Power (kW)'],"tab:blue", "tab:blue", -1)
    
    # Add colorbar

    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    #sc1.set_clim(20, 140)
    
    plt.locator_params(axis='x', nbins=16)
    plt.locator_params(axis='y', nbins=24)
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Anode in and out pressure at {flight_level} kft, {recup}")
    #ax1.set_xlim([0,650])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_xlabel("Current [A]")
    ax1.set_ylabel("Pressure [bara]")

    # Add legends for both axes
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_ylim([1.0,3.2])
    # Title and layout adjustments
    #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
    #fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
    #fig.subplots_adjust(right=1.2)
    plt.show()
    
# %% Plot the cathode pressure in and outs
filtered_df = filter_data(120,True)
filtered_dg = filter_data(120,False)

filtered_dh = filter_data(100,True)
filtered_di = filter_data(100,False)

dataset = [filtered_df,filtered_dg,filtered_dh,filtered_di]#


for data in dataset:
    # Extract relevant columns from the filtered data
    x = data['current_A (Value)']
    y = data[["pressure_cathode_in_bara (Value)",
              "cathode_pressure_drop_bar",
              "anode_pressure_drop_bar",
              "pressure_anode_in_bara (Value)"]]

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot
    ax1.plot(x, y["pressure_cathode_in_bara (Value)"], label='Anode in', color='k', linewidth=2, zorder=0)
    sc1 = ax1.scatter(x, y["pressure_cathode_in_bara (Value)"], 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    
    annotate_data(ax1, x, y["pressure_cathode_in_bara (Value)"], 
                  data['System Power (kW)'], "k", "k", 1)
    
    
    ax1.plot(x, y["pressure_cathode_in_bara (Value)"]-y["cathode_pressure_drop_bar"], label='Anode out', color='tab:blue', linewidth=2, zorder=0)
    ax1.scatter(x, y["pressure_cathode_in_bara (Value)"]-y["cathode_pressure_drop_bar"], 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    annotate_data(ax1, x, y["pressure_cathode_in_bara (Value)"]-y["cathode_pressure_drop_bar"], 
                  data['System Power (kW)'],"tab:blue", "tab:blue", -1)
    
    # Add colorbar

    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    #sc1.set_clim(20, 140)
    
    plt.locator_params(axis='x', nbins=16)
    plt.locator_params(axis='y', nbins=24)
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Cathode in and out pressure at {flight_level} kft, {recup}")
    #ax1.set_xlim([0,650])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_xlabel("Current [A]")
    ax1.set_ylabel("Pressure [bara]")

    # Add legends for both axes
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_ylim([0.8,3.0])
    # Title and layout adjustments
    #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
    #fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
    #fig.subplots_adjust(right=1.2)
    plt.show()   
    
    
#%% Plot the pressure drop for anode and cathode:

filtered_df = filter_data(120, True)
filtered_dg = filter_data(120, False)
filtered_dh = filter_data(100, True)
filtered_di = filter_data(100, False)

dataset = [filtered_df, filtered_dg, filtered_dh, filtered_di]    

for data in dataset:
    # Extract relevant columns
    x = data['current_A (Value)']
    y_anode = data["anode_pressure_drop_bar"]
    y_cathode = data["cathode_pressure_drop_bar"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_anode, label='Anode Pressure Drop', color='k', linewidth=2, zorder=0)
    ax1.plot(x, y_cathode, label='Cathode Pressure Drop', color='tab:blue', linewidth=2, zorder=0)

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_anode, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    sc2 = ax1.scatter(x, y_cathode, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')

    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    sc1.set_clim(20, 140)
    
    # Add annotations with connecting lines
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 0.02 * max(y_anode.max(), y_cathode.max())  # Adjust offset dynamically
        
        # Anode annotation
        ax1.annotate(power_val, (x.iloc[i], y_anode.iloc[i] + y_offset),
                     textcoords="offset points", xytext=(0, 10), ha='center', fontsize=10, color='black',
                     bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'),
                     arrowprops=dict(arrowstyle='-', color='black', linewidth=0.8))

        # Cathode annotation
        ax1.annotate(power_val, (x.iloc[i], y_cathode.iloc[i] + y_offset),
                     textcoords="offset points", xytext=(0, 10), ha='center', fontsize=10, color='tab:blue',
                     bbox=dict(facecolor='white', edgecolor='blue', boxstyle='round,pad=0.3'),
                     arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))

    # Adjust tick density
    ax1.xaxis.set_major_locator(plt.MaxNLocator(15))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(13))

    # Titles and labels
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Anode & Cathode Pressure Drop at {flight_level} kft, {recup}", fontsize=14)
    ax1.set_xlabel("Current [A]", fontsize=12)
    ax1.set_ylabel("Pressure Drop [bar]", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_ylim([0, 0.27])
    # Improve layout
    fig.tight_layout()
    plt.show()
 
 #%%


   
   
    
   
    
   
    
   
    
   
    
   
    
   
    
   
    
   
    
   
    
   
    
   
    
   
    
   
    
    
