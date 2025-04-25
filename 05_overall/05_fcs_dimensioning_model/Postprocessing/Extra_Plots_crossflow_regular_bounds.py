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
        y_offset = flip * 0.08 * (y.max() - y.min())  # Dynamic vertical offset

        ax.annotate(power_val, 
                    (x.iloc[i], y.iloc[i] + y_offset),
                    textcoords="offset points", xytext=(0, flip * 10), ha='center', 
                    fontsize=10, color=color,
                    bbox=dict(facecolor='white', edgecolor=edge_color, boxstyle='round,pad=0.3'),
                    arrowprops=dict(arrowstyle='-', color=color, linewidth=0.8))


def condense_data(df, use=True):
    if not use:
        return df, pd.DataFrame()

    grouped = df.groupby("Power Constraint (kW)")
    mean_df_list = []
    std_df_list = []

    for group_val, group in grouped:
        mean_row = group.mean(numeric_only=True)
        mean_row["Power Constraint (kW)"] = group_val  # re-attach group label
        mean_df_list.append(mean_row)

        if len(group) > 1:
            std_row = group.std(numeric_only=True)
        else:
            std_row = pd.Series(0.0, index=group.select_dtypes(include='number').columns)
        std_row["Power Constraint (kW)"] = group_val
        std_df_list.append(std_row)

    condensed_mean_df = pd.DataFrame(mean_df_list).set_index("Power Constraint (kW)")
    condensed_std_df = pd.DataFrame(std_df_list).set_index("Power Constraint (kW)")

    return condensed_mean_df, condensed_std_df

def condense_data_median_IQR(df, use=True):
    if not use:
        return df, pd.DataFrame()

    grouped = df.groupby("Power Constraint (kW)")
    mean_df_list = []
    iqr_df_list = []

    for group_val, group in grouped:
        mean_row = group.median(numeric_only=True)
        mean_row["Power Constraint (kW)"] = group_val  # re-attach group label
        mean_df_list.append(mean_row)

        # Calculate the IQR for the group
        if len(group) > 1:
            q75 = group.quantile(0.75, numeric_only=True)
            q25 = group.quantile(0.25, numeric_only=True)
            iqr_row = q75 - q25
        else:
            iqr_row = pd.Series(0.0, index=group.select_dtypes(include='number').columns)
        iqr_row["Power Constraint (kW)"] = group_val
        iqr_df_list.append(iqr_row)

    condensed_mean_df = pd.DataFrame(mean_df_list).set_index("Power Constraint (kW)")
    condensed_iqr_df = pd.DataFrame(iqr_df_list).set_index("Power Constraint (kW)")

    return condensed_mean_df, condensed_iqr_df


def add_errorbars(ax, df_mean, df_std, x_col, y_col, orientation="vertical", **kwargs):
    x = df_mean[x_col]
    y = df_mean[y_col]
    

    if orientation == "vertical":
        err = df_std[y_col]
        ax.errorbar(x, y, yerr=err, fmt='none', ecolor='k', alpha=1, capsize=4, zorder=2, **kwargs)
    elif orientation == "horizontal":
        err = df_std[x_col]
        ax.errorbar(x, y, xerr=err, fmt='none', ecolor='k', alpha=1, capsize=4, zorder=2, **kwargs)


# %% ETL
# File path to the CSV file
#Regular operation:
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-145kW_455-455_100-120ft__1\optimized_parameters_20-145kW_455-455_100-120ft.csv"

#Accepted operation:
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-145kW_455-455_120-120ft__1\optimized_parameters_20-145kW_455-455_120-120ft.csv"

#Regular operation with no compressor map:
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-145kW_455-455_120-120ft__3\optimized_parameters_20-145kW_455-455_120-120ft.csv"

# Accepted with no compressormap:
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-145kW_455-455_120-120ft__2\optimized_parameters_20-145kW_455-455_120-120ft.csv"

#newest csv
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-160kW_455-455_0-150ft__1\optimized_parameters_20-160kW_455-455_0-150ft.csv"

#newest 2x run no compressor map:
#csv_file_path =r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-160kW_455-455_0-150ft__2\optimized_parameters_20-160kW_455-455_0-150ft.csv"

#newest run no compressor, anode presusre= 3.0
#csv_file_path =r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-160kW_455-455_0-150ft__4\optimized_parameters_20-160kW_455-455_0-150ft.csv"


#newest run multiple FL120 multiple times
#csv_file_path =r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-160kW_455-455_120-120ft__2\optimized_parameters_20-160kW_455-455_120-120ft.csv"


# newest run multirun more iter
#csv_file_path =r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-160kW_455-455_120-120ft__3\optimized_parameters_20-160kW_455-455_120-120ft.csv"

# newest run multi run only FL120, 120 kW x40 
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_120-120kW_455-455_120-120ft__1\optimized_parameters_120-120kW_455-455_120-120ft.csv"

# newest run multi with new Stack Model, iris 100 kW recombi 0.8
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_100-100kW_455-455_120-120ft__1\optimized_parameters_100-100kW_455-455_120-120ft.csv"

# multi run new stack model, none 120 kw:    recombi 0.8
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_120-120kW_455-455_120-120ft__8\optimized_parameters_120-120kW_455-455_120-120ft.csv"

#multi run new stack model, iris 120 kW with recombi 0.9
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_120-120kW_455-455_120-120ft__9\optimized_parameters_120-120kW_455-455_120-120ft.csv"

# power sweep new stack model, iris, regular operation:
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-160kW_455-455_120-120ft__5\optimized_parameters_20-160kW_455-455_120-120ft.csv"

# power sweep new stack model, iris, accepted  operation:
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-160kW_455-455_120-120ft__6\optimized_parameters_20-160kW_455-455_120-120ft.csv"
 
# power sweep multi run with iris, accepted:#
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-160kW_455-455_120-120ft__7\optimized_parameters_20-160kW_455-455_120-120ft.csv"
 
# big run over weekend: IRIS, regular, FL120 
#csv_file_path1 = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_120-120ft__4\optimized_parameters_40-160kW_455-455_120-120ft.csv"

#Big run: IRIS, accepted, FL120
csv_file_path1 =r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_120-120ft__8\optimized_parameters_40-160kW_455-455_120-120ft.csv"

#Big run: IRIS, accepted, FL120, Co-flow:
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_120-120ft__9\optimized_parameters_40-160kW_455-455_120-120ft.csv"

#Big run_ IRIS, regular, FL12 Co-flow:   
#csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_120-120ft__10\optimized_parameters_40-160kW_455-455_120-120ft.csv"

#%%
#Big run with FL changes:
#csv_file_path1 = r"S:\01_Python\01_TOS\14_ Refined_Stack_Operating_Limits_Crossflow\optimized_parameters_10-160kW_455-455_0-120ft.csv"
#big run with further fl0 and 40:
#csv_file_path2 = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_0-40ft__1\optimized_parameters_40-160kW_455-455_0-40ft.csv"
#run low powers different FL
#csv_file_path2 = r"S:\01_Python\01_TOS\14_ Refined_Stack_Operating_Limits_Crossflow\optimized_parameters_10-160kW_455-455_0-120ft.csv"
# Process the data:
df = pd.read_csv(csv_file_path1)    
#load second csv and append to first:
#df2 = pd.read_csv(csv_file_path2)
#df = pd.concat([df1, df2], ignore_index=True)
# add columns to df which can be generated:
df["pressure_cathode_out_bara"] = df["pressure_cathode_in_bara (Value)"] - df["cathode_pressure_drop_bar"]
df["pressure_anode_out_bara"] = df["pressure_anode_in_bara (Value)"] - df["anode_pressure_drop_bar"]    

df["pressure_Ain_Cout"] = df["pressure_anode_in_bara (Value)"] - df["pressure_cathode_out_bara"]
df["pressure_Aout_Cin"] = df["pressure_anode_out_bara"] - df["pressure_cathode_in_bara (Value)"]

#filtered_di = filter_data(df,0, True)
#filtered_dj = filter_data(df,40, True)
#filtered_df = filter_data(df,80, True)
#filtered_dg = filter_data(df,100, True)
filtered_dh = filter_data(df,120, True)

#correct compressor_massflow if compressor map was None:
#filtered_df["Compressor Corrected Air Flow (g/s)"] =  filtered_df["Compressor Corrected Air Flow (g/s)"]

#filtered_df = filtered_df[filtered_df["current_A (Value)"] <= 600]

#If you want to use the mean and std of the data, use this:
#df_mean, df_std = condense_data(filtered_df)
#dg_mean, dg_std = condense_data(filtered_dg)
#dh_mean, dh_std = condense_data(filtered_dh)

#If you want to use the median and IQR of the data, use this:
#di_mean, di_std = condense_data_median_IQR(filtered_di)
#dj_mean, dj_std = condense_data_median_IQR(filtered_dj)
#df_mean, df_std = condense_data_median_IQR(filtered_df)
#dg_mean, dg_std = condense_data_median_IQR(filtered_dg)
dh_mean, dh_std = condense_data_median_IQR(filtered_dh)

#dataset = [[di_mean, di_std],[dh_mean, dh_std]]#,[dj_mean, dj_std]
dataset = [#[di_mean, di_std],
           #[dj_mean, dj_std],
           #[df_mean, df_std],
           #[dg_mean, dg_std],
           [dh_mean, dh_std],
           ]#

use_error_bars = True
xmax = 660

#save the created dataframes to csv:
#round to 2 digits:
#df_mean = df_mean.round(2)
#df_mean.to_csv(r"S:\01_Python\01_TOS\14_ Refined_Stack_Operating_Limits_Crossflow\median_data_plotted.csv", index=False)
#dg_mean.to_csv(r"S:\01_Python\01_TOS\14_ Refined_Stack_Operating_Limits_Crossflow\median_data_plotted.csv", index=False)
#dh_mean.round(2).to_csv(r"S:\01_Python\01_TOS\14_ Refined_Stack_Operating_Limits_Crossflow\median_data_plotted.csv", index=False)

# %% Plot the anode pressure in and outs

for data, std in dataset:
    # Extract relevant columns from the filtered data
    x = data['current_A (Value)']
    y = data[["pressure_anode_out_bara",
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
    
    
    ax1.plot(x, y["pressure_anode_out_bara"], label='Anode out', color='tab:blue', linewidth=2, zorder=0, linestyle = "--")
    ax1.scatter(x, y["pressure_anode_out_bara"], 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    
    annotate_data(ax1, x, y["pressure_anode_out_bara"], 
                  data['System Power (kW)'],"tab:blue", "tab:blue", -1)
    
    if use_error_bars:
        add_errorbars(ax1, data, std, "current_A (Value)", "pressure_anode_in_bara (Value)")
        add_errorbars(ax1, data, std, "current_A (Value)", "pressure_anode_out_bara")
        
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    #sc1.set_clim(20, 140)
    
    plt.locator_params(axis='x', nbins=16)
    plt.locator_params(axis='y', nbins=24)
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Anode in and out pressure at FL {flight_level}, ")#{recup}")
    #ax1.set_xlim([0,650])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_xlabel("Current [A]")
    ax1.set_ylabel("Pressure [bara]")

    # Add legends for both axes
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_ylim([1.0,3.2])
    ax1.set_xlim([0,xmax])
    # Title and layout adjustments
    #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
    #fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
    #fig.subplots_adjust(right=1.2)
    plt.show()
    plt.close(fig)
# %% Plot the cathode pressure in and outs

for data, std in dataset:
    # Extract relevant columns from the filtered data
    x = data['current_A (Value)']
    y = data[["pressure_cathode_in_bara (Value)",
              "pressure_cathode_out_bara"]]
    
    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot
    ax1.plot(x, y["pressure_cathode_in_bara (Value)"], label='Cathode in', color='k', linewidth=2, zorder=0)
    sc1 = ax1.scatter(x, y["pressure_cathode_in_bara (Value)"], 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    
    annotate_data(ax1, x, y["pressure_cathode_in_bara (Value)"], 
                  data['System Power (kW)'], "k", "k", 1)
    
    
    ax1.plot(x, y["pressure_cathode_out_bara"], label='Cathode out', color='tab:blue', linewidth=2, zorder=0, linestyle = "--")
    ax1.scatter(x, y["pressure_cathode_out_bara"], 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    annotate_data(ax1, x, y["pressure_cathode_out_bara"], 
                  data['System Power (kW)'],"tab:blue", "tab:blue", -1)
    
    if use_error_bars:
        add_errorbars(ax1, data, std, "current_A (Value)", "pressure_cathode_in_bara (Value)")
        add_errorbars(ax1, data, std, "current_A (Value)", "pressure_cathode_out_bara")
        
    # Add colorbar

    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    #sc1.set_clim(20, 140)
    
    plt.locator_params(axis='x', nbins=16)
    plt.locator_params(axis='y', nbins=24)
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Cathode in and out pressure at FL {flight_level}")
    ax1.set_xlim([0,xmax])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_xlabel("Current [A]")
    ax1.set_ylabel("Pressure [bara]")

    # Add legends for both axes
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_ylim([0.8,3.3])
    # Title and layout adjustments
    #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
    #fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
    #fig.subplots_adjust(right=1.2)
    plt.show()   
    plt.close(fig)
    
# %% Plot the pressure drop for anode and cathode: 

for data, std in dataset:
    # Extract relevant columns
    x = data['current_A (Value)']
    y_anode = data["anode_pressure_drop_bar"]
    y_cathode = data["cathode_pressure_drop_bar"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_anode, label='Anode Pressure Drop', color='k', linewidth=2, zorder=0)
    ax1.plot(x, y_cathode, label='Cathode Pressure Drop', color='tab:blue', linewidth=2, zorder=0, linestyle = "--")

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_anode, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    sc2 = ax1.scatter(x, y_cathode, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    
    if use_error_bars:
        add_errorbars(ax1, data, std, "current_A (Value)", 'anode_pressure_drop_bar')
        add_errorbars(ax1, data, std, "current_A (Value)", 'cathode_pressure_drop_bar')
    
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
    ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(13))

    # Titles and labels
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Anode & Cathode Pressure Drop at FL {flight_level}", fontsize=14)
    ax1.set_xlabel("Current [A]", fontsize=12)
    ax1.set_ylabel("Pressure Drop [bar]", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_ylim([0, 0.3])
    ax1.set_xlim([0, xmax])
    # Improve layout
    fig.tight_layout()
    plt.show()
    plt.close(fig)
# %% Plot cathode massflow over current  

for data, std in dataset:
    # Extract relevant columns
    x = data['current_A (Value)']
    #y_anode = data["anode_pressure_drop_bar"]
    y_cathode = data["Compressor Corrected Air Flow (g/s)"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    #ax1.plot(x, y_anode, label='Anode Pressure Drop', color='k', linewidth=2, zorder=0)
    ax1.plot(x, y_cathode, label='Compressor Corrected Air Flow (g/s)', color='k', linewidth=2, zorder=0)

    # Scatter plots with color coding
    #sc1 = ax1.scatter(x, y_anode, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    sc2 = ax1.scatter(x, y_cathode, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')

    if use_error_bars:
        add_errorbars(ax1, data, std, "current_A (Value)", 'Compressor Corrected Air Flow (g/s)')
    
    # Add colorbar
    cbar = plt.colorbar(sc2, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    sc2.set_clim(20, 140)
    
    # Add annotations with connecting lines
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 0.02 * y_cathode.max()  # Adjust offset dynamically

        # Cathode annotation
        ax1.annotate(power_val, (x.iloc[i], y_cathode.iloc[i] + y_offset),
                     textcoords="offset points", xytext=(0, 10), ha='center', fontsize=10, color='k',
                     bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
                     arrowprops=dict(arrowstyle='-', color='k', linewidth=0.8))

    # Adjust tick density
    ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(13))

    # Titles and labels
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Cathode corrected massflow FL {flight_level}", fontsize=14)
    ax1.set_xlabel("Current [A]", fontsize=12)
    ax1.set_ylabel("Corrected Massflog [g/s]", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_ylim([0, 2*120])
    ax1.set_xlim([0, xmax])
    # Improve layout
    fig.tight_layout()
    plt.show()
    plt.close(fig)
# %% Plot the pressure difference between Anode and cathode ins and outs 

for data, std in dataset:
    # Extract relevant columns
    x = data['current_A (Value)']
    
    y_1 = data["pressure_Ain_Cout"]
    y_2 = data["pressure_Aout_Cin"]
    
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_1, label='Anode_IN - Cathode_OUT', color='k', linewidth=2, zorder=0)
    ax1.plot(x, y_2, label='Anode_OUT - Cathode_IN', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    
    if use_error_bars:
        add_errorbars(ax1, data, std, "current_A (Value)", 'pressure_Ain_Cout')
        add_errorbars(ax1, data, std, "current_A (Value)", 'pressure_Aout_Cin')
        
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    sc1.set_clim(20, 140)
    
    # Add annotations with connecting lines dynamically
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 0.1 * abs(max(y_1.max(), y_2.max()))  # Scaled offset for better spacing
    
        # Determine which function is on top
        if y_1.iloc[i] > y_2.iloc[i]:
            y1_text_pos = y_1.iloc[i] + y_offset  # Above y1
            y2_text_pos = y_2.iloc[i] - y_offset  # Below y2
        else:
            y1_text_pos = y_1.iloc[i] - y_offset  # Below y1
            y2_text_pos = y_2.iloc[i] + y_offset  # Above y2
    
        # y1 annotation
        ax1.annotate(power_val, (x.iloc[i], y1_text_pos),
                     textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                     bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
                     arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
    
        # y2 annotation
        ax1.annotate(power_val, (x.iloc[i], y2_text_pos),
                     textcoords="offset points", xytext=(0, -10), ha='center', fontsize=10, color='tab:blue',
                     bbox=dict(facecolor='white', edgecolor='blue', boxstyle='round,pad=0.3'),
                     arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
        
        
    #ax1.hlines(0, 0, 600, 'k')
    ax1.hlines(0.550, 0, 600, 'tab:red', "--")
    ax1.hlines(-0.550, 0, 600, 'tab:red', "--")
    
    # Adjust tick density
    ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(23))

    # Titles and labels
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Pressure difference between Anode and Cathode in and outputs FL {flight_level}", fontsize=14)
    ax1.set_xlabel("Current [A]", fontsize=12)
    ax1.set_ylabel("Pressure [bar]", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='lower left', fontsize=12)
    ax1.set_xlim([0, xmax])
    ax1.set_ylim([-0.65, 0.65])
    # Improve layout
    fig.tight_layout()
    plt.show()
    plt.close(fig)

#%% Slop Plot of Felix & Flade
net_power_wanted = 135

for df, std in dataset:

    minanode =  (df["pressure_anode_in_bara (Value)"] - df["anode_pressure_drop_bar"]).min()
    mincathode = (df["pressure_cathode_in_bara (Value)"] - df["cathode_pressure_drop_bar"]).min()
    ymin = min(minanode,mincathode)-0.1
    
    minanode =  (df["pressure_anode_in_bara (Value)"]).max()
    mincathode = (df["pressure_cathode_in_bara (Value)"]).max()
    ymax = max(minanode,mincathode)+0.1
    
    for _, data in df.iterrows():  # Loop through each row
        # Extract pressure values
        A_in  = data["pressure_anode_in_bara (Value)"]
        A_out = A_in - data["anode_pressure_drop_bar"]
        C_in  = data["pressure_cathode_in_bara (Value)"]
        C_out = C_in - data["cathode_pressure_drop_bar"]
        name = data["Power Constraint (kW)"]
        flight_level = data["Flight Level (100x ft)"]
        recup = "w/o recuperator" if data["recuperator_(t/f)"] == False  else "w/ recuperator"
        # Create figure and axis
        fig, ax = plt.subplots(figsize=(5, 5), dpi=300)

        # Plot points and connect them
        ax.plot([0, 1], [A_out, A_in], 'o-', color='tab:blue', label="A*")  
        ax.plot([0, 1], [C_in, C_out], 'o-', color='tab:orange', label="C*")  

        # Add horizontal lines
        ax.plot([-0.25, 0], [C_in, C_in], '-', color='tab:orange')  
        ax.plot([-0.25, 0], [A_out, A_out], '-', color='tab:blue')  
        ax.plot([1, 1.25], [A_in, A_in], '-', color='tab:blue')  
        ax.plot([1, 1.25], [C_out, C_out], '-', color='tab:orange')  

        # Set axis limits and make them black
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(ymin, ymax)
        #ax.set_ylim(min(C_out, A_out) - 0.1, max(A_in, C_in) + 0.1)

        for spine in ax.spines.values():
            spine.set_color('black')

        # Add labels with bounding boxes
        bbox_props = dict(boxstyle="round,pad=0.3", edgecolor="black", facecolor="white")

        ax.text(-0.2, C_in, "C_in", va='center', ha='left', color='tab:orange', fontsize=10, bbox=bbox_props)
        ax.text(-0.2, A_out, "A_out", va='center', ha='left', color='tab:blue', fontsize=10, bbox=bbox_props)
        ax.text(1.22, A_in, "A_in", va='center', ha='right', color='tab:blue', fontsize=10, bbox=bbox_props)
        ax.text(1.22, C_out, "C_out", va='center', ha='right', color='tab:orange', fontsize=10, bbox=bbox_props)

        # Labels, grid, and layout
        ax.set_ylabel("Pressure [bara]")
        ax.set_title(f"Stack Crossflow Pressures at {name} kW, FL {flight_level}, {recup} ")
        ax.set_xticks([])
        ax.yaxis.set_tick_params(pad=0)

        ax.grid(visible=True, which='major', color='black', linestyle='-')
        #ax.grid(visible=True, which='minor', color='gray', linestyle='--')
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.025))
        
        
        fig.tight_layout()
        #plt.show()
        #plt.close(fig)
    
# %% Plot the Cathode massflow:  

for df, std in dataset:
    # Extract relevant columns
    x = data['current_A (Value)']
    y_1 = data["Cathode Total Airflow (g/s)"]
    #y_2 = anode_out - data["pressure_cathode_in_bara (Value)"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_1, label='Cathode Total Airflow (g/s)', color='k', linewidth=2, zorder=0)
    #ax1.plot(x, y_2, label='Anode_OUT - Cathode_IN', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    #sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')

    if use_error_bars:
        add_errorbars(ax1, data, std, "current_A (Value)", 'Cathode Total Airflow (g/s)')
        
        
        
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    sc1.set_clim(20, 140)
    
    # Add annotations with connecting lines dynamically
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 5  # Scaled offset for better spacing
    
        ax1.annotate(power_val, (x.iloc[i], y_1.iloc[i] + y_offset),
                     textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                     bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
                     arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
    
        
    #plt.hlines(0, 0, 600, 'k')
    # Adjust tick density
    ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(21))

    # Titles and labels
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"FL {flight_level}", fontsize=14)
    ax1.set_xlabel("Current [A]", fontsize=12)
    ax1.set_ylabel("Massflow [g/s]", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_xlim([0, xmax])
    #ax1.set_ylim([-0.550, 0.65])
    # Improve layout
    fig.tight_layout()
    plt.show()    
    plt.close(fig)
    

# %% Plot the compressor maps with and without recup:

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

    def plot_compressor_map_with_operating_points(self, operating_points, std):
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
        operating_points = operating_points.sort_values(by='Compressor Corrected Air Flow (g/s)')
        
        # Add a line plot connecting the operating points
        ax1.plot(
            operating_points['Compressor Corrected Air Flow (g/s)'],
            operating_points['Compressor Pressure Ratio (-)'],
            color='k',
            linewidth=2,
            linestyle='-',
            zorder = 1
            #label='Operating Point Connection'
        )
        
        # Plot the operating points
        scatter = ax1.scatter(
            operating_points['Compressor Corrected Air Flow (g/s)'],
            operating_points['Compressor Pressure Ratio (-)'],
            c=operating_points['System Power (kW)'],
            cmap='jet',
            edgecolor='black',
            s=120,
            alpha=1,
            label='Operating Points',
            zorder = 2
        )
        plt.colorbar(scatter, label="System Power (kW)", ticks=np.linspace(10, 150, 15))
        
        # Add annotations with connecting lines dynamically
        x = operating_points['Compressor Corrected Air Flow (g/s)']
        y_1 = operating_points['Compressor Pressure Ratio (-)']
        
        if use_error_bars:
            add_errorbars(ax1, operating_points, std,'Compressor Corrected Air Flow (g/s)','Compressor Pressure Ratio (-)')
            add_errorbars(ax1, operating_points, std,'Compressor Corrected Air Flow (g/s)','Compressor Pressure Ratio (-)',orientation="horizontal")
            
        system_power = operating_points['System Power (kW)']
        for i in range(len(x)):
            power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
            y_offset = 1  # Scaled offset for better spacing
        
            # y1 annotation
            plt.annotate(power_val, (x.iloc[i], y_1.iloc[i] + y_offset),
                         textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                         bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
                         arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
        
        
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
        flight_level = operating_points["Flight Level (100x ft)"].iloc[0]
        plt.title(f"Compressor Map at FL {flight_level}")
        plt.tight_layout()

        # Display the plot
        plt.show()
        plt.close(fig)


# Instantiate the Compressor_Parameters class
compressor_params = Compressor_Parameters()

# Plot the compressor map with the filtered operating points
for data, std in dataset:
    compressor_params.plot_compressor_map_with_operating_points(data, std)


# %% extract experiment: 
    
# data = dataset[0]

# recup = True
# FL = 120
# extract = data[((df["recuperator_(t/f)"] == recup) &
#              (df["Flight Level (100x ft)"] == FL) &
#              (df["Compressor Corrected Air Flow (g/s)"].between(86,90))
#              )]   
# print(extract[["Power Constraint (kW)","stoich_cathode (Value)","Compressor Corrected Air Flow (g/s)"]])
# temp = extract[["Power Constraint (kW)","current_A (Value)","stoich_cathode (Value)","Compressor Corrected Air Flow (g/s)","Compressor Pressure Ratio (-)"]]
# %% Plot the Cathode stoich

for data, std in dataset:
    # Extract relevant columns
    x = data['current_A (Value)']
    y_1 = data["stoich_cathode (Value)"]
    #y_2 = anode_out - data["pressure_cathode_in_bara (Value)"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_1, label='stoich_cathode (Value)', color='k', linewidth=2, zorder=0)
    #ax1.plot(x, y_2, label='Anode_OUT - Cathode_IN', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    #sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')

    if use_error_bars:
        add_errorbars(ax1, data, std,'current_A (Value)',"stoich_cathode (Value)")
       
        
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    sc1.set_clim(20, 140)
    
    # Add annotations with connecting lines dynamically
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 0.2  # Scaled offset for better spacing
    
        # y1 annotation
        ax1.annotate(power_val, (x.iloc[i], y_1.iloc[i]+y_offset),
                     textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                     bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
                     arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
    
        # y2 annotation
        # ax1.annotate(power_val, (x.iloc[i], y2_text_pos),
        #              textcoords="offset points", xytext=(0, -10), ha='center', fontsize=10, color='tab:blue',
        #              bbox=dict(facecolor='white', edgecolor='blue', boxstyle='round,pad=0.3'),
        #              arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
        
        
    #plt.hlines(0, 0, 600, 'k')
    # Adjust tick density
    ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(21))

    # Titles and labels
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Cathode Stoichiometry at FL {flight_level}", fontsize=14)
    ax1.set_xlabel("Current [A]", fontsize=12)
    ax1.set_ylabel("Stoichiometry", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper right', fontsize=12)
    ax1.set_xlim([0, xmax])
    ax1.set_ylim([1, 4.5])
    # Improve layout
    fig.tight_layout()
    plt.show()    
    plt.close(fig)    
  
# %% Plot the Anode stoich

for df, std in dataset:
    # Extract relevant columns
    x = data['current_A (Value)']
    y_1 = data["stoich_anode (Value)"]
    #y_2 = anode_out - data["pressure_cathode_in_bara (Value)"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_1, label='stoich_anode (Value)', color='k', linewidth=2, zorder=0)
    #ax1.plot(x, y_2, label='Anode_OUT - Cathode_IN', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    #sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    
    if use_error_bars:
        add_errorbars(ax1, df, std,'current_A (Value)',"stoich_anode (Value)")
       
        
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    sc1.set_clim(20, 140)
    
    # Add annotations with connecting lines dynamically
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 0.2  # Scaled offset for better spacing
    
        # y1 annotation
        ax1.annotate(power_val, (x.iloc[i], y_1.iloc[i]+y_offset),
                     textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                     bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
                     arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
    
        # y2 annotation
        # ax1.annotate(power_val, (x.iloc[i], y2_text_pos),
        #              textcoords="offset points", xytext=(0, -10), ha='center', fontsize=10, color='tab:blue',
        #              bbox=dict(facecolor='white', edgecolor='blue', boxstyle='round,pad=0.3'),
        #              arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
        
        
    #plt.hlines(0, 0, 600, 'k')
    # Adjust tick density
    ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(21))

    # Titles and labels
    flight_level = df["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Anode Stoichiometry at FL {flight_level}", fontsize=14)
    ax1.set_xlabel("Current [A]", fontsize=12)
    ax1.set_ylabel("Stoichiometry", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper right', fontsize=12)
    ax1.set_xlim([0, xmax])
    ax1.set_ylim([1, 4.5])
    # Improve layout
    fig.tight_layout()
    plt.show()    
    plt.close(fig)     
# %% Plot the Compressor and turbine Power

for df, std in dataset:
    # Extract relevant columns
    x = data['current_A (Value)']
    y_1 = data["compressor_shaft_power_kW"]
    y_2 = data["turbine_shaft_power_kW"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_1, label='compressor_shaft_power_kW', color='k', linewidth=2, zorder=0)
    ax1.plot(x, y_2, label='turbine_shaft_power_kW', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    
    if use_error_bars:
        add_errorbars(ax1, df, std,'current_A (Value)',"compressor_shaft_power_kW")
        add_errorbars(ax1, df, std,'current_A (Value)',"turbine_shaft_power_kW")
        
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    sc1.set_clim(20, 140)
    
    # Add annotations with connecting lines dynamically
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 0.1 * abs(max(y_1.max(), y_2.max()))  # Scaled offset for better spacing
    
        # Determine which function is on top
        if y_1.iloc[i] > y_2.iloc[i]:
            y1_text_pos = y_1.iloc[i] + y_offset  # Above y1
            y2_text_pos = y_2.iloc[i] - y_offset  # Below y2
        else:
            y1_text_pos = y_1.iloc[i] - y_offset  # Below y1
            y2_text_pos = y_2.iloc[i] + y_offset  # Above y2
    
        # y1 annotation
        ax1.annotate(power_val, (x.iloc[i], y1_text_pos),
                     textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                     bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
                     arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
    
        # y2 annotation
        ax1.annotate(power_val, (x.iloc[i], y2_text_pos),
                      textcoords="offset points", xytext=(0, -10), ha='center', fontsize=10, color='tab:blue',
                      bbox=dict(facecolor='white', edgecolor='blue', boxstyle='round,pad=0.3'),
                      arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
        
        
    #plt.hlines(0, 0, 600, 'k')
    # Adjust tick density
    ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(21))

    # Titles and labels
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"Compressor and Turbine Shaft Powers at FL {flight_level}", fontsize=14)
    ax1.set_xlabel("Current [A]", fontsize=12)
    ax1.set_ylabel("Power [kw]", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_xlim([0, xmax])
    #ax1.set_ylim([0, 16])
    # Improve layout
    fig.tight_layout()
    plt.show()    
    plt.close(fig)    
       
# %%  System efficiency vs Net power "Flade" plot 

for data, std in dataset:
    # Extract relevant columns
    x = data['current_A (Value)']
    y_1 = data["system_efficiency"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_1, label='system_efficiency', color='k', linewidth=2, zorder=0)
    #ax1.plot(x, y_2, label='turbine_shaft_power_kW', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    #sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    
    if use_error_bars:
        add_errorbars(ax1, data, std,'current_A (Value)',"system_efficiency")
          
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    sc1.set_clim(20, 140)
    
    # Add annotations with connecting lines dynamically
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 0.009 # Scaled offset for better spacing
    
        #y1 annotation
        ax1.annotate(power_val, (x.iloc[i], y_1.iloc[i] + y_offset),
                      textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                      bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
                      arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
    
        
    #plt.hlines(0, 0, 600, 'k')
    # Adjust tick density
    ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(21))

    # Titles and labels
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"at FL {flight_level}", fontsize=14)
    ax1.set_xlabel("Current [A]", fontsize=12)
    ax1.set_ylabel("system_efficiency", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.set_xlim([0, xmax])
    ax1.set_ylim([0.40, .53])
    # Improve layout
    fig.tight_layout()
    plt.show()    
    plt.close(fig)      

# %%  H2 consumption vs Net power "Flade" plot 

for data, std in dataset:
    # Extract relevant columns
    x = data['System Power (kW)']
    y_1 = data["Hydrogen Supply Rate (g/s)"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_1, label='Hydrogen Supply Rate (g/s)', color='k', linewidth=2, zorder=0)
    #ax1.plot(x, y_2, label='turbine_shaft_power_kW', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    #sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    
    if use_error_bars:
        add_errorbars(ax1, data, std,'System Power (kW)', "Hydrogen Supply Rate (g/s)")
          
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    sc1.set_clim(20, 140)
    
    # Add annotations with connecting lines dynamically
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 0.1 # Scaled offset for better spacing
    
        #y1 annotation
        ax1.annotate(power_val, (x.iloc[i], y_1.iloc[i] + y_offset),
                      textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                      bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
                      arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
    
        
    #plt.hlines(0, 0, 600, 'k')
    # Adjust tick density
    ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
    ax1.yaxis.set_major_locator(plt.MaxNLocator(21))

    # Titles and labels
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"at FL {flight_level}", fontsize=14)#, {recup}
    ax1.set_xlabel("System Net Power [kW]", fontsize=12)
    ax1.set_ylabel("Hydrogen Supply Rate [g/s]", fontsize=12)

    # Grid and legend
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper left', fontsize=12)
    #ax1.set_xlim([0, xmax])
    #ax1.set_ylim([0.40, .53])
    # Improve layout
    fig.tight_layout()
    plt.show()    
    plt.close(fig)
       
# %% Ana old data:
# csv_file_path = r"S:\01_Python\01_TOS\01_KW-06_HPC_vs_MPC\consolidated_20-150kW_455-455_120-120ft__1_2xIris_cstoich1_6\optimized_parameters_20-150kW_455-455_120-120ft.csv"
# df = pd.read_csv(csv_file_path)   
 
# def filter_data(df,FL,recup):
#     filtered_df = df[(df['converged (t/f)'] == True)& (df["Flight Level (100x ft)"] == FL)]# (df["recuperator_(t/f)"] == recup) &
#     return filtered_df.sort_values(by="Power Constraint (kW)")


# filtered_df = filter_data(df,120, True)
# dataset = [filtered_df]  

# #Plot under new crossflow constraint
# for data in dataset:
#     # Extract relevant columns
#     x = data['current_A (Value)']
#     cathode_out = data["pressure_cathode_in_bara (Value)"] - data["cathode_pressure_drop_bar"]
#     anode_out = data["pressure_anode_in_bara (Value)"] - data["anode_pressure_drop_bar"]
#     y_1 = data["pressure_anode_in_bara (Value)"] - cathode_out
#     y_2 = anode_out - data["pressure_cathode_in_bara (Value)"]
#     system_power = data['System Power (kW)']

#     # Create the figure and axes
#     fig, ax1 = plt.subplots(figsize=(12, 8))

#     # Plot lines
#     ax1.plot(x, y_1, label='Anode_In - Cathode_OUT', color='k', linewidth=2, zorder=0)
#     ax1.plot(x, y_2, label='Anode_OUT - Cathode_IN', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

#     # Scatter plots with color coding
#     sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
#     sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')

#     # Add colorbar
#     cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
#     cbar.ax.tick_params(labelsize=12)
#     sc1.set_clim(20, 140)
    
#     # Add annotations with connecting lines dynamically
#     for i in range(len(x)):
#         power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
#         y_offset = 0.1 * abs(max(y_1.max(), y_2.max()))  # Scaled offset for better spacing
    
#         # Determine which function is on top
#         if y_1.iloc[i] > y_2.iloc[i]:
#             y1_text_pos = y_1.iloc[i] + y_offset  # Above y1
#             y2_text_pos = y_2.iloc[i] - y_offset  # Below y2
#         else:
#             y1_text_pos = y_1.iloc[i] - y_offset  # Below y1
#             y2_text_pos = y_2.iloc[i] + y_offset  # Above y2
    
#         # y1 annotation
#         ax1.annotate(power_val, (x.iloc[i], y1_text_pos),
#                      textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
#                      bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
#                      arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
    
#         # y2 annotation
#         ax1.annotate(power_val, (x.iloc[i], y2_text_pos),
#                      textcoords="offset points", xytext=(0, -10), ha='center', fontsize=10, color='tab:blue',
#                      bbox=dict(facecolor='white', edgecolor='blue', boxstyle='round,pad=0.3'),
#                      arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
        
        
#     ax1.hlines(0, 0, 600, 'k')
#     ax1.hlines(0.550, 0, 600, 'tab:red', "--")
#     ax1.hlines(-0.550, 0, 600, 'tab:red', "--")
    
#     # Adjust tick density
#     ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
#     ax1.yaxis.set_major_locator(plt.MaxNLocator(23))

#     # Titles and labels
#     flight_level = data["Flight Level (100x ft)"].iloc[0]
#     #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
#     #plt.title(f"Pressure difference between Anode and Cathode in and outputs FL {flight_level}, {recup}", fontsize=14)
#     ax1.set_xlabel("Current [A]", fontsize=12)
#     ax1.set_ylabel("Pressure [bar]", fontsize=12)

#     # Grid and legend
#     ax1.grid(True, linestyle='--', alpha=0.6)
#     ax1.legend(loc='lower left', fontsize=12)
#     ax1.set_xlim([0, 600])
#     ax1.set_ylim([-0.65, 0.65])
#     # Improve layout
#     fig.tight_layout()
#     plt.show()
#     plt.close(fig)    

    
# # Plot under old constraint:
# for data in dataset:
#     # Extract relevant columns
#     x = data['current_A (Value)']
#     cathode_out = data["pressure_cathode_in_bara (Value)"] - data["cathode_pressure_drop_bar"]
#     anode_out = data["pressure_anode_in_bara (Value)"] - data["anode_pressure_drop_bar"]
#     y_1 = data["pressure_anode_in_bara (Value)"] - data["pressure_cathode_in_bara (Value)"]
#     y_2 = anode_out - cathode_out
#     system_power = data['System Power (kW)']

#     # Create the figure and axes
#     fig, ax1 = plt.subplots(figsize=(12, 8))

#     # Plot lines
#     ax1.plot(x, y_1, label='Anode_In - Cathode_OUT', color='k', linewidth=2, zorder=0)
#     ax1.plot(x, y_2, label='Anode_OUT - Cathode_IN', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

#     # Scatter plots with color coding
#     sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
#     sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')

#     # Add colorbar
#     cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
#     cbar.ax.tick_params(labelsize=12)
#     sc1.set_clim(20, 140)
    
#     # Add annotations with connecting lines dynamically
#     for i in range(len(x)):
#         power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
#         y_offset = 0.1 * abs(max(y_1.max(), y_2.max()))  # Scaled offset for better spacing
    
#         # Determine which function is on top
#         if y_1.iloc[i] > y_2.iloc[i]:
#             y1_text_pos = y_1.iloc[i] + y_offset  # Above y1
#             y2_text_pos = y_2.iloc[i] - y_offset  # Below y2
#         else:
#             y1_text_pos = y_1.iloc[i] - y_offset  # Below y1
#             y2_text_pos = y_2.iloc[i] + y_offset  # Above y2
    
#         # y1 annotation
#         ax1.annotate(power_val, (x.iloc[i], y1_text_pos),
#                      textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
#                      bbox=dict(facecolor='white', edgecolor='k', boxstyle='round,pad=0.3'),
#                      arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
    
#         # y2 annotation
#         ax1.annotate(power_val, (x.iloc[i], y2_text_pos),
#                      textcoords="offset points", xytext=(0, -10), ha='center', fontsize=10, color='tab:blue',
#                      bbox=dict(facecolor='white', edgecolor='blue', boxstyle='round,pad=0.3'),
#                      arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
        
        
#     ax1.hlines(0, 0, 600, 'k')
#     ax1.hlines(0.550, 0, 600, 'tab:red', "--")
#     ax1.hlines(-0.550, 0, 600, 'tab:red', "--")
    
#     # Adjust tick density
#     ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
#     ax1.yaxis.set_major_locator(plt.MaxNLocator(23))

#     # Titles and labels
#     flight_level = data["Flight Level (100x ft)"].iloc[0]
#     #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
#     #plt.title(f"Pressure difference between Anode and Cathode in and outputs FL {flight_level}, {recup}", fontsize=14)
#     ax1.set_xlabel("Current [A]", fontsize=12)
#     ax1.set_ylabel("Pressure [bar]", fontsize=12)

#     # Grid and legend
#     ax1.grid(True, linestyle='--', alpha=0.6)
#     ax1.legend(loc='lower left', fontsize=12)
#     ax1.set_xlim([0, 600])
#     ax1.set_ylim([-0.65, 0.65])
#     # Improve layout
#     fig.tight_layout()
#     plt.show()
#     plt.close(fig)       
   
    
   
    
   
    
   
    
   
    
    
# %% Histogram of data in a power sweep
# Define the flight levels and recuperator condition
flight_levels = [80, 100, 120]
recup = True  # Example recuperator condition

# Iterate over each flight level
for flight_level in flight_levels:
    # Filter the original dataframe for the current flight level and conditions
    filtered_original_df = df[(df["Flight Level (100x ft)"] == flight_level) & (df["recuperator_(t/f)"] == recup)]

    # Iterate over the dataset (converged data) and compare to the original filtered dataframe
    for data, std in dataset:
        # Define the column of interest
        y_col = "Power Constraint (kW)"

        # Extract Series
        y_data = data[y_col]  # Converged data
        y_original = filtered_original_df[y_col]  # All simulated data

        # Value counts for both: converged and all simulated
        count_data = y_data.value_counts().sort_index()
        count_original = y_original.value_counts().sort_index()

        # Align indices (bar positions)
        all_indices = count_data.index.union(count_original.index).sort_values()
        count_data = count_data.reindex(all_indices, fill_value=0)
        count_original = count_original.reindex(all_indices, fill_value=0)

        # Plot
        fig, ax = plt.subplots(figsize=(12, 8))

        bar_width = 1.5
        ax.bar(
            all_indices,
            count_data.values,
            width=bar_width,
            color="#4C72B0",  # Blue
            edgecolor='black',
            alpha=1,
            align='center',
            label="Converged Points"
        )

        ax.bar(
            all_indices + 2,  # Offset for better visibility
            count_original.values,
            width=bar_width,
            color="#DD8452",  # Orange
            edgecolor='black',
            alpha=1,
            align='center',
            label="Simulated Points"
        )

        # Horizontal line at y=40 (optional)
        ax.axhline(y=40, color='gray', linestyle='--', linewidth=1.5)

        # Legend with convergence fraction
        converged_frac = len(y_data) / len(y_original) if len(y_original) > 0 else 0
        legend_title = f"Convergence Rate: {converged_frac:.1%}"
        ax.legend(title=legend_title, fontsize=12, title_fontsize=12)

        # Title and axes
        title = f"Power Constraint Distribution at FL {flight_level}, {'w/ recuperator' if recup else 'w/o recuperator'}"
        ax.set_title(title, fontsize=14)

        ax.set_xlabel("Power Constraint [kW]", fontsize=13)
        ax.set_ylabel("Count", fontsize=13)
        ax.tick_params(axis='both', labelsize=11)

        ax.set_ylim(0, max(count_original.max(), 40) * 1.2)
        ax.grid(True, linestyle='--', alpha=0.5, zorder=0)

        plt.tight_layout()
        plt.show()
        plt.close(fig)




































# %% System eff 2 datasets 1 plot

# big run over weekend: IRIS, regular, FL120 
#csv_file_path_regular = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_120-120ft__4\optimized_parameters_40-160kW_455-455_120-120ft.csv"
csv_file_path_regular = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_120-120ft__10\optimized_parameters_40-160kW_455-455_120-120ft.csv"

# Process the data:
df = pd.read_csv(csv_file_path_regular)    
filtered_df = filter_data(df,120, True)

#Big run: IRIS, accepted, FL120
#csv_file_path_accepted =r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_120-120ft__8\optimized_parameters_40-160kW_455-455_120-120ft.csv"
csv_file_path_accepted = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_120-120ft__9\optimized_parameters_40-160kW_455-455_120-120ft.csv"


# Process the data:
dg = pd.read_csv(csv_file_path_accepted)    
filtered_dg = filter_data(dg,120, True)

df_mean, df_std = condense_data(filtered_df) #regular
dg_mean, dg_std = condense_data(filtered_dg) #accepted
dataset = [[df_mean, df_std], [dg_mean, dg_std]]

styles = [["k","regular","-",-1],["tab:blue","accepted","--",1]]
# Create the figure and axes
fig, ax1 = plt.subplots(figsize=(12, 8))

for (data, std), (color, label, linestyle, sign) in zip(dataset, styles):
    x = data['current_A (Value)']
    y_1 = data["system_efficiency"]
    #y_2 = data["turbine_shaft_power_kW"]
    system_power = data['System Power (kW)']

    # Create the figure and axes
    #fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot lines
    ax1.plot(x, y_1, label=f'{label} operation', color=color, linewidth=2, zorder=0, linestyle = linestyle)
    #ax1.plot(x, y_2, label='turbine_shaft_power_kW', linestyle  = '--', color='tab:blue', linewidth=2, zorder=0)

    # Scatter plots with color coding
    sc1 = ax1.scatter(x, y_1, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    #sc2 = ax1.scatter(x, y_2, linewidth=1, zorder=1, c=system_power, cmap='jet', s=120, edgecolor='black')
    
    if use_error_bars:
        add_errorbars(ax1, data, std,'current_A (Value)',"system_efficiency")
          

    
    #Add annotations with connecting lines dynamically
    for i in range(len(x)):
        power_val = f"{system_power.iloc[i]:.1f}"  # Format to 1 decimal place
        y_offset = 0.004 # Scaled offset for better spacing
    
    
        #y1 annotation
        ax1.annotate(power_val, (x.iloc[i], y_1.iloc[i]+sign*y_offset),
                      textcoords="offset points", xytext=(0, 5), ha='center', fontsize=10, color='k',
                      bbox=dict(facecolor='white', edgecolor=color, boxstyle='round,pad=0.3'),
                      arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))

        #y2 annotation
        # ax1.annotate(power_val, (x.iloc[i], y2_text_pos),
        #               textcoords="offset points", xytext=(0, -10), ha='center', fontsize=10, color='tab:blue',
        #               bbox=dict(facecolor='white', edgecolor='blue', boxstyle='round,pad=0.3'),
        #               arrowprops=dict(arrowstyle='-', color='blue', linewidth=0.8))
        


# Add colorbar
cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
cbar.ax.tick_params(labelsize=12)
sc1.set_clim(20, 160)
        
#plt.hlines(0, 0, 600, 'k')
# Adjust tick density
ax1.xaxis.set_major_locator(plt.MaxNLocator(21))
ax1.yaxis.set_major_locator(plt.MaxNLocator(21))

# Titles and labels
flight_level = data["Flight Level (100x ft)"].iloc[0]
recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
plt.title(f"at FL {flight_level}, {recup}", fontsize=14)
ax1.set_xlabel("Current [A]", fontsize=12)
ax1.set_ylabel("system_efficiency", fontsize=12)

# Grid and legend
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper right', fontsize=12)
ax1.set_xlim([0, 650])
ax1.set_ylim([0.42, .52])
# Improve layout
fig.tight_layout()
plt.show()    
plt.close(fig) 

# %% Violine plot of anode & cathode pressure and cathode stoich:
import seaborn as sns
import matplotlib.pyplot as plt

# Function to create violin plots for anode or cathode pressure
def plot_violin_pressure(df, y_col, title, ylabel):
    # Filter the data for 80 kW and 100 kW points
    filtered_80kW = df[df["Power Constraint (kW)"] == 80]
    filtered_100kW = df[df["Power Constraint (kW)"] == 100]

    # Combine the filtered data for plotting
    filtered_data = pd.concat([filtered_80kW, filtered_100kW])
    filtered_data["Power Constraint (kW)"] = filtered_data["Power Constraint (kW)"].astype(str)  # Convert to string for grouping

    # Create the violin plot
    fig, ax = plt.subplots(figsize=(12, 8))

    sns.violinplot(
        data=filtered_data,
        x="Power Constraint (kW)",
        y=y_col,
        inner="quartile",  # Show quartiles inside the violin
        scale="width",  # Scale violins by width
        palette=["tab:blue", "tab:orange"],  # Different colors for violins
        ax=ax
    )

    # Add scatter points for individual data points
    sns.stripplot(
        data=filtered_data,
        x="Power Constraint (kW)",
        y=y_col,
        color="black",
        size=4,
        jitter=False,  # Add jitter for better visibility
        ax=ax
    )

    # Add mean points as red X
    mean_values = filtered_data.groupby("Power Constraint (kW)")[y_col].mean()
    for power, mean in mean_values.items():
        ax.scatter(
            [power],  # Use the power constraint as the x-coordinate
            [mean],  # Use the mean value as the y-coordinate
            color="red",  # Red color for mean points
            s=100,
            label=f"{power} kW: Mean: {mean:.2f}",  # Include power and mean value in the legend
            marker="X",
            zorder=3
        )

    # Add median points as green X
    median_values = filtered_data.groupby("Power Constraint (kW)")[y_col].median()
    for power, median in median_values.items():
        ax.scatter(
            [power],  # Use the power constraint as the x-coordinate
            [median],  # Use the median value as the y-coordinate
            color="green",  # Green color for median points
            s=100,
            label=f"{power} kW: Median: {median:.2f}",  # Include power and median value in the legend
            marker="X",
            zorder=3
        )

    # Titles and labels
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Power Constraint [kW]", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    # Add legend
    ax.legend(title="Legend", fontsize=12, title_fontsize=12, loc="upper right")

    # Grid and layout
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()

    # Show the plot
    plt.show()

# Define flight levels
flight_levels = [80, 100, 120]

# Loop over flight levels and generate violin plots
for flight_level in flight_levels:
    # Filter the data for the current flight level
    filtered_df = df[df["Flight Level (100x ft)"] == flight_level]

    # Plot for anode pressure
    plot_violin_pressure(
        filtered_df,
        y_col="pressure_anode_in_bara (Value)",
        title=f"Anode Pressure Distribution at FL {flight_level}",
        ylabel="Anode Pressure [bara]"
    )

    # Plot for cathode pressure
    plot_violin_pressure(
        filtered_df,
        y_col="pressure_cathode_in_bara (Value)",
        title=f"Cathode Pressure Distribution at FL {flight_level}",
        ylabel="Cathode Pressure [bara]"
    )
    
    # Plot for cathode pressure
    plot_violin_pressure(
        filtered_df,
        y_col="stoich_cathode (Value)",
        title=f"Cathode Stoichometry Distribution at FL {flight_level}",
        ylabel="Cathode Stoichometry [-]"
    )
    
# %% manuel extraction of point for H2 mass calclation

import csv

# Prepare the dataset
dataset = [[df_mean, df_std], [dg_mean, dg_std], [dh_mean, dh_std]]

# Prepare the output data for saving to a CSV file
output_data = []

# Print header for the table
header = f"{'Flight Level':^15}{'Power (kW)':^15}{'Duration (h)':^15}{'H2 Mass (kg)':^15}"
print(header)
print("-" * 60)

# Add header to the output data
output_data.append(["Flight Level", "Power (kW)", "Duration (h)", "H2 Mass (kg)","H2 Rate (g/s)"])

for df, std in dataset:
    # Extract relevant columns for Power Constraint (kW) = 60
    power = 60
    if power in df.index:
        h2_rate_mean = df.loc[power, "Hydrogen Supply Rate (g/s)"]
        h2_rate_std = std.loc[power, "Hydrogen Supply Rate (g/s)"]
        flight_level = int(round(df.loc[power, "Flight Level (100x ft)"], 0))  # Convert to integer
    else:
        print(f"{'N/A':^15}{power:^15}{'N/A':^15}{'N/A':^15}")
        output_data.append(["N/A", power, "N/A", "N/A"])
        continue

    # Convert hydrogen supply rate from g/s to kg/h
    hydrogen_supply_rate_kg_per_h = 2 * h2_rate_mean * 3.6  # 1 g/s = 3.6 kg/h

    # Loop through each mission duration and calculate total H2 mass
    mission_durations = [1.5]  # Mission durations in hours
    for duration in mission_durations:
        total_h2_mass_kg = round(hydrogen_supply_rate_kg_per_h * duration, 1)  # Multiply by mission duration
        # Print the results in a clean, tabular format
        print(f"{flight_level:^15}{power*2:^15}{duration:^15.1f}{total_h2_mass_kg:^15.1f}{h2_rate_mean*2:^15.3f}")
        # Add the results to the output data
        output_data.append([flight_level, round(power, 0), round(duration, 1), round(total_h2_mass_kg, 1), round(h2_rate_mean, 3)])

# Save the output data to a CSV file
output_file = f"h2_mass_calculation_{power}.csv"
with open(output_file, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerows(output_data)

print(f"\nResults saved to {output_file}")

        
#save the data to a csv file
#df.to_csv(f"h2_mass_calculation_{power}.csv", index=False)



# %% Plot whatever vs current:
# pressure_anode_in_bara (Value)	
# pressure_cathode_in_bara (Value)
# temp_coolant_inlet_degC (Value)	
# temp_coolant_outlet_degC (Value)	
# stoich_cathode (Value)
# stoich_anode (Value)
#anode_pressure_drop_bar
#cathode_pressure_drop_bar
column_name= "temp_coolant_outlet_degC (Value)"

for data, std in dataset:
    flight_level = data["Flight Level (100x ft)"].iloc[0]
    # Extract relevant columns from the filtered data
    #export columns current_A and pressure_cathode_in_bara (Value) as excel file for each FL:
    data[["System Power (kW)","current_A (Value)",column_name]].round(2).to_excel(rf"S:\01_Python\01_TOS\14_ Refined_Stack_Operating_Limits_Crossflow\median_data_plotted_FL{flight_level:.0f}_{column_name}.xlsx", index=False)

    x = data['current_A (Value)']
    y = data[column_name]

    # Create the figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # Plot
    ax1.plot(x, y, label='Anode in', color='k', linewidth=2, zorder=0)
    sc1 = ax1.scatter(x, y, 
                linewidth=1, zorder=1,
                c=data['System Power (kW)'],
                cmap='jet', s=120, edgecolor='black')
    
    annotate_data(ax1, x, y, 
                  data['System Power (kW)'], "k", "k", 1)
    
    #annotate_data(ax1, x, y, 
    #              data['System Power (kW)'],"tab:blue", "tab:blue", -1)
    
    if use_error_bars:
        add_errorbars(ax1, data, std, "current_A (Value)", column_name)
        
    # Add colorbar
    cbar = plt.colorbar(sc1, ax=ax1, label="System Power (kW)", pad=0.02)
    cbar.ax.tick_params(labelsize=12)
    #sc1.set_clim(20, 140)
    
    plt.locator_params(axis='x', nbins=16)
    plt.locator_params(axis='y', nbins=24)
    
    #recup = "w/o recuperator" if data["recuperator_(t/f)"].iloc[0] == False  else "w/ recuperator"
    plt.title(f"{column_name} at FL {flight_level}")#{recup}")
    #ax1.set_xlim([0,650])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_xlabel("Current [A]")
    ax1.set_ylabel("Temperature [°C]")

    # Add legends for both axes
    #ax1.legend(loc='upper left', fontsize=12)
    ax1.set_ylim([55,75])
    ax1.set_xlim([0,xmax])
    #vertical line at 600 A
    ax1.axvline(x=600, color='tab:red', linestyle='--', linewidth=2, label='600 A')
    #red shaded area starting at 600 A
    ax1.fill_betweenx(ax1.get_ylim(), 600, xmax, color='tab:red', alpha=0.2, label='600 A limit')
    # Title and layout adjustments
    #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
    #fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
    #fig.subplots_adjust(right=1.2)
    plt.show()
    plt.close(fig)
# %%
