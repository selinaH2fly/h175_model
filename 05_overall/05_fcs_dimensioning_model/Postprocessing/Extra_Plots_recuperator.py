import pandas as pd
import matplotlib.pyplot as plt

# File path to the CSV file
csv_file_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_40-160kW_455-455_0-120ft__1\optimized_parameters_40-160kW_455-455_0-120ft.csv"
#580 A data
#csv_file_path =r"C:\dev\H175\05_overall\05_fcs_dimensioning_model\consolidated_140-140kW_455-455_0-120ft__3\optimized_parameters_140-140kW_455-455_0-120ft.csv"
# Read the CSV file into a pandas DataFrame
df = pd.read_csv(csv_file_path)




# %% turbine shaft power
import numpy as np
# Filter the data: only use rows where 'converged' is True and 'eol' is False
filtered_df = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False) & (df["recuperator_(t/f)"] == False) & (df["Power Constraint (kW)"] == 140)]
filtered_df = filtered_df.sort_values(by='Flight Level (100x ft)')
filtered_dg = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False) & (df["recuperator_(t/f)"] == True) & (df["Power Constraint (kW)"] == 140)]
filtered_dg = filtered_dg.sort_values(by='Flight Level (100x ft)')


# Extract relevant columns from the filtered data
x = filtered_df["Flight Level (100x ft)"]
y1 = filtered_df['turbine_shaft_power_kW']
y2 = filtered_dg['turbine_shaft_power_kW']
#y3 = filtered_df['pressure_cathode_in_bara (Value)']  # Add the cathode inlet pressure

# Create the figure and axes
fig, ax1 = plt.subplots(figsize=(12, 12))

# Plot Compressor Corrected Air Flow on the primary y-axis
ax1.plot(x, y2, label='Turbine Shaft Power w/ Recuperator', color='tab:blue', linewidth=2, zorder=0)
ax1.scatter(x, y2, 
            linewidth=2, zorder=1,color='tab:blue')
ax1.plot(x, y1, label='Turbine Shaft Power w/o Recuperator', color='tab:orange', linewidth=2, zorder=0)
ax1.scatter(x, y1, linewidth=2, zorder=1,color='tab:orange')

ax1.set_xlabel('Altitude (kft)', fontsize=14)
ax1.set_ylabel('Component Power [kW]', fontsize=14)
ax1.tick_params(axis='y')
ax1.grid(True, linestyle='--', alpha=0.6)

ax1.set_yticks(np.linspace(0, 22, 23))  # Adjust the number of ticks
#ax1.set_ylim(0, 35)

# Create a secondary y-axis (for Cathode Inlet Pressure)
#ax2 = ax1.twinx()
#ax2.plot(x, y3, label='Cathode Inlet Pressure', color='tab:red', linewidth=2, zorder=0)
# ax2.scatter(x, y3, linewidth=1, zorder=1,
#             c=filtered_df['System Power (kW)'],
#             cmap='jet', s=120, edgecolor='black')

# Set the label for the secondary y-axis
#ax2.set_ylabel('Cathode Inlet Pressure (Pa)', fontsize=14)
#ax2.tick_params(axis='y')

# Add colorbar
#cbar = plt.colorbar(ax2.collections[0], ax=ax2, label="System Power (kW)", ticks=np.linspace(10, 150, 15))

plt.locator_params(axis='x', nbins=16)
ax1.set_xlim([0,120])
ax1.set_ylim([7,15])
# Add legends for both axes
lines_1, labels_1 = ax1.get_legend_handles_labels()
#lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend( fontsize=12)#lines_1 + lines_2, labels_1 + labels_2, loc='upper left'


# Title and layout adjustments
#fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
fig.subplots_adjust(right=1.2)
plt.show()


# %% compressor +  turbine electrical power + current
import numpy as np
# Filter the data: only use rows where 'converged' is True and 'eol' is False
filtered_df = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False) & (df["recuperator_(t/f)"] == False) & (df["Power Constraint (kW)"] == 140)]
filtered_df = filtered_df.sort_values(by='Flight Level (100x ft)')
filtered_dg = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False) & (df["recuperator_(t/f)"] == True) & (df["Power Constraint (kW)"] == 140)]
filtered_dg = filtered_dg.sort_values(by='Flight Level (100x ft)')


# Extract relevant columns from the filtered data
x1 = filtered_df["Flight Level (100x ft)"]
x2 = filtered_dg["Flight Level (100x ft)"]
y1 = filtered_df['compressor_single_assembly_electrical_power_kW']
y2 = filtered_dg['compressor_single_assembly_electrical_power_kW']
#y3 = filtered_df['pressure_cathode_in_bara (Value)']  # Add the cathode inlet pressure

# Create the figure and axes
fig, ax1 = plt.subplots(figsize=(12, 12))

# Plot Compressor Corrected Air Flow on the primary y-axis
ax1.plot(x1, y1, label='DC Power w/o Recuperator', color='tab:orange', linewidth=2, zorder=0)
ax1.scatter(x1, y1, color='tab:orange', linewidth=2, zorder=0)
# ax1.scatter(x, y1, 
#             linewidth=1, zorder=1,
#             c=filtered_df['System Power (kW)'],
#             cmap='jet', s=120, edgecolor='black')

ax1.plot(x2, y2, label='DC Power w/ Recuperator', color='tab:blue', linewidth=2, zorder=0)
ax1.scatter(x2, y2, color='tab:blue', linewidth=2, zorder=0)
# ax1.scatter(x, y2, linewidth=1, zorder=1,
#             c=filtered_df['System Power (kW)'],
#             cmap='jet', s=120, edgecolor='black')

ax1.set_xlabel('Altitude (kft)', fontsize=14)
ax1.set_ylabel('Component Power [kW]', fontsize=14)
ax1.tick_params(axis='y')
ax1.grid(True, linestyle='--', alpha=0.6)

ax1.set_yticks(np.linspace(0, 22, 23))  # Adjust the number of ticks
#ax1.set_ylim(0, 35)

# Create a secondary y-axis (for Cathode Inlet Pressure)
# ax2 = ax1.twinx()
# y3 = filtered_df['current_A (Value)']
# y4 = filtered_dg['current_A (Value)']
# ax2.plot(x1, y3, label='Current w/o Recuperator', color='tab:orange', linewidth=2, zorder=0, linestyle='dashed')
# ax2.plot(x2, y4, label='Current w/ Recuperator', color='tab:blue', linewidth=2, zorder=0, linestyle='dashed')
        # ax2.scatter(x, y3, linewidth=1, zorder=1,
        #             c=filtered_df['System Power (kW)'],
        #             cmap='jet', s=120, edgecolor='black')
#ax2.set_yticks(np.linspace(400, 600, 21))
# Set the label for the secondary y-axis
#ax2.set_ylabel('Current [A]', fontsize=14)
#ax2.tick_params(axis="y")
# Add colorbar
#cbar = plt.colorbar(ax2.collections[0], ax=ax2, label="System Power (kW)", ticks=np.linspace(10, 150, 15))

plt.locator_params(axis='x', nbins=16)
ax1.set_xlim([0,120])
ax1.set_ylim([10,19])
# Add legends for both axes
lines_1, labels_1 = ax1.get_legend_handles_labels()
#lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1, labels_1, loc='upper left', fontsize=12)#lines_1 + lines_2, labels_1 + labels_2, loc='upper left'


# Title and layout adjustments
plt.title('TurboCompressor DC Power and Current vs. Altitude at 140 kW Net Power', fontsize=16)
fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
fig.subplots_adjust(right=1.2)
plt.show()





# %% Extract Zustandsgrößen aus component csvs:

import os
import pandas as pd

# Define the main directory
main_path = r"C:\dev\H175\05_overall\05_fcs_dimensioning_model"  # Change this to the actual path

# Define file-specific columns
file_columns = {
    "Turbine.csv": ["temperature_in_K", "temperature_out_K", "pressure_in_Pa", "pressure_out_Pa", "air_mass_flow_kg_s"],
    "Compressor.csv": ["temperature_in_K", "temperature_out_K", "pressure_in_Pa", "pressure_out_Pa", "air_mass_flow_kg_s"],
    "Intercooler.csv": ["coolant_mdot_in_kg_s", "primary_mdot_in_kg_s", "primary_p_in_Pa", "primary_p_out_Pa", 
                         "coolant_T_in_K", "coolant_T_out_K", "coolant_mdot_in_kg_s"],
    "Recuperator.csv": ["coolant_mdot_in_kg_s", "primary_mdot_in_kg_s", "primary_p_in_Pa", "primary_p_out_Pa", 
                         "coolant_T_in_K", "coolant_T_out_K", "coolant_mdot_in_kg_s"]
}

# Function to format values
def format_value(value):
    """Convert numbers to 4 decimal places, otherwise return as string."""
    try:
        return f"{float(value):.4f}"
    except ValueError:
        return value  # Return as is if not a number

# Loop through numbered experiment folders
for i in range(1, 100):  # Assuming n < 100, change if needed
    exp_folder = os.path.join(main_path, f"{i}_gpr_doe_model_optimization_experiment", "components_csv")

    if not os.path.exists(exp_folder):
        continue  # Skip if folder doesn't exist

    print(f"\n{'='*15} Experiment {i} {'='*15}")

    # Process each required CSV file
    for file, columns in file_columns.items():
        file_path = os.path.join(exp_folder, file)

        if os.path.exists(file_path):
            df = pd.read_csv(file_path)

            # Extract values or replace missing ones with (-)
            values = [f"{col}: {format_value(df[col].iloc[0])}" if col in df.columns else f"{col}: (-)" for col in columns]

            # Print the file name in the center
            print(f"\n{file.center(50, ' ')}")
            print("-" * 50)
            print("\n".join(values).center(50))
        else:
            print(f"\n{file.center(50, ' ')}")
            print("-" * 50)
            print("No data available".center(50))

# %% cathode in p with Jama Function
# import numpy as np
# vmin = 20
# vmax = 150

# #Include Plot of TOS 5.0 Jama function into this plot:
# def piecewise_function(x):
#     # First condition: 0 <= x <= 430
#     if 0 <= x <= 160:
#         return 1.15#0.013*x + 62.34#5.617e-7 * (x-240)**2 + 2.5
#     # Second condition: 430 < x <= 600
#     elif 160 <= x <= 420:
#         return (2.56-1.15)/(420-160) * (x-160) + 1.15
#     elif 420 <= x <= 601:
#         return 2.56
#     # Optional: return 0 or any other value for out-of-bound inputs
#     else:
#         return 0
    
# df2 = pd.read_csv(csv_file_path)
# # Filter the data: only use rows where 'converged' is True and 'eol' is False
# filtered_df = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False)]

# # Filter the data: only use rows where 'converged' is True, 'eol' is False, and current > 400
# #filtered_df2 = df2[(df2['converged (t/f)'] == True) & (df2['eol (t/f)'] == False)]

# # Sort the filtered DataFrame by 'System Power (kW)' to ensure orderly plots
# filtered_df = filtered_df.sort_values(by='System Power (kW)')
# #filtered_df2 = filtered_df2.sort_values(by='System Power (kW)')

# # Extract relevant columns from the filtered data
# x = filtered_df['current_A (Value)']
# y1 = filtered_df['pressure_cathode_in_bara (Value)']  # Add the cathode inlet pressure

# x2 = filtered_df['current_A (Value)']
# y2 = filtered_df['Stack_out_pressure_bara']

# # Create the figure and axes
# fig, ax1 = plt.subplots(figsize=(12, 8))

# # Plot
# ax1.plot(x, y1, label='Cathode inlet pressure', color='k', linewidth=2, zorder=0)
# ax1.scatter(x, y1, 
#             linewidth=1, zorder=1,
#             c=filtered_df['System Power (kW)'],
#             cmap='jet', s=120, edgecolor='black', vmin=vmin,vmax=vmax)

# # ax1.plot(x2, y2, label='Stack outlet pressure', color='gray', linewidth=2, zorder=0, linestyle="--")
# # ax1.scatter(x2, y2, 
# #             linewidth=1, zorder=1,
# #             c=filtered_df['System Power (kW)'],
# #             cmap='jet', s=50, edgecolor='black', vmin=vmin,vmax=vmax)

# # #include old data of TOS 5.0
# # # File path to the CSV file
# # csv_file_path_TOS5 = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_TOS_5_compact_data\FL120.csv"

# # # Read the CSV file into a pandas DataFrame
# # dg = pd.read_csv(csv_file_path_TOS5)
# # filtered_dg = dg[(dg['converged (t/f)'] == True) & (dg['eol (t/f)'] == False)]
# # # Sort the filtered DataFrame by 'System Power (kW)' to ensure orderly plots
# # filtered_dg = filtered_dg.sort_values(by='System Power (kW)')
# # x5 = filtered_dg['current_A (Value)']
# # y5 = filtered_dg['pressure_cathode_in_bara (Value)']  # Add the cathode inlet pressure

# # #ax1.plot(x5, y5, label='TOS 5.0 Cathode inlet pressure ', color='tab:green', linewidth=2, zorder=0)
# # ax1.scatter(x5, y5, 
# #             linewidth=1, zorder=0,
# #             c=filtered_dg['System Power (kW)'],
# #             cmap='jet', s=60, edgecolor='black', alpha = 0.5)



# #Old functions of TOS 5.0:
# x_range = np.linspace(x.min(), x.max(), 600)  # Create a smooth range of x values
# y_tos = [piecewise_function(x_val) for x_val in x_range]  # Apply the piecewise function
# ax1.plot(x_range, y_tos, label='TOS 5.0 Jama Function', color='tab:orange', linestyle='-', linewidth=2, zorder=0)

# # Add colorbar
# cbar = plt.colorbar(ax1.collections[0], ax=ax1, label="System Power (kW)", ticks=np.linspace(0, 150, 16))

# plt.locator_params(axis='x', nbins=16)
# plt.locator_params(axis='y', nbins=24)
# plt.title("Stack Inlet and Outlet Pressures with Iris Compressors at FL120")
# ax1.set_xlim([0,650])
# ax1.grid(True, linestyle='--', alpha=0.6)
# ax1.set_xlabel("Current [A]")
# ax1.set_ylabel("Pressure [bara]")

# # Add legends for both axes
# ax1.legend(loc='upper left', fontsize=12)

# # Title and layout adjustments
# #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
# fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
# fig.subplots_adjust(right=1.2)
# plt.show()


# %% Cathode insights high amps for two Datasets

# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np

# # Load the data from CSVs
# df1 = df  # Assuming df is already loaded
# df2 = pd.read_csv(r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_120-154kW_455-455_120-120ft__1\optimized_parameters_120-154kW_455-455_120-120ft.csv")

# # Filter the data: only use rows where 'converged' is True, 'eol' is False, and current > 400
# filtered_df1 = df1[(df1['converged (t/f)'] == True) & (df1['eol (t/f)'] == False) & (df1['current_A (Value)'] > 400)]
# filtered_df2 = df2[(df2['converged (t/f)'] == True) & (df2['eol (t/f)'] == False) & (df2['current_A (Value)'] > 400)]

# # Sort data by 'current_A (Value)'
# filtered_df1 = filtered_df1.sort_values(by='current_A (Value)')
# filtered_df2 = filtered_df2.sort_values(by='current_A (Value)')

# # Create the figure and axes
# fig, ax1 = plt.subplots(figsize=(12, 8))

# # Plot system efficiency for both datasets
# ax1.plot(filtered_df1['current_A (Value)'], filtered_df1['system_efficiency'], label='System Efficiency (Dataset 1)', color='k', linewidth=2, zorder=1)
# ax1.plot(filtered_df2['current_A (Value)'], filtered_df2['system_efficiency'], label='System Efficiency (2.7 bara)', color='k', linewidth=2, linestyle='--', zorder=0)

# # Add annotations for filtered_df1 (black above the graph)
# for _, row in filtered_df1.iterrows():
#     ax1.annotate(
#         f"{row['System Power (kW)']:.1f}",
#         xy=(row['current_A (Value)'], row['system_efficiency']),
#         xytext=(0, 20),  # Offset annotation 10 units above
#         textcoords='offset points',
#         ha='center',
#         fontsize=10,
#         color='black',
#     )

# # Add annotations for filtered_df2 (red below the graph)
# for _, row in filtered_df2.iterrows():
#     ax1.annotate(
#         f"{row['System Power (kW)']:.1f}",
#         xy=(row['current_A (Value)'], row['system_efficiency']),
#         xytext=(0, -22),  # Offset annotation 12 units below
#         textcoords='offset points',
#         ha='center',
#         fontsize=10,
#         color='red',
#     )

# # Add labels and grid to the primary y-axis
# ax1.set_xlabel('Current (A)', fontsize=14)
# ax1.set_ylabel('System Efficiency (%)', fontsize=14)
# ax1.grid(True, linestyle='--', alpha=0.6)

# # Add legends
# ax1.legend(loc='upper right', fontsize=12)

# # Set axis limits
# ax1.set_xlim([400, 650])
# ax1.set_ylim([0.41, 0.48])

# # Adjust layout
# fig.tight_layout()

# # Show the plot
# plt.show()




# %% anode in p with Jama Function
# import numpy as np

# #Include Plot of TOS 5.0 Jama function into this plot:
# def piecewise_function(x):
#     # First condition: 0 <= x <= 430
#     if 0 <= x <= 220:
#         return 1.6#0.013*x + 62.34#5.617e-7 * (x-240)**2 + 2.5
#     # Second condition: 430 < x <= 600
#     elif 220 <= x <= 400:
#         return (3.0-1.6)/(400-220) * (x-220) + 1.6
#     elif 400 <= x <= 601:
#         return 3.0
#     # Optional: return 0 or any other value for out-of-bound inputs
#     else:
#         return 0
    
# # Filter the data: only use rows where 'converged' is True and 'eol' is False
# filtered_df = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False)]

# # Sort the filtered DataFrame by 'System Power (kW)' to ensure orderly plots
# filtered_df = filtered_df.sort_values(by='System Power (kW)')

# # Extract relevant columns from the filtered data
# x = filtered_df['current_A (Value)']
# y1 = filtered_df['pressure_anode_in_bara (Value)']  # Add the cathode inlet pressure

# # Create the figure and axes
# fig, ax1 = plt.subplots(figsize=(12, 8))

# # Plot
# ax1.plot(x, y1, label='Anode inlet pressure', color='tab:blue', linewidth=2, zorder=0)
# ax1.scatter(x, y1, 
#             linewidth=1, zorder=1,
#             c=filtered_df['System Power (kW)'],
#             cmap='jet', s=120, edgecolor='black')

# #include old data of TOS 5.0
# # File path to the CSV file
# csv_file_path_TOS5 = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_TOS_5_compact_data\FL120.csv"

# # Read the CSV file into a pandas DataFrame
# dg = pd.read_csv(csv_file_path_TOS5)
# filtered_dg = dg[(dg['converged (t/f)'] == True) & (dg['eol (t/f)'] == False)]
# # Sort the filtered DataFrame by 'System Power (kW)' to ensure orderly plots
# filtered_dg = filtered_dg.sort_values(by='System Power (kW)')
# x5 = filtered_dg['current_A (Value)']
# y5 = filtered_dg['pressure_anode_in_bara (Value)']  # Add the cathode inlet pressure

# #ax1.plot(x5, y5, label='TOS 5.0 Anode inlet pressure ', color='tab:green', linewidth=2, zorder=0)
# # ax1.scatter(x5, y5, 
# #             linewidth=1, zorder=0,
# #             c=filtered_dg['System Power (kW)'],
# #             cmap='jet', s=60, edgecolor='black', alpha = 0.5)

# #Old functions of TOS 5.0:
# x_range = np.linspace(x.min(), x.max(), 600)  # Create a smooth range of x values
# y_tos = [piecewise_function(x_val) for x_val in x_range]  # Apply the piecewise function
# ax1.plot(x_range, y_tos, label='TOS 5.0 Jama Function', color='tab:orange', linestyle='-', linewidth=2, zorder=0)

# # Add colorbar
# cbar = plt.colorbar(ax1.collections[0], ax=ax1, label="System Power (kW)", ticks=np.linspace(0, 150, 16))

# plt.locator_params(axis='x', nbins=16)
# plt.locator_params(axis='y', nbins=24)
# plt.title("Anode inlet pressure at FL120")
# ax1.set_xlim([0,650])
# ax1.grid(True, linestyle='--', alpha=0.6)
# ax1.set_xlabel("Current [A]")
# ax1.set_ylabel("Pressure [bara]")

# # Add legends for both axes
# ax1.legend(loc='upper left', fontsize=12)

# # Title and layout adjustments
# #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
# fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
# fig.subplots_adjust(right=1.2)
# plt.show()

# %% Polcurves of TOS 5 and 6
# import numpy as np

    
# # Filter the data: only use rows where 'converged' is True and 'eol' is False
# filtered_df = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False)]

# # Sort the filtered DataFrame by 'System Power (kW)' to ensure orderly plots
# filtered_df = filtered_df.sort_values(by='System Power (kW)')

# # Extract relevant columns from the filtered data
# x = filtered_df['current_A (Value)']
# y1 = filtered_df['Cell Voltage (V)']  # Add the cathode inlet pressure

# # Create the figure and axes
# fig, ax1 = plt.subplots(figsize=(12, 8))

# # Plot
# ax1.plot(x, y1, label='Polarization Curve TOS 6.0 (Iris Compressors)', color='k', linewidth=2, zorder=0)
# ax1.scatter(x, y1, 
#             linewidth=1, zorder=1,
#             c=filtered_df['System Power (kW)'],
#             cmap='jet', s=120, edgecolor='black')

# #include old data of TOS 5.0
# # File path to the CSV file
# csv_file_path_TOS5 = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_TOS_5_compact_data\FL120.csv"

# # Read the CSV file into a pandas DataFrame
# dg = pd.read_csv(csv_file_path_TOS5)
# filtered_dg = dg[(dg['converged (t/f)'] == True) & (dg['eol (t/f)'] == False)]
# # Sort the filtered DataFrame by 'System Power (kW)' to ensure orderly plots
# filtered_dg = filtered_dg.sort_values(by='System Power (kW)')
# x5 = filtered_dg['current_A (Value)']
# y5 = filtered_dg['Cell Voltage (V)']  # Add the cathode inlet pressure

# ax1.plot(x5, y5, label='Polarization Curve TOS 5.0', color='k',linestyle = "--", linewidth=2, zorder=0, alpha=0.5)
# ax1.scatter(x5, y5, 
#             linewidth=1, zorder=0,
#             c=filtered_dg['System Power (kW)'],
#             cmap='jet', s=60, edgecolor='black', alpha = 0.3)


# # Add colorbar
# cbar = plt.colorbar(ax1.collections[0], ax=ax1, label="System Power (kW)", ticks=np.linspace(0, 150, 16))

# plt.locator_params(axis='x', nbins=16)
# plt.locator_params(axis='y', nbins=24)
# plt.title("Polarization Curves at FL120")
# ax1.set_xlim([0,650])
# ax1.grid(True, linestyle='--', alpha=0.6)
# ax1.set_xlabel("Current [A]")
# ax1.set_ylabel("Cell Voltage [V]")

# # Add legends for both axes
# ax1.legend(loc='upper right', fontsize=12)

# # Title and layout adjustments
# #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
# fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
# fig.subplots_adjust(right=1.2)
# plt.show()












# # %% better compressor map with data in the background

# import os
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.spatial import ConvexHull
# from scipy.interpolate import griddata

# # Define the Compressor_Parameters class
# class Compressor_Parameters:
#     def __init__(self):
#         path = os.getcwd()
#         compressor_map_Iris = pd.read_csv('../../Components/20211113_Verdichterkennfeld_Iris.csv')

#         self.compressor_map = {
#             "corrected_massflow_g_s": np.array(compressor_map_Iris["Massenstrom"] * 1000),
#             "pressure_ratio": np.array(compressor_map_Iris["Druckverhaeltnis"]),
#             "efficiency": np.array(compressor_map_Iris["Efficiency"]),
#         }

#     def _map_to_convex_hull(self):
#         # Extract the original grid points and efficiency values
#         corrected_massflows = self.compressor_map["corrected_massflow_g_s"]
#         pressure_ratios = self.compressor_map["pressure_ratio"]
#         efficiencies = self.compressor_map["efficiency"]

#         # Flatten the input arrays
#         flattened_massflow = corrected_massflows.flatten()
#         flattened_pressure_ratio = pressure_ratios.flatten()
#         flattened_efficiency = efficiencies.flatten()

#         # Combine massflow and pressure_ratio into points
#         points = np.array([flattened_massflow, flattened_pressure_ratio]).T

#         # Compute the convex hull
#         hull = ConvexHull(points)

#         # Get the points that define the convex hull
#         hull_points = points[hull.vertices]

#         # Generate a grid that spans the convex hull
#         grid_massflow, grid_pressure_ratio = np.meshgrid(
#             np.linspace(hull_points[:, 0].min(), hull_points[:, 0].max(), 100),
#             np.linspace(hull_points[:, 1].min(), hull_points[:, 1].max(), 100)
#         )

#         # Interpolate efficiency values over the grid
#         grid_efficiency = griddata(points, flattened_efficiency, (grid_massflow, grid_pressure_ratio), method='linear', rescale=True)

#         return grid_massflow, grid_pressure_ratio, grid_efficiency, hull, points

#     def plot_compressor_map_with_operating_points(self, operating_points):
#         # Compute the convex hull and efficiency grid
#         grid_massflow, grid_pressure_ratio, grid_efficiency, hull, points = self._map_to_convex_hull()

#         # Create the compressor map plot
#         plt.figure(figsize=(12, 10))

#         # Plot the convex hull edges
#         for simplex in hull.simplices:
#             plt.plot(points[simplex, 0], points[simplex, 1], 'gray', linestyle='--', linewidth=2)

#         # Contour plot for efficiency over pressure ratio and corrected mass flow
#         contours = plt.contourf(grid_massflow, grid_pressure_ratio, grid_efficiency, levels=30, cmap="viridis")
#         plt.colorbar(contours, label="Efficiency")
        
#         # Add efficiency contour lines and labels
#         contour_lines = plt.contour(
#             grid_massflow,
#             grid_pressure_ratio,
#             grid_efficiency,
#             levels=10,  # Adjust number of contour lines
#             colors='black',
#             linestyles='--'
#         )
#         plt.clabel(contour_lines, inline=True, fontsize=10, fmt="%.2f")
        
#         # Sort the operating points by 'Compressor Corrected Air Flow (g/s)'
#         operating_points = operating_points.sort_values(by='Compressor Corrected Air Flow (g/s)')
        
#         # Add a line plot connecting the operating points
#         plt.plot(
#             operating_points['Compressor Corrected Air Flow (g/s)'],
#             operating_points['Compressor Pressure Ratio (-)'],
#             color='k',
#             linewidth=2,
#             linestyle='-',
#             zorder = 1
#             #label='Operating Point Connection'
#         )
        
#         # Plot the operating points
#         scatter = plt.scatter(
#             operating_points['Compressor Corrected Air Flow (g/s)'],
#             operating_points['Compressor Pressure Ratio (-)'],
#             c=operating_points['System Power (kW)'],
#             cmap='jet',
#             edgecolor='black',
#             s=120,
#             alpha=1,
#             label='Operating Points',
#             zorder = 2
#         )
#         plt.colorbar(scatter, label="System Power (kW)", ticks=np.linspace(10, 150, 15))
        
#         # Increase the number of ticks on the x-axis
#         plt.locator_params(axis='x', nbins=16)
        
#         # Labels and title
#         #plt.title("Compressor Map: Pressure Ratio vs Corrected Mass Flow at FL 120", fontsize=16)
#         plt.xlabel("Corrected Mass Flow (g/s)", fontsize=14)
#         plt.ylabel("Pressure Ratio (-)", fontsize=14)
#         plt.legend(loc='upper left')
#         plt.grid(True, linestyle='--', alpha=0.6)
#         plt.xlim([0,140])
#         plt.ylim([0,7])
#         plt.title("Compressor Map at FL120 (Iris Compressor)")
#         plt.tight_layout()

#         # Display the plot
#         plt.show()

# # Main script to generate the combined plot
# if __name__ == "__main__":
#     # Load the operating points from the CSV
#     #csv_file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-150kW_455-455_120-120ft__2\optimized_parameters_10-150kW_455-455_120-120ft.csv"
#     df = pd.read_csv(csv_file_path)

#     # Filter the data: only use rows where 'converged' is True and 'eol' is False
#     filtered_df = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False)]

#     # Instantiate the Compressor_Parameters class
#     compressor_params = Compressor_Parameters()

#     # Plot the compressor map with the filtered operating points
#     compressor_params.plot_compressor_map_with_operating_points(filtered_df)



# # %% again why not with second dataset which was keept at 2.7 bara

# import os
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.spatial import ConvexHull
# from scipy.interpolate import griddata

# # Define the Compressor_Parameters class
# class Compressor_Parameters:
#     def __init__(self):
#         path = os.getcwd()
#         compressor_map_Iris = pd.read_csv(r'../Components/20211113_Verdichterkennfeld_Iris.csv')

#         self.compressor_map = {
#             "corrected_massflow_g_s": np.array(compressor_map_Iris["Massenstrom"] * 1000),
#             "pressure_ratio": np.array(compressor_map_Iris["Druckverhaeltnis"]),
#             "efficiency": np.array(compressor_map_Iris["Efficiency"]),
#         }

#     def _map_to_convex_hull(self):
#         # Extract the original grid points and efficiency values
#         corrected_massflows = self.compressor_map["corrected_massflow_g_s"]
#         pressure_ratios = self.compressor_map["pressure_ratio"]
#         efficiencies = self.compressor_map["efficiency"]

#         # Flatten the input arrays
#         flattened_massflow = corrected_massflows.flatten()
#         flattened_pressure_ratio = pressure_ratios.flatten()
#         flattened_efficiency = efficiencies.flatten()

#         # Combine massflow and pressure_ratio into points
#         points = np.array([flattened_massflow, flattened_pressure_ratio]).T

#         # Compute the convex hull
#         hull = ConvexHull(points)

#         # Get the points that define the convex hull
#         hull_points = points[hull.vertices]

#         # Generate a grid that spans the convex hull
#         grid_massflow, grid_pressure_ratio = np.meshgrid(
#             np.linspace(hull_points[:, 0].min(), hull_points[:, 0].max(), 100),
#             np.linspace(hull_points[:, 1].min(), hull_points[:, 1].max(), 100)
#         )

#         # Interpolate efficiency values over the grid
#         grid_efficiency = griddata(points, flattened_efficiency, (grid_massflow, grid_pressure_ratio), method='linear', rescale=True)

#         return grid_massflow, grid_pressure_ratio, grid_efficiency, hull, points

#     def plot_compressor_map_with_operating_points(self, operating_points,operating_points2):
#         # Compute the convex hull and efficiency grid
#         grid_massflow, grid_pressure_ratio, grid_efficiency, hull, points = self._map_to_convex_hull()

#         # Create the compressor map plot
#         plt.figure(figsize=(12, 10))

#         # Plot the convex hull edges
#         for simplex in hull.simplices:
#             plt.plot(points[simplex, 0], points[simplex, 1], 'gray', linestyle='--', linewidth=2)

#         # Contour plot for efficiency over pressure ratio and corrected mass flow
#         contours = plt.contourf(grid_massflow, grid_pressure_ratio, grid_efficiency, levels=30, cmap="viridis")
#         plt.colorbar(contours, label="Efficiency")
        
#         # Add efficiency contour lines and labels
#         contour_lines = plt.contour(
#             grid_massflow,
#             grid_pressure_ratio,
#             grid_efficiency,
#             levels=10,  # Adjust number of contour lines
#             colors='black',
#             linestyles='--'
#         )
#         plt.clabel(contour_lines, inline=True, fontsize=10, fmt="%.2f")
        
#         # Sort the operating points by 'Compressor Corrected Air Flow (g/s)'
#         operating_points = operating_points.sort_values(by='Compressor Corrected Air Flow (g/s)')
#         operating_points2 = operating_points2.sort_values(by='Compressor Corrected Air Flow (g/s)')
#         # Add a line plot connecting the operating points
#         plt.plot(
#             operating_points['Compressor Corrected Air Flow (g/s)'],
#             operating_points['Compressor Pressure Ratio (-)'],
#             color='k',
#             linewidth=2,
#             linestyle='-',
#             zorder = 1
#             #label='Operating Point Connection'
#         )
        
#         # Plot the operating points
#         scatter = plt.scatter(
#             operating_points['Compressor Corrected Air Flow (g/s)'],
#             operating_points['Compressor Pressure Ratio (-)'],
#             c=operating_points['System Power (kW)'],
#             cmap='jet',
#             edgecolor='black',
#             s=120,
#             alpha=1,
#             label='Operating Points with 0.75 turbine efficiency',
#             zorder = 2
#         )
#         plt.colorbar(scatter, label="System Power (kW)", ticks=np.linspace(10, 150, 15))
#         # Plot second dataset:
#         # Add a line plot connecting the operating points
#         plt.plot(
#             operating_points2['Compressor Corrected Air Flow (g/s)'],
#             operating_points2['Compressor Pressure Ratio (-)'],
#             color='k',
#             linewidth=2,
#             linestyle='--',
#             zorder = 1,
#             alpha = 0.5
#             #label='Operating Point Connection'
#         )
        
#         # Plot the operating points
#         scatter = plt.scatter(
#             operating_points2['Compressor Corrected Air Flow (g/s)'],
#             operating_points2['Compressor Pressure Ratio (-)'],
#             c=operating_points2['System Power (kW)'],
#             cmap='jet',
#             edgecolor='black',
#             s=120,
#             alpha=0.5,
#             label='Operating Points with 0.50 turbine efficiency',
#             zorder = 2
#         )
        
        
        
#         # Increase the number of ticks on the x-axis
#         plt.locator_params(axis='x', nbins=16)
        
#         # Labels and title
#         #plt.title("Compressor Map: Pressure Ratio vs Corrected Mass Flow at FL 120", fontsize=16)
#         plt.xlabel("Corrected Mass Flow (g/s)", fontsize=14)
#         plt.ylabel("Pressure Ratio (-)", fontsize=14)
#         plt.legend(loc='upper left')
#         plt.grid(True, linestyle='--', alpha=0.6)
#         plt.xlim([0,140])
#         plt.ylim([0,7])
#         plt.title("Compressor Map at FL120 (Iris Compressor)")
#         plt.tight_layout()

#         # Display the plot
#         plt.show()

# # Main script to generate the combined plot
# if __name__ == "__main__":
#     # Load the operating points from the CSV
#     #csv_file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-150kW_455-455_120-120ft__2\optimized_parameters_10-150kW_455-455_120-120ft.csv"
#     df = pd.read_csv(csv_file_path)
#     #load teh second dataset which will be plotted into the compressor map:
#     csv_file_path1 = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-150kW_455-455_120-120ft__3\optimized_parameters_20-150kW_455-455_120-120ft.csv"
#     dg = pd.read_csv(csv_file_path1)
#     # Filter the data: only use rows where 'converged' is True and 'eol' is False
#     filtered_df = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False)]
#     filtered_dg = dg[(dg['converged (t/f)'] == True) & (dg['eol (t/f)'] == False)]
#     # Instantiate the Compressor_Parameters class
#     compressor_params = Compressor_Parameters()

#     # Plot the compressor map with the filtered operating points
#     compressor_params.plot_compressor_map_with_operating_points(filtered_df,filtered_dg)









# # %% Plot Fast XY

# import numpy as np

    
# # Filter the data: only use rows where 'converged' is True and 'eol' is False
# filtered_df = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False)]

# # Sort the filtered DataFrame by 'System Power (kW)' to ensure orderly plots
# filtered_df = filtered_df.sort_values(by='System Power (kW)')

# # Extract relevant columns from the filtered data
# #Compressor Power (kW),Turbine Power (kW)
# x = filtered_df['System Power (kW)']
# y1 = filtered_df['Compressor Power (kW)']  # Add the cathode inlet pressure

# # Create the figure and axes
# fig, ax1 = plt.subplots(figsize=(12, 8))

# # Plot
# ax1.plot(x, y1, label='2x Iris Compressor', color='k', linewidth=2, zorder=0)
# ax1.scatter(x, y1, 
#             linewidth=1, zorder=1,
#             c=filtered_df['System Power (kW)'],
#             cmap='jet', s=120, edgecolor='black')

# #include old data of TOS 5.0
# # File path to the CSV file
# #csv_file_path_TOS5 = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_TOS_5_compact_data\FL120.csv"

# # Read the CSV file into a pandas DataFrame
# #dg = pd.read_csv(csv_file_path_TOS5)
# #filtered_dg = dg[(dg['converged (t/f)'] == True) & (dg['eol (t/f)'] == False)]
# # Sort the filtered DataFrame by 'System Power (kW)' to ensure orderly plots
# #filtered_dg = filtered_dg.sort_values(by='System Power (kW)')
# #x5 = filtered_dg['current_A (Value)']
# #y5 = filtered_dg['Cell Voltage (V)']  # Add the cathode inlet pressure

# #ax1.plot(x5, y5, label='Polarization Curve TOS 5.0', color='k',linestyle = "--", linewidth=2, zorder=0, alpha=0.5)
# #ax1.scatter(x5, y5, 
# #            linewidth=1, zorder=0,
# #            c=filtered_dg['System Power (kW)'],
# #            cmap='jet', s=60, edgecolor='black', alpha = 0.3)


# # # Add colorbar
# # cbar = plt.colorbar(ax1.collections[0], ax=ax1, label="System Power (kW)", ticks=np.linspace(0, 150, 16))

# # plt.locator_params(axis='x', nbins=16)
# # plt.locator_params(axis='y', nbins=24)
# # plt.title("Polarization Curves at FL120")
# # ax1.set_xlim([10,160])
# # ax1.grid(True, linestyle='--', alpha=0.6)
# # ax1.set_xlabel("System Net Power [kW]")
# # ax1.set_ylabel("Component Power demand [kW]")

# # # Add legends for both axes
# # ax1.legend(loc='upper left', fontsize=12)

# # # Title and layout adjustments
# # #fig.suptitle('Compressor Metrics vs System Power (Filtered)', fontsize=16, weight='bold')
# # fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the title
# # fig.subplots_adjust(right=1.2)
# # plt.show()

# # import os
# # import pandas as pd
# # import numpy as np
# # import matplotlib.pyplot as plt
# # from scipy.spatial import ConvexHull
# # from scipy.interpolate import griddata

# # # Define the Compressor_Parameters class
# # class Compressor_Parameters:
# #     def __init__(self):
# #         path = os.getcwd()
# #         compressor_map_Iris = pd.read_csv('../../Components/20211113_Verdichterkennfeld_Iris.csv')

# #         self.compressor_map = {
# #             "corrected_massflow_g_s": np.array(compressor_map_Iris["Massenstrom"] * 1000),
# #             "pressure_ratio": np.array(compressor_map_Iris["Druckverhaeltnis"]),
# #             "efficiency": np.array(compressor_map_Iris["Efficiency"]),
# #         }

# #     def _map_to_convex_hull(self):
# #         # Extract the original grid points and efficiency values
# #         corrected_massflows = self.compressor_map["corrected_massflow_g_s"]
# #         pressure_ratios = self.compressor_map["pressure_ratio"]
# #         efficiencies = self.compressor_map["efficiency"]

# #         # Flatten the input arrays
# #         flattened_massflow = corrected_massflows.flatten()
# #         flattened_pressure_ratio = pressure_ratios.flatten()
# #         flattened_efficiency = efficiencies.flatten()

# #         # Combine massflow and pressure_ratio into points
# #         points = np.array([flattened_massflow, flattened_pressure_ratio]).T

# #         # Compute the convex hull
# #         hull = ConvexHull(points)

# #         # Get the points that define the convex hull
# #         hull_points = points[hull.vertices]

# #         # Generate a grid that spans the convex hull
# #         grid_massflow, grid_pressure_ratio = np.meshgrid(
# #             np.linspace(hull_points[:, 0].min(), hull_points[:, 0].max(), 100),
# #             np.linspace(hull_points[:, 1].min(), hull_points[:, 1].max(), 100)
# #         )

# #         # Interpolate efficiency values over the grid
# #         grid_efficiency = griddata(points, flattened_efficiency, (grid_massflow, grid_pressure_ratio), method='linear', rescale=True)

# #         return grid_massflow, grid_pressure_ratio, grid_efficiency, hull, points

# #     def plot_compressor_map_with_operating_points(self, operating_points,operating_points2):
# #         vmin = 20
# #         vmax = 150
# #         # Compute the convex hull and efficiency grid
# #         grid_massflow, grid_pressure_ratio, grid_efficiency, hull, points = self._map_to_convex_hull()

# #         # Create the compressor map plot
# #         plt.figure(figsize=(12, 10))

# #         # Plot the convex hull edges
# #         for simplex in hull.simplices:
# #             plt.plot(points[simplex, 0], points[simplex, 1], 'gray', linestyle='--', linewidth=2)

# #         # Contour plot for efficiency over pressure ratio and corrected mass flow
# #         contours = plt.contourf(grid_massflow, grid_pressure_ratio, grid_efficiency, levels=30, cmap="viridis")
# #         plt.colorbar(contours, label="Compressor Efficiency", ticks=np.linspace(0.15, 0.75, 25))
        
# #         # Add efficiency contour lines and labels
# #         contour_lines = plt.contour(
# #             grid_massflow,
# #             grid_pressure_ratio,
# #             grid_efficiency,
# #             levels=24,  # Adjust number of contour lines
# #             colors='black',
# #             linestyles='--'
# #         )
# #         plt.clabel(contour_lines, inline=True, fontsize=10, fmt="%.2f")
        
# #         # Sort the operating points by 'Compressor Corrected Air Flow (g/s)'
# #         operating_points = operating_points.sort_values(by='Compressor Corrected Air Flow (g/s)')
# #         operating_points2 = operating_points2.sort_values(by='Compressor Corrected Air Flow (g/s)')
        
# #         # Add a line plot connecting the operating points
# #         plt.plot(
# #             operating_points['Compressor Corrected Air Flow (g/s)'],
# #             operating_points['Compressor Pressure Ratio (-)'],
# #             color='k',
# #             linewidth=2,
# #             linestyle='-',
# #             zorder = 1,
# #             label='Operating Points'
# #             #label='Operating Point Connection'
# #         )
        
# #         # Plot the operating points
# #         scatter = plt.scatter(
# #             operating_points['Compressor Corrected Air Flow (g/s)'],
# #             operating_points['Compressor Pressure Ratio (-)'],
# #             c=operating_points['System Power (kW)'],
# #             cmap='jet', vmin=vmin, vmax=vmax,
# #             edgecolor='black',
# #             s=120,
# #             alpha=1,
# #             zorder = 2
# #         )
        
# #         # Add a line plot connecting the operating points
# #         plt.plot(
# #             operating_points2['Compressor Corrected Air Flow (g/s)'],
# #             operating_points2['Compressor Pressure Ratio (-)'],
# #             color='k',
# #             linewidth=2,
# #             linestyle='--',
# #             zorder = 1,
# #             label='Operating Points with limited Cathode pressure at 2.56 bara'
# #             #label='Operating Point Connection'
# #         )
        
# #         #Plot the operating points
# #         scatter = plt.scatter(
# #             operating_points2['Compressor Corrected Air Flow (g/s)'],
# #             operating_points2['Compressor Pressure Ratio (-)'],
# #             c=operating_points2['System Power (kW)'],
# #             cmap='jet', vmin=vmin, vmax=vmax,
# #             edgecolor='black',
# #             s=120,
# #             alpha=1,
# #             zorder = 2
# #         )
        
# #         plt.colorbar(scatter, label="System Net Power (kW)", ticks=np.linspace(10, 150, 15))
        
# #         # Increase the number of ticks on the x-axis
# #         plt.locator_params(axis='x', nbins=16)
        
# #         # Labels and title
# #         #plt.title("Compressor Map: Pressure Ratio vs Corrected Mass Flow", fontsize=16, weight='bold')
# #         plt.xlabel("Corrected Mass Flow (g/s)", fontsize=14)
# #         plt.ylabel("Pressure Ratio (-)", fontsize=14)
# #         plt.legend(loc='upper left')
# #         plt.grid(True, linestyle='--', alpha=0.6)
# #         plt.xlim([0,140])
# #         plt.ylim([0,7])
# #         plt.title("Compressor Map at FL120 (Iris Compressor)")
# #         plt.tight_layout()

# #         # Display the plot
# #         plt.show()

# # Main script to generate the combined plot
# if __name__ == "__main__":
#     # Load the operating points from the CSV
#     #csv_file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-150kW_455-455_120-120ft__2\optimized_parameters_10-150kW_455-455_120-120ft.csv"
#     csv_file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-150kW_455-455_120-120ft__1\optimized_parameters_20-150kW_455-455_120-120ft.csv"
#     df = pd.read_csv(csv_file_path)
#     df2 = pd.read_csv(r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-150kW_455-455_120-120ft__2\optimized_parameters_20-150kW_455-455_120-120ft.csv")
    
#     # Filter the data: only use rows where 'converged' is True and 'eol' is False
#     filtered_df = df[(df['converged (t/f)'] == True) & (df['eol (t/f)'] == False)]
#     filtered_df2 = df2[(df2['converged (t/f)'] == True) & (df2['eol (t/f)'] == False) & (df2["System Power (kW)"])]
#     # Instantiate the Compressor_Parameters class
#     compressor_params = Compressor_Parameters()

#     # Plot the compressor map with the filtered operating points
#     compressor_params.plot_compressor_map_with_operating_points(filtered_df, filtered_df2)
    
#     tos6_value =  filtered_df1.loc[filtered_df1["Power Constraint (kW)"] == 150,"Hydrogen Supply Rate (g/s)"].values[0]
#     tos5_value = filtered_df2.loc[filtered_df2["Power Constraint (kW)"] == 150,"Hydrogen Supply Rate (g/s)"].values[0]
    
#     hydrogen_sup_rate_diff = tos6_value/tos5_value * 100
#     print(100-hydrogen_sup_rate_diff)                                         

# # %% Cathode insights high amps for two Datasets

# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np

# # Load the data from CSVs
# df1 = df  # Assuming df is already loaded
# df2 = pd.read_csv(r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_20-150kW_455-455_120-120ft__2\optimized_parameters_20-150kW_455-455_120-120ft.csv")

# # Filter the data: only use rows where 'converged' is True, 'eol' is False, and current > 400
# filtered_df1 = df1[(df1['converged (t/f)'] == True) & (df1['eol (t/f)'] == False)]# & (df1['current_A (Value)'] > 400)]
# filtered_df2 = df2[(df2['converged (t/f)'] == True) & (df2['eol (t/f)'] == False)]# & (df2['current_A (Value)'] > 400)]

# # Sort data by 'current_A (Value)'
# filtered_df1 = filtered_df1.sort_values(by='current_A (Value)')
# filtered_df2 = filtered_df2.sort_values(by='current_A (Value)')

# # Create the figure and axes
# fig, ax1 = plt.subplots(figsize=(12, 8))

# # Plot system efficiency for both datasets
# ax1.plot(filtered_df1['current_A (Value)'], filtered_df1['Cell Voltage (V)'], label='System Efficiency Turbine efficiency 0.75', color='k', linewidth=2, zorder=1)
# ax1.scatter(filtered_df1['current_A (Value)'], filtered_df1['Cell Voltage (V)'], color='k', linewidth=2, zorder=1)

# ax1.plot(filtered_df2['current_A (Value)'], filtered_df2['Cell Voltage (V)'], label='System Efficiency Turbine efficiency 0.50', color='r', linewidth=2, linestyle='--', zorder=0)
# ax1.scatter(filtered_df2['current_A (Value)'], filtered_df2['Cell Voltage (V)'], color='k', linewidth=2, zorder=1)

# # Add annotations for filtered_df1 (black above the graph)
# for _, row in filtered_df1.iterrows():
#     ax1.annotate(
#         f"{row['System Power (kW)']:.1f}",
#         xy=(row['current_A (Value)'], row['Cell Voltage (V)']),
#         xytext=(0, 10),  # Offset annotation 10 units above
#         textcoords='offset points',
#         ha='center',
#         fontsize=10,
#         color='black',
#     )

# # Add annotations for filtered_df2 (red below the graph)
# for _, row in filtered_df2.iterrows():
#     ax1.annotate(
#         f"{row['System Power (kW)']:.1f}",
#         xy=(row['current_A (Value)'], row['Cell Voltage (V)']),
#         xytext=(0, -22),  # Offset annotation 12 units below
#         textcoords='offset points',
#         ha='center',
#         fontsize=10,
#         color='red',
#     )

# # Add labels and grid to the primary y-axis
# ax1.set_xlabel('Current (A)', fontsize=14)
# ax1.set_ylabel('Cell Voltage (V)', fontsize=14)
# ax1.grid(True, linestyle='--', alpha=0.6)

# # Add legends
# ax1.legend(loc='upper right', fontsize=12)

# # Set axis limits
# ax1.set_xlim([0, 650])
# #ax1.set_ylim([0.41, 0.48])

# # Adjust layout
# fig.tight_layout()

# # Show the plot
# plt.show()