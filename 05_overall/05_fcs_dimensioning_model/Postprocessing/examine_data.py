import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.lines as mlines

# Load the CSV file
file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_TOS_5_compact_data\TOS_5.0_data_combined.csv"
#FL0
#file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-154kW_455-455_0-0ft__1\optimized_parameters_10-154kW_455-455_0-0ft.csv"
#FL30-90
#file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-154kW_455-455_30-90ft__1\optimized_parameters_10-154kW_455-455_30-90ft.csv"
#FL120
#file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-154kW_455-455_120-120ft__4\optimized_parameters_10-154kW_455-455_120-120ft.csv"
#FL150
#file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_10-154kW_455-455_150-150ft__1\optimized_parameters_10-154kW_455-455_150-150ft.csv"
df1 = pd.read_csv(file_path)


# Filter the DataFrame
filtered_df1 = df1[
    #(df['Flight Level (100x ft)'] == flight_level_var) &
    (df1['eol (t/f)'] == False) &
    (df1['converged (t/f)'] == True)
]

#df_final = filtered_df[["Power Constraint (kW)","Stack Power (kW)", "current_A (Value)"]]
# Sort the DataFrame by 'current_A (Value)'
#sorted_filtered_df = filtered_df.sort_values(by='current_A (Value)')

# Display the result
#print(sorted_filtered_df)
# %%
import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_TOS_5_compact_data\TOS_5.0_data_combined.csv"
df1 = pd.read_csv(file_path)

# Clean whitespace and convert (t/f) columns to boolean
columns_to_clean = ["converged (t/f)", "eol (t/f)", "turbine (t/f)"]
for col in columns_to_clean:
    if col in df1.columns:
        df1[col] = df1[col].str.strip().map({'True': True, 'False': False}).fillna(False)  # Fallback to False for NaNs
    else:
        print(f"Warning: Column '{col}' not found in dataset.")

# Define flight level variable
flight_level_var = [0, 30, 60, 90, 120, 150]

# Filter the DataFrame
filtered_df1 = df1[
    # Uncomment if filtering by specific Flight Level is needed
    # (df1['Flight Level (100x ft)'].isin(flight_level_var)) &
    (df1['eol (t/f)'] == True) &
    (df1['converged (t/f)'] == True)
]

# Ensure columns needed for scatter plot exist
required_columns = ['System Power (kW)', 'Hydrogen Supply Rate (g/s)']
missing_columns = [col for col in required_columns if col not in filtered_df1.columns]
if missing_columns:
    raise KeyError(f"Missing required columns in dataset: {missing_columns}")

# Avoid division by zero in calculations
filtered_df1 = filtered_df1[filtered_df1['Hydrogen Supply Rate (g/s)'] != 0]

# Scatter plot preparation
fig, ax = plt.subplots(figsize=(12, 8))
fig.tight_layout()

# Constants for calculations
efficiency_conversion_factor = 33.33 * 3600  # TODO: Replace magic number if needed
scatter_size = 100  # Scatter plot marker size

# Scatter plot preparation
fig, ax = plt.subplots(figsize=(12, 8))
fig.tight_layout()

# Generate distinct colors using a colormap
colors = plt.cm.tab10(range(len(flight_level_var)))  # Use a colormap to get distinct colors

# Plot scatter for each flight level
for FL, color in zip(flight_level_var, colors):
    subset = filtered_df1[filtered_df1['Flight Level (100x ft)'] == FL]  # Subset data for each flight level
    if subset.empty:  # Skip if there are no points for this flight level
        continue
    scatter = ax.scatter(
        subset['System Power (kW)'],
        (subset['System Power (kW)'] / (subset['Hydrogen Supply Rate (g/s)'] * efficiency_conversion_factor)) * 1000,
        s=scatter_size, edgecolor='k', color=color,marker = "P", label=f'FL {FL}'
    )

# Enhance plot with grid, labels, and title
ax.set_title('EoL: System Power vs Efficiency at Various Flight Levels', fontsize=16)
ax.set_xlabel('System Power (kW)', fontsize=12)
ax.set_ylabel('Efficiency', fontsize=12)
ax.set_ylim([0.3,0.6])
ax.set_xlim([0.0,160])
ax.grid(True)
ax.legend(title="Flight Levels", fontsize=10)
plt.show()


# %%


# %%
import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
file_path = r"F:\GIT\H175\05_overall\05_fcs_dimensioning_model\consolidated_TOS_5_compact_data\TOS_5.0_data_combined.csv"
df1 = pd.read_csv(file_path)

# Clean whitespace and convert (t/f) columns to boolean
columns_to_clean = ["converged (t/f)", "eol (t/f)", "turbine (t/f)"]
for col in columns_to_clean:
    if col in df1.columns:
        df1[col] = df1[col].str.strip().map({'True': True, 'False': False}).fillna(False)  # Fallback to False for NaNs
    else:
        print(f"Warning: Column '{col}' not found in dataset.")

# Define flight level variable
flight_level_var = [0, 30, 60, 90, 120, 150]

# Filter the DataFrame
filtered_df1 = df1[
    # Uncomment if filtering by specific Flight Level is needed
    # (df1['Flight Level (100x ft)'].isin(flight_level_var)) &
    (df1['eol (t/f)'] == True) &
    (df1['converged (t/f)'] == True)
]


# Scatter plot preparation
fig, ax = plt.subplots(figsize=(12, 8))
fig.tight_layout()

# Constants for calculations
efficiency_conversion_factor = 33.33 * 3600  # TODO: Replace magic number if needed
scatter_size = 100  # Scatter plot marker size

# Scatter plot preparation
fig, ax = plt.subplots(figsize=(12, 8))
fig.tight_layout()

# Generate distinct colors using a colormap
colors = plt.cm.tab10(range(len(flight_level_var)))  # Use a colormap to get distinct colors

# Plot scatter for each flight level
for FL, color in zip(flight_level_var, colors):
    subset = filtered_df1[filtered_df1['Flight Level (100x ft)'] == FL]  # Subset data for each flight level
    if subset.empty:  # Skip if there are no points for this flight level
        continue
    scatter = ax.scatter(subset['System Power (kW)'], 
                        (subset['Hydrogen Supply Rate (g/s)']), 
                        s=100, edgecolor='k', color=color, marker="P",label=f'FL {FL}')

# Enhance plot with grid, labels, and title
ax.set_title('EoL: Hydrogen Supply Rate vs System Net Power', fontsize=16)
ax.set_xlabel('System Power [kW]', fontsize=12)
ax.set_ylabel('Hydrogen Supply Rate [g/s]', fontsize=12)

ax.set_ylim([0.0,3.5])
ax.set_xlim([0.0,160])

ax.grid(True)
ax.legend(title="Flight Levels", fontsize=10)
plt.show()