# %% Imports:
import itertools
import pandas as pd
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.pyplot as plt

from get_plot_settings import *            

def plot_temp_grid(plot_params, params_general, show_plot, saving=True):
    """
    Plot a heatmap-like representation of coolant temperatures by radiator variant.
    
    Parameters:
    - plot_params (dict): Plot configuration parameters
    - params_general (dict): General parameters containing data and settings
    - show_plot (bool): Whether to display the plot
    - saving (bool): Whether to save the plot to file
    """

    data = params_general['data']
    fl_set = params_general['fl']
    weightings = params_general['weightings']
    true_airspeeds = params_general['tas']
    radiator_variants = params_general['radiator_variants']
    module_counts = params_general['modulecounts']
    power_constraints = params_general['power_constraints']
    
    # For temperature grid, we always evaluate radiator variants on y-axis
    iteration_params = itertools.product(weightings, fl_set, true_airspeeds, module_counts, power_constraints)
    data_iterator = zip(data)

    for params_tuple in iteration_params:
        weighting, fl, tas, module_count, power_constraint = params_tuple
        for df1 in data_iterator:
            df, _, radiator_order_get = format_data_for_temperature_plot(
                df1[0], plot_params['components'], fl, tas, radiator_variants, 
                [power_constraint], weighting, eol_col='eol_(bool)', module_count=module_count
            )
            
            if df.empty:
                print(f"No data available for Coolant Temperatures at FL {fl} or for weighting {weighting}. Skipping plot.")
                continue
            
            # Sort df according to the specified radiator variant order
            radiator_order_set = ["None", "Low dp - Large Size", "Med dp - Med Size", "High dp - Small Size"]
            radiator_order_get = [radiator_order_set.index(r) for r in radiator_order_get]
            df = df.iloc[radiator_order_get, :]

        # Set up the figure and axis
        fig, ax = plt.subplots(figsize=(8, 6))
    
        # Define the colormap and normalization for temperature
        norm, cmap = create_colormap_temperature_grid(plot_params['vmin'], plot_params['vmax'])

        # Adjust y-ticks to be centered on the colored boxes (radiator variants)
        set_y_axis_temperature_grid(ax, radiator_order_set)

        # Plot each cell for temperature data
        create_cells_temperature_grid(df, ax, cmap, norm)
        annotate_temperature_boxes(ax, df, cell_width=1, cell_height=1)
        
        # Set x-axis for temperature columns (Inlet, Outlet)
        set_x_axis_temperature_grid(ax)
        
        # Add colorbar
        add_colorbar_temperature_grid(fig, norm, cmap, ax)

        # Set the title
        plot_title = f"{plot_params['name']} (°C)"
        ax.set_title(f"{plot_title}", pad=20, loc='center', fontsize=14)

        # Create footnote text
        footnote_text = f"FCM Equivalent Power Demand = {power_constraint/module_count} kW, TAS = {tas} kn at FL{fl}\nCoolant Temperature Range per FCM ({module_count} FCMs in FCS)"
        filename = f"{plot_params['name']}_tas{tas}_fl{fl}_weighting{weighting}.png"
        
        ax.text(1.0, -0.12, footnote_text, ha='right', va='top', transform=ax.transAxes, fontsize=10)
    
        # Save and show the plot
        if saving and ax.texts:
            file_path = create_plot_save_directory(filename, weighting, fl)
            plt.savefig(file_path, bbox_inches='tight')

        plt.show() if show_plot and ax.texts else plt.close()

def format_data_for_temperature_plot(df, components, fl, tas, radiator_variants, power_constraints, weighting, eol_col, module_count):
    """Format data specifically for temperature plotting"""
    # Filter data based on conditions
    filtered_df = df[
        (df['flight_level_(100ft)'] == fl) & 
        (df['tas_(kn)'] == tas) & 
        (df['weighting_(-)'] == weighting) & 
        (df['module_count_(-)'] == module_count) &
        (df['power_constraint_(kW)'].isin(power_constraints)) &
        (df['radiator_variant_(str)'].isin(radiator_variants))
    ]
    
    if filtered_df.empty:
        return pd.DataFrame(), None, []
    
    # Use the correct column names that match your dataframe
    temp_columns = ['temp_coolant_inlet_(C)', 'temp_coolant_outlet_(C)']
    
    # Create formatted dataframe with radiator variants as index
    result_df = pd.DataFrame()
    radiator_order = []
    
    for variant in radiator_variants:
        variant_data = filtered_df[filtered_df['radiator_variant_(str)'] == variant]
        if not variant_data.empty:
            # Get BoL and EoL data
            bol_data = variant_data[variant_data[eol_col] == False]
            eol_data = variant_data[variant_data[eol_col] == True]
            
            row_data = {}
            for i, temp_col in enumerate(temp_columns):
                if not bol_data.empty:
                    row_data[f'{temp_col}_bol'] = bol_data[temp_col].iloc[0]
                if not eol_data.empty:
                    row_data[f'{temp_col}_eol'] = eol_data[temp_col].iloc[0]
            
            if row_data:
                result_df = pd.concat([result_df, pd.DataFrame([row_data])], ignore_index=True)
                radiator_order.append(variant)
    
    return result_df, None, radiator_order

def create_colormap_temperature_grid(vmin, vmax):
    """Create colormap for temperature visualization"""
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.get_cmap('coolwarm')  # Good for temperature data
    return norm, cmap

def set_y_axis_temperature_grid(ax, radiator_variants):
    """Set y-axis labels for radiator variants"""
    ax.set_yticks(range(len(radiator_variants)))
    ax.set_yticklabels([variant.replace(' - ', '\n') for variant in radiator_variants])

def set_x_axis_temperature_grid(ax):
    """Set x-axis for temperature columns"""
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(['Inlet Temp', 'Outlet Temp'])
    ax.set_xlim(0, 2)

def create_cells_temperature_grid(df, ax, cmap, norm):
    """Create colored cells for temperature data"""
    for i, row in df.iterrows():
        for j, col in enumerate(['temp_coolant_inlet_(C)_bol', 'temp_coolant_outlet_(C)_bol']):
            if col in df.columns and not pd.isna(row[col]):
                color = cmap(norm(row[col]))
                rect = plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor='black', linewidth=1)
                ax.add_patch(rect)

def annotate_temperature_boxes(ax, df, cell_width, cell_height):
    """Add temperature values as text annotations"""
    for i, row in df.iterrows():
        for j, col in enumerate(['temp_coolant_inlet_(C)_bol', 'temp_coolant_outlet_(C)_bol']):
            if col in df.columns and not pd.isna(row[col]):
                ax.text(j + cell_width/2, i + cell_height/2, f'{row[col]:.1f}', 
                       ha='center', va='center', fontsize=12, fontweight='bold')

def add_colorbar_temperature_grid(fig, norm, cmap, ax):
    """Add colorbar for temperature scale"""
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label('Temperature (°C)', rotation=270, labelpad=20)