# %% Imports:
import itertools
import pandas as pd
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.pyplot as plt

from get_plot_settings import *

            


def plot_grid(plot_params, params_general, show_plot, saving=True):
    """
    Plot a heatmap-like representation of power needs by components, with specific formatting.

    Parameters:
    - data (list of pd.DataFrame): List of DataFrames where each DataFrame represents different conditions.
    - titles (list of str): List of titles for each DataFrame.
    - saving (bool): If True, saves the plot to a file. Defaults to False.
    """
    data = params_general['data']
    fl_set = params_general['fl']
    weightings = params_general['weightings']
    true_airspeeds = params_general['tas']
    radiator_variants = params_general['radiator_variants']
    titles = params_general['titles']
    module_counts = params_general['modulecounts']

    # for weighting, fl in itertools.product(weightings, fl_set):
    for weighting, fl, tas, rad, module_count in itertools.product(weightings, fl_set, true_airspeeds, radiator_variants, module_counts): 

        for df1, title in zip(data, titles):
            
            #Formate the data to the needed formate:
            df, power_range  = format_data_for_plot(df1, plot_params['components'], fl, tas, [rad], plot_params['power_range'], weighting, eol_col='eol_(bool)', module_count=module_count)
            plot_params['power_range'] = power_range
            
            if df.empty:
                print(f"No data available for Component Powers {title} at FL {fl} or for weighting {weighting}. Skipping plot.")
                continue  # Skip plotting if no data exists  
                  
            # Set up the figure and axis
            fig, ax = plt.subplots(figsize=(10, 8))
        
            # Define the colormap and normalization
            norm, cmap = create_colormap_power_grid(plot_params['vmin'], plot_params['vmax'])

            # Adjust y-ticks to be centered on the colored boxes
            # Y-Axis should have as many entries as len(power_range)
            set_y_axis_power_grid(ax, plot_params['power_range']/module_count)

            # Plot each cell with a gap between every second column
            create_cells_power_grid(df, ax, cmap, norm)
            
            annotate_boxes(ax, df, cell_width=1, cell_height=2)
            
            # Adjust xlim to ensure the first cell is fully inside the plot
            set_x_axis_power_grid(ax, df)
            ax2 = create_second_x_axis_power_grid(ax, df)

            ax2.set_xticklabels([col.replace(' Power (kW)_bol', '').replace(' Power (kW)_eol', '') for col in df.columns[1::2]])
            ax2.set_xticklabels(plot_params['names'])
            
            # Add colorbar
            add_colorbar_power_grid(fig, norm, cmap, ax)

            # Set the title centered between the colored boxes
            title = f"{plot_params['name']} (kW)"
            ax.set_title(f"{title}", pad=30, loc='center', fontsize=14)

            # Create footnote text and insert it into the plot
            footnote_text = f"TAS = {tas} kn at FL{fl}, Radiator Variant: {rad}\n$^*$Radiator Share per FCM"
            ax.text(1.0, -0.08, footnote_text, ha='right', va='top', transform=ax.transAxes, fontsize=10)
        
            # Save and show the plot
            if saving and ax.texts:
                
                file_path = create_plot_save_directory((f"{plot_params['name']}_tas{tas}_fl{fl}_{rad}_weighting{weighting}.png"),  weighting, fl)
                plt.savefig(file_path, bbox_inches='tight')
    
            plt.show() if show_plot and ax.texts else plt.close()

def plot_grid_radiator_eval(plot_params, params_general, show_plot, saving=True):
    # Plot a heatmap-like representation of power needs by components, with specific formatting.
    # The same as plot_grid but instead of power_range, on the y-axis the different radiator variants are plotted.

    data = params_general['data']
    fl_set = params_general['fl']
    weightings = params_general['weightings']
    true_airspeeds = params_general['tas']
    radiator_variants = params_general['radiator_variants']
    # Sort radiator_variants according to the specified order
    radiator_order = ["None", "Low dp - Large Size", "Med dp - Med Size", "High dp - Small Size"]
    radiator_variants = sorted(radiator_variants, key=lambda x: radiator_order.index(x) if x in radiator_order else len(radiator_order))
    titles = params_general['titles']
    module_counts = params_general['modulecounts']
    power_constraints = params_general['power_constraints']

    for weighting, fl, tas, module_count, power_constraint in itertools.product(weightings, fl_set, true_airspeeds, module_counts, power_constraints):

        for df1 in zip(data):

            #Formate the data to the needed format
            df, _  = format_data_for_plot(df1[0], plot_params['components'], fl, tas, radiator_variants, [power_constraint], weighting, eol_col='eol_(bool)', module_count=module_count)
            
            # Sort df according to the specified radiator variant order
            radiator_order = ["None", "Low dp - Large Size", "Med dp - Med Size", "High dp - Small Size"]
            
            if df.empty:
                print(f"No data available for Component Powers {title} at FL {fl} or for weighting {weighting}. Skipping plot.")
                continue  # Skip plotting if no data exists

            # Set up the figure and axis
            fig, ax = plt.subplots(figsize=(10, 8))

            # Define the colormap and normalization
            norm, cmap = create_colormap_power_grid(plot_params['vmin'], plot_params['vmax'])

            # Adjust y-ticks to be centered on the colored boxes
            set_y_axis_power_grid_radiator_eval(ax, radiator_variants)

            # Plot each cell with a gap between every second column
            create_cells_power_grid(df, ax, cmap, norm)
            annotate_boxes(ax, df, cell_width=1, cell_height=2)

            # Adjust xlim to ensure the first cell is fully inside the plot
            set_x_axis_power_grid(ax, df)
            ax2 = create_second_x_axis_power_grid(ax, df)
            ax2.set_xticklabels([col.replace(' Power (kW)_bol', '').replace(' Power (kW)_eol', '') for col in df.columns[1::2]])
            ax2.set_xticklabels(plot_params['names'])

            # Add colorbar
            add_colorbar_power_grid(fig, norm, cmap, ax)

            # Set the title centered between the colored boxes
            title = f"{plot_params['name']} (kW)"
            ax.set_title(f"{title}", pad=30, loc='center', fontsize=14)

            # Create footnote text and insert it into the plot
            footnote_text = f"FCM Equivalent Power Demand = {power_constraint/module_count} (kW), TAS = {tas} kn at FL{fl}\n$^*$Radiator Share per FCM"
            ax.text(1.0, -0.08, footnote_text, ha='right', va='top', transform=ax.transAxes, fontsize=10)

            # Save and show the plot
            if saving and ax.texts:
                file_path = create_plot_save_directory((f"{plot_params['name']}_tas{tas}_fl{fl}_weighting{weighting}.png"),  weighting, fl)
                plt.savefig(file_path, bbox_inches='tight')

            plt.show() if show_plot and ax.texts else plt.close()