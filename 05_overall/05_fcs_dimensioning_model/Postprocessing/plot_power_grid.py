# %% Imports:
import itertools
import pandas as pd
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.pyplot as plt

from get_plot_settings import *            

def plot_grid(plot_params, params_general, show_plot, saving=True, radiator_eval=False):
    """
    Plot a heatmap-like representation of power needs by components, with specific formatting.
    
    Parameters:
    - plot_params (dict): Plot configuration parameters
    - params_general (dict): General parameters containing data and settings
    - show_plot (bool): Whether to display the plot
    - saving (bool): Whether to save the plot to file
    - radiator_eval (bool): If True, plots radiator variants on y-axis instead of power range
    """

    data = params_general['data']
    fl_set = params_general['fl']
    weightings = params_general['weightings']
    true_airspeeds = params_general['tas']
    radiator_variants = params_general['radiator_variants']
    titles = params_general['titles']
    module_counts = params_general['modulecounts']
    
    if radiator_eval:
        power_constraints = params_general['power_constraints']
        iteration_params = itertools.product(weightings, fl_set, true_airspeeds, module_counts, power_constraints)
        radiator_order_set = ["None", "Low dp - Large Size", "Med dp - Med Size", "High dp - Small Size"]
    else:
        iteration_params = itertools.product(weightings, fl_set, true_airspeeds, radiator_variants, module_counts)

    for params_tuple in iteration_params:
        if radiator_eval:
            weighting, fl, tas, module_count, power_constraint = params_tuple
            data_iterator = zip(data) #TODO: Do we need zip(data)? 
            for df1 in data_iterator:
                df, _ = format_data_for_plot(
                    df1[0], plot_params['components'], fl, tas, radiator_variants, 
                    [power_constraint], weighting, eol_col='eol_(bool)', module_count=module_count
                )
                
                if df.empty:
                    print(f"No data available for Component Powers at FL {fl} or for weighting {weighting}. Skipping plot.")
                    continue

                title = None  # No title needed for radiator eval
                rad = None    # Not used in radiator eval
                
        else:
            weighting, fl, tas, rad, module_count = params_tuple
            data_iterator = zip(data, titles) #TODO: Do we need zip(data)? 
            for df1, title in data_iterator:
                df, power_range = format_data_for_plot(
                    df1, plot_params['components'], fl, tas, [rad], 
                    plot_params['power_range'], weighting, eol_col='eol_(bool)', module_count=module_count
                )
                plot_params['power_range'] = power_range
                
                if df.empty:
                    print(f"No data available for Component Powers {title} at FL {fl} or for weighting {weighting}. Skipping plot.")
                    continue
                
                power_constraint = None  # Not used in regular grid plot

        # Check if temperature components are being plotted
        temp_components = ['temp_coolant_inlet_(C)', 'temp_coolant_outlet_(C)']
        is_temperature_plot = any(comp in plot_params['components'] for comp in temp_components)
        
        # Set up the figure and axis
        fig, ax = plt.subplots(figsize=(10, 8))

        # Discard radiator_variant columns from the dataframe
        df_plot = df.drop(columns=[col for col in df.columns if 'radiator_variant' in col], errors='ignore')
    
        # Define the colormap and normalization
        norm, cmap, colorbar_label = create_colormap_power_grid(plot_params['vmin'], plot_params['vmax'], is_temperature_plot)

        # Adjust y-ticks to be centered on the colored boxes
        if radiator_eval:
            set_y_axis_power_grid_radiator_eval(ax, radiator_order_set) # TODO: Check if all radiator variants are present in the data

            # Remove NaN and keep only variants present in radiator_order_set
            valid_bol_variants = [v for v in radiator_order_set if v in df['radiator_variant_(str)_bol'].dropna().values]
            valid_eol_variants = [v for v in radiator_order_set if v in df['radiator_variant_(str)_eol'].dropna().values]

            # Create a mask for valid rows and sort according to radiator_order_set; TODO: This only works if there are no gaps in between the radiator variants
            df_bol_sorted = (
                df[df['radiator_variant_(str)_bol'].isin(valid_bol_variants)]
                .set_index('radiator_variant_(str)_bol')
                .loc[valid_bol_variants]
                .reset_index()
            )

            df_eol_sorted = (
                df[df['radiator_variant_(str)_eol'].isin(valid_eol_variants)]
                .set_index('radiator_variant_(str)_eol')
                .loc[valid_eol_variants]
                .reset_index()
            )
            
            create_cells_radiator_eval(df_bol_sorted.drop(columns=[col for col in df_bol_sorted.columns if 'radiator_variant' in col], errors='ignore'), ax, cmap, norm, eol=False)
            create_cells_radiator_eval(df_eol_sorted.drop(columns=[col for col in df_eol_sorted.columns if 'radiator_variant' in col], errors='ignore'), ax, cmap, norm, eol=True)

            annotate_boxes_radiator_eval(ax, df_bol_sorted.drop(columns=[col for col in df_bol_sorted.columns if 'radiator_variant' in col], errors='ignore'), cell_width=1, cell_height=2, eol=False)
            annotate_boxes_radiator_eval(ax, df_eol_sorted.drop(columns=[col for col in df_eol_sorted.columns if 'radiator_variant' in col], errors='ignore'), cell_width=1, cell_height=2, eol=True)


        else:
            set_y_axis_power_grid(ax, plot_params['power_range']/module_count)
            create_cells_power_grid(df_plot, ax, cmap, norm)
            annotate_boxes(ax, df_plot, cell_width=1, cell_height=2)
        
        
        # Adjust xlim to ensure the first cell is fully inside the plot
        set_x_axis_power_grid(ax, df_plot)
        ax2 = create_second_x_axis_power_grid(ax, df_plot)
        ax2.set_xticklabels([col.replace(' Power (kW)_bol', '').replace(' Power (kW)_eol', '') for col in df_plot.columns[1::2]])
        ax2.set_xticklabels(plot_params['names'])
        
        add_colorbar_power_grid(fig, norm, cmap, ax, label=colorbar_label)

        # Create footnote text and plot title
        plot_title = f"{plot_params['name']}"
        if radiator_eval:
            if is_temperature_plot:
                footnote_text = f"FCS Equivalent Power Demand = {power_constraint:.0f} kW, TAS = {tas} kn at FL{fl}"
            else:
                footnote_text = f"FCM Equivalent Power Demand = {power_constraint/module_count:.0f} kW, TAS = {tas} kn at FL{fl}\n$^*$Share per FCM ({module_count} FCMs in FCS)"
            filename = f"{plot_params['name']}_tas{tas}_fl{fl}_weighting{weighting}.png"
        else:
            footnote_text = f"TAS = {tas} kn at FL{fl}, Radiator Variant: {rad}\n$^*$Share per FCM ({module_count} FCMs in FCS)"
            filename = f"{plot_params['name']}_tas{tas}_fl{fl}_{rad}_weighting{weighting}.png"

        ax.set_title(f"{plot_title}", pad=30, loc='center', fontsize=14)
        ax.text(1.0, -0.08, footnote_text, ha='right', va='top', transform=ax.transAxes, fontsize=10)
    
        # Save and show the plot
        if saving and ax.texts:
            file_path = create_plot_save_directory(filename, weighting, fl)
            plt.savefig(file_path, bbox_inches='tight')

        plt.show() if show_plot and ax.texts else plt.close()