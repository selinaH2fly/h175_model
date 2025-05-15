#%% Imports

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from scipy.interpolate import griddata
import itertools
from get_plot_settings import *


# %% helper function:
def load_compressor_map(folder_path: str, compressor_type: str):
    """Find and load the latest CSV file ending with _{compressor_type}.csv."""
    files = sorted(
        (f for f in os.listdir(folder_path) if f.endswith(f"_{compressor_type}.csv")),
        reverse=True
    )
    if files:
        file_path = os.path.join(folder_path, files[0])
        print(f"Loaded: {file_path}")
        return pd.read_csv(file_path)
    print(f"No matching file for: {compressor_type}")
    return None 

def round_up_to_next_10(n):
    return (n + 9) // 10 * 10   

# %% PLOT: Compressormap from data
def plot_compressor_map_of_all_operating_points(plot_params, params_general, show_plot, saving=True, mode="bol"):
    """
    Plots the compressor map for multiple datasets in one plot.
    
    Parameters:
    - data: List of DataFrames, where each DataFrame contains the data to be plotted.
    - titles: List of strings, corresponding to the titles for each dataset.
    - colors: List of colors for each dataset.
    - markers: List of markers for each dataset.
    - saving: Boolean, if True, saves the plots as PNG files.
    """

    data = params_general['data']
    fl_set = params_general['fl']
    weightings = params_general['weightings'] 
    colors = params_general['colors']
    markers = params_general['markers']
    titles = params_general['titles']
    
    # Determine the filter mode
    filter_mode, mode_name = getMode(mode)

    # Create a colormap and normalize for the color gradient
    norm, cmap = create_colormap(plot_params['vmin'], plot_params['vmax'], cmap="jet")
    
    #Load Compressor Map data and calculate convex hull
    folder_path = os.getcwd()
    
    compressor_type = plot_params["compressor_type"]
    
    if compressor_type != "None":
        compressormap_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../Components"))
        compressor_map = load_compressor_map(compressormap_path, compressor_type)
        

        # Extract the required columns as numpy arrays
        corrected_massflow = compressor_map["corrected_massflow_g_s"].to_numpy()
        pressure_ratio = compressor_map["pressure_ratio"].to_numpy()
        efficiency = compressor_map["efficiency"].to_numpy()
    
        # Flatten the input arrays
        flattened_massflow = corrected_massflow.flatten()
        flattened_pressure_ratio = pressure_ratio.flatten()
        flattened_efficiency = efficiency.flatten()
    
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
    
    else:
        grid_efficiency = None
        
    non_empty_data = [df for df in data if not df.empty]
    
    #plot_params["x_lim"] = [0, round_up_to_next_10(max(flattened_massflow))+10]
    #plot_params["y_lim"] = [round(min(flattened_pressure_ratio)), round(max(flattened_pressure_ratio))]
    # empty list for plot legend icons
    legend_handles  = []
    for weighting, fl in itertools.product(weightings, fl_set):     
        fig, axs = plt.subplots(nrows=1, ncols=len(non_empty_data), figsize=(12, 10))
        axs = axs.flatten() if isinstance(axs, np.ndarray) else [axs]
        # Iterate through the data, titles, colors, and markers
        for i, (df, title, color, marker) in enumerate(zip(data, titles, colors, markers)):
            ax = axs[i]  # Select the appropriate subplot
            
            # Set title and axis labels
            plot_params.update({'title': titles[i]}) # Add subfigure title for each subplot

            configure_axes(ax, **plot_params)
            
            df = df[(df["eol (t/f)"] == filter_mode) & 
                    (df['current_A (Value)'] <= 700) &
                    (df['weighting ([0,1])'] == weighting) & 
                    (df['Flight Level (100x ft)'] == fl)] # filter out eol points, FL and points above 700 A
            
            if df.empty:
                print(f"No data available for ideal Compressor Map {title} for current_A <= 700, {mode_name} or weighting {weighting}. Skipping plot.")
                continue  # Skip plotting if no data exists
                
            if grid_efficiency is not None:
                # Plot the convex hull edges
                for simplex in hull.simplices:
                    ax.plot(points[simplex, 0], points[simplex, 1], 'gray', linestyle='--', linewidth=2)
                
                # Contour plot for efficiency over pressure ratio and corrected mass flow
                #contours = ax.contourf(grid_massflow, grid_pressure_ratio, grid_efficiency, levels=30, cmap="viridis")
                contours = ax.contourf(grid_massflow, grid_pressure_ratio, grid_efficiency, levels=np.linspace(0, 0.8, 17), cmap="viridis")
                fig.colorbar(contours, label="Compressor Efficiency", ticks=np.linspace(0, 0.8, 17), pad = 0.0001)    
                
                # Add efficiency contour lines and labels
                contour_lines = ax.contour(
                    grid_massflow,
                    grid_pressure_ratio,
                    grid_efficiency,
                    levels=24,  # Adjust number of contour lines
                    colors='black',
                    linestyles='--'
                )
                ax.clabel(contour_lines, inline=True, fontsize=10, fmt="%.2f")
            
            # Sort the operating points by 'Compressor Corrected Air Flow (g/s)'
            operating_points = df.sort_values(by='System Power (kW)')
            
            # Add a line plot connecting the operating points
            ax.plot(
                operating_points['Compressor Corrected Air Flow (g/s)'],
                operating_points['Compressor Pressure Ratio (-)'],
                color='k',
                linewidth=2,
                linestyle='-',
                zorder = 1,
                label='Operating Points'
                #label='Operating Point Connection'
            )
            
            # Plot the operating points
            scatter = ax.scatter(
                operating_points['Compressor Corrected Air Flow (g/s)'],
                operating_points['Compressor Pressure Ratio (-)'],
                c=operating_points['System Power (kW)'],
                cmap='jet', vmin=plot_params['vmin'], vmax=plot_params['vmax'],
                edgecolor='black',
                s=120,
                alpha=1,
                zorder = 2
            )
            
            fig.colorbar(scatter, label="System Net Power (kW)", ticks=np.linspace(10, plot_params['vmax'], 15), pad=0.02)
            
            # add system power values as text 
            for x, y, value in zip(operating_points['Compressor Corrected Air Flow (g/s)'], 
                                   operating_points['Compressor Pressure Ratio (-)'],
                                   operating_points['System Power (kW)']):
                y_text = y + 0.3
                
                # Draw a line from the point to the text
                ax.text(x, y_text, f'{value:.0f} kW', fontsize=10, ha='center', va='bottom', color = "k", zorder = 1)
                # Plot text
                ax.plot([x, x], [y, y_text], color='k', linestyle='dashed', linewidth=2, zorder = 0)
                
                
        # Increase the number of ticks on the x-axis
        ax.locator_params(axis='x', nbins=16)
        ax.set_ylim([plot_params["y_lim"][0],plot_params["y_lim"][1]])
        # Add title and a legend for the datasets
        fig.suptitle(f'Compressor Pressure Ratio vs Corrected Air Flow, {mode_name}, FL {fl}, Weighting {weighting}', fontsize=14)

        # Create a custom legend
        #fig.legend(legend_handles, [handle.get_label() for handle in legend_handles], loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.1), fontsize='medium', title='Legend')
        #legend_handles.clear()           
        plt.legend(loc='upper left')
        #plt.title("Compressor Map at FL120 (Iris Compressor)")
        plt.tight_layout()

        # Save the plot as a PNG file if saving is True
        if saving and ax.collections:
            file_path = create_plot_save_directory(f'Compressor_map_with_OP_{mode_name}_fl_{fl}_weighting_{weighting}.png', weighting, fl)
            plt.savefig(file_path, bbox_inches='tight')
        
        # Show the plot
        plt.show() #if show_plot and ax.collections else plt.close()