#%% Imports
import itertools
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.lines as mlines

from get_plot_settings import *

# %% PLOT: Polcurve single BoL/EoL
def plot_flex_xy_graphs(plot_params, params_general, show_plot, saving=True):
    """
    Plots the polarization curves for multiple datasets.

    Parameters:
    - data: List of DataFrames, where each DataFrame contains the data to be plotted.
    - titles: List of strings, corresponding to the titles for each dataset.
    - saving: Boolean, if True, saves the plots as PNG files.
    """
    data = params_general['data']
    fl_set = params_general['fl']
    weightings = params_general['weightings'] 
    titles = params_general['titles']
    markers = params_general['markers_oL']
    graphs = plot_params['graphs']
    
    for weighting, fl in itertools.product(weightings,fl_set): 
        for df, title in zip(data, titles):
            if df.empty:
                print(f"No data available for Flex XY Plots {title} at FL {fl} and weighting {weighting}. Skipping plot.")
                continue  # Skip plotting if no data exists
            
            df_bol, df_eol = seperate_bol_eol(df)
            df_bol.sort_values(by="power_constraint_(kW)")
            df_eol.sort_values(by="power_constraint_(kW)")
            
            for idx, graph in enumerate(graphs, 1):
                x_data = graph[0]
                y_data = graph[1]
                xlim = graph[2]
                ylim = graph[3]
                
                try:
                    x_name = graph[4]
                except IndexError:
                    x_name = df_bol[x_data].name.replace('_', ' ')
                try:
                    y_name = graph[5]
                except IndexError:
                    y_name = df_bol[y_data].name.replace('_', ' ')
                title_name = f"{y_name} vs {x_name}"
                
                # Plot
                # Create the figure and axis
                fig1, ax1 = plt.subplots(figsize=(12, 8))
                #Bol data:
                ax1.plot(df_bol[x_data], df_bol[y_data], label=f'{y_name} BoL', color='tab:blue', linewidth=2, zorder=0)
                sc1 = ax1.scatter(df_bol[x_data], df_bol[y_data], 
                            
                            linewidth=1, zorder=1,
                            c=df_bol['module_net_power_(kW)'],
                            s=120, edgecolor='black',
                            cmap='jet',
                            vmin=plot_params['vmin'], vmax=plot_params['vmax']
                            ,)
    
                annotate_data(ax1, df_bol[x_data], df_bol[y_data], 
                            df_bol['module_net_power_(kW)'], "tab:blue", "tab:blue", -1)
                #EoL data:
                ax1.plot(df_eol[x_data], df_eol[y_data], label=f'{y_name} EoL', color='tab:orange', linewidth=2, zorder=0)
                sc2 = ax1.scatter(df_eol[x_data], df_eol[y_data],
                            linewidth=1, zorder=1,
                            c=df_eol['module_net_power_(kW)'],
                            s=120, edgecolor='black',
                            cmap='jet',
                            vmin=plot_params['vmin'], vmax=plot_params['vmax']
                            ,)
                annotate_data(ax1, df_eol[x_data], df_eol[y_data],
                            df_eol['module_net_power_(kW)'], "tab:orange", "tab:orange", -1)
                
                # Set up colormap for 'System Power (kW)'
                norm, cmap = create_colormap(plot_params['vmin'], plot_params['vmax'], cmap='viridis')
                # Add colorbar
                cbar = plt.colorbar(sc1, ax=ax1, label="module_net_power_(kW)", pad=0.02)
                cbar.ax.tick_params(labelsize=12)
                plt.title(f"{title_name}, at FL {int(fl)}, weighting {weighting}")
                sc1.set_clim(20, 140)
                
                ax1.grid(True, linestyle='--', alpha=0.6)
                ax1.set_xlabel(x_name)
                ax1.set_ylabel(y_name)  
                ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=12)
                #ax1.legend(loc='upper left', fontsize=12)
                ax1.set_ylim(ylim[0],ylim[1])
                ax1.set_xlim(xlim[0],xlim[1])
                
                # Adjust layout and save the plot if necessary
                fig1.tight_layout()
                if saving and ax1.collections:
                    # Save the figure
                    fig_number = f"{idx:02d}"
                    filename = f"{fig_number}_{y_name.replace(' ', '_').replace('/', '_')}_vs_{x_name.replace(' ', '_').replace('/', '_')}.png"
                    file_path = create_plot_save_directory((f'{filename}_FL_{fl}_weighting_{weighting}.png'), weighting, fl)
                    plt.savefig(file_path, bbox_inches='tight')

                # Show the plot
                plt.show() if show_plot and ax1.collections else plt.close()
