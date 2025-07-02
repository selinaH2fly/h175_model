import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.lines as mlines
import os
import sys

import numpy as np
import pandas as pd




def filter_data_by_fl_and_weight(df, fl_set, weighting):
    df = df[(df['flight_level_(100ft)'] == fl_set) & (df['weighting_(-)'] == weighting)]
    return df


def filter_data_by_fl_and_power_constraint(df, fl_set, power_constraint):
    df = df[(df['flight_level_(100ft)'] == fl_set) & (df['power_constraint_(kW)'] == power_constraint)]
    return df


def create_plot_save_directory(filename, weighting="None",fl="None", directory=""):
    if directory != "": 
        folder_name = os.path.join(f'{directory}',f'fl_{fl}',f'weighting_{weighting}')
    else: 
        folder_name = os.path.join(f'fl_{fl}',f'weighting_{weighting}')
    folder_path = os.path.join(os.getcwd(), folder_name)
    file_path = os.path.join(folder_path, filename)
    os.makedirs(folder_path, exist_ok=True)
    return file_path
 

def configure_axes(ax, **params):
        ax.set_title(params.get('title', 'Standard Titel'))
        ax.set_xlabel(params.get('x_label', 'X-Achse'))
        ax.set_xlim(params.get('x_lim', None))
        ax.set_ylabel(params.get('y_label', 'Y-Achse'))
        ax.set_ylim(params.get('y_lim', None))
        ax.grid(True)

def create_legend(ax, markers_oL):
        legend_bol = mlines.Line2D([], [], color='none', marker=markers_oL[0], 
                                      markerfacecolor='none', markeredgecolor='green', 
                                      markersize=11, linestyle='None', label='System Power BoL [kW]')
        legend_eol = mlines.Line2D([], [], color='none', marker=markers_oL[1],
                                      markerfacecolor='none', markeredgecolor='red', 
                                      markersize=11, linestyle='None', label='System Power EoL [kW]')
        
        ax.legend(handles=[legend_bol,legend_eol], loc='best')

def create_colormap(vmin, vmax, cmap='viridis'): 
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cmap = cm.ScalarMappable(norm=norm, cmap=cm.get_cmap(cmap))
        return norm, cmap



def seperate_bol_eol(df):
        df_bol = df[df["eol_(bool)"] == False]
        df_eol = df[df["eol_(bool)"] == True]
        return df_bol, df_eol



def add_colorbar(cmap, ax):
        # Add colorbar for the gradient
        cbar = plt.colorbar(cmap, ax=ax)
        cbar.set_label('System Net Power (kW)')
        
        # Set custom colorbar ticks
        #cbar.set_ticks([20, 50, 75, 100, 125, 150, 175])
        #cbar.ax.set_yticklabels([f'{int(t)} kW' for t in cbar.get_ticks()])


def plot_scatter(ax, x, y, color_data=None, label=None, marker='o', edgecolor='k', cmap='viridis', norm=None, size=100, zorder=None, alpha=1.0):
    scatter = ax.scatter(
        x, y, c=color_data, cmap=cmap, norm=norm, edgecolor=edgecolor, 
        s=size, marker=marker, label=label, zorder=zorder, alpha=alpha
    )
    return scatter

def getMode(mode): 
    return (True, "EoL") if mode == "eol" else (False, "BoL")

"""     
def get_values_generalParam_dict(dict): 
    data = dict['data']
    fl_set = dict['fl']
    fl_max = dict['fl_max']
    weightings = dict['weightings']
    cellcounts = dict['cellcounts']
    titles = dict['titles'] 
    colors = dict['colors']
    markers = dict['markers_oL']
    titles = dict['titles']   
    return [*dict.values()]
"""     
#######Systempower and System Effizienz
# Create the polynomial function
def poly(x, coeffs):
    return coeffs[0] * x**2 + coeffs[1] * x + (coeffs[2] if len(coeffs) > 2 else 0)
# Create the polynomial function and plot polynomial fit
def create_plot_polynomial_function(ax, x, linestyle, color, coeffs): 
    line_x = np.linspace(x.min(), x.max(), 500)
    line_y = poly(line_x, coeffs)
    line, = ax.plot(line_x, line_y, linestyle=linestyle, color=color, alpha=0.7)
    return line

def handles_lables_for_legends(handles, labels, scatter, title, label_suffix, line, formula): 
    handles.append(scatter)
    labels.append(f'{title} ({label_suffix}) Data')
    handles.append(line)
    labels.append(formula)



#####Power Grid
def create_colormap_power_grid(vmin, vmax, is_temperature_plot=False): 
        cmap = plt.cm.coolwarm
        if is_temperature_plot:
            label = 'Temperature (°C)'
            norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        else:
            label = 'Power (kW)'            
            norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)  # Logarithmic normalization
        return norm, cmap, label

def add_colorbar_power_grid(fig, norm, cmap, ax, label='Power (kW)'): 
        cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)
        cbar.set_label(label)
        return cbar

def set_y_axis_power_grid(ax, power_range): 
    y_tick_positions = np.arange(1, len(power_range) * 2, 2) - 0.5  # Center y-ticks by shifting them down
    ax.set_yticks(y_tick_positions)
    #power_range = [20,50,80,125,150,175]
    ax.set_yticklabels([f'{power_range[i]} kW' for i in range(len(power_range))])
    ax.set_ylim(-0.5, len(y_tick_positions) * 2 - 0.5)

def set_y_axis_power_grid_radiator_eval(ax, radiator_variants): 
    y_tick_positions = np.arange(1, len(radiator_variants) * 2, 2) - 0.5  # Center y-ticks by shifting them down
    ax.set_yticks(y_tick_positions)
    #power_range = [20,50,80,125,150,175]
    ax.set_yticklabels([f'{radiator_variants[i]}' for i in range(len(radiator_variants))])
    ax.set_ylim(-0.5, len(y_tick_positions) * 2 - 0.5)


def set_x_axis_power_grid(ax, df): 
    total_columns = df.shape[1] - 1 + (df.shape[1] - 2) // 2  # Adjusted number of columns with gaps
    ax.set_xlim(-0.5, total_columns + 0.5)

    # Calculate adjusted x-tick positions (centered)
    col_positions = [i + (i // 2) + 0.5 for i in range(df.shape[1] - 1)]
    ax.set_xticks(col_positions)

    # Set x-tick labels to alternate between 'BoL' and 'EoL'
    ax.set_xticklabels(['BoL' if i % 2 == 0 else 'EoL' for i in range(df.shape[1] - 1)])

def create_second_x_axis_power_grid(ax, df):
    # Add secondary x-axis on top, with centered labels above each pair of boxes
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())  # Ensure the limits are the same

    # Determine the tick positions for the secondary x-axis
    positions = [1 + 3 * i for i in range((df.shape[1] - 2) // 2 + 1)]  # Positions for labels, adjust to the center
    ax2.set_xticks(positions)
    return ax2


def create_cells_power_grid(df, ax, cmap, norm): 
    for i in range(len(df)):
        for j in range(df.shape[1] - 1):
            col_pos = j + (j // 2)  # Calculate position with gaps after every second column
            cell_value = df.iloc[i, j + 1]
            # Check if the cell value is numeric and not NaN
            if isinstance(cell_value, (int, float)) or pd.isna(cell_value):
                y_pos = i * 2  # This matches the actual index directly without inverting
                ax.imshow([[cell_value]], aspect='auto', cmap=cmap, norm=norm,
                            extent=[col_pos, col_pos + 1, y_pos, y_pos + 1])
                
def create_cells_radiator_eval(df, ax, cmap, norm, eol=False): 
    for i in range(len(df)):
        for j in range((df.shape[1] - 1)//2):
            if eol:
                col_pos = 3*j + 1
                cell_value = df.iloc[i, 2*j + 2]
            else:
                col_pos = 3*j
                cell_value = df.iloc[i, 2*j + 1]    
            # Check if the cell value is numeric and not NaN
            if isinstance(cell_value, (int, float)) or pd.isna(cell_value):
                y_pos = i * 2  # This matches the actual index directly without inverting
                ax.imshow([[cell_value]], aspect='auto', cmap=cmap, norm=norm,
                            extent=[col_pos, col_pos + 1, y_pos, y_pos + 1])



# %% PLOT: Power Grid, fancy
def annotate_boxes(ax, df, cell_width=1, cell_height=2):
    """
    Annotates each cell in the plot with its corresponding value, taking into account the gaps between columns.
    - ax: plt ax object of the plot (eg for 400 cells)
    - df: data of the plot (eg for 400 cells)
    - cell_width: int, size of the cell width
    - cell_height: int, size of the cell height
    """
    for i in range(len(df)):
        for j in range(df.shape[1] - 1):
            col_pos = j + (j // 2)  # Column position considering the gaps
            y_pos = i * cell_height-0.5  # Y position for each row
            
            # Get the cell value and handle NaN values
            cell_value = df.iloc[i, j + 1]
            
            if isinstance(cell_value, (int, float)) and not pd.isna(cell_value):
                # Round the value to the nearest integer
                cell_value = round(cell_value)
                if cell_value == 0: #<= cell_value <= 0.99:
                    # in case of radiator drag power, show "-" instead of "< 1" since it means that the radiator drag is not considered
                    if df.columns[j + 1].endswith('radiator_drag_power_(kW)_bol') or df.columns[j + 1].endswith('radiator_drag_power_(kW)_eol'):
                        # Annotate the cell with "-"
                        ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2, 
                                str("-"), color='black', ha='center', va='center')
                    else:
                        # Annotate the cell with "< 1"
                        ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2, 
                                str("< 1"), color='black', ha='center', va='center')
                # elif cell_value == 0:
                #     # Annotate the cell with "X"
                #     ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2, 
                #             str("X"), color='black', ha='center', va='center')
                    
                else:
                    
                    # Annotate the cell with the value
                    if df.columns[j + 1].endswith('radiator_drag_power_(kW)_bol') or df.columns[j + 1].endswith('radiator_drag_power_(kW)_eol') \
                        or df.columns[j + 1].endswith('radiator_heat_flux_(kW)_bol') or df.columns[j + 1].endswith('radiator_heat_flux_(kW)_eol') \
                            or df.columns[j + 1].endswith('evaporator_heat_flux_(kW)_eol') or df.columns[j + 1].endswith('evaporator_heat_flux_(kW)_bol'):
                        # Add a footnote sign for radiator drag power, radiator heat flux and evaporator heat flux
                        ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2,
                                str(f"{cell_value}$^*$"), color='black', ha='center', va='center')
                    else:
                        ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2,
                                str(cell_value), color='black', ha='center', va='center')

            else:
                # if it is NaN make it an X
                cell_value = "X"
                
                # Annotate the cell with the value
                ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2, 
                        str(cell_value), color='black', ha='center', va='center')
                
def annotate_boxes_radiator_eval(ax, df, cell_width=1, cell_height=2, eol=False):
    """
    Annotates each cell in the plot with its corresponding value, taking into account the gaps between columns.
    - ax: plt ax object of the plot (eg for 400 cells)
    - df: data of the plot (eg for 400 cells)
    - cell_width: int, size of the cell width
    - cell_height: int, size of the cell height
    """
    for i in range(len(df)):
        for j in range((df.shape[1] - 1)//2):

            if eol:
                col_pos = 3*j + 1
                cell_value = df.iloc[i, 2*j + 2]
            else:
                col_pos = 3*j
                cell_value = df.iloc[i, 2*j + 1]

            y_pos = i * cell_height-0.5  # Y position for each row
            
            if isinstance(cell_value, (int, float)) and not pd.isna(cell_value):
                # Round the value to the nearest integer
                cell_value = round(cell_value)
                if cell_value == 0: #<= cell_value <= 0.99:
                    # in case of radiator drag power, show "-" instead of "< 1" since it means that the radiator drag is not considered
                    if df.columns[2*j + 1].endswith('radiator_drag_power_(kW)_bol') or df.columns[2*j + 2].endswith('radiator_drag_power_(kW)_eol'):
                        # Annotate the cell with "-"
                        ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2, 
                                str("-"), color='black', ha='center', va='center')
                    else:
                        # Annotate the cell with "< 1"
                        ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2, 
                                str("< 1"), color='black', ha='center', va='center')
                # elif cell_value == 0:
                #     # Annotate the cell with "X"
                #     ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2, 
                #             str("X"), color='black', ha='center', va='center')
                    
                else:
                    
                    # Annotate the cell with the value
                    if df.columns[2*j + 1].endswith('radiator_drag_power_(kW)_bol') or df.columns[2*j + 2].endswith('radiator_drag_power_(kW)_eol') \
                        or df.columns[2*j + 1].endswith('radiator_heat_flux_(kW)_bol') or df.columns[2*j + 2].endswith('radiator_heat_flux_(kW)_eol') \
                            or df.columns[2*j + 1].endswith('evaporator_heat_flux_(kW)_eol') or df.columns[2*j + 2].endswith('evaporator_heat_flux_(kW)_bol'):
                        # Add a footnote sign for radiator drag power, radiator heat flux and evaporator heat flux
                        ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2,
                                str(f"{cell_value}$^*$"), color='black', ha='center', va='center')
                    else:
                        ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2,
                                str(cell_value), color='black', ha='center', va='center')

            else:
                # if it is NaN make it an X
                cell_value = "X"
                
                # Annotate the cell with the value
                ax.text(col_pos + cell_width / 2, y_pos + cell_height / 2, 
                        str(cell_value), color='black', ha='center', va='center')
                


def format_data_for_plot(df, components, fl_set, tas, rad, power_range = None, weighting = 0, eol_col='eol_(bool)', module_count = 1):
    """
    Formats the DataFrame for plotting by separating components based on the eol_(bool) column.
    Also checks if 'power_constraint_(kW)_bol' matches the stack power values within a tolerance and sets NaN if not.

    Parameters:
    - df (pd.DataFrame): The DataFrame to be formatted.
    - components (list): List of component columns to include in the formatted DataFrame.
    - eol_col (str): Name of the column containing 'True' or 'False' values to split by.
    - tolerance (float): The allowed tolerance factor for matching values.

    Returns:
    - pd.DataFrame: A formatted DataFrame for plotting.
    """

    # Create an empty DataFrame to store formatted data
    formatted_df = pd.DataFrame()
    if power_range is None:
        power_range = sorted(df['power_constraint_(kW)'].unique())

    # Filter the DataFrame based on the provided parameters
    df = df[
        (df['flight_level_(100ft)'] == fl_set) &
        (df['tas_(kn)'] == tas) &
        (df['radiator_variant_(str)'].isin(rad)) &
        (df['power_constraint_(kW)'].isin(power_range)) &
        (df['weighting_(-)'] == weighting)
    ]
    
    for component in components:
        # Filter out the columns related to the component
        component_df = df[[component, eol_col]].copy()

        # Separate the data based on eol_(bool)
        df_false = component_df[component_df[eol_col] == False].drop(columns=[eol_col]).reset_index(drop=True)
        df_false.columns = [f'{component}_bol']  # Rename the columns of df_false by adding _bol

        df_true = component_df[component_df[eol_col] == True].drop(columns=[eol_col]).reset_index(drop=True)
        df_true.columns = [f'{component}_eol']  # Rename the columns of df_true by adding _eol

        # Append to the formatted DataFrame
        formatted_df = pd.concat([formatted_df, df_false, df_true], axis=1)

    # Convert to numeric, coercing errors to NaN
    formatted_df['current_(A)_bol'] = pd.to_numeric(formatted_df['current_(A)_bol'], errors='coerce')
    formatted_df['current_(A)_eol'] = pd.to_numeric(formatted_df['current_(A)_eol'], errors='coerce')
    
    # Identify rows where current exceeds threshold for BOL and EOL
    # if current_threshold_A is not None:
    #     bol_exceeds_threshold = formatted_df['current_(A)_bol'] > current_threshold_A
    #     eol_exceeds_threshold = formatted_df['current_(A)_eol'] > current_threshold_A

    # Set all component power values to NaN if their corresponding current exceeds the threshold
    # for component in components:
    #     bol_col = f'{component}_bol'
    #     eol_col = f'{component}_eol'

        # if bol_col in formatted_df.columns:
        #     formatted_df.loc[bol_exceeds_threshold, bol_col] = np.nan

        # if eol_col in formatted_df.columns:
        #     formatted_df.loc[eol_exceeds_threshold, eol_col] = np.nan
    
    
    # Drop columns that should not be in the final DataFrame
    drop_columns = ['power_constraint_(kW)_eol','current_(A)_bol','current_(A)_eol']
    for drop_column in drop_columns:
        if drop_column in formatted_df.columns:
            formatted_df.drop(drop_column, axis=1, inplace=True)

    # Divide ratiator drag power by the module count
    if 'radiator_drag_power_(kW)_bol' in formatted_df.columns:
        formatted_df['radiator_drag_power_(kW)_bol'] /= module_count
    if 'radiator_drag_power_(kW)_eol' in formatted_df.columns:
        formatted_df['radiator_drag_power_(kW)_eol'] /= module_count

    # Divide radiator heat flux power by the module count
    if 'radiator_heat_flux_(kW)_bol' in formatted_df.columns:
        formatted_df['radiator_heat_flux_(kW)_bol'] /= module_count
    if 'radiator_heat_flux_(kW)_eol' in formatted_df.columns:
        formatted_df['radiator_heat_flux_(kW)_eol'] /= module_count

    # Convert numeric columns to absolute values
    numeric_columns = formatted_df.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        formatted_df[col] = formatted_df[col].abs()

    
    # # Return the radiator variants in the consistent order as the data in formatted_df
    # if 'radiator_variant_(str)' in df.columns:
    #     radiator_variants = df['radiator_variant_(str)'].unique()

    # Include the radiator variants in the formatted DataFrame
    # formatted_df['radiator_variant_(str)'] = df['radiator_variant_(str)']


    return formatted_df, power_range



def annotate_data(ax, x, y, system_power, color, edge_color, flip=1):
    """
    Annotates scatter points with 'system_power_(kW)' values.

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
        y_offset = flip * 0.1 * (y.max() - y.min())  # Dynamic vertical offset

        ax.annotate(power_val, 
                    (x.iloc[i], y.iloc[i] + y_offset),
                    textcoords="offset points", xytext=(0, flip * 10), ha='center', 
                    fontsize=10, color=color,
                    bbox=dict(facecolor='white', edgecolor=edge_color, boxstyle='round,pad=0.3'),
                    arrowprops=dict(arrowstyle='-', color=color, linewidth=0.8))