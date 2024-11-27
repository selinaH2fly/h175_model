import pandas as pd
import matplotlib.pyplot as plt
from architecture import Pressuredrop

# Do you want to vary one boundary condition? If not no plots will be made, but results will be safed in excel.
vary_bc = True

# Do you want to compare all temperatures, all pressures and all flows in each one plot?
plot_temp_pr_vd = True



if vary_bc is True: # Adjust Input_dict only if you want to vary a boundary condition
    # input_dict = {"Variable_Name": ["Variable_Name in Architecture", [List of Values], "Text for plotting"]}

    #input_dict = {"Vdot_in" : ["Vdot_1", [8/60, 10/60, 12/60], "BoP Eingangsvolumenstrom l/s"]}
    #input_dict = {"p_in": ["p_1", [1.1, 1.15, 1.2, 1.25, 1.3], "Input Pressure [bar]"]} #1.3, 1.35, 1.4, 1.45, 1.5, 1.55, 1.6
    input_dict = {"pipe_diameter" : ["pipe_diameter", [0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05], "pipe inner diameter [m]"],
                  "pipeturn_diameter": ["pipeturn_diameter", [0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05], "pipeturn inner diameter [m]"]}
else:
    input_dict = None

# input
bc_dict = {"T_in" : 273.15 + 60.0,
            "Vdot_in" : 3.418,   # either vdot or p_in
            #"p_in" : 1.3,
            "p_end" : 1,
            "pipe_diameter" : 0.032,
            "pipe_length" : 5,
            "pipe_roughness" : 0.0016,
            "number_turn" : 5
           }
 
result_dict = {"Vdot_in" :              ['', [], 'BoP Input flow [l/s]'], 
                "p_in" :                ["", [], 'pipe pressure drop [bar]'],
                "dp_pipe":              ["", [], "pressure drop straight pipe [bar]"],
                "mass" :                ["", [], "pipe mass including coolant [kg]"],
                "dp_turn":              ["", [], "pressure drop 90°turn [bar]"]}

##########   calculation ###########################################################################################
excel_dict = {}
result_dict_new = {}
key_init = "Pressuredrop.initialize(%s, %s, %s)" %(input_dict, result_dict, bc_dict)
circ, input_dict, result_dict_new = eval(key_init)
print("Start to evaluate architecture ")
result_dict_new = circ.analyse_arch(input_dict, result_dict_new)

for name in result_dict_new:    # rewrite results in one dictionary
    excel_dict["%s"%(name)] = result_dict_new[name][1]

#max_len = 0    # fills gap in excel_dict with 0, important for architectures without second pump
#for name in excel_dict:
 #   list_len = len(excel_dict[name])
  #  if list_len > max_len:
   #     max_len = list_len
#for name in excel_dict:
 #   while len(excel_dict[name]) < max_len:
  #      excel_dict[name].append(0)

if input_dict is not None:
    for name in input_dict:
            excel_dict[input_dict[name][2]] = input_dict[name][1]
data = pd.DataFrame(excel_dict)
datatoexcel = pd.ExcelWriter('results.xlsx')
data.to_excel(datatoexcel)
datatoexcel.close()

if vary_bc is True and plot_temp_pr_vd is True:        # condition that all temp, vdot and pressure get plottet in one plot
     for input_name in input_dict:                  # just to get the key of input_dict, no loop!
        for result_name in result_dict_new:          # loops through all result
            if ("vdot" in result_name) or ("Vdot" in result_name):
                plt.plot(input_dict[input_name][1], result_dict_new[result_name][1], label=result_dict_new[result_name][2])
        plt.ylabel('Flow in Branches in [l/s]')
        plt.xlabel(input_dict[input_name][2])
        plt.legend()
        plt.grid()
        plt.show()
        for result_name in result_dict_new:
            if "dot_" not in result_name and (("t_in" in result_name) or ("t_out" in result_name) or ("T_" in result_name)):
                plt.plot(input_dict[input_name][1], result_dict_new[result_name][1], label=result_dict_new[result_name][2])
        plt.ylabel('Temperature in [K]')
        plt.xlabel(input_dict[input_name][2])
        plt.legend(loc = 'lower left')
        plt.grid()
        plt.show()
        for result_name in result_dict_new:
            if "delta_p" in result_name or "dp_" in result_name:
                plt.plot(input_dict[input_name][1], result_dict_new[result_name][1], label=result_dict_new[result_name][2])
                
            if "p_in" in result_name:
                y = 0
                while y < len(result_dict_new[result_name][1]):
                    result_dict_new[result_name][1][y] = 1 - result_dict_new[result_name][1][y]
                    y +=1
                plt.plot(input_dict[input_name][1], result_dict_new[result_name][1], label=result_dict_new[result_name][2])
        plt.ylabel('pipe pressure drop [bar]')
        plt.xlabel(input_dict[input_name][2])
        plt.legend()
        plt.grid()
        plt.show()

if vary_bc is True  and plot_temp_pr_vd is False:
    for input_name in input_dict:                  # just to get the key of input_dict, no loop!
        for result_name in result_dict_new:         # loops through all result
            plt.plot(input_dict[input_name][1], result_dict_new[result_name][1])
            plt.ylabel(result_dict_new[result_name][2])
            plt.xlabel(input_dict[input_name][2])
            plt.grid()
            plt.show()



