# Import libraries
import os
import csv
import numpy as np
import torch
import gpytorch
import matplotlib.pyplot as plt
import random
from pathlib import Path
import argparse

# Import custom classes and functions
import parameters
from file_handling import create_experiment_folder
from gpr_model import ExactGPModel
from MultitaskGPModel import MultitaskGPModel
from data_processing import load_high_amp_doe_data, load_high_temp_doe_data, load_BBM_PowerCell_DoE, preprocess_data
from prediction_performance_evaluation import eval_prediction_performance, plot_prediction_performance, create_prediction_performance_video
from partial_dependence_analysis import plot_partial_dependence
from train_gpr_model import train_gpr_model

# Entry point of the script
if __name__ == '__main__':
    # batch run, single task model

    # define the target groups
    target_groups = {
    "debug": ["U_Stack"],
    "debug2": ["xN2_an_out_frac_gas","xH2Ovap_an_out_frac_gas","m_dot_an_out_liq_g_s"],
    "general_performance": ["U_Stack","P_el_kW","P_fuel_kW"],
    "anode_outlet": ["m_dot_an_out_gas_g_s","p_an_out_bara","T_an_out_K"],
    "anode_composition": ["xH2Ovap_an_out_frac_gas","xH2_an_out_frac_gas","xN2_an_out_frac_gas","m_dot_an_out_liq_g_s"],
    "cathode_outlet": ["m_dot_cat_out_gas_g_s","p_cat_out_bara","T_cat_out_K"],
    "cathode_composition": ["xN2_cat_out_frac_gas","xO2_cat_out_frac_gas","m_dot_cat_out_liq_g_s","xH2Ovap_cat_out_frac_gas"],
    "coolant_outlet": ["T_cool_out_K","p_cool_out_bara"],
    "internal_state": ["RH_an_vol1_percent","RH_an_vol2_percent","RH_an_vol3_percent","RH_an_vol4_percent","RH_an_vol5_percent","RH_cat_vol1_percent","RH_cat_vol2_percent","RH_cat_vol3_percent","RH_cat_vol4_percent","RH_cat_vol5_percent","water_mem_vol1_1","water_mem_vol2_1","water_mem_vol3_1","water_mem_vol4_1","water_mem_vol5_1"],
    "all": ["U_Stack","P_el_kW","P_fuel_kW","T_cool_out_K","p_cool_out_bara","m_dot_an_out_gas_g_s","p_an_out_bara","T_an_out_K","xH2Ovap_an_out_frac_gas","xH2_an_out_frac_gas","xN2_an_out_frac_gas","m_dot_cat_out_gas_g_s","p_cat_out_bara","T_cat_out_K","xH2Ovap_cat_out_frac_gas","xN2_cat_out_frac_gas","xO2_cat_out_frac_gas","m_dot_an_out_liq_g_s","m_dot_cat_out_liq_g_s","RH_an_vol1_percent","RH_an_vol2_percent","RH_an_vol3_percent","RH_an_vol4_percent","RH_an_vol5_percent","RH_cat_vol1_percent","RH_cat_vol2_percent","RH_cat_vol3_percent","RH_cat_vol4_percent","RH_cat_vol5_percent","water_mem_vol1_1","water_mem_vol2_1","water_mem_vol3_1","water_mem_vol4_1","water_mem_vol5_1"]
    }
    # Prompt user to select a group
    print("Please select a group:")
    print("general_performance: ", ", ".join(target_groups["general_performance"]))
    print("anode_outlet: ", ", ".join(target_groups["anode_outlet"]))
    print("anode_composition: ", ", ".join(target_groups["anode_composition"]))
    print("cathode_outlet: ", ", ".join(target_groups["cathode_outlet"]))
    print("cathode_composition: ", ", ".join(target_groups["cathode_composition"]))
    print("coolant_outlet: ", ", ".join(target_groups["coolant_outlet"]))
    print("internal_state: ", ", ".join(target_groups["internal_state"]))
    group = input("Enter group name (general_performance, anode_outlet, anode_composition, cathode_outlet, cathode_composition, coolant_outlet or internal_state): ")
    # Validate group selection
    if group not in target_groups:
        print(f"Invalid group '{group}'. Please select from general_performance, anode_outlet, cathode_outlet, coolant_outlet or internal_state.")
   # prompt user to select component model or standalone model
    print("Please select if this model should be used standalone or as a component model embedded into a system model")
    usecase = input("Enter standalone or embedded: ")
    # validate usecase
    if usecase != "standalone" and usecase !="embedded":
            print("Invalid use case selected")
    internal =0
    if group == "anode_composition" or group =="cathode_composition" or group == "internal_state":
         internal =1        
    parser = argparse.ArgumentParser(description="Train a Gaussian process regression model on Powercell DoE data (measurement)")
    # parser.add_argument("-t", "--target", type=str, help="Target variable for Gaussian process regression", default="cell_voltage")
    parser.add_argument("-c", "--cutoff", type=float, help="Datapoints below cutoff current are removed from training data", default=20.0)
    parser.add_argument("-m", "--model", type=str, help="Load a pretrained GPR model", default=None)
    parser.add_argument("--data", type=str, choices=["high_amp","high_temp"], help="Select the DoE dataset (data s.t. std. MEA is default)", default="BBM_PowerCell") 
    args = parser.parse_args()        
   # sequentially process each target in the group
    selected_group = target_groups[group]
    for target in selected_group:
        start_dir = os.getcwd()
        print(f"Processing target: {target}")
        train_gpr_model(target, args.cutoff, args.model, args.data, usecase,internal)
        os.chdir(start_dir)
    print('-*'*50) 
    print(f"batch training of {group} is completed") 
    print('-*'*50) 