function [cell_voltage_V,press_cat_out_bara,Temp_cat_out_degC,RH_cat_out_perc,press_an_out_bara, Temp_an_out_degC, press_cool_out_bara, Temp_cool_out_degC] = test_function(current_A, pressure_cathode_in_bara, temp_cathode_in_degC, cathode_rh_in_perc,stoich_cathode, pressure_anode_in_bara, temp_anode_in_degC, anode_rh_in_perc, H2_concentration,stoich_anode,temp_coolant_inlet_degC,flow_coolant_lpm)
cell_voltage_V      = 1;
press_cat_out_bara  = 1;
Temp_cat_out_degC   = 1;
RH_cat_out_perc     = 1;
press_an_out_bara   = 1;
Temp_an_out_degC    = 1;
press_cool_out_bara = 1;
Temp_cool_out_degC  = 1;
coder.extrinsic('IRIS_ann_model_multi_target');
[cell_voltage_V,press_cat_out_bara,Temp_cat_out_degC,RH_cat_out_perc,press_an_out_bara, Temp_an_out_degC, press_cool_out_bara, Temp_cool_out_degC] = IRIS_ann_model_multi_target(current_A, pressure_cathode_in_bara, temp_cathode_in_degC, cathode_rh_in_perc,stoich_cathode, pressure_anode_in_bara, temp_anode_in_degC, anode_rh_in_perc, H2_concentration,stoich_anode,temp_coolant_inlet_degC,flow_coolant_lpm);