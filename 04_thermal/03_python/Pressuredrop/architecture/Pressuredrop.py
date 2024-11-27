import sys
import os

sys.path.insert(1, os.path.join(sys.path[0], '..'))
import ThermSim


'''
-----> Pipes ------> Turns ------>
1               2           3
'''
def initialize(input_dict, result_dict, bc_dict):

    circ = ThermSim.Circuit()
    pipe = ThermSim.Pipe(1, 2, "pipe")
    circ.add_comp(pipe)
    pipeturn = ThermSim.Pipeturn(2, 3, "pipeturn")
    circ.add_comp(pipeturn)


    """
    Provide input on boundary conditions, values are specified in run.py, compare.py and analyse.py
    """
    circ.add_bc("%s = %s"%(pipe.diameter, bc_dict["pipe_diameter"]))
    circ.add_bc("%s = %s"%(pipe.length, bc_dict["pipe_length"]))
    circ.add_bc("%s = %s"%(pipe.roughness, bc_dict["pipe_roughness"]))

    circ.add_bc("%s = %s"%(pipeturn.number, bc_dict["number_turn"]))
    circ.add_bc("%s = %s"%(pipeturn.diameter, bc_dict["pipe_diameter"]))

    circ.add_bc("%s = %f" %(pipeturn.p_out, bc_dict["p_end"]))    

    circ.add_bc("T_1 = %f" %bc_dict["T_in"])
    for name in bc_dict:
        if "Vdot_in" == name:
            circ.add_bc("Vdot_1 = %f" %bc_dict["Vdot_in"])
        elif "p_in" == name:
            circ.add_bc("%s = %f" %(pipe.p_in, bc_dict["p_in"]))


    """
    Relate the variable name in the circuit to the variable in result_dict and input_dict
    """
    if input_dict is not None:
        for name in input_dict:
            if name == "Vdot_in":
                input_dict[name][0] = pipe.Vdot_in
            if name == "p_in":
                input_dict[name][0] = pipe.p_in
            if name == "pipe_diameter":
                input_dict[name][0] = pipe.diameter
            if name == "pipeturn_diameter":
                input_dict[name][0] = pipeturn.diameter

    for name in result_dict:
        if name == "dp_pipe":
            result_dict[name][0] = pipe.delta_p
        elif name == "dp_turn":
            result_dict[name][0] = pipeturn.delta_p
        elif name == "p_in":
            result_dict[name][0] = pipe.p_in
        elif name == "Vdot_in":
            result_dict[name][0] = pipe.Vdot_in
        elif name == "mass":
            result_dict[name][0] = pipe.mass
      

    
    return circ, input_dict, result_dict
