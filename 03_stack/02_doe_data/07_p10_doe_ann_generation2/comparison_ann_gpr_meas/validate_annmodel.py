import torch
import numpy as np
from ann_model import ANN_Stack_Model
from gpr_model import ExactGPModel
import torch.nn.functional as F
import gpytorch
import matplotlib.pyplot as plt
# Define a GP model
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood=gpytorch.likelihoods.GaussianLikelihood())
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
    
class GPRModelContainer:
    def __init__(self, model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names):
        self.model = model
        self.likelihood = likelihood
        self.input_data_mean = input_data_mean
        self.input_data_std = input_data_std
        self.target_data_mean = target_data_mean
        self.target_data_std = target_data_std
        self.feature_names = feature_names

def load_gpr_model(file_path):
    # Load the saved dictionary
    gpr_save_dict = torch.load(file_path)
    
    # Extract components
    model_state_dict = gpr_save_dict['model_state_dict']
    likelihood_state_dict = gpr_save_dict['likelihood_state_dict']
    input_data_mean = gpr_save_dict['input_data_mean']
    input_data_std = gpr_save_dict['input_data_std']
    target_data_mean = gpr_save_dict['target_data_mean']
    target_data_std = gpr_save_dict['target_data_std']
    feature_names = gpr_save_dict['feature_names']
    train_input_tensor = gpr_save_dict['train_input_tensor']
    train_target_tensor = gpr_save_dict['train_target_tensor']

    # gpr_input_data_mean_array = np.array(gpr_input_data_mean)
    # gpr_input_data_std_array = np.array(gpr_input_data_std)

    # Initialize the model and likelihood
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    gpr_model = ExactGPModel(train_input_tensor, train_target_tensor, likelihood)
    
    # Load the state dictionaries into the model and likelihood
    gpr_model.load_state_dict(model_state_dict)
    likelihood.load_state_dict(likelihood_state_dict)

    # Set the model and likelihood in evaluation mode
    gpr_model.eval()
    likelihood.eval()

    # Return a single encapsulated object
    return GPRModelContainer(gpr_model, likelihood, input_data_mean, input_data_std, target_data_mean, target_data_std, feature_names)



# current_A_values = [50,100,200,300,400,450,500,550,600,650]
# cathode_rh_in_perc = 64.24
# stoich_cathode = 1.45
# pressure_cathode_in_bara = 2.45
# temp_coolant_inlet_degC = 70
# temp_coolant_outlet_degC = 77.468
# stoich_anode = 1.5
# pressure_anode_in_bara = 2.4

# current_A_measured = 630
# voltage_V_measured = 169.132/275


current_A_values = [50,100,200,300,400,450,500,550,600,650]
cathode_rh_in_perc = 36.15
stoich_cathode = 3
pressure_cathode_in_bara = 2.8
temp_coolant_inlet_degC = 65
temp_coolant_outlet_degC = 68.417
stoich_anode = 2.3
pressure_anode_in_bara = 2.45

current_A_measured = 300
voltage_V_measured = 202.693/275

## ann model
# load the saved dictionary
ann_model_dict = torch.load('ann_model.pt')

# access the individual elements
ann_model_state_dict = ann_model_dict['model_state_dict']
ann_optimizer_state_dict = ann_model_dict['optimizer_state_dict']
ann_input_data_mean = ann_model_dict['input_data_mean']
ann_input_data_std = ann_model_dict['input_data_std']
ann_target_data_mean = ann_model_dict['target_data_mean']
ann_target_data_std = ann_model_dict['target_data_std']
ann_feature_names = ann_model_dict['feature_names']

ann_model=ANN_Stack_Model(num_inputs=8,num_outputs=1,hidden_layer_sizes=[64,64],dropout_prob=0.3)
ann_model.load_state_dict(ann_model_state_dict)
ann_model.eval()
ann_voltage_V_values=[]
for current_A in current_A_values:
    ann_current_norm                = (current_A - ann_input_data_mean[0] ) / ann_input_data_std[0] 
    ann_cathode_rh                  = (cathode_rh_in_perc - ann_input_data_mean[1] ) / ann_input_data_std[1]
    ann_stoich_cathode_norm         = ( stoich_cathode - ann_input_data_mean[2] ) / ann_input_data_std[2]
    ann_pressure_cathode_in_norm    = (pressure_cathode_in_bara - ann_input_data_mean[3])/ann_input_data_std[3]
    ann_temp_coolant_inlet_norm     = ( temp_coolant_inlet_degC - ann_input_data_mean[4] ) / ann_input_data_std[4]
    ann_temp_coolant_outlet_norm    = ( temp_coolant_outlet_degC - ann_input_data_mean[5] ) / ann_input_data_std[5]
    ann_stoich_anode_norm           = ( stoich_anode - ann_input_data_mean[6] ) / ann_input_data_std[6]
    ann_pressure_anode_in_norm      = ( pressure_anode_in_bara - ann_input_data_mean[7] ) / ann_input_data_std[7]

    ann_input_norm=torch.tensor([[ann_current_norm, ann_cathode_rh, ann_stoich_cathode_norm, ann_pressure_cathode_in_norm, ann_temp_coolant_inlet_norm, ann_temp_coolant_outlet_norm,ann_stoich_anode_norm, ann_pressure_anode_in_norm]])

    # make predictions
    with torch.no_grad(): #disable gradient computation
        ann_cell_voltage_norm = ann_model(ann_input_norm)

    #denormalize the output
    ann_cell_voltage_V = ann_cell_voltage_norm * ann_target_data_std + ann_target_data_mean
    ann_voltage_V_values.append(ann_cell_voltage_V.item())
    print(f"Current (A): {current_A}, Predicted Voltage by ann model (V): {ann_cell_voltage_V.item()}")

## gpr model
gpr_model = load_gpr_model("gpr_model_cell_voltage.pth")
gpr_voltage_V_values=[]

for current_A in current_A_values:
    gpr_current_norm                = (current_A - gpr_model.input_data_mean[0])                / gpr_model.input_data_std[0] 
    gpr_cathode_rh_norm             = (cathode_rh_in_perc - gpr_model.input_data_mean[1] )      / gpr_model.input_data_std[1]
    gpr_stoich_cathode_norm         = (stoich_cathode - gpr_model.input_data_mean[2])           / gpr_model.input_data_std[2]
    gpr_pressure_cathode_in_norm    = (pressure_cathode_in_bara - gpr_model.input_data_mean[3]) / gpr_model.input_data_std[3]
    gpr_temp_coolant_inlet_norm     = (temp_coolant_inlet_degC - gpr_model.input_data_mean[4])  / gpr_model.input_data_std[4]
    gpr_temp_coolant_outlet_norm    = (temp_coolant_outlet_degC - gpr_model.input_data_mean[5]) / gpr_model.input_data_std[5]
    gpr_stoich_anode_norm           = (stoich_anode - gpr_model.input_data_mean[6])             / gpr_model.input_data_std[6]
    gpr_pressure_anode_in_norm      = (pressure_anode_in_bara - gpr_model.input_data_mean[7])   / gpr_model.input_data_std[7]

    gpr_input_norm=torch.tensor([[gpr_current_norm, gpr_cathode_rh_norm, gpr_stoich_cathode_norm, gpr_pressure_cathode_in_norm, gpr_temp_coolant_inlet_norm, gpr_temp_coolant_outlet_norm, gpr_stoich_anode_norm, gpr_pressure_anode_in_norm]])

    with torch.no_grad(): #disables gradient calculation for interference
        gpr_cell_voltage_norm = gpr_model.model(gpr_input_norm)

    #denormalize the output
    gpr_cell_voltage_V = gpr_cell_voltage_norm.mean * gpr_model.target_data_std + gpr_model.target_data_mean
    #append the result to the list
    gpr_voltage_V_values.append(gpr_cell_voltage_V.item())
    print(f"Current (A): {current_A}, Predicted Voltage by gpr (V): {gpr_cell_voltage_V.item()}")

#print('predicted voltage by gpr model:', gpr_cell_voltage_V)
#plot 'gpr_cell_voltage_V' vs 'current_A'
plt.figure(figsize=(8,6))
plt.plot(current_A_measured,voltage_V_measured,marker='x',linestyle='-',color='k',label='measured')
plt.plot(current_A_values,ann_voltage_V_values,marker='o',linestyle='-',color='r',label='ANN Model')
plt.plot(current_A_values,gpr_voltage_V_values,marker='o',linestyle='-',color='b',label='GPR Model')
plt.title('Model Voltage vs Current')
plt.xlabel('Current / A')
plt.ylabel('Predicted Voltage (V)')
plt.ylim(0.3,1)
plt.legend()
plt.grid(True)
plt.show()