import os
import sys


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..','..','05_overall', '05_fcs_dimensioning_model')))
import file_handling

class Modelcontainer:
    #def __init__(self, parent, model_container, input):
    def __init__(self, path):
        self.path = path
        self.input_normalization=None, 
        self.target_normalization= None
        """         
        self.train_inputs = model_container.model.train_inputs[0]
        self.feature_names = model_container.feature_names 
        self.input_data_mean = model_container.input_data_mean, 
        self.input_data_std = model_container.input_data_std, 
        self.target_data_mean = model_container.target_data_mean
        self.target_data_std = model_container.target_data_std """
        self.model = self.load_model(path)


    def get_normalization(self, mean, std): 
        if isinstance(mean, tuple):
            mean = mean[0] 
        if isinstance(std, tuple):
            std = std[0] 
        return (mean, std)
    
    def load_model(self, path): 
        print(os.getcwd())
        three_levels_up = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
        trained_model = file_handling.load_gpr_model(os.path.join(three_levels_up,path))
        return trained_model
    



    

    def denormalize_input(self, normalization): 
        #targets = target_tensor.numpy() * target_normalization[1].numpy() + target_normalization[0].numpy()
        #X_temp_new_norm =  (input_denormalized - normalization[0]) / normalization[1]
        return self.model.model.train_inputs[0] * normalization[1]  + normalization[0]