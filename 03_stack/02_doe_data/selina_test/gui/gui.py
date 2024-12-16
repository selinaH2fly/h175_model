import customtkinter as ctk 
import tkinter as tk
import pdp.pdp
import torch
import customtkinter as ctk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

ctk.set_appearance_mode('dark')
ctk.set_default_color_theme('dark-blue')

class App(ctk.CTk): 
    def __init__(self, title, size, model_container, pdp_plotter, fig):

        # main setup
        super().__init__()
        self.title(title)
        self.geometry(f'{size[0]}x{size[1]}')

        model = model_container.model
        feature_names = model_container.feature_names 
        self.fig = fig
        # widgets
        self.menu = Menu(self, pdp_plotter)
        self.main = Main(self, self.menu, model, fig)

        self.mainloop()



class FeatureManager:
    def __init__(self, feature_ranges, default_values, feature_names):
        self.feature_ranges = feature_ranges  # Dict with {feature: (min, max)}
        self.default_values = default_values  # Dict with {feature: default_value}
        self.current_values = default_values.copy()
        self.feature_names = feature_names

    def set_feature_value(self, feature, value):
        if feature in self.feature_ranges:
            min_val, max_val = self.feature_ranges[feature]
            if min_val <= value <= max_val:
                self.current_values[feature] = value
            else:
                raise ValueError(f"Value for {feature} must be in range {min_val} to {max_val}.")
        else:
            raise KeyError(f"Feature {feature} not found.")

    def get_feature_value(self, feature):
        return self.current_values.get(feature, None)
    
    def get_normalized_values(values, features): 
        input_data_dict = dict(zip(features, values))
        input_data_tensor = torch.tensor(list(input_data_dict.values()), dtype=torch.float32).T
        input_data_mean = input_data_tensor.mean(dim=0)
        input_data_std = input_data_tensor.std(dim=0)
        input_value = (input_data_tensor - input_data_mean) / input_data_std

        return input_value, input_data_mean, input_data_std

class Menu(ctk.CTkFrame):
    def __init__(self, parent, pdp_plotter):
        super().__init__(parent)
        self.pdp_plotter=pdp_plotter
        self.feature_names = self.pdp_plotter.feature_names
        self.feature_ranges = self.pdp_plotter.feature_ranges
        self.input = self.pdp_plotter.input
        self.widget_dict = {}  
        self.widget_dict["fixed Value"] =  self.feature_names[0]

        self.create_widgets_variables()
        self.create_other_widgets()

    def update_labels(self, value, name):
        label = self.widget_dict[f"label_{name}"]
        label.configure(text=f"{name}: {value:.2f}")  
        self.widget_dict[f"slider_{name}"] = float(value)


    

    def combobox_callback(self, choice):
        self.widget_dict["fixed Value"] = choice


    def create_widgets_variables(self):


        label_combobox = ctk.CTkLabel(master=self, text="choose your fixed Value")
        label_combobox.pack(padx=20, pady=(5, 5))  
        combobox = ctk.CTkComboBox(master=self, values=self.feature_names, command=self.combobox_callback)
        combobox.pack(padx=20, pady=(10, 10))  

        for i in self.feature_names:

            frame = ctk.CTkFrame(master=self)
            frame.pack(padx=20, pady=10, fill="x")
            label = ctk.CTkLabel(master=frame, text=f"{i}: {self.input[i]}")
            label.pack(pady=(5, 5))  





            slider = ctk.CTkSlider(master=frame, from_=self.feature_ranges[i][0], to=self.feature_ranges[i][1], number_of_steps=100)
            slider.pack() 
            min_label = ctk.CTkLabel(master=frame, text=str(self.feature_ranges[i][0]), font=("Arial", 14, "bold"))
            min_label.pack(side="left", padx=20)

            max_label = ctk.CTkLabel(master=frame, text=str(self.feature_ranges[i][1]), font=("Arial", 14, "bold"))
            max_label.pack(side="right",padx=20)

            self.widget_dict[f"slider_{i}"] = slider.get()
            self.widget_dict[f"label_{i}"] = label
           
            slider.configure(command=lambda value, name=i: self.update_labels(value, name))

        self.pack(expand=True)
        # 30% breite, 100 % Höhe
        self.place(x=0, y=0, relwidth=0.3, relheight=1)


        #self.create_widgets(feature_names)
        #self.create_layout()

    def update_label(self, value):
        self.current_A_label.configure(text=f"Curr A: {int(float(value))}")
        print(int(float(value)))
        return int(float(value))
    

    
    def _quit(self):
        self.quit()     # stops mainloop
        self.destroy()  
    
    def run_plot(self):
        if 'fixed Value' in self.widget_dict:
            print(self.widget_dict)

        else: 
            print("choose your fixed value!!")
        return self.widget_dict
    
    def create_other_widgets(self): 

        self.quit_button = ctk.CTkButton(master=self, text="Quit", command=self._quit)
        self.run_Button = ctk.CTkButton(master=self, font=("Arial Bold", 15), text="create Plot", command=self.run_plot)
        self.quit_button.pack(side=tk.BOTTOM)
        self.run_Button.pack(padx=20, pady=(0, 20))

class Main(ctk.CTkFrame): 
    def __init__(self, parent, menu, model, fig):
        super().__init__(parent)    
        self.menu = menu
        self.place(relx=0.3, y=0, relwidth=0.7, relheight=1)

        self.create_border()
        

        frame = ctk.CTkFrame(master=self)
        #label = ctk.CTkLabel(master = frame, text = "plot", bg_color='red')
        #label.pack(expand=True, fill='both')
        frame.pack(side='left', expand=True, fill='both', padx=20, pady=20)
        self.plot_plots(fig, frame)


    def create_border(self):
        self.outer_frame = ctk.CTkFrame(master=self, fg_color="gray")  
        vertical_margin = 10
        self.outer_frame.place(x=0, y=vertical_margin, relwidth=0.005,  relheight=1)

    def get_feature_values(self): 
        return self.menu.widget_dict



    def plot_plots(self, fig, frame):
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)
        pass
