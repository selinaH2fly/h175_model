import customtkinter as ctk 
import tkinter as tk

import torch

ctk.set_appearance_mode('dark')
ctk.set_default_color_theme('dark-blue')

class App(ctk.CTk): 
    def __init__(self, title, size, gpr_model_cell_voltage):

        # main setup
        super().__init__()
        self.title(title)
        self.geometry(f'{size[0]}x{size[1]}')

        model = gpr_model_cell_voltage.model
        feature_names = gpr_model_cell_voltage.feature_names 

        # widgets
        self.menu = Menu(self, feature_names)
        self.main = Main(self, self.menu, model)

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
    def __init__(self, parent, feature_names):
        super().__init__(parent)
        self.widgets = {}  
        self.create_widgets_variables(feature_names)
        self.create_other_widgets()

    def update_labels(self, value, name):
        label = getattr(self, f"label_{name}")
        label.configure(text=f"{name}: {value:.2f}")  # Wert des Sliders auf 2 Nachkommastellen runden
        self.widgets[f"slider_{name}"] = float(value)
        #print("neu: ", self.widgets)

        #print(f"Slider für {name} geändert auf Wert: {value:.2f}")

    def get_features_values(self, value, name):
        label = getattr(self, f"label_{name}")
        label.configure(text=f"{name}: {value:.2f}")  # Wert des Sliders auf 2 Nachkommastellen runden
        print(f"Slider für {name} geändert auf Wert: {value:.2f}")
        
    def create_widgets_variables(self, feature_names):
        # Dynamische Erstellung der Slider und Labels
        for i in feature_names:
            # Erstelle Label
            label = ctk.CTkLabel(master=self, text=f"{i}: 50")
            label.pack(padx=20, pady=(10, 10))  # Label mit Abstand

            # Erstelle Slider
            slider = ctk.CTkSlider(master=self, from_=0, to=100, number_of_steps=100)
            slider.pack(padx=20, pady=(10, 10))  # Slider mit Abstand

            # Speichere das Label-Slider-Paar im Dictionary
            self.widgets[f"slider_{i}"] = slider.get()
            setattr(self, f"label_{i}", label)
            setattr(self, f"slider_{i}", slider)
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

        print(self.widgets)
        return self.widgets
    
    def create_other_widgets(self): 

        self.quit_button = ctk.CTkButton(master=self, text="Quit", command=self._quit)
        self.run_Button = ctk.CTkButton(master=self, font=("Arial Bold", 15), text="create Plot", command=self.run_plot)
        self.quit_button.pack(side=tk.BOTTOM)
        self.run_Button.pack(padx=20, pady=(0, 20))

class Main(ctk.CTkFrame): 
    def __init__(self, parent, menu, model):
        super().__init__(parent)    
        self.menu = menu
        self.place(relx=0.3, y=0, relwidth=0.7, relheight=1)

        self.create_border()
        

        frame = ctk.CTkFrame(master=self)
        label = ctk.CTkLabel(master = frame, text = "plot", bg_color='red')
        label.pack(expand=True, fill='both')
        frame.pack(side='left', expand=True, fill='both', padx=20, pady=20)

        values = self.get_feature_values()
        self.calc_pdp(values)

    def create_border(self):
        self.outer_frame = ctk.CTkFrame(master=self, fg_color="gray")  
        vertical_margin = 10
        self.outer_frame.place(x=0, y=vertical_margin, relwidth=0.005,  relheight=1)

    def get_feature_values(self): 
        return self.menu.widgets

        
    def calc_pdp(self, values):
        pass

    def create_plots(self):
        #canvas = ctk.FigureCanvasTkAgg(fig, master=self)  # A tk.DrawingArea.
        #canvas.draw()
        #canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        pass



""" def plot_pdp_in_gui():
    set_appearance_mode("dark")
    app = CTk()
    app.geometry("1200x400")





    def update_label(value):
        current_A_label.configure(text=f"Curr A: {int(float(value))}")
        print(int(float(value)))

    frame_1 = CTkFrame(master=app, height= app.winfo_height()*0.95, width = app.winfo_width()*0.66)
    frame_1.grid(row=0, column=0, sticky="nsew", padx=50, pady=50)


    current_A_label = CTkLabel(master=frame_1, font=("Arial Bold", 20), text="Curr A: 50")
    current_A_label.grid(row=1, column=0, padx=20, pady=(0, 20), sticky="w")

    current_A_slider = CTkSlider(master=frame_1, from_=0, to=100, command=update_label)
    current_A_slider.grid(row=2, column=0, padx=20, pady=(0, 20), sticky="w")

    stoich_anode_label = CTkLabel(master=frame_1, font=("Arial Bold", 20), text="Stoich anode: 50")
    stoich_anode_label.grid(row=3, column=0, padx=20, pady=(0, 20), sticky="w")

    stoich_anode_slider = CTkSlider(master=frame_1, from_=0, to=100)
    stoich_anode_slider.grid(row=4, column=0, padx=20, pady=(0, 20), sticky="w")
    # Hauptfenster ausführen
    app.mainloop()


plot_pdp_in_gui()
"""






""" 
    frame_2 = CTkFrame(master=app, fg_color="#606190")
    frame_2.grid(row=0, column=1, padx=50, pady=50)

    CTkLabel(master=frame_2, text="Section 2", font=("Arial Bold", 20), justify="left").pack(expand=True, pady=(30, 15))
    CTkRadioButton(master=frame_2, text="Setting 1", fg_color="#ffffff", border_color="#ffffff").pack(expand=True, side="left", padx=20, pady=(20, 50))
    CTkRadioButton(master=frame_2, text="Setting 2", fg_color="#ffffff", border_color="#ffffff").pack(expand=True, side="left", padx=20, pady=(20, 50))
    CTkRadioButton(master=frame_2, text="Setting 3", fg_color="#ffffff", border_color="#ffffff").pack(expand=True, side="left", padx=20, pady=(20, 50))

    frame_3 = CTkFrame(master=app, fg_color="#4EAC7D")
    frame_3.grid(row=1, column=1)

    CTkLabel(master=frame_3, text="Section 3", font=("Arial Bold", 20), justify="left").pack(expand=True, pady=(30, 15))
    CTkEntry(master=frame_3, placeholder_text="Enter your username", width=400).pack(expand=True, pady=15, padx=20)
    CTkEntry(master=frame_3, placeholder_text="Enter your password", width=400).pack(expand=True, pady=15, padx=20)
    CTkButton(master=frame_3, text="Login").pack(expand=True, fill="both", pady=(30, 15), padx=30) """