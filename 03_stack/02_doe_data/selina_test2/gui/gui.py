
import tkinter as tk
import customtkinter as ctk

from  model.model import Modelcontainer
from pdp.pdp import  PartialDependencePlotter
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

ctk.set_appearance_mode('dark')
#ctk.set_default_color_theme('dark-blue')



from gui.config import *

class CustomSlider(ctk.CTkSlider):
    def __init__(self, master, name, **kwargs):
        super().__init__(master, **kwargs)
        self.name = name 

class CustomScrollableFrame(ctk.CTkScrollableFrame):
    def __init__(self, master, name, **kwargs):
        super().__init__(master, **kwargs)
        self.name = name 

class CustomEntry(ctk.CTkEntry):
    def __init__(self, master, name, **kwargs):
        super().__init__(master, **kwargs)
        self.name = name 

    def _set_entry_value(self, value, entry):
        entry.delete(0, 'end')  
        entry.insert(0, round(value, 2))  

class MenuFrame(ctk.CTkFrame):
    def __init__(self, master ,title, grid_resolution,  plot_frame):
        super().__init__(master)

        self.master = master
        self.plot_frame = plot_frame
        self.plot_title = title
        self.grid_resolution =  grid_resolution
        self.pdp_plotter = []
        self.model_container = []
        self.fig = None
        self.axes= None
        self.second_model = 0
        self.slider_dict = {}  
        self.label_dict = {}  

        # self.grid(row=0, column=0, sticky="nsew") 
        # Container (Eltern-Widget) konfigurieren
        self.rowconfigure(0, weight=9)
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1) 

        #container.rowconfigure(1, weight=1)      
        #container.rowconfigure(2, weight=1)      

        self._create_widgets()

    def _create_widgets(self):
        scroll_frame = self._create_scrollable_menu()
        frame =self._create_outer_frame()
        self._create_btn(scroll_frame, frame)
        self._create_checkbox(frame)

    def _create_outer_frame(self): 
        frame = ctk.CTkFrame(master=self)
        frame.grid(column=0, row=1,sticky="nsew", padx=10)
        return frame
    
    def _create_scrollable_menu(self):
        scroll_frame = CustomScrollableFrame(master=self, name="scrollable_menu")
        scroll_frame.grid(column=0, row=0, sticky="nsew", padx=10)
        return scroll_frame


    def _create_btn(self, scroll_frame, frame): 
            self._create_load_model_btn(frame, scroll_frame)
            self._create_quit_btn(frame)

    def _create_load_model_btn(self, frame, scroll_frame): 
            self.save_Button = ctk.CTkButton(master=frame, font=("Arial Bold", 15, "bold"), text="Load Model", text_color=COLORS["text"],fg_color=COLORS["primary"],hover_color=COLORS['hover'] ,command=lambda: self._upload_new_model(scroll_frame))
            self.save_Button.grid(column=0, row=0, sticky="nswe",padx=10, pady=10)

    def _quit(self):
        self.quit()   
        self.destroy() 

    def _create_quit_btn(self, frame): 
        self.quit_button = ctk.CTkButton(master=frame,font=("Arial Bold", 15, "bold"), text="Quit",text_color=COLORS["text"], fg_color=COLORS["primary"],hover_color=COLORS['hover'], command=self._quit)
        self.quit_button.grid(column=0, row=1, sticky="nswe",padx=10, pady=10)

    def _checkbox_event(self):
        self.second_model=self.checkbox.get()
        print("checkbox toggled, current value:", self.second_model)     


    def _create_checkbox(self,frame):
        self.checkbox = ctk.CTkCheckBox(master=frame, text="Load second Model",  fg_color=COLORS["hover"], command = self._checkbox_event, hover_color=COLORS['hover'])
        self.checkbox.grid(column=1, row=0, sticky="nswe",padx=10, pady=10)








    
    def _get_object_by_name(self,name, list): 
        return next((ele for ele in list if ele.name == name), None)
    
    def _update_label_slider_value(self, value, name): 
        label = self.label_dict[f"label_{name}"]
        label.configure(text=f"{name}: {value:.2f}")  
        self.slider_dict[f"{name}"] = round(float(value), 2)


    def _change_slider(self, value, name, entry_list):
        entry = self._get_object_by_name(name, entry_list)
        self._update_label_slider_value(value, name)
        entry._set_entry_value(value, entry)
        self._update_plot()

    def _change_entry(self, event, name, slider_list):
        current_value = round(float(event.widget.get()),2)  
        slider = self._get_object_by_name(name, slider_list)
        slider.set(current_value) 
        self._update_label_slider_value(current_value, name)
        self._update_plot()


    
    def _update_plot(self):
        self.pdp_plotter.input = self.slider_dict
        if self.second_model == 1:
            grids, pdps = [], []
            for model in self.model_container:
                grid, pdp = self._calc_and_plot_pdp(model)
                grids.append(grid)
                pdps.append(pdp)
            self.pdp_plotter.plot_pdps(grids, pdps, self.axes, self.fig)    

        else:
            self._calc_and_plot_pdp()
        self.fig.canvas.draw() 


    def _create_feature_scroll_menu(self, scroll_frame):
        slider_list=[]
        entry_list=[]
        self.slider_dict.clear()
        self.label_dict.clear()

        if self.model_container:
            if scroll_frame.winfo_children():  
                for widget in scroll_frame.winfo_children():
                    widget.destroy()
            for row_index, feature_name in enumerate(self.model_container.model.feature_names):

                frame = ctk.CTkFrame(master=scroll_frame)
                frame.grid(row=row_index, column=0, sticky="nsew", padx=10, pady=10)
                label = ctk.CTkLabel(master=frame, text=f"{feature_name}: {self.pdp_plotter.input[feature_name]:.2f}")
                label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
                entry = CustomEntry(master=frame, name = feature_name, placeholder_text=f"{self.pdp_plotter.input[feature_name]:.2f}")
                entry.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
                entry_list.append(entry)


                slider = CustomSlider(master=frame, name = feature_name, button_hover_color=COLORS['hover'], button_color=COLORS['primary'], from_=self.pdp_plotter.feature_ranges[feature_name][0], to=self.pdp_plotter.feature_ranges[feature_name][1], number_of_steps=100)
                slider.grid(row=2, column=0, sticky="nsew", padx=10, pady=10)
                slider_list.append(slider)
                min_label = ctk.CTkLabel(master=frame, text=str(self.pdp_plotter.feature_ranges[feature_name][0]), font=("Arial", 14, "bold"))
                min_label.grid(row=2, column=0, sticky="w", padx=10, pady=10)

                max_label = ctk.CTkLabel(master=frame, text=str(self.pdp_plotter.feature_ranges[feature_name][1]), font=("Arial", 14, "bold"))
                max_label.grid(row=2, column=0, sticky="e", padx=10, pady=10)

                self.slider_dict[f"{feature_name}"] = slider.get()
                self.label_dict[f"label_{feature_name}"] = label
            
                slider.configure(command=lambda value, name=feature_name: self._change_slider(value, name, entry_list))
                entry.bind("<FocusOut>", lambda event, name=feature_name: self._change_entry(event, name, slider_list))


    def _get_new_model_path(self): 
        filepath = tk.filedialog.askopenfilename(
            title="choose a Model File",  
            filetypes=[( "PyTorch-Modelldateien", "*.pth")]
        )
        if filepath:
                return filepath	
        else:   
             print("No/wrong file selected")  


    def _initialize_model_container(self, model_path, grid_resolution=100):


        self.model_container = self._ensure_list(self.model_container)  
        if self.second_model == 0:
                self.model_container.insert(0, Modelcontainer(model_path))
                input_normalized = self.model_container[0].model.model.train_inputs
                input_denormalized = self.model_container[0].denormalize_input(self.model_container[0].input_normalization)
        else:
            if len(self.model_container) == 2:
                self.model_container.pop()  
            self.model_container.insert(0, Modelcontainer(model_path))
            input_normalized = self.model_container[1].model.model.train_inputs
            input_denormalized = self.model_container[1].denormalize_input(self.model_container[1].input_normalization)

        return input_normalized, input_denormalized
    
    def _initialize_pdp_plotter(self, grid_resolution, feature_ranges=None, input=None):
        self.pdp_plotter = self._ensure_list(self.pdp_plotter)

        if self.second_model == 0:
            self.pdp_plotter.insert(0,PartialDependencePlotter('voltage', grid_resolution, feature_ranges, input))
        else:
            if len(self.pdp_plotter) == 2:
                self.pdp_plotter.pop() 
            self.pdp_plotter.insert(0, PartialDependencePlotter('voltage', grid_resolution, feature_ranges, input))


    def _create_pdp_plot(self, plot_frame):
           inner_frame = ctk.CTkFrame(master=self.plot_frame)
           inner_frame.grid(column=0, row=0, sticky="nsew", padx=10)
           plot_frame.menu = self
           plot_frame._create_canvas_and_toolbar(self.fig, inner_frame)

    def _calc_and_plot_pdp(self, model = None):
        #if isinstance(self.model_container, list): 
        #    grids, pdps = self.pdp_plotter[0].calc_pdp(self.model_container[0])
        #    self.pdp_plotter[0].plot_pdps(grids, pdps, self.axes, self.fig)
        if model is None:
            grids, pdps = self.pdp_plotter.calc_pdp(self.model_container)
            self.pdp_plotter.plot_pdps(grids, pdps, self.axes, self.fig)    
        else:
            grids, pdps = self.pdp_plotter.calc_pdp(model)

            #self.pdp_plotter.plot_pdps(grids, pdps, self.axes, self.fig)        

        return grids, pdps
    def _ensure_list(self, obj, get_first=False):
        obj_as_list = obj if isinstance(obj, list) else [obj]
        return obj_as_list[0] if get_first else obj_as_list
    
    def _clear_lists(self):
        if len(self.model_container)==2 and len(self.pdp_plotter)==2:
            self.pdp_plotter=None
            self.model_container=None

    def _upload_new_model(self, scroll_frame):
        #print("sec Model: ", self.second_model)
        
        path = self._get_new_model_path()
        print(f"File: {path}")
        if self.second_model == 0: 
            #self._clear_lists()

            input_normalized, input_denormalized = self._initialize_model_container(path)
            self._initialize_pdp_plotter(self.grid_resolution)
            self.pdp_plotter = self._ensure_list(self.pdp_plotter, True)
            self.model_container = self._ensure_list(self.model_container, True)
            
            self.pdp_plotter.feature_ranges = self.pdp_plotter.get_feature_ranges(self.model_container.model.feature_names, input_denormalized)
            feature_ranges_normalized = self.pdp_plotter.get_feature_ranges(self.model_container.model.feature_names, input_normalized)

            self.pdp_plotter.input = self.pdp_plotter.set_default_values(self.pdp_plotter.feature_ranges)
            input_normalized = self.pdp_plotter.set_default_values(feature_ranges_normalized)
            num_features = len(self.model_container.model.feature_names)
            self.fig, self.axes = self.pdp_plotter.create_subplots(self.plot_title, num_features, self.model_container)
            self._calc_and_plot_pdp()
            self._create_feature_scroll_menu(scroll_frame)
            self._create_pdp_plot(self.plot_frame)
        if self.second_model == 1:
            input_normalized, input_denormalized = self._initialize_model_container(path)
            print("model_container: ", self.model_container[0].path)
            print("model_container: ", self.model_container[1].path)
            #self._initialize_pdp_plotter(self.grid_resolution)
            #print("pdp_plotter: ", self.pdp_plotter)
            grids, pdps=[], []
            for model in self.model_container:
                            
                #pdp.feature_ranges =pdp.get_feature_ranges(model.model.feature_names, input_denormalized)
                #feature_ranges_normalized = pdp.get_feature_ranges(model.model.feature_names, input_normalized)

                #self.pdp_plotter.input = self.pdp_plotter.set_default_values(self.pdp_plotter.feature_ranges)
                #input_normalized = self.pdp_plotter.set_default_values(feature_ranges_normalized)
                #num_features = len(model.model.feature_names)
                #self.fig, self.axes = self.pdp_plotter.create_subplots(self.plot_title, num_features, model)

                grid, pdp = self._calc_and_plot_pdp(model)
                grids.append(grid)
                pdps.append(pdp)
            self.pdp_plotter.plot_pdps(grids, pdps, self.axes, self.fig, update=False)    

            self._create_pdp_plot(self.plot_frame)


            #self.pdp_plotter.feature_ranges = self.pdp_plotter.get_feature_ranges(self.model_container[0].model.feature_names, input_denormalized)
            #feature_ranges_normalized = self.pdp_plotter.get_feature_ranges(self.model_container[0].model.feature_names, input_normalized)
            #self.pdp_plotter.input = self.pdp_plotter.set_default_values(self.pdp_plotter.feature_ranges)
            #input_normalized = self.pdp_plotter.set_default_values(feature_ranges_normalized)
            #num_features = len(self.model_container.model.feature_names)
            #self.fig, self.axes = self.pdp_plotter.create_subplots(self.plot_title, num_features, self.model_container)


            pass 
            
            #input_normalized, input_denormalized = self._initialize_model_container(path)
            #self._initialize_pdp_plotter(self.grid_resolution)
            #first_pdp = next(iter(self.pdp_plotter.values()))
            #first_model = next(iter(self.model_container.values()))

            #self.model_container = first_model
            #self.pdp_plotter = first_pdp
            ## check same features_names

         



class PlotFrame(ctk.CTkFrame):
    def __init__(self, container):
        super().__init__(container)
        self.menu = None

        self.rowconfigure(0, weight=1)
        #self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1) 

    def _create_canvas_and_toolbar(self, fig, frame):
        canvas = FigureCanvasTkAgg(fig, master=frame)
        toolbar = NavigationToolbar2Tk(canvas, frame)
        toolbar.update()
        toolbar.pack(side="top", fill="x")
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)

        self.menu.fig.canvas.mpl_connect("draw_event", self._on_draw)
        self.menu.fig.canvas.mpl_connect("button_release_event", self._on_release)

    def _on_draw(self, event):
        saved_ylim = [ax.get_ylim() for ax in self.menu.axes]
        for range, ax, ylim in zip(self.menu.pdp_plotter.feature_ranges.values(), self.menu.axes, saved_ylim):
            ax.set_xlim(range)

    def _on_release(self, event):
        if event.inaxes:
            new_ylim = event.inaxes.get_ylim()
        for range, ax in zip(self.menu.pdp_plotter.feature_ranges.values(), self.menu.axes):
            ax.set_xlim(range)
            if new_ylim: 
                ax.set_ylim(new_ylim)

        self.menu.fig.canvas.draw_idle()

class App(ctk.CTk): 
    def __init__(self, title, grid_resolution):
        super().__init__()
        self.title(title)
        self.plot_title = title


        self.grid_resolution=grid_resolution

        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()        
        self.geometry(f"{screen_width}x{screen_height}")

        self._create_widgets()

    def _create_widgets(self):
            self.columnconfigure(0, weight=2) 
            self.columnconfigure(1, weight=8)  
            self.rowconfigure(0, weight=1) 
            self.rowconfigure(1, weight=1) 

            plot_frame = PlotFrame(self)
            plot_frame.grid(column=1,  row=0, rowspan=2, sticky="nsew", padx=10, pady=10)
            menu_frame = MenuFrame(self,self.plot_title, self.grid_resolution, plot_frame )
            menu_frame.grid(column=0, row=0, rowspan=2, sticky="nsew", padx=10, pady=10)

            



