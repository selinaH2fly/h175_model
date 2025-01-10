
import tkinter as tk
import customtkinter as ctk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from  model.model import Modelcontainer

from pdp.pdp import  PartialDependencePlotter

ctk.set_appearance_mode('dark')
ctk.set_default_color_theme('dark-blue')


from gui.config import *

class App(ctk.CTk): 
    def __init__(self, title, size, model_container, pdp_plotter, fig, axes):

        # main setup
        super().__init__()
        self.title(title)
        self.geometry(f'{size[0]}x{size[1]}')
        self.model_update_callback = None

        self.pdp_plotter = pdp_plotter
        self.model_container = model_container
        self.fig = fig
        self.axes= axes

        # widgets
        self.menu = Menu(self, self.model_container, self.pdp_plotter, self.fig, self.axes)
        self.main = Main(self, self.menu, self.model_container, self.pdp_plotter, self.fig, self.axes)



    
    def set_model_update_callback(self, callback):
       # self.model_update_callback = callback
       # print("Callback has been set.")  # Debugging statement
        pass
    
    def get_new_model_path(self):
        filepath = tk.filedialog.askopenfilename(
            title="Wähle eine Datei aus",  # Titel des Dialogs
            filetypes=[( "PyTorch-Modelldateien", "*.pth")]
        )
        if filepath:
                print(f"Ausgewählte Datei: {filepath}")  # Pfad der ausgewählten Datei anzeigen
                #if self.model_update_callback:
                #    self.model_update_callback(filepath)  # Call the callback with the new model path
                
              


class Menu(ctk.CTkFrame):
    def __init__(self, master, model_container, pdp_plotter, fig, axes):
        super().__init__(master)
        self.master = master
        self.model_container=model_container
        self.target = pdp_plotter.target
        self.feature_ranges = pdp_plotter.feature_ranges
        self.input = pdp_plotter.input
        self.grid_resolution = pdp_plotter.grid_resolution
        self.fig = fig
        self.axes= axes
        self.slider_dict = {}  
        self.label_dict = {}  

        self.create_feature_widgets()
        self.create_btn()

   

    def create_btn(self): 
        frame = ctk.CTkFrame(master=self)
        frame.pack(side="bottom", fill="x")
        #frame.pack(padx=20, pady=10,  side=tk.BOTTOM)

        self.create_load_model_btn(frame)
        self.create_quit_btn(frame)



    def get_new_pdp_plotter_values(self): 
        pdp_plotter_new = PartialDependencePlotter(self.target, self.grid_resolution, self.feature_ranges, self.slider_dict)
        grids, pdps = pdp_plotter_new.calc_pdp(self.model_container)        
        return grids, pdps, pdp_plotter_new
    
    def update_plot(self):
        grids, pdps, pdp_plotter_new = self.get_new_pdp_plotter_values()
        axes = pdp_plotter_new.plot_pdps(grids, pdps, self.axes, self.fig)
        #saved_ylim = [ax.get_ylim() for ax in self.axes]

        #for ax, ylim in zip(self.axes, saved_ylim):
        #    ax.set_ylim(ylim)

        self.fig.canvas.draw() 

    def update_label_slider_value(self, value, name): 
        label = self.label_dict[f"label_{name}"]
        label.configure(text=f"{name}: {value:.2f}")  
        self.slider_dict[f"{name}"] = round(float(value), 2)

    def change_slider(self, value, name, entry_list):
        entry = self.get_object_by_name(name, entry_list)
        self.update_label_slider_value(value, name)
        entry.set_entry_value(value, entry)

        self.update_plot()



    
    def get_object_by_name(self,name, list): 
        return next((ele for ele in list if ele.name == name), None)


    def change_entry(self, event, name, slider_list):
        current_value = round(float(event.widget.get()),2)  
        slider = self.get_object_by_name(name, slider_list)
        slider.set(current_value) 
        self.update_label_slider_value(current_value, name)
        self.update_plot()


    def create_feature_widgets(self):
        outer_frame = CustomScrollableFrame(master=self, name="scrollable_menu")
        outer_frame.place_frame()
        slider_list=[]
        entry_list=[]
        for i in self.model_container.model.feature_names:

            frame = ctk.CTkFrame(master=outer_frame)
            frame.pack(padx=20, pady=10, fill="x")
            label = ctk.CTkLabel(master=frame, text=f"{i}: {self.input[i]}")
            label.pack(pady=(5, 5))  
            entry = CustomEntry(master=frame, name = i, width=50, placeholder_text=f"{self.input[i]}")
            entry.pack(pady=(5, 5)) 
            entry_list.append(entry)


            slider = CustomSlider(master=frame, name = i, button_hover_color=COLORS['hover'], button_color=COLORS['primary'], from_=self.feature_ranges[i][0], to=self.feature_ranges[i][1], number_of_steps=100)
            slider.pack() 
            slider_list.append(slider)
            min_label = ctk.CTkLabel(master=frame, text=str(self.feature_ranges[i][0]), font=("Arial", 14, "bold"))
            min_label.pack(side="left", padx=20)

            max_label = ctk.CTkLabel(master=frame, text=str(self.feature_ranges[i][1]), font=("Arial", 14, "bold"))
            max_label.pack(side="right",padx=20)

            self.slider_dict[f"{i}"] = slider.get()
            self.label_dict[f"label_{i}"] = label
           
            slider.configure(command=lambda value, name=i: self.change_slider(value, name, entry_list))
            entry.bind("<FocusOut>", lambda event, name=i: self.change_entry(event, name, slider_list))


        self.pack(expand=True)
        self.place(x=0, y=0, relwidth=0.2, relheight=1)



        
       
       
       
       
       
       
       
    def upload_new_model(self):
        self.master.get_new_model_path()

        
    
    def create_load_model_btn(self, frame): 
        self.save_Button = ctk.CTkButton(master=frame, font=("Arial Bold", 15, "bold"), text="Load Model", text_color=COLORS["text"],fg_color=COLORS["primary"],hover_color=COLORS['hover'] ,command=self.upload_new_model)
        self.save_Button.pack(padx=20, pady=(0, 20))

    def _quit(self):
        self.quit()   
        self.destroy() 

    def create_quit_btn(self, frame): 
        self.quit_button = ctk.CTkButton(master=frame,font=("Arial Bold", 15, "bold"), text="Quit",text_color=COLORS["text"], fg_color=COLORS["primary"],hover_color=COLORS['hover'], command=self._quit)
        self.quit_button.pack(side=tk.BOTTOM)

class CustomSlider(ctk.CTkSlider):
    def __init__(self, master, name, **kwargs):
        super().__init__(master, **kwargs)
        self.name = name 

class CustomScrollableFrame(ctk.CTkScrollableFrame):
    def __init__(self, master, name, **kwargs):
        super().__init__(master, **kwargs)
        self.name = name 

    def place_frame(self, height=0.8):
        self.pack(padx=10)
        self.place(relwidth=1, relheight=height)

class CustomEntry(ctk.CTkEntry):
    def __init__(self, master, name, **kwargs):
        super().__init__(master, **kwargs)
        self.name = name 

    def set_entry_value(self, value, entry):
        entry.delete(0, 'end')  
        entry.insert(0, round(value, 2))  
class Main(ctk.CTkFrame): 
    def __init__(self, parent, menu, model, pdp_plotter, fig, axes):
        super().__init__(parent)    
        self.feature_ranges = pdp_plotter.feature_ranges
        self.menu = menu
        self.fig = fig
        self.axes = axes
        self.place(relx=0.2, y=0, relwidth=0.8, relheight=1)

        #self.create_border()
        outer_frame = CustomScrollableFrame(master=self, name="scrollable_main")
        outer_frame.place_frame(height=1)


        frame = ctk.CTkFrame(master=self)
        #label = ctk.CTkLabel(master = frame, text = "plot", bg_color='red')

        frame.pack(side='left', expand=True, fill='both', padx=20, pady=20)
        self.create_canvas_and_toolbar(fig, frame)
        #self.create_navigation_toolbar(fig, outer_frame, canvas)

    def create_border(self):
        self.outer_frame = ctk.CTkFrame(master=self, fg_color="gray")  
        vertical_margin = 10
        self.outer_frame.place(x=0, y=vertical_margin, relwidth=0.005,  relheight=1)




    def create_canvas_and_toolbar(self, fig, frame):
 

        canvas = FigureCanvasTkAgg(fig, master=frame)
        toolbar = NavigationToolbar2Tk(canvas, frame)
        toolbar.update()
        toolbar.pack(side="top", fill="x")
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)

        self.fig.canvas.mpl_connect("draw_event", self.on_draw)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)

    def on_draw(self, event):
        saved_ylim = [ax.get_ylim() for ax in self.axes]

        for range, ax, ylim in zip(self.feature_ranges.values(), self.axes, saved_ylim):
            ax.set_xlim(range)
            #ax.set_ylim(ylim)

    def on_release(self, event):
        if event.inaxes:
            new_ylim = event.inaxes.get_ylim()
        for range, ax in zip(self.feature_ranges.values(), self.axes):
            ax.set_xlim(range)
            if new_ylim: 
                ax.set_ylim(new_ylim)

        self.fig.canvas.draw_idle()

        

    def create_navigation_toolbar(self, fig, frame, canvas):
        toolbar = NavigationToolbar2Tk(FigureCanvasTkAgg(fig, frame), frame)
        toolbar.update()
        toolbar.pack(side="top", fill="x")
        canvas.draw()
   
