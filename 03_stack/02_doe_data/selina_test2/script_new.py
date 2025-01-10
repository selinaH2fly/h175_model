
from gui.gui import App
from pdp.pdp import  PartialDependencePlotter
from  model.model import Modelcontainer

#400 (curr A), 70 (relative Feuchte), 1.6 (stoich cathode), temp in 60, temp out 69, stoich anode 1.5, pressure anode 3.0, pressure cathode 2.67 (curr A), 70 (relative Feuchte), 1.6 (stoich cathode), temp in 60, temp out 69, stoich anode 1.5, pressure anode 3.0, pressure cathode 2.67        

# get target from model dict!!!!



def main():
    print("Start Main..")

    # Set title and grid resolution
    title = 'localized partial dependence analysis'
    grid_resolution = 100

    
    print("Start GUI..")

    app = App(title, grid_resolution, None, None, None, None)
    app.mainloop() 

if __name__ == "__main__":
    main()
   




