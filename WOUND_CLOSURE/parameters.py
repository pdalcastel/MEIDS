#import cc3d
#from cc3d.core.PySteppables import SteppableBasePy
#from cc3d.core.PyCoreSpecs import PixelTrackerPlugin, BoundaryPixelTrackerPlugin, NeighborTrackerPlugin
#import numpy as np 
#import math
#from pathlib import Path
#from run_multiple import dir_folder
pi = 3.141592653589793

#important! need square domain from wound creation logic
thick_f = 4
thick_w = 2
L=35#2002   

#woundMakerTime=100 #mcs when wound is created -- No longer needed with WoundMakerForce.py instead of Steppable_S.py
wN = 750#177 #number of cells in the wound

#wR = 40 # wound radius in pixels 
target_volume, lambda_volume = 100, 0.5
wound_mcs = None
relaxation_mcs = 30 #after domain completely filled wait relaxation_mcs before opening wound 
force=120

N=1 #repeated runs
t=850001 #not inclusive: last mcs = t-1 ----- Maximum MCS 


domain_filled = False
domain_filled_mcs = None

BC = False #True = Stretchbale BC , False = Solid Adhesive BC 

#def parameter_tag():
#    return f"L{domain_size}_R{wR}_lv{lambda_volume}_f{force}"



#r_folder = dir_folder#( Path("Runs") / parameter_tag() ) # f"Lx{domain_size}_Ly{domain_size}" / f"R{wR}" / parameter_tag() ) 

