import cc3d
from cc3d.core.PyCoreSpecs import (
    PottsCore,
    CellTypePlugin,
    VolumePlugin,
    ContactPlugin,
    FocalPointPlasticityPlugin,
    ExternalPotentialPlugin,
    CurvaturePlugin,
    NeighborTrackerPlugin,
    ContactInternalPlugin,
    ConnectivityGlobalPlugin,
    Metadata,
    SurfacePlugin
    )
from cc3d.core.simservice.CC3DSimService import CC3DSimService
from cc3d.core.PySteppables import SteppableBasePy, MitosisSteppableBase
from pathlib import Path
import shutil
import matplotlib.pyplot as plt
from math import hypot
import numpy as np
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


class LocalFocalPointPlasticityPlugin(FocalPointPlasticityPlugin):
    """FPP specification that enables per-link parameter updates."""

    @property
    def xml(self):
        xml = super().xml
        xml.ElementCC3D("Local")
        return xml


# domain settings 
grid_x=2000
grid_y=200
cy = grid_y // 2
cx=grid_x // 2
t=85001

# boundary settings
wall_width = 5
compartment_heights = 10//3

# cell settings
target_volume_cell=100
lambda_volume_cell=0.2

target_volume_apical=100//3
lambda_volume_apical=2

target_volume_basal=250//3
lambda_volume_basal=2

target_volume_M=50//3
lambda_volume_M=2

cell_width=10


# cell seeding settings
napical=16 #number of fold cells
fold_region_width=cell_width*(napical) #radius of fold region

spacing = cell_width

# centre the fold region in the domain
fold_start = cx - fold_region_width // 2
fold_end = fold_start + fold_region_width

# total number of cells that fit between the walls
tissue_width = grid_x - 2*wall_width
ncells = tissue_width // cell_width - napical



lambda_distance_apical=200.0
target_distance_apical=10.0
max_distance_apical=100.0

lambda_distance_connection=200.0
target_distance_connection=10.0
max_distance_connection=100.0

lambda_distance_cell=10#100.0
target_distance_cell=10.0
max_distance_cell=100.0

lambda_distance_wall=100.0
target_distance_wall=10.0
max_distance_wall=100.0

#link settings for all links
max_junctions=4 
neighbour_order=1



target_distance_change_rate = 0.001#0.18 #0.001
final_target_distance = 3.0
target_volume_basal_change_rate = 0.00001#0.00008
final_target_volume_basal=500//3 #500//3

# ============================================================
# VISUALISATION SETTINGS
# ============================================================

VISUALIZATION_FREQUENCY = 100

# Fixed zoom region around the centre of the domain
FOLD_CENTER_X = grid_x // 2
FOLD_CENTER_Y = grid_y // 2

# Show the visualization window while the simulation runs
VISUALIZATION_LIVE = False
# Show the fold inset?
SHOW_FOLD_INSET = True

FOLD_ZOOM_WIDTH = 400
FOLD_ZOOM_HEIGHT = 200

# ============================================================
# INSET SETTINGS
# ============================================================

# Fraction of the main plot height occupied by the inset
INSET_HEIGHT = 0.2
# Vertical position of inset
INSET_BOTTOM = 0.02





BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" 
RUN_DIR =  DATA_DIR / f"{grid_x}_{grid_y}_{napical}_{ncells}"

import shutil

if RUN_DIR.exists():
    shutil.rmtree(RUN_DIR)

RUN_DIR.mkdir(parents=True, exist_ok=True)

SCREENSHOT_DIR = RUN_DIR

class DomainInitialiser(SteppableBasePy):
    def __init__(self, frequency=1):
        super().__init__(frequency)
        self.links_created = False
        self.fig = None
        self.ax = None
        self.stats_fig = None
        self.stats_ax = None
        self.basal_stats_fig = None
        self.basal_stats_ax = None
        self.mcs_history = []
        self.avg_link_length_history = []
        self.avg_target_distance_history = []
        self.avg_basal_size_history = []
        self.avg_basal_target_volume_history = []

    def start(self):
    
        # positions inside walls
        tissue_start = wall_width
        tissue_end = grid_x - wall_width

        #x positions for seeding cells (left of fold, in fold, right of fold)
        x_positions = [i for i in range(tissue_start,fold_start, spacing)]
        x_positions2 = [i for i in range(fold_start,fold_end, spacing)]
        x_positions3 = [i for i in range(fold_end,tissue_end, spacing)]
        y = grid_y//2
        cells = []

        
        #seeding cells in one line on the left and right of the fold region
        for x in x_positions:
                    cell = self.new_cell(self.CELL)
                    cell.targetVolume = target_volume_cell
                    cell.lambdaVolume = lambda_volume_cell
                    self.cell_field[int(x):int(x)+cell_width, int(y):int(y)+cell_width, 0] = cell
                    cells.append(cell)
        for x in x_positions3:
                    cell = self.new_cell(self.CELL)
                    cell.targetVolume = target_volume_cell
                    cell.lambdaVolume = lambda_volume_cell
                    self.cell_field[int(x):int(x)+cell_width, int(y):int(y)+cell_width, 0] = cell
                    cells.append(cell)
        

        #compartments APICAL, M, BASAL 
        for x in x_positions2:
            apical = self.new_cell(self.APICAL)
            basal = self.new_cell(self.BASAL)
            m = self.new_cell(self.M)
            apical.targetVolume = target_volume_apical
            basal.targetVolume = target_volume_basal
            apical.lambdaVolume = lambda_volume_apical
            basal.lambdaVolume = lambda_volume_basal
            m.lambdaVolume = lambda_volume_M
            m.targetVolume = target_volume_M
            self.cell_field[int(x):int(x)+cell_width, int(y):int(y)+compartment_heights, 0] = basal
            self.cell_field[int(x):int(x)+cell_width, int(y)+compartment_heights:int(y)+compartment_heights*2, 0] = m
            self.cell_field[int(x):int(x)+cell_width, int(y)+compartment_heights*2:int(y)+compartment_heights*3, 0] = apical
            self.reassign_cluster_id(apical,basal.clusterId)
            self.reassign_cluster_id(m,basal.clusterId)
            cells.append(apical)
            cells.append(basal)
            cells.append(m)


        '''
        # left and right solid walls
        left_wall = self.new_cell(self.WALL)
        left_wall.targetVolume = 1
        right_wall = self.new_cell(self.WALL)
        right_wall.targetVolume = 1

        self.cell_field[
            0:wall_width,
            int(y):int(y)+cell_width*3,
            0
        ] = left_wall


        self.cell_field[
            grid_x-wall_width:grid_x,
            int(y):int(y)+cell_width*3,
            0
        ] = right_wall
        '''

        #links between apical cells (constriction)
        self.add_links_to_cells_by_type(
            type = self.APICAL, 
            lambda_distance = lambda_distance_apical, 
            target_distance = target_distance_apical, 
            max_distance = max_distance_apical
            )
           
        self.add_links_to_cells_by_type(
                    type = self.CELL, 
                    lambda_distance = lambda_distance_cell, 
                    target_distance = target_distance_cell, 
                    max_distance = max_distance_cell    
                    )
        


        
        #links from cells to apical compartment (one link on each side)
        self.add_links_to_cells_by_two_types(
            type1 = self.CELL,
            type2 = self.APICAL,
            lambda_distance = lambda_distance_connection,
            target_distance = target_distance_connection,
            max_distance = max_distance_connection
        )
        
        
        '''
        #links from wall to cell attaching only on left and right boundary
        cells = list(self.cell_list_by_type(self.CELL))
        cells.sort(key=lambda c: c.xCOM)

        if cells:
            left_cell = cells[0]
            right_cell = cells[-1]

            self.new_fpp_link(
                left_wall,
                left_cell,
                lambda_distance_wall,
                target_distance_wall,
                max_distance_wall
            )
        
            self.new_fpp_link(
                right_wall,
                right_cell,
                lambda_distance_wall,
                target_distance_wall,
                max_distance_wall
            )
        
        '''
                
    def step(self,mcs):
        if mcs % 10 == 0:
            
            for cell in self.cell_list_by_type(self.APICAL):
                #for link in self.get_fpp_links_by_cell(cell):
                for linked_cell in self.get_fpp_linked_cells(cell):
                    if linked_cell.type == self.APICAL:

                        link = self.get_fpp_link_by_cells(cell, linked_cell)
                        if not link.isInitiator(cell):
                            continue
                        
                        td = link.getTargetDistance()
                        ld = link.getLambdaDistance()
                        other = link.getOtherCell(cell)
                        #print(cell.type, other.type, cell.id, other.id, td, ld)
                        link.setTargetDistance(
                            td + (final_target_distance - td) * target_distance_change_rate
                        )

            for cell in self.cell_list_by_type(self.BASAL):      
                tv=cell.targetVolume     
                cell.targetVolume=tv+(final_target_volume_basal-tv)*target_volume_basal_change_rate


        '''
        average_volume = []
        average_surface = []
        for cell in self.cell_list_by_type(self.CELL):
            average_volume.append(cell.volume)
            average_surface.append(cell.surface)

        average_volume = np.mean(average_volume)
        average_surface = np.mean(average_surface)

        print(f"Average cell volume: {average_volume:.3f}")
        print(f"Average cell surface: {average_surface:.3f}")         
        '''



        '''       
        if mcs % 100 == 0:
            avg_length, avg_target = self.get_average_fold_link_stats(self.APICAL)
            self.mcs_history.append(mcs)
            self.avg_link_length_history.append(avg_length)
            self.avg_target_distance_history.append(avg_target)

            avg_basal_size, avg_basal_target = self.get_average_basal_size_stats(self.BASAL)
            self.avg_basal_size_history.append(avg_basal_size)
            self.avg_basal_target_volume_history.append(avg_basal_target)

            self.plot_average_fold_link_stats()
            self.plot_average_basal_stats()
            #input('Press any key to continue...')
        '''

        if mcs % VISUALIZATION_FREQUENCY == 0:
            self.save_simulation_visualization(mcs)
        
    
        

    #link output function
    def print_links(self):
        for cell in self.cell_list:
            links = self.get_fpp_links_by_cell(cell)
            #print(f"Cell {cell.id}: {len(links)} links")


    def get_average_fold_link_stats(self, type):
        lengths = []
        target_distances = []

        for cell in self.cell_list_by_type(type):
            for link in self.get_fpp_links_by_cell(cell):
                other = link.getOtherCell(cell)
                if other is None or other.type != type:
                    continue

                if not link.isInitiator(cell):
                    continue

                if hasattr(link, "getCurrentDistance"):
                    lengths.append(link.getCurrentDistance())
                else:
                    dx = cell.xCOM - other.xCOM
                    dy = cell.yCOM - other.yCOM
                    lengths.append(hypot(dx, dy))

                target_distances.append(link.getTargetDistance())

        if lengths:
            avg_length = sum(lengths) / len(lengths)
        else:
            avg_length = 0.0

        if target_distances:
            avg_target = sum(target_distances) / len(target_distances)
        else:
            avg_target = 0.0

        print(f"Average {type} link length: {avg_length:.3f}")
        print(f"Average {type} target distance: {avg_target:.3f}")

        return avg_length, avg_target


    def plot_average_fold_link_stats(self):
        if self.stats_fig is None:
            plt.ion()
            self.stats_fig, self.stats_ax = plt.subplots(figsize=(4, 3))

        self.stats_ax.clear()
        self.stats_ax.plot(self.mcs_history, self.avg_link_length_history, '-o', label='avg current link length')
        self.stats_ax.plot(self.mcs_history, self.avg_target_distance_history, '-s', label='avg target distance')
        self.stats_ax.set_xlabel('MCS')
        self.stats_ax.set_ylabel('Distance')
        self.stats_ax.set_title('Fold link length vs target distance')
        self.stats_ax.legend()
        self.stats_ax.grid(True)
        plt.pause(0.001)


    def get_average_basal_size_stats(self, type):
        sizes = []
        target_volumes = []

        for cell in self.cell_list_by_type(type):
            size = getattr(cell, 'volume', None)
            if size is not None:
                sizes.append(size)
            target_volumes.append(cell.targetVolume)

        if sizes:
            avg_size = sum(sizes) / len(sizes)
        else:
            avg_size = 0.0

        if target_volumes:
            avg_target = sum(target_volumes) / len(target_volumes)
        else:
            avg_target = 0.0

        print(f"Average {type} cell size: {avg_size:.3f}")
        print(f"Average {type} target volume: {avg_target:.3f}")

        return avg_size, avg_target


    def plot_average_basal_stats(self):
        if self.basal_stats_fig is None:
            plt.ion()
            self.basal_stats_fig, self.basal_stats_ax = plt.subplots(figsize=(4, 3))

        self.basal_stats_ax.clear()
        self.basal_stats_ax.plot(self.mcs_history, self.avg_basal_size_history, '-o', label='avg basal size')
        self.basal_stats_ax.plot(self.mcs_history, self.avg_basal_target_volume_history, '-s', label='avg basal target volume')
        self.basal_stats_ax.set_xlabel('MCS')
        self.basal_stats_ax.set_ylabel('Volume')
        self.basal_stats_ax.set_title('Basal cell size and target volume')
        self.basal_stats_ax.legend()
        self.basal_stats_ax.grid(True)
        plt.pause(0.001)


    def add_links_to_cells_by_type(self, type, lambda_distance, target_distance, max_distance):
        cells = sorted(self.cell_list_by_type(type),key=lambda c: c.xCOM)
        for c1, c2 in zip(cells[:-1], cells[1:]):
            self.new_fpp_link(
                c1,
                c2,
                lambda_distance=lambda_distance, 
                target_distance=target_distance, 
                max_distance=max_distance)

            
    def add_links_to_cells_by_two_types(self, type1, type2, lambda_distance, target_distance, max_distance):
        cells = sorted(self.cell_list_by_type(type1,type2),key=lambda c: c.xCOM)
        for c1, c2 in zip(cells[:-1], cells[1:]):
            if c1.type != c2.type:
                self.new_fpp_link(
                    c1,
                    c2,
                    lambda_distance=lambda_distance, 
                    target_distance=target_distance, 
                    max_distance=max_distance)
                
            

        

    
    def plot_links(self):

        # create window only once
        if self.fig is None:
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(14,4))

        self.ax.clear()

        # -----------------------------
        # draw cells
        # -----------------------------
        for cell in self.cell_list:

            if cell.type == self.CELL:
                color = "tab:blue"

            elif cell.type == self.APICAL:
                color = "tab:red"

            elif cell.type == self.BASAL:
                color = "tab:green"

            elif cell.type == self.M:
                color = "orange"

            else:
                color = "gray"

            self.ax.scatter(
                cell.xCOM,
                cell.yCOM,
                color=color,
                s=50,
                zorder=2
            )

            self.ax.text(
                cell.xCOM,
                cell.yCOM + 1.5,
                str(cell.id),
                fontsize=8,
                ha="center"
            )

        # -----------------------------
        # draw links
        # -----------------------------
        drawn = set()

        for cell in self.cell_list:

            for link in self.get_fpp_links_by_cell(cell):

                other = link.getOtherCell(cell)

                if other is None:
                    continue

                pair = tuple(sorted((cell.id, other.id)))

                if pair in drawn:
                    continue

                drawn.add(pair)

                self.ax.plot(
                    [cell.xCOM, other.xCOM],
                    [cell.yCOM, other.yCOM],
                    "k-",
                    linewidth=1.5,
                    zorder=1
                )

        self.ax.set_xlim(0, grid_x)
        self.ax.set_ylim(grid_y, 0)      # same orientation as CC3D

        self.ax.set_aspect("equal")
        self.ax.set_title(f"MCS {self.mcs}")

        plt.pause(0.001)


    def save_simulation_visualization(self, mcs):
        """
        Save a visualization of the current simulation state.

        Main plot:
            Zoomed view of the fold region.

        Inset:
            Full simulation domain with a rectangle showing
            the region displayed in the main plot.

        FPP links are not visualised.
        """

        # ---------------------------------------------------------
        # Only visualize at the specified frequency
        # ---------------------------------------------------------

        if mcs % VISUALIZATION_FREQUENCY != 0:
            return

        # ---------------------------------------------------------
        # Make sure screenshot directory exists
        # ---------------------------------------------------------

        screenshot_dir = Path(SCREENSHOT_DIR)
        screenshot_dir.mkdir(parents=True, exist_ok=True)

        # ---------------------------------------------------------
        # Create figure only once
        # ---------------------------------------------------------

        if not hasattr(self, "visualization_fig"):

            plt.ion()

            self.visualization_fig, self.visualization_ax = plt.subplots(
                figsize=(16, 5)
            )

        # ---------------------------------------------------------
        # Main axes
        # ---------------------------------------------------------

        ax = self.visualization_ax

        # IMPORTANT:
        # Clear the main axes BEFORE creating the inset.
        ax.clear()

        ax.set_facecolor("white")

        # ---------------------------------------------------------
        # Create the inset AFTER ax.clear()
        # ---------------------------------------------------------
        '''
        if SHOW_FOLD_INSET:

            # Aspect ratio of the actual simulation domain
            domain_aspect = grid_x / grid_y

            # Desired maximum size of the inset
            max_inset_width = 0.95
            max_inset_height = 0.38

            # Start by making the inset tall
            inset_height = max_inset_height

            # Calculate width required to preserve the domain aspect ratio
            inset_width = inset_height * domain_aspect

            # If too wide, reduce width while keeping the
            # exact domain aspect ratio
            if inset_width > max_inset_width:
                inset_width = max_inset_width
                inset_height = inset_width / domain_aspect

            # Center horizontally
            inset_left = (1 - inset_width) / 2

            # Position near bottom
            inset_bottom = 0.03

            inset = ax.inset_axes(
                [
                    inset_left,
                    inset_bottom,
                    inset_width,
                    inset_height
                ]
            )

            inset.set_facecolor("white")
            inset.set_aspect("equal")
        '''

        # ---------------------------------------------------------
        # COLOURS
        # ---------------------------------------------------------

        colors = {
            self.CELL:   [0.357, 0.608, 0.835],
            self.APICAL: [0.616, 0.765, 0.902],
            self.M:      [0.498, 0.690, 0.835],
            self.BASAL:  [0.184, 0.459, 0.710],
            self.WALL:   [0.0, 0.0, 0.0]
        }

        # ---------------------------------------------------------
        # CREATE IMAGE
        # ---------------------------------------------------------

        image = np.ones(
            (grid_y, grid_x, 3),
            dtype=float
        )

        # ---------------------------------------------------------
        # Fill image from CC3D lattice
        # ---------------------------------------------------------

        for x in range(grid_x):

            for y in range(grid_y):

                cell = self.cell_field[x, y, 0]

                if cell is None:
                    continue

                if cell.type in colors:
                    image[y, x] = colors[cell.type]

        # =========================================================
        # DETERMINE FOLD ZOOM REGION
        # =========================================================

        x_min = max(
            0,
            FOLD_CENTER_X - FOLD_ZOOM_WIDTH // 2
        )

        x_max = min(
            grid_x,
            FOLD_CENTER_X + FOLD_ZOOM_WIDTH // 2
        )

        y_min = max(
            0,
            FOLD_CENTER_Y - FOLD_ZOOM_HEIGHT // 2
        )

        y_max = min(
            grid_y,
            FOLD_CENTER_Y + FOLD_ZOOM_HEIGHT // 2
        )

        # =========================================================
        # MAIN PLOT — ZOOMED FOLD
        # =========================================================

        ax.imshow(
            image,
            origin="lower",
            interpolation="nearest",
            aspect="equal"
        )

        ax.set_xlim(
            x_min,
            x_max
        )

        ax.set_ylim(
            y_min,
            y_max
        )

        ax.set_xlabel("x (pixel)",fontsize=30)
        ax.set_ylabel("y (pixel)",fontsize=30)

        ax.tick_params(axis="both",labelsize=30)

        from matplotlib.ticker import LinearLocator
        ax.xaxis.set_major_locator(LinearLocator(3))
        ax.yaxis.set_major_locator(LinearLocator(3))


        ax.set_title(
            f"MCS {mcs}",
            fontsize=20,
            pad=12
        )

        # =========================================================
        # INSET — FULL DOMAIN
        # =========================================================

        if SHOW_FOLD_INSET:

            # -----------------------------------------------------
            # INSET SIZE
            #
            # Keep the inset HEIGHT fixed.
            # Make the WIDTH proportional to the actual
            # simulation domain aspect ratio.
            #
            # Therefore:
            #   800 x 200  -> inset aspect ratio = 4
            #   1200 x 200 -> inset aspect ratio = 6
            #   2000 x 200 -> inset aspect ratio = 10
            # -----------------------------------------------------

            inset_height = INSET_HEIGHT

            domain_aspect = grid_x / grid_y

            inset_width = inset_height * domain_aspect

            # Center horizontally
            inset_left = (1.0 - inset_width) / 2.0

            inset = ax.inset_axes(
                [
                    inset_left,
                    INSET_BOTTOM,
                    inset_width,
                    inset_height
                ]
            )

            inset.set_facecolor("white")

            # -----------------------------------------------------
            # Show the COMPLETE simulation domain
            # -----------------------------------------------------

            inset.imshow(
                image,
                origin="lower",
                interpolation="nearest",
                aspect="equal"
            )

            inset.set_xlim(0, grid_x)
            inset.set_ylim(0, grid_y)

            # -----------------------------------------------------
            # Remove inset axes and ticks
            # -----------------------------------------------------

            inset.axis("off")

            # -----------------------------------------------------
            # Title
            # -----------------------------------------------------

            #inset.set_title(
            #    "Full domain",
            #    fontsize=10,
            #    pad=4
            #)

            # -----------------------------------------------------
            # Inset border
            # -----------------------------------------------------

            for spine in inset.spines.values():
                spine.set_edgecolor("black")
                spine.set_linewidth(2.0)

            # -----------------------------------------------------
            # BLACK BOX = EXACT SAME REGION AS MAIN PLOT
            #
            # IMPORTANT:
            # This is now defined in DATA COORDINATES.
            #
            # Therefore the box is ALWAYS:
            #
            #       width  = 400
            #       height = 200
            #
            # regardless of grid_x.
            # -----------------------------------------------------

            rectangle = Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                fill=False,
                edgecolor="black",
                linewidth=1.5,
                transform=inset.transData
            )

            inset.add_patch(rectangle)
        # =========================================================
        # SAVE SCREENSHOT
        # =========================================================

        filename = screenshot_dir / f"frame_{mcs:07d}.png"

        self.visualization_fig.savefig(
            filename,
            dpi=150,
            facecolor="white",
            bbox_inches="tight"
        )

        # =========================================================
        # LIVE VISUALIZATION
        # =========================================================

        if VISUALIZATION_LIVE:

            self.visualization_fig.canvas.draw()
            self.visualization_fig.canvas.flush_events()

            #plt.pause(0.001)



def specs_gen():
    specs = [PottsCore(dim_x=grid_x, dim_y=grid_y, neighbor_order=1)]

    cell_types = CellTypePlugin("Cell","Wall","Apical","Basal","M")
    cell_types.frozen_set("Wall", True)
    specs.append(cell_types)

    volume_specs = VolumePlugin()
    specs.append(volume_specs)

    #specs.append(ExternalPotentialPlugin(com_based=True))
    #specs.append(NeighborTrackerPlugin())

    contact_specs = ContactPlugin(neighbor_order=4)
    contact_specs.param_new(type_1="Medium", type_2="Medium", energy=5)
    contact_specs.param_new(type_1="Medium", type_2="Apical", energy=5)
    contact_specs.param_new(type_1="Medium", type_2="M", energy=30)
    contact_specs.param_new(type_1="Medium", type_2="Basal", energy=5)
    contact_specs.param_new(type_1="Medium", type_2="Cell", energy=2)
    contact_specs.param_new(type_1="Medium", type_2="Wall", energy=4)
    #Fold and Base should prefer medium?

    #Cell should stick to Wall 
    contact_specs.param_new(type_1="Cell", type_2="Wall", energy=4)#4

    contact_specs.param_new(type_1="Apical", type_2="M", energy=30)
    contact_specs.param_new(type_1="Basal", type_2="M", energy=10)
    contact_specs.param_new(type_1="Apical", type_2="Cell", energy=8)
    contact_specs.param_new(type_1="Apical", type_2="Wall", energy=10)

    contact_specs.param_new(type_1="Cell", type_2="Basal", energy=8)
    contact_specs.param_new(type_1="Wall", type_2="Basal", energy=10)
    contact_specs.param_new(type_1="Cell", type_2="M", energy=8)
    contact_specs.param_new(type_1="Wall", type_2="M", energy=10)

    #Fold and Base should not like each other
    contact_specs.param_new(type_1="Wall", type_2="Wall", energy=100)
    contact_specs.param_new(type_1="Apical", type_2="Basal", energy=30)

    
    #cells should like to stay next to each other cell wise instead of mixing
    contact_specs.param_new(type_1="M", type_2="M", energy=10)
    contact_specs.param_new(type_1="Basal", type_2="Basal", energy=10)
    contact_specs.param_new(type_1="Apical", type_2="Apical", energy=10)
    contact_specs.param_new(type_1="Cell", type_2="Cell", energy=4)#8

    specs.append(contact_specs)
    #compartments between fold and base 
    contact_intern_specs = ContactInternalPlugin(neighbor_order=3)
    
    '''contact_intern_specs.param_new(type_1="Medium", type_2="Medium", energy=5) 
    contact_intern_specs.param_new(type_1="Fold", type_2="Fold", energy=10)  
    contact_intern_specs.param_new(type_1="Base", type_2="Base", energy=10) 
    contact_intern_specs.param_new(type_1="M", type_2="M", energy=10)
    contact_intern_specs.param_new(type_1="Medium", type_2="Fold", energy=5)
    contact_intern_specs.param_new(type_1="Medium", type_2="M", energy=30)
    contact_intern_specs.param_new(type_1="Medium", type_2="Base", energy=5)     '''

    contact_intern_specs.param_new(type_1="Apical", type_2="M", energy=0.0)
    contact_intern_specs.param_new(type_1="M", type_2="Basal", energy=0.0)
    contact_intern_specs.param_new(type_1="Apical", type_2="Basal", energy=50) # was 50 before

    specs.append(contact_intern_specs)


    fpp_specs = LocalFocalPointPlasticityPlugin()

    '''fpp_specs.params_new(
        "Fold",
        "Fold",
        lambda_fpp=lambda_distance_fold,
        activation_energy=0.0,
        target_distance=target_distance_fold,
        max_distance=max_distance_fold,
        max_junctions=max_junctions,
        neighbor_order=neighbour_order,
        
    )

    fpp_specs.params_new(
        "Base",
        "Base",
        lambda_fpp=lambda_distance_base,
        activation_energy=0.0,
        target_distance=target_distance_base,
        max_distance=max_distance_base,
        max_junctions=max_junctions,
        neighbor_order=neighbour_order
    )'''

    specs.append(fpp_specs)
    
    connectivity = ConnectivityGlobalPlugin()
    specs.append(connectivity)

    surface = SurfacePlugin()
    specs.append(surface)

    specs.append(Metadata(debug_output_frequency=100))

    return specs 
    
if __name__ == '__main__':



    specs=specs_gen()
    sim = CC3DSimService()
    sim.register_specs(specs)
    sim.register_steppable(steppable=DomainInitialiser(frequency=1))
    sim.run()
    sim.init()
    sim.start()


    #frame_object=sim.visualize(plot_freq=50)
    #input('Press any key to continue...')
    while sim.current_step < t:
        sim.step()
