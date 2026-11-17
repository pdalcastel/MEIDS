"""
Hybrid CC3D + Cellular Automaton model

BOTTOM LAYER:
CC3D Potts cells:
A, B, C
A = susceptible
B = infected
C = dead

TOP LAYER:
Python/NumPy cellular automaton agents:
Each Top agent occupies exactly one lattice site (x, y).
Periodic BCs

CHEMOATTRACTANT:
NumPy 2D concentration field. Periodic BC

    B cells:
        - secrete chemoattractant at their calculated COM

    Chemoattractant:
        - diffuses spatially using Gaussian convolution
        - decays exponentially over time

    Top cells:
        - perform a random walk
        - accept/reject movement based on local
          chemoattractant concentration

VISUALIZATION:
Left:
    A / B / C tissue + Top cells

Right:
    Chemoattractant field + Top cells
    + B-cell COM markers


    
The simulation halts if there are no B cells remaining in the bottom layer or if an infected cell (B) 
has been in contact with the domain boundary.
"""

import csv
import cc3d
import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter

from cc3d.CompuCellSetup.CC3DCaller import CC3DSimService

from cc3d.core.PyCoreSpecs import (
    PottsCore,
    CellTypePlugin,
    VolumePlugin,
    ContactPlugin,
    NeighborTrackerPlugin,
    PixelTrackerPlugin,
    Metadata,
    CenterOfMassPlugin
)

from cc3d.core.PySteppables import SteppableBasePy

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import Patch
import os
from pathlib import Path

import parameters



dim_x = int(parameters.dim_x)
dim_y = dim_x
dim_z = int(parameters.dim_z)

STEPS = 100001

NEIGHBOR_ORDER = 2
TEMPERATURE = 10.0


# Save one visualization frame every N MCS & also visualise this frequently
SCREENSHOT_FREQUENCY = 1

INITIAL_B_SIZE = 10
NUMBER_INITIAL_B_CELL = 5

BOTTOM_CELL_SIZE = 10
BOTTOM_TARGET_VOLUME = 20
LAMBDA_VOLUME_BOTTOM = 20


TOP_CELL_DENSITY_PER_UNIT_AREA = 0.01
N_TOP_CELLS = int((dim_x * dim_y) * TOP_CELL_DENSITY_PER_UNIT_AREA)

RANDOM_WALK_PROBABILITY = 1.0

MAX_TOP_CELLS = None

TOP_LIFESPAN = 5000000


#N_NEW_IMMUNE_CELLS_PER_B_DETECTION = 0#1

M_AB = 0.008 #0.005       #units: probability/neighbour
# virus cycle (1/M_AB) / #neighbours = 67 mcs 
# this is 5-10 hours = 67 mcs 

A_LIFESPAN = 10000
B_LIFESPAN = 3000 #(mcs) #make it 24hours and call it
# 24 hours lifespan * 67 / 5-10 = 161-322

T_CELL_APOPTOSIS_INDUCTION_PROBABILITY = 0.01

#EXPOSURE_TIME = 5







# ------------------------------------------------------------
# Diffusion coefficient
#
# This is no longer restricted by the explicit-Euler
# stability limit of the previous Laplacian solver.
#
# Gaussian diffusion uses:
#
#     sigma = sqrt(2 * D * dt)
#
# Larger D -> broader diffusion per MCS.
# ------------------------------------------------------------

CHEMO_DIFFUSION_RATE = 25

# Explicit chemo timestep
CHEMO_DT = 1.0

# First-order decay rate
CHEMO_DECAY_RATE = 0.1

CHEMOTACTIC_SENSITIVITY = 2000.0

CHEMO_SECRETION_RATE = 10.0



BASE_DIR = Path(__file__).resolve().parent
#DATA_DIR = BASE_DIR / "Data"
SCREEN_DIR = BASE_DIR / "Screenshots" /f"{dim_x}{dim_y}{M_AB}{TOP_CELL_DENSITY_PER_UNIT_AREA}{RANDOM_WALK_PROBABILITY}"

import shutil
if SCREEN_DIR.exists():
    shutil.rmtree(SCREEN_DIR)
SCREEN_DIR.mkdir(parents=True, exist_ok=True)

# Save one visualization frame every N MCS & also visualise this frequently



class StateSteppable(SteppableBasePy):

    def __init__(self, frequency=1):
        super().__init__(frequency)
        self.bottom_B_cells = []
        self.top_agents = []
        self.next_top_id = 0
        self.top_field = np.zeros((dim_x, dim_y),dtype=bool)
        self.simulation_stopped = False 

        self.SCREEN_DIR = Path(SCREEN_DIR)
        self.SCREEN_DIR.mkdir(parents=True, exist_ok=True)

        #self.measurement_file = RUN_DIR / "measurements.txt"
        #with open(self.measurement_file, "w", newline="") as f:
        #    writer = csv.writer(f, delimiter="\t")
        #    writer.writerow(["MCS", "Infection_Size", "Immune_Cells"])

        self.output_file = BASE_DIR / "output.txt"
        with open(self.output_file, "w", newline="") as f:
            #writer = csv.writer(f, delimiter="\t")
            f.write(f"#dim_x={dim_x}\n")
            f.write(f"#dim_y={dim_y}\n")
            f.write(f"#infection probability={M_AB}\n")
            f.write(f"#immune cell density={TOP_CELL_DENSITY_PER_UNIT_AREA}\n")
            f.write("#mcs\tA_cells\tB_cells\tC_cells\tTop_cells\n")



        # ----------------------------------------------------
        # CHEMO FIELD
        # Internal indexing:
        #     chemo_field[x, y]
        # Visualization uses:
        #     chemo_field.T
        # so that matplotlib x/y coordinates correspond
        # correctly to the lattice.
        # ----------------------------------------------------

        self.chemo_field = np.zeros((dim_x, dim_y),dtype=np.float64)

        self.fig = None

        self.ax_cells = None
        self.ax_chemo = None

        self.cell_cmap = None
        self.cell_norm = None

        self.cell_image = None
        self.top_cell_image = None

        self.chemo_image = None
        self.chemo_colorbar = None

        self.top_chemo_scatter = None
        self.b_com_scatter = None


    def start(self):

        self.create_bottom_sheet()
        self.create_top_cells()
        self.update_bottom_B_cells()
        self.setup_visualization()
        self.update_visualization(0)
        self.save_screenshot(0)



    def step(self, mcs):


        self.convert_A_to_B_near_B(mcs) # TODO : needs optimization - for loop should be explicit inside the step function and this function should be inside the for loop
        self.secrete_chemoattractant() # TODO : needs optimization - for loop should be explicit inside the step function and this function should be inside the for loop
        self.update_chemoattractant()
        self.random_walk_top_cells()
        self.convert_B_to_C_after_top_contact(mcs) # TODO : needs optimization - for loop should be explicit inside the step function and this function should be inside the for loop
        #self.remove_top_cells_after_lifespan(mcs)
        self.convert_B_to_C_after_lifespan(mcs) # TODO : needs optimization - for loop should be explicit inside the step function and this function should be inside the for loop

        

        if mcs % SCREENSHOT_FREQUENCY == 0:
            self.update_visualization(mcs)
            self.save_screenshot(mcs)

        # writes to file mcs, infection size and number of immune cells for every mcs in folder "Data" by domain settings
        #self.measure(mcs) 

        # writes to file the number of A, B, C cells and number of top cells for every mcs
        self.save_to_file(mcs)

        if len(self.cell_list_by_type(self.cell_type.B)) == 0:
            self.simulation_stopped = True
            print(f"Simulation stopped at MCS {mcs}: no B cells remain.")
                        
        buffer=5
        if any(cell.xCOM <= buffer or cell.xCOM >= dim_x - buffer or cell.yCOM <= buffer or cell.yCOM >= dim_y - buffer for cell in self.cell_list_by_type(self.cell_type.B)):
            self.simulation_stopped = True
            print(f"Simulation stopped at MCS {mcs}: B cell has contacted the domain boundary.")



    def create_bottom_sheet(self):

        """
        Create approximately regular hexagonal cells packed as a honeycomb.

        Bottom layer:
            z = 0

        CC3D uses a square lattice, so the continuous hexagons are
        rasterized onto lattice sites.  The hexagon centres use the exact
        flat-top honeycomb spacing, and each lattice site is assigned to its
        nearest centre.  This gives clipped hexagonal regions without gaps.
        """

        # Area of a regular hexagon:
        #     A = (3 * sqrt(3) / 2) * s**2
        hex_side = np.sqrt(2.0 * BOTTOM_TARGET_VOLUME / (3.0 * np.sqrt(3.0)))

        # Flat-top honeycomb geometry.
        hex_dx = 1.5 * hex_side
        hex_dy = np.sqrt(3.0) * hex_side
        hex_height = np.sqrt(3.0) * hex_side

        # Generate enough centres to cover the square domain.  Hexagons at
        # the boundary are naturally clipped by the CC3D lattice.
        n_columns = int(np.ceil(dim_x / hex_dx)) + 2
        n_rows = int(np.ceil(dim_y / hex_dy)) + 2

        centers = []

        for column in range(-1, n_columns):

            x = column * hex_dx

            # Every second column is shifted vertically by half a hexagon.
            y_offset = (0.5 * hex_dy if column % 2 else 0.0)

            for row in range(-1, n_rows):

                y = row * hex_dy + y_offset

                # Keep only hexagons that can overlap the domain.
                if x + hex_side < 0 or x - hex_side > dim_x:
                    continue
                if y + 0.5 * hex_height < 0:
                    continue
                if y - 0.5 * hex_height > dim_y:
                    continue

                centers.append((x, y))

        centers = np.asarray(centers, dtype=float)

        # Use lattice-site centres when rasterizing the continuous geometry.
        x_grid, y_grid = np.meshgrid(
            np.arange(dim_x, dtype=float) + 0.5,
            np.arange(dim_y, dtype=float) + 0.5,
            indexing="ij"
        )

        # The Voronoi regions of this triangular centre lattice are regular
        # hexagons.  Update incrementally to avoid a large 3-D array of
        # distances.
        min_distances = np.full((dim_x, dim_y),np.inf,dtype=float)

        region_grid = np.empty((dim_x, dim_y), dtype=int)

        for region_index, (center_x, center_y) in enumerate(centers):

            distances = ((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)

            closer_sites = distances < min_distances

            region_grid[closer_sites] = region_index
            min_distances[closer_sites] = distances[closer_sites]

        if not isinstance(NUMBER_INITIAL_B_CELL, (int, np.integer)):
            raise TypeError("NUMBER_INITIAL_B_CELL must be an integer.")
        if NUMBER_INITIAL_B_CELL < 1:
            raise ValueError("NUMBER_INITIAL_B_CELL must be at least 1.")
        populated_region_indices = np.flatnonzero(
            np.bincount(region_grid.ravel(), minlength=len(centers)) > 0
        )

        if NUMBER_INITIAL_B_CELL > len(populated_region_indices):
            raise ValueError(
                "NUMBER_INITIAL_B_CELL cannot exceed the number of bottom-layer cells."
            )

        central_site = np.array([dim_x / 2.0, dim_y / 2.0],dtype=float)

        distances_to_centre = np.sum((centers - central_site) ** 2, axis=1)
        nearest_populated_regions = populated_region_indices[
            np.argsort(distances_to_centre[populated_region_indices])
        ]
        initial_B_regions = set(
            nearest_populated_regions[:NUMBER_INITIAL_B_CELL].tolist()
        )

        # Create one CC3D cell per hexagonal region.  The regions nearest the
        # centre of the domain become the initial B-cell cluster.
        for region_index in range(len(centers)):

            is_initial_B_region = region_index in initial_B_regions
            cell_type = (self.cell_type.B if is_initial_B_region else self.cell_type.A)

            cell = self.new_cell(cell_type)

            cell.targetVolume = BOTTOM_TARGET_VOLUME
            cell.lambdaVolume = LAMBDA_VOLUME_BOTTOM

            cell.dict["state"] = "B" if is_initial_B_region else "A"
            cell.dict["birth_mcs"] = 0
            cell.dict["lifespan"] = (B_LIFESPAN if is_initial_B_region else A_LIFESPAN)

            if is_initial_B_region:
                cell.dict["top_contact_time"] = 0

            # Assign contiguous runs row by row.  This avoids relying on
            # advanced-indexing support in the CC3D lattice field.
            region_mask = region_grid == region_index

            for y in range(dim_y):

                x_positions = np.flatnonzero(region_mask[:, y])

                if len(x_positions) == 0:

                    continue

                # Convert NumPy integer scalars to native Python ints before
                # passing them to the CC3D C++ lattice-field wrapper.
                run_start = int(x_positions[0])
                previous_x = int(x_positions[0])

                for x in x_positions[1:]:

                    x = int(x)

                    if x != previous_x + 1:
                        self.cell_field[run_start:previous_x + 1,y,0] = cell
                        run_start = x
                    previous_x = x

                self.cell_field[run_start:previous_x + 1,y,0] = cell


    def create_top_cells(self):

        for _ in range(N_TOP_CELLS):
            success = self.create_new_top_cell(mcs=0,random_position=True)

            if not success:
                print("WARNING: Could not place initial Top agent.")
                break

    def create_new_top_cell(self,mcs,random_position=True):

        if (MAX_TOP_CELLS is not None and len(self.top_agents) >= MAX_TOP_CELLS):
            return False


        if random_position:
            empty_sites = np.argwhere(self.top_field == False)

            if len(empty_sites) == 0:
                return False
            index = np.random.randint(0,len(empty_sites))
            x, y = empty_sites[index]
            x = int(x)
            y = int(y)

        else:
            return False

        agent = {
            "id": self.next_top_id,
            "x": x,
            "y": y,
            "birth_mcs": mcs,
            "new_cells_created": False,
        }

        self.next_top_id += 1
        self.top_agents.append(agent)

        self.top_field[x,y] = True

        return True


    def random_walk_top_cells(self):

        new_top_field = np.zeros((dim_x, dim_y),dtype=bool)
        new_positions = []

        for agent in self.top_agents:

            x = agent["x"]
            y = agent["y"]

            if self.cell_field[int(x), int(y), 0].type != self.cell_type.B:
                move = int(np.random.rand() < RANDOM_WALK_PROBABILITY) 
            else:
                move = 0

            directions = np.array([[1, 1], [0, 1], [1, 0], [-1, 1], [1, -1], [0, -1], [-1, 0], [-1, -1]])
            rng = np.random.default_rng()
            sample = rng.choice(directions, axis=0)
            dx = move*sample[0]
            dy = move*sample[1]

            proposed_x = (x + dx) % dim_x
            proposed_y = (y + dy) % dim_y

            #valid_position = (0 <= proposed_x < dim_x and 0 <= proposed_y < dim_y)

            #if not valid_position:
            #    proposed_x = x
            #    proposed_y = y

            if new_top_field[
                proposed_x,
                proposed_y
            ]:

                proposed_x = x
                proposed_y = y

            if (proposed_x != x or proposed_y != y):

                C_old = self.chemo_field[x,y]
                C_new = self.chemo_field[proposed_x,proposed_y]
                delta_C = (C_new - C_old)

                if delta_C >= 0:
                    accept_probability = 1.0
                else:
                    exponent = (CHEMOTACTIC_SENSITIVITY * delta_C)
                    #maximal_acceptance = -700.0 #exp(-700) is chosen
                    #exponent = max(exponent,maximal_acceptance)
                    accept_probability = np.exp(exponent)

                if (np.random.rand() >= accept_probability):

                    proposed_x = x
                    proposed_y = y


            new_positions.append((proposed_x,proposed_y))
            new_top_field[proposed_x,proposed_y] = True


        for agent, position in zip(self.top_agents,new_positions):

            agent["x"] = position[0]
            agent["y"] = position[1]


        self.top_field = (new_top_field)


    def get_B_COM_positions(self):

        B_cells = list(self.cell_list_by_type(self.cell_type.B))

        x_positions = []
        y_positions = []

        for B_cell in B_cells:
            x_com = int(round(B_cell.xCOM))
            y_com = int(round(B_cell.yCOM))

            x_com = max(0, min(dim_x - 1, x_com))
            y_com = max(0, min(dim_y - 1, y_com))
            
            x_positions.append(x_com)
            y_positions.append(y_com)


        return (np.array(x_positions),np.array(y_positions))


    def secrete_chemoattractant(self):
        secretion = np.zeros((dim_x, dim_y), dtype=np.float64)
        B_x, B_y = self.get_B_COM_positions()

        for x_com, y_com in zip(B_x, B_y):
            secretion[x_com, y_com] += CHEMO_SECRETION_RATE
        self.chemo_field += secretion

    def update_chemoattractant(self):

        """
        Update the chemoattractant field using Gaussian
        convolution as the diffusion operator.

        For the diffusion equation

            dC/dt = D * Laplacian(C)

        the solution over a timestep dt can be represented
        by convolution with a Gaussian whose standard
        deviation is

            sigma = sqrt(2 * D * dt)

        Therefore:

            larger D -> broader diffusion
            smaller D -> more local diffusion
        """

        C = self.chemo_field

        sigma = np.sqrt(2.0 * CHEMO_DIFFUSION_RATE * CHEMO_DT)

        diffused = gaussian_filter(C,sigma=sigma,mode="wrap") #mode=reflect is no-flux bC

        decay_factor = np.exp(-CHEMO_DECAY_RATE * CHEMO_DT)

        diffused *= decay_factor
        self.chemo_field = diffused
        self.chemo_field = np.maximum(self.chemo_field,0.0)


    def remove_top_cells_after_lifespan(self,mcs):

        surviving_agents = []
        for agent in self.top_agents:
            age = (mcs - agent["birth_mcs"])

            if age >= TOP_LIFESPAN:
                x = agent["x"]
                y = agent["y"]
                self.top_field[x,y] = False

            else:
                surviving_agents.append(agent)

        self.top_agents = (surviving_agents)

    def convert_B_to_C_after_lifespan(self,mcs):

        B_cells = list(self.cell_list_by_type(self.cell_type.B))
        for B_cell in B_cells:
            age = (mcs - B_cell.dict["birth_mcs"])
            if age >= B_LIFESPAN:
                B_cell.type = self.cell_type.C
            
                
                

    def convert_A_to_B_near_B(self,mcs):

        A_cells = list(self.cell_list_by_type(self.cell_type.A))

        for A_cell in A_cells:
            number_B_neighbours = 0
            for neighbour in (self.get_cell_neighbor_data_list(A_cell)):

                neighbour_cell = (neighbour[0])
                if (neighbour_cell is not None and neighbour_cell.type == self.cell_type.B ):
                    number_B_neighbours += 1

            if number_B_neighbours == 0:
                continue

            probability_A_to_B = (M_AB*number_B_neighbours)
            probability_A_to_B = min(probability_A_to_B,1.0)

            if (np.random.uniform(0.0,1.0)<probability_A_to_B):

                A_cell.type = (self.cell_type.B)
                A_cell.dict["state"] = "B"
                A_cell.dict["birth_mcs"] = mcs
                A_cell.dict["lifespan"] = (B_LIFESPAN)
                A_cell.dict["top_contact_time"] = 0


        self.update_bottom_B_cells()

    def convert_B_to_C_after_top_contact(self,mcs):
        contacted_B_ids = set()
        z_bottom = 0

        for top_agent in self.top_agents:

            x = top_agent["x"]
            y = top_agent["y"]
            cell = self.cell_field[int(x), int(y), 0]

            if cell.type == self.B:
                if np.random.uniform() < T_CELL_APOPTOSIS_INDUCTION_PROBABILITY:
                    cell.type = self.C
            
    def update_bottom_B_cells(self):
        self.bottom_B_cells = list(self.cell_list_by_type(self.cell_type.B))

    def setup_visualization(self):

        plt.ion()

        colors = [

            "white",       # Medium

            "white",   # A

            "red",         # B

            "gray",       # C

            "black",      # Top

        ]

        self.cell_cmap = ListedColormap(colors)
        self.cell_norm = BoundaryNorm(
            [
                -0.5,
                0.5,
                1.5,
                2.5,
                3.5,
                4.5
            ],
            ncolors=len(colors)
        )



        self.fig, (self.ax_cells,self.ax_chemo) = plt.subplots(1,2,figsize=(5*1.5, 3*1.5),constrained_layout=True)

        empty_cells = np.zeros(
            (dim_y, dim_x),
            dtype=int
        )

        self.cell_image = self.ax_cells.imshow(
            empty_cells,
            origin="lower",
            interpolation="nearest",
            cmap=self.cell_cmap,
            norm=self.cell_norm
        )

        empty_top = np.full(
            (dim_y, dim_x),
            np.nan
        )

        self.top_cell_image = (
            self.ax_cells.imshow(
                empty_top,
                origin="lower",
                interpolation="nearest",
                cmap=self.cell_cmap,
                norm=self.cell_norm)
        )


        self.chemo_image = (
            self.ax_chemo.imshow(
                np.zeros((dim_y, dim_x)),
                origin="lower",
                interpolation="nearest",
                cmap="Blues",
                vmin=0.0,
                vmax=1.0)
        )

        self.chemo_colorbar = (
            self.fig.colorbar(
                self.chemo_image,
                ax=self.ax_chemo,
                fraction=0.046,
                pad=0.04)
        )

        # Always show colorbar ticks in scientific notation like 1.0E+2.
        self.chemo_colorbar.formatter = FormatStrFormatter("%.1E")
        self.chemo_colorbar.update_ticks()

        self.chemo_colorbar.set_label("Chemoattractant concentration")



        self.top_chemo_scatter = (
            self.ax_chemo.scatter(
                [],
                [],
                s=25,
                c="black",
                edgecolors="white",
                linewidths=0.5,
                label="Top")
        )


          
        self.b_com_scatter = (
                self.ax_chemo.scatter(
                [],
                [],
                s=70,
                facecolors="none",
                edgecolors="red",
                linewidths=2.0,
                label="B COM")
        )
        

        for ax in [self.ax_cells,self.ax_chemo]:
            ax.set_xlim(0,dim_x)
            ax.set_ylim(0,dim_y)
            ax.set_aspect("equal")
            ax.set_xlabel("x (pixels)")
            ax.set_ylabel("y (pixels)")


        legend_elements = [
            #Patch(facecolor="white",edgecolor="black",label="Medium"),
            Patch(facecolor="white",edgecolor="black",label="Susceptible"),
            Patch(facecolor="red",edgecolor="black",label="Infected"),
            Patch(facecolor="gray",edgecolor="black",label="Dead"),
            Patch(facecolor="black",edgecolor="black",label="T-Cell"),
            ]


        #self.ax_cells.legend(handles=legend_elements,loc="upper right",fontsize=14)
        #self.ax_chemo.legend(loc="upper right",fontsize=14)
        self.fig.show()

    def save_screenshot(self, mcs):

        filename = self.SCREEN_DIR / f"frame_{mcs:06d}.png"

        self.fig.savefig(
            filename,
            dpi=120,
            #bbox_inches="tight"
        )

    def get_bottom_layer_array(self):

        layer = np.zeros((dim_y, dim_x),dtype=int)

        for x in range(dim_x):
            for y in range(dim_y):
                cell = self.cell_field[x,y,0]

                if cell is None:
                    layer[y, x] = 0

                elif cell.type == self.cell_type.A:
                    layer[y, x] = 1

                elif cell.type == self.cell_type.B:
                    layer[y, x] = 2

                elif cell.type == self.cell_type.C:
                    layer[y, x] = 3
        return layer

    def get_top_overlay(self):

        top_overlay = np.full((dim_y, dim_x),np.nan,dtype=float)
        top_overlay[self.top_field.T] = 4
        return top_overlay

    def get_top_points(self):

        if len(self.top_agents) == 0:
            return (np.array([]),np.array([]))

        x_positions = np.array([agent["x"] for agent in self.top_agents])
        y_positions = np.array([agent["y"] for agent in self.top_agents])
        return (x_positions,y_positions)

    def update_visualization(self,mcs):

        bottom = (self.get_bottom_layer_array())
        top_overlay = (self.get_top_overlay())
        top_x, top_y = (self.get_top_points())
        B_x, B_y = (self.get_B_COM_positions())
        self.cell_image.set_data(bottom)
        self.top_cell_image.set_data(top_overlay)

        self.ax_cells.set_title(
            f"Cellular state\n"
            f"Top agents: "
            f"{len(self.top_agents)}\n"
            f"MCS {mcs}"
        )

        max_chemo = float(np.max(self.chemo_field))
        self.chemo_image.set_data(self.chemo_field.T)

        if max_chemo > 0:
            self.chemo_image.set_clim(0.0,max_chemo)
        else:
            self.chemo_image.set_clim(0.0,1.0)

        self.chemo_colorbar.update_normal(self.chemo_image)
        self.chemo_colorbar.update_ticks()

        if len(top_x) > 0:
            self.top_chemo_scatter.set_offsets(
                np.column_stack((top_x,top_y)))

        else:
            self.top_chemo_scatter.set_offsets(np.empty((0, 2)))

        # if len(B_x) > 0:
        #     self.b_com_scatter.set_offsets(np.column_stack((B_x,B_y)))
        # else:
        #     self.b_com_scatter.set_offsets(np.empty((0, 2)))

        self.ax_chemo.set_title(
            f"Chemoattractant field\n"
            f"Max = {max_chemo:.3f} | "
            f"D = {CHEMO_DIFFUSION_RATE}\n"
            f"MCS {mcs}"
        )

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


    def measure(self, mcs):
        if hasattr(self, "last_measured_mcs") and mcs == self.last_measured_mcs:
            return

        C_pixels = sum(len(list(self.get_cell_pixel_list(cell))) for cell in self.cell_list_by_type(self.cell_type.C))
        C_pixels = C_pixels / (dim_x*dim_y)
        Top_cells = len(self.top_agents)
        with open(self.measurement_file, "a", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow([mcs, C_pixels, Top_cells])

        self.last_measured_mcs = mcs

    def save_to_file(self, mcs):
        #save number of A,B,C cells and number of top cells to file for every mcs
        A_cells = len(list(self.cell_list_by_type(self.cell_type.A)))
        B_cells = len(list(self.cell_list_by_type(self.cell_type.B)))
        C_cells = len(list(self.cell_list_by_type(self.cell_type.C)))
        Top_cells = len(self.top_agents)
        with open(self.output_file, "a", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow([mcs, A_cells, B_cells, C_cells, Top_cells])



#def save_model_parameters():
#    with open(RUN_DIR / "parameters.txt", "w") as f:
#        for name, value in globals().items():
#            if name.isupper() and name not in {"BASE_DIR", "DATA_DIR", "RUN_DIR", "SCREEN_DIR"}:
#                f.write(f"{name} = {value}\\n")


def build_simulation():

    specs = [PottsCore(dim_x=dim_x,dim_y=dim_y,dim_z=dim_z,steps=STEPS, neighbor_order=NEIGHBOR_ORDER,
        fluctuation_amplitude=TEMPERATURE,boundary_x="Periodic",boundary_y="Periodic",boundary_z="NoFlux")]

    cell_type_specs = CellTypePlugin("A", "B","C")
    #cell_type_specs.frozen_set("A",True)
    #cell_type_specs.frozen_set("B",True)
    #cell_type_specs.frozen_set("C",True)
    specs.append(cell_type_specs)

    volume_specs = VolumePlugin()
    specs.append(volume_specs)

    #volume_specs.param_new("A",target_volume=BOTTOM_TARGET_VOLUME,lambda_volume=LAMBDA_VOLUME_BOTTOM)
    #volume_specs.param_new("B",target_volume=BOTTOM_TARGET_VOLUME,lambda_volume=LAMBDA_VOLUME_BOTTOM)
    #volume_specs.param_new("C",target_volume=BOTTOM_TARGET_VOLUME,lambda_volume=LAMBDA_VOLUME_BOTTOM)

    contact_specs = ContactPlugin(neighbor_order=NEIGHBOR_ORDER) #w/ medium 20 and rest 5
    contact_specs.param_new(type_1="Medium",type_2="A",energy=10.0)
    contact_specs.param_new(type_1="Medium",type_2="B",energy=10.0)
    contact_specs.param_new(type_1="Medium",type_2="C",energy=10.0)
    contact_specs.param_new(type_1="A",type_2="A",energy=10.0)
    contact_specs.param_new(type_1="A",type_2="B",energy=10.0)
    contact_specs.param_new(type_1="A",type_2="C",energy=10.0)
    contact_specs.param_new(type_1="B",type_2="B",energy=10.0)
    contact_specs.param_new(type_1="B",type_2="C",energy=10.0)
    contact_specs.param_new(type_1="C",type_2="C",energy=10.0)
    specs.append(contact_specs)


    neighbor_tracker_specs = NeighborTrackerPlugin()
    specs.append(neighbor_tracker_specs)
    pixel_tracker_specs = PixelTrackerPlugin()
    specs.append(pixel_tracker_specs)
    specs.append(Metadata())#debug_output_frequency=100))
    centre_of_mass=CenterOfMassPlugin()
    specs.append(centre_of_mass)

    return specs



def main():

    specs = build_simulation()
    cc3d_sim = CC3DSimService()
    cc3d_sim.register_specs(specs)
    state_steppable = StateSteppable(frequency=1)
    cc3d_sim.register_steppable(steppable=state_steppable)

    #save_model_parameters()

    cc3d_sim.run()
    cc3d_sim.init()
    cc3d_sim.start()

    while (cc3d_sim.current_step<STEPS):
        cc3d_sim.step()

        if state_steppable.simulation_stopped:
            break

if __name__ == "__main__":

    main()
