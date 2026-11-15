import cc3d
import numpy as np
import warnings; warnings.filterwarnings("ignore", category=UserWarning, module="cc3d.core.logging")
import os
from pathlib import Path
from cc3d.core.PySteppables import SteppableBasePy
from cc3d.CompuCellSetup.CC3DCaller import CC3DSimService
from cc3d.core.PyCoreSpecs import PottsCore, CellTypePlugin, VolumePlugin, ContactPlugin, CenterOfMassPlugin, PixelTrackerPlugin, BoundaryPixelTrackerPlugin, NeighborTrackerPlugin, ExternalPotentialPlugin, UniformInitializer
import Parameters

# ============================================================
# LATTICE OUTPUT
# ============================================================
# Set to True to save the complete cell lattice after every MCS.
# Set to False to disable lattice saving.
SAVE_LATTICE = True
SAVE_FREQUENCY = 1
save_kymograph_data = False

cc3d.CC3D_OpenCL_enabled = False

wound_radius_in_cells = (Parameters.wN/np.pi)**0.5 # in cells
cell_diameter = (Parameters.target_volume/np.pi)**0.5*2 # in pixels
wR_pix = int((wound_radius_in_cells+1)*cell_diameter)
#r_fc = (min(grid_x, grid_y) // 2) - (Parameters.thick_w + Parameters.thick_f)
r_cf = np.round(cell_diameter * Parameters.L/2)
N_expected = int(np.pi * r_cf**2 / Parameters.target_volume)
boundary_size=2*(Parameters.thick_f+Parameters.thick_w)
grid_x = 2 * r_cf + boundary_size #multiple of 12 bc of layers 
grid_y = grid_x
cx = grid_x // 2
cy = grid_y // 2



class CircularDomainInitialiser(SteppableBasePy):
    def __init__(self, frequency=1):
        super().__init__(frequency)

    def start(self):
        thick_f = 4
        thick_w = 2



        r_cw = cell_diameter * Parameters.L/2 + thick_f  # outer radius (wall)
        r_cf = cell_diameter * Parameters.L/2

        wall = self.new_cell(self.WALL)
        fluid = self.new_cell(self.FLUID)

        for cell in self.cell_list_by_type(self.WALL):
            cell.targetVolume = 1
            cell.lambdaVolume = 1
        for cell in self.cell_list_by_type(self.FLUID):
            cell.targetVolume = 0
            cell.lambdaVolume = 0

        # --- Paint wall and fluid outside ---
        for x, y, z in self.every_pixel():
            r2 = (x - cx)**2 + (y - cy)**2
            if r2 > r_cw**2:
                self.cell_field[x, y, 0] = wall
            elif r_cw**2 >= r2 > r_cf**2:
                self.cell_field[x, y, 0] = fluid

        # drawing the cells in concentric rings in the domain such that the total number of cells is the total volume of the domain divided by the target volume of the cells
        number_of_rings = int(Parameters.L / 2) # number of rings that can fit within r_cf
        circumference = []
        r_mean = []
        for i in range(number_of_rings):
            r_inner = i * cell_diameter
            r_outer = (i + 1) * cell_diameter
            r_mean.append((r_inner + r_outer) / 2)
            circumference.append(2 * np.pi * r_mean[-1])
        total_length = sum(circumference)
        weights = [c / total_length for c in circumference]
        cells_per_ring = [np.round(w * N_expected) for w in weights] # 

        cells_created = 0
        for i in range(number_of_rings):
            k = np.arange(cells_per_ring[i])
            phase = (2j * np.pi) / cells_per_ring[i] / 2.
            position_in_complex_plane = r_mean[i] * np.exp((2j * np.pi * k) / cells_per_ring[i] + phase*(i%2)) # adding a phase shift that alternates every ring to avoid perfect alignment of cells in adjacent rings
            x_positions = np.real(position_in_complex_plane) + cx
            y_positions = np.imag(position_in_complex_plane) + cy
            for x, y in zip(x_positions, y_positions):
                cell = self.new_cell(self.CELL)
                cell.targetVolume = Parameters.target_volume
                cell.lambdaVolume = Parameters.lambda_volume
                self.cell_field[int(x)-3:int(x)+5, int(y)-3:int(y)+5, 0] = cell
                cells_created += 1

        print(f"Seeded {cells_created} cells (expected ~{N_expected})")
            
class Measurements(SteppableBasePy):
    def __init__(self, frequency=1):
        super().__init__(frequency=frequency)


        self.wound_closed_flag = False # it is not yet opened really
        self.header_updated = False
        self.closed_counter = 0
        self.closed_counter2 = 0

        self.MEAN_WINDOW = 50       # MCS per averaging window
        #self.MEAN_TOL = 10         # pixels
        self.REL_TOL = 0.005  # 0.5%
        self.area_buffer = []
        self.prev_mean_area = None
        #self.stop_reason = None
        self.MIN_AREA_FOR_FAILURE_CHECK = 10  # pixels (tune this)
        #self.Area_condition=None
        self.prev_COM = {}

    def start(self):
        #os.getcwd()
        self.run_dir = Path(os.path.dirname(os.path.abspath(__file__)))  #( Path("SolidRuns") / f"Lx{Parameters.domain_size}_Ly{Parameters.domain_size}" / f"R{Parameters.wN}" / Parameters.parameter_tag() )

        # create file path
        self.output_file = self.run_dir / f"simulation_results.txt"
        
        # Lattice Output
        self.lattice_dir = self.run_dir / "Lattice"

        self.radial_file = self.run_dir / "radial_data.txt"

        if SAVE_LATTICE:
            # Clear existing lattice files before starting a new simulation
            self.lattice_dir.mkdir(exist_ok=True)

            for old_file in self.lattice_dir.glob("lattice_*.npz"):
                old_file.unlink()

            print(f"Lattice output enabled: {self.lattice_dir}")
            print("Existing lattice files cleared.")

        print(self.run_dir, self.output_file)

        with open(self.output_file, "w") as f:
            f.write(f"# Domain Size: Lx={Parameters.L}, Ly={Parameters.L}, BC={Parameters.BC}\n")
            f.write(f"# Wound Radius Created: N={Parameters.wN} % of domain size, R={wR_pix} in pixels (overestimamted)\n")
            f.write("# Wound created at mcs: {wound_mcs}\n")  # placeholder
            f.write("mcs,woundArea\n")

        if save_kymograph_data:

            with open(self.radial_file, "w") as f:
                f.write(f"# Radial velocity + strain dataset\n")
                f.write(f"# Domain: L={Parameters.L}\n")
                f.write(f"# BC={Parameters.BC}\n")
                f.write(f"# wN={Parameters.wN}, wR_pix={wR_pix}\n")
                f.write(f"# target_volume={Parameters.target_volume}\n")
                f.write("# Wound created at mcs: {wound_mcs}\n")  # placeholder
                f.write(f"# columns: mcs,cell_id,xCOM,yCOM,radial_velocity,radial_distance,volume,lambda_volume,strain\n")

            

    def step(self,mcs):
        
        # Lattice Output
        # Save after the other steppables have acted at this MCS.
        if SAVE_LATTICE:
            if mcs % SAVE_FREQUENCY == 0:
                self.lattice(mcs)

        if not self.header_updated:
            if Parameters.wound_mcs is not None:
                self._update_wound_header(Parameters.wound_mcs)
                if save_kymograph_data:
                    self._update_radial_header(Parameters.wound_mcs)
                self.header_updated = True

        woundArea = self.compute_wound_area()
        if mcs == Parameters.wound_mcs:
            domain_area = Parameters.L**2 
            ratio = woundArea/domain_area
            print(f"woundArea={woundArea},ratio={ratio}")
        
        with open(self.output_file, "a") as f:
            f.write(f"{mcs},{woundArea}\n")

        if save_kymograph_data:
            self.compute_radial_data(mcs) #kymograph data 
        
        # -------------------------------------------------
        # Condition 1: exact closure (area == 0)
        # -------------------------------------------------

        if self.header_updated and not self.wound_closed_flag:
            if woundArea == 0:
                self.closed_counter += 1
            else:
                self.closed_counter = 0

            if self.closed_counter >= 3:
                print(f"Stopped at mcs {mcs}: wound area reached zero")
                self.wound_closed_flag = True

                self.stop_simulation()
                return

        # -------------------------------------------------
        # Condition 2: mean-area comparison (healing failure)
        # -------------------------------------------------
        if woundArea > self.MIN_AREA_FOR_FAILURE_CHECK:
            self.area_buffer.append(woundArea)
            
            # Optional: wait until wound exists and buffers are full
            if Parameters.wound_mcs is None:
                return

            if mcs < Parameters.wound_mcs + 2 * self.MEAN_WINDOW:
                return

            if len(self.area_buffer) < 2 * self.MEAN_WINDOW:
                return

            prev_window = self.area_buffer[:self.MEAN_WINDOW]
            curr_window = self.area_buffer[self.MEAN_WINDOW:2 * self.MEAN_WINDOW]

            prev_mean = np.mean(prev_window)
            curr_mean = np.mean(curr_window)

            if self.header_updated and not self.wound_closed_flag:
                #if  self.Area_condition < self.REL_TOL:
                if curr_mean >= prev_mean * (1 - self.REL_TOL):
                #if curr_mean >= prev_mean - self.MEAN_TOL:
                    self.closed_counter2 += 1
                    print(f"area stopping criterion activated for {self.closed_counter2}/3.")
                else:
                    self.closed_counter2 = 0
                    print(f"Reset area stopping criterion.")

                if self.closed_counter2 >= 3:            
                    print(f"Stopped at mcs {mcs}: wound not closing")
                    self.wound_closed_flag = True
                    self.stop_simulation()
                    return
        
            # -------------------------------------------------
            # Slide window forward
            # -------------------------------------------------
            if not self.wound_closed_flag:
                self.area_buffer = self.area_buffer[self.MEAN_WINDOW:]

    def _update_radial_header(self, wound_mcs):
        with open(self.radial_file, "r") as f:
            lines = f.readlines()

        for i, line in enumerate(lines):
            if line.startswith("# Wound created at mcs:"):
                lines[i] = f"# Wound created at mcs: {wound_mcs}\n"
                break

        with open(self.radial_file, "w") as f:
            f.writelines(lines)

    def compute_radial_data(self, mcs):
        lines = []

        for cell in self.cell_list_by_type(self.CELL):
            if cell.type != self.CELL:
                continue

            cid = cell.id
            x = cell.xCOM
            y = cell.yCOM

            # --- radial vector (cell -> center) ---
            rx = cx - x
            ry = cy - y
            r = np.sqrt(rx*rx + ry*ry)

            if r < 1e-8:
                continue

            r_hat_x = rx / r
            r_hat_y = ry / r

            # --- velocity (finite difference COM) ---
            if cid in self.prev_COM:
                px, py = self.prev_COM[cid]
                vx = x - px
                vy = y - py

                v_rad = vx * r_hat_x + vy * r_hat_y
            else:
                v_rad = 0.0

            # --- strain ---
            strain = (cell.volume - Parameters.target_volume) / Parameters.target_volume

            lines.append(
                f"{mcs},{cid},{x},{y},{v_rad},{r},{cell.volume},{cell.lambdaVolume},{strain}\n"
            )

            # update COM history
            self.prev_COM[cid] = (x, y)

        # write all at once
        with open(self.radial_file, "a") as f:
            f.writelines(lines)



    def compute_wound_area(self):
        woundArea = 0
        for x in range(int(grid_x)):
            for y in range(int(grid_y)):
                if self.cellField[x, y, 0] is None:  # medium pixel
                    woundArea += 1
        return woundArea
    
    def _update_wound_header(self, wound_mcs):
        with open(self.output_file, "r") as f:
            lines = f.readlines()

        for i, line in enumerate(lines):
            if line.startswith("# Wound created at mcs:"):
                lines[i] = f"# Wound created at mcs: {wound_mcs}\n"
                break

        with open(self.output_file, "w") as f:
            f.writelines(lines)

    def lattice(self, mcs):
        """
        Save the complete lattice for this MCS.

        cell_type:
            0 = Medium
            self.CELL = Cell
            self.WALL = Wall
            self.FLUID = Fluid

        cell_id:
            Unique CC3D cell ID for every occupied pixel.
            This is needed by the visualisation script to draw
            individual cell borders.
        """
        print(f"Saving lattice at MCS {mcs}")

        cell_type = np.zeros((self.dim.y, self.dim.x), dtype=np.uint8)
        cell_id = np.zeros((self.dim.y, self.dim.x), dtype=np.int32)

        for x, y, z in self.every_pixel():
            cell = self.cell_field[x, y, z]

            if cell is not None:
                cell_type[y, x] = cell.type
                cell_id[y, x] = cell.id

        # Keep cell type and cell ID together in one file.
        # Uncompressed .npz is used to avoid the CPU cost of
        # compressing a file at every MCS.
        np.savez(
            self.lattice_dir / f"lattice_{mcs:06d}.npz",
            cell_type=cell_type,
            cell_id=cell_id
        )


class WoundMakerSteppable(SteppableBasePy):
    def __init__(self, frequency=1):
        super().__init__(frequency=frequency)
        self.wound_made = False   
        self.domain_filled = False
        self.wound_mcs = None
        self.wait_time_counter = 0
        self.fluid_fluid=Parameters.BC

    def start(self):

        for cell in self.cell_list_by_type(self.FLUID):
            cell.lambdaVolume = 1e9
            cell.targetVolume = cell.volume
            print("Fluid cells frozen (for relaxation)")
            
    def step(self,mcs):

        min_vol = 1.0

        for cell in self.cell_list_by_type(self.CELL):
            cell.lambdaVolume = Parameters.lambda_volume*(cell.volume + Parameters.target_volume)/(max(cell.volume,min_vol))

        if not self.wound_made:
            if not self.domain_filled:
                self.domain_filled = self.is_domain_filled(tolerance=0) #tolerance=0 domain must be fully occupied

            if self.domain_filled:
                Parameters.domain_filled=True
                if self.wait_time_counter == 0: 
                    Parameters.domain_filled_mcs=mcs
                self.wait_time_counter += 1
                if self.wait_time_counter >= Parameters.relaxation_mcs: #wait another relaxation_mcs before opening wound
                    self.make_wound(mcs)
                    if self.fluid_fluid:
                        for cell in self.cell_list_by_type(self.FLUID):
                            cell.lambdaVolume = 0
                            cell.targetVolume= 1
                        print(f"Fluid cells unfrozen at MCS {mcs}")

        if self.wound_made and mcs > self.wound_mcs:
        #if mcs > woundMakerTime: 
            for cell in self.cell_list_by_type(self.CELL):
                if cell is None:
                    print("cell_list_by_type returned None!")
                vector = self.get_local_polarity_vector(cell)
                force = Parameters.force
                # Make sure ExternalPotential plugin is loaded
                cell.lambdaVecX = -force*vector[0]  # force component pointing along X axis - towards positive X's
                cell.lambdaVecY = -force*vector[1]  # force component pointing along Y axis - towards negative Y's

        #helping to fill the domain faster
        if not self.domain_filled:
        #if mcs > woundMakerTime: 
            for cell in self.cell_list_by_type(self.CELL):
                if cell is None:
                    print("cell_list_by_type returned None!")
                vector = self.get_local_polarity_vector(cell)
                # Make sure ExternalPotential plugin is loaded
                cell.lambdaVecX = -Parameters.force*vector[0]  # force component pointing along X axis - towards positive X's
                cell.lambdaVecY = -Parameters.force*vector[1]  # force component pointing along Y axis - towards negative Y's

    def is_domain_filled(self, tolerance=0):
        medium_pixels = 0
        for x in range(self.dim.x):
            for y in range(self.dim.y):
                if self.cellField[x, y, 0] is None:
                    medium_pixels += 1
                    if medium_pixels > tolerance:
                        return False
        return True
            
    def make_wound(self, mcs):
        cx = self.dim.x // 2
        cy = self.dim.y // 2

        candidates = {}
        # Collect candidate cells and store min distance to center
        counter = 0
        for x in range(self.dim.x):
            for y in range(self.dim.y):
                if (x - cx)**2 + (y - cy)**2 <= wR_pix**2:
                    
                    cell = self.cellField[x, y, 0]
                    if cell and cell.type == self.CELL:  #and counter < Parameters.wN:
                        d2 = (cell.xCOM - cx)**2 + (cell.yCOM - cy)**2

                        if cell.id not in candidates:
                            candidates[cell.id] = (cell, d2)
                        else:
                            # keep smallest distance found
                            if d2 < candidates[cell.id][1]:
                                candidates[cell.id] = (cell, d2)
                            
                        #self.delete_cell(cell)
                        #counter += 1
        # Convert to list and sort by distance
        cells_sorted = sorted(candidates.values(), key=lambda c: c[1])

        # Select exactly wN closest cells
        cells_to_delete = [c[0] for c in cells_sorted[:Parameters.wN]]

        for cell in cells_to_delete:
            self.delete_cell(cell)
        self.wound_made = True
        self.wound_mcs = mcs

        Parameters.wound_mcs = mcs
        print("Circular wound created at MCS =", mcs)
        print("Wound size in cells =", counter)

    def get_local_polarity_vector(self, cell):
        boundary_pixels = self.get_cell_boundary_pixel_list(cell)
        #fixing circular domain issue with this function
        if not boundary_pixels:
            return np.array([0.0, 0.0])

        pixels = np.array([[p.pixel.x,p.pixel.y] for p in boundary_pixels])
        #another safeguard
        if pixels.size == 0:
            return np.array([0.0, 0.0])
        vec = pixels - np.array([cell.xCOM,cell.yCOM])
        norm = np.linalg.norm(vec,axis=1,keepdims=True)
        vec_norm = np.divide(vec,norm,where=norm>1e-6)
        pixels_proj = np.round(pixels + vec_norm).astype(int)
        mask_inside = (
            (pixels_proj[:,0] >= 0) &
            (pixels_proj[:,0] < self.dim.x) &
            (pixels_proj[:,1] >= 0) &
            (pixels_proj[:,1] < self.dim.y)
        )
        pixels_proj = pixels_proj[mask_inside]

        medium_check = [False if self.cellField[int(p[0]), int(p[1]), 0] else True for p in pixels_proj]

        if np.any(medium_check): #any entry is 1 (true) 
            vec_norm=vec_norm[mask_inside][medium_check]
            vector = np.average(vec_norm, axis=0)
            return vector
            
        else:
            vector = np.array([0.0, 0.0])
            return vector
            
def specs_gen():

    specs = [PottsCore(dim_x=grid_x, dim_y=grid_y, neighbor_order=1)]

    cell_types = CellTypePlugin("Cell","Wall","Fluid")
    cell_types.frozen_set("Wall", True)
    specs.append(cell_types)

    volume_specs = VolumePlugin()

    specs.append(volume_specs)

    contact_specs = ContactPlugin(neighbor_order=4)
    contact_specs.param_new(type_1="Medium", type_2="Cell", energy=10)
    contact_specs.param_new(type_1="Cell", type_2="Cell", energy=10)
    contact_specs.param_new(type_1="Medium", type_2="Wall", energy=10)
    contact_specs.param_new(type_1="Wall", type_2="Wall", energy=10)
    contact_specs.param_new(type_1="Medium", type_2="Fluid", energy=10)
    contact_specs.param_new(type_1="Fluid", type_2="Fluid", energy=10)

    contact_specs.param_new(type_1="Cell", type_2="Wall", energy=100)
    contact_specs.param_new(type_1="Cell", type_2="Fluid", energy=10)
    #contact_specs.param_new(type_1="Wall", type_2="Fluid", energy=10)
    contact_specs.param_new(type_1="Wall", type_2="Fluid", energy=-10)

    specs.append(contact_specs)

    specs.append(PixelTrackerPlugin())
    specs.append(BoundaryPixelTrackerPlugin())

    specs.append(ExternalPotentialPlugin(com_based=False))

    specs.append(CenterOfMassPlugin())
    specs.append(NeighborTrackerPlugin())

    return specs 
    
if __name__ == '__main__':

    specs=specs_gen()
    sim = CC3DSimService()
    sim.register_specs(specs)
    sim.register_steppable(steppable=CircularDomainInitialiser(frequency=1))
    #sim.register_steppable(CellGrowthRampSteppable(frequency=1))
    #sim.register_steppable(GapFillerSteppable(frequency=1, run_at_mcs=50))
    sim.register_steppable(steppable=WoundMakerSteppable(frequency=1))
    measurements_steppable = Measurements(frequency=1)
    sim.register_steppable(steppable=measurements_steppable)
    #sim.register_steppable(steppable=CellVolumeMeasurement(frequency=1, run_id=run_id))
    sim.run()
    sim.init()
    sim.start()

    #frame_object=sim.visualize(plot_freq=1)
    
    #input('Press any key to continue...')

    while sim.current_step < Parameters.t and not measurements_steppable.wound_closed_flag:
        sim.step()