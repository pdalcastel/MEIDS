# Run a pure Python CompuCell3D simulation

These steps use the [CompuCell3D Conda installation instructions](https://compucell3d.org/SrcBin#Conda). Open a terminal (or Anaconda Prompt on Windows). If Conda is not installed, [install Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Miniforge first.

## 1. Create and activate the environment

```bash
conda create -n cc3d_470_312 -c conda-forge python=3.12
conda activate cc3d_470_312
```

## 2. Install CompuCell3D

The linked instructions use Mamba to install CompuCell3D 4.7.0. With the environment active, run:

```bash
conda install -c conda-forge mamba=2.1.1
```

On **Windows (Anaconda Prompt)**, run:

```bat
set PYTHONIOENCODING=utf-8
mamba install -c conda-forge -c compucell3d compucell3d=4.7.0
```

On **macOS or Linux**, run:

```bash
mamba install -c conda-forge -c compucell3d compucell3d=4.7.0
```

## 3. Run the Python simulation

In the terminal, navigate to the directory containing your simulation's `.py` file. Activate the environment again if you opened a new terminal:

```bash
conda activate cc3d_470_312
```

Then type the following command, replacing `<simulation_name>` with your file's name, and press **Enter**:

```bash
python <simulation_name>.py
```

For example, if your file is `my_simulation.py`, run `python my_simulation.py`.
