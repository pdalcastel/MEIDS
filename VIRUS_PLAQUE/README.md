To run one simulation locally, run plaque_dynamics.py. The parameters.py file must exist and be in the same level as the simulation file.

To run it in a slurm cluster for various parameter values, use cluster_parameter_scan.py. You must adapt this script for your particular user and cluster 
specifications. The parameters file and the simulation file must be in the same level as the cluster script. This is how you would reproduce the data in 
the compressed plaque_dynamics_data.tgz.

To reproduce figure X of the supplemental materials, you must decompress the data folder and run arrest_analysis.py.

Running the simulation generates a snapshots folder with simulation snapshots inside it. To generate a gif, you have to run the gifmaker.py script on the
relevant folder.
