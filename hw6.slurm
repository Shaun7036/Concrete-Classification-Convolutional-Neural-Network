#!/bin/bash
#SBATCH --account=tma26892_1425
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=6:00:0
echo ""

# Purge and unload python to ensure conda loads with Python 3.10
module purge
module unload python 2>/dev/null
source ~/.bashrc
source ~/miniconda3/etc/profile.d/conda.sh

echo "Starting at $(date)"
echo "Running on hosts: $SLURM_NODELIST"
echo "Running on $SLURM_NNODES nodes."
echo "Running on $SLURM_NPROCS processors."

# Move to the correct directory and activate the conda environment
echo "Activating Conda"
conda activate hw6
echo "Activated env hw6"
cd /home1/shaunlal/hw6/
echo "Current working directory is `pwd`"

# Run the CNN script
python3.10 concrete_cnn.py
# end of the program
echo "Program finished with exit code $? at: `date`"
echo ""
