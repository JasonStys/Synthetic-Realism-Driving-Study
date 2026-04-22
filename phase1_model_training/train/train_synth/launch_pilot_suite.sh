#!/bin/bash

# launch_pilot_suite.sh
# Submits all 6 variants (L1-L3 for Faster R-CNN and DINO) for 20-epoch Pilot runs.

EPOCHS=20

echo "Submitting Pilot Suite (6 models)..."

# Faster R-CNN Suite
sbatch submit_pilot.sh faster_rcnn L1 $EPOCHS
sbatch submit_pilot.sh faster_rcnn L2 $EPOCHS
sbatch submit_pilot.sh faster_rcnn L3 $EPOCHS

# DINO Suite
sbatch submit_pilot.sh dino L1 $EPOCHS
sbatch submit_pilot.sh dino L2 $EPOCHS
sbatch submit_pilot.sh dino L3 $EPOCHS

echo "All jobs submitted. Check status with 'squeue -u $USER'"
