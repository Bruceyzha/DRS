#!/bin/bash

# Define MPS directories
MPS_PIPE_DIR="/tmp/nvidia-mps"
MPS_LOG_DIR="/tmp/nvidia-mps-log"

# Create the directories if they don't exist
mkdir -p $MPS_PIPE_DIR
mkdir -p $MPS_LOG_DIR

# Set environment variables
export CUDA_MPS_PIPE_DIRECTORY=$MPS_PIPE_DIR
export CUDA_MPS_LOG_DIRECTORY=$MPS_LOG_DIR

# Check if MPS control daemon is already running
if pgrep -x "nvidia-cuda-mps-control" > /dev/null
then
    echo "MPS control daemon is already running."
else
    # Start the MPS server
    nvidia-cuda-mps-control -d
    if [ $? -eq 0 ]; then
        echo "MPS enabled. You can now run CUDA applications."
    else
        echo "Failed to start MPS control daemon. Check permissions and ensure CUDA is installed correctly."
    fi
fi
