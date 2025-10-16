#!/bin/bash

# Define MPS directories
MPS_PIPE_DIR="/tmp/nvidia-mps"
MPS_LOG_DIR="/tmp/nvidia-mps-log"

# Check if MPS control daemon is running
if pgrep -x "nvidia-cuda-mps-control" > /dev/null
then
    # Stop the MPS server
    echo "quit" | nvidia-cuda-mps-control
    if [ $? -eq 0 ]; then
        echo "MPS server stopped successfully."

        # Optionally, remove the MPS directories
        rm -rf $MPS_PIPE_DIR
        rm -rf $MPS_LOG_DIR
        echo "MPS directories removed."
    else
        echo "Failed to stop MPS control daemon. It might be running with different permissions or already stopped."
    fi
else
    echo "MPS control daemon is not running."
fi