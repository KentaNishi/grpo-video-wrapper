#!/bin/bash

set -euo pipefail

DIR="/workspace"

if [ -d "$DIR" ]; then
    echo "Directory exists: $DIR"
else
    mkdir -p $DIR
fi
cd $DIR
GIT_DIR = "${DIR}/grpo-video-wrapper"
git clone https://github.com/KentaNishi/grpo-video-wrapper.git
cd $GIT_DIR 
docker run -it --gpus all --ipc host -v ./:/workspace -v /workspace/.venv hbengineer/trl-dev:latest