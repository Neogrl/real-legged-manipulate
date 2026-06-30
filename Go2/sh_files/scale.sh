#!/bin/bash

cd /root/EAI/codes/Go2

rostopic list | grep move_base

source devel/setup.sh

source /opt/conda/etc/profile.d/conda.sh
conda activate inference

rosrun go2_scale go2_scale.py