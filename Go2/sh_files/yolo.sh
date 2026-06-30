cd /root/EAI/codes/Go2

source devel/setup.sh

rosparam set /use_sim_time true

source /opt/conda/etc/profile.d/conda.sh
conda activate inference

rosrun go_arm go2_yolov8.py