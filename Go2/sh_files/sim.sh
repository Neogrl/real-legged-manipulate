cd /root/EAI/codes/EAICON
source ../Go2/devel/setup.sh

rosparam set /use_sim_time true

# bash ../EAICON/run_go2_sim.sh
# $ISAACSIM_PYTHON_EXE Source/Go2/go2_sim.py
$ISAACSIM_PYTHON_EXE Source/Go2/go2_sim_1103_backup.py --robot-pos -2.65 0.13 0.3 --robot-quat -0.7071068 0 0 0.7071068

# $ISAACSIM_PYTHON_EXE Source/Go2/go2_sim.py --robot-pos 2.617 2.268 0.317 --robot-quat -0.7071068 0 0 0.7071068
# 2.925 -3.18 0.315  smoke_bomb
# -2.65 0.13 0.3 flashlight
# 2.617 2.268 0.317 grenade

# $ISAACSIM_PYTHON_EXE Source/Go2/go2_sim.py
# [3.61487, 4.2607, 0.3] 
# [-0.7071068 0 0 0.7071068] -90
# [0.7071068, 0, 0, 0.7071068] 90  

# origin: [-2.8365, -1.61689, 0.0] 
# [-2.65 0.13 0.3] -> []

# 0.1865 0.148689 0.3
# 5.23 3.76