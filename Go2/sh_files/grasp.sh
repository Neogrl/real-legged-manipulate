# rostopic pub /line_follow_control std_msgs/String "data:'start'"
# rostopic pub /model_output std_msgs/String "data: ' {"x":5.25,"y":3.72,"yaw":1.57}'"

#                                                   426,264             手电
# 正常状态加y是朝腿，加x是朝里

# rostopic pub /model_output std_msgs/String "data: '(464,265,0.35m,0.00)'" 

# 旋转90度的时候加y是向头方向前进，加x是朝里
#                                                   (387,286,0.33m,90.00) 手雷
rostopic pub /model_output std_msgs/String "data: '(421,284,0.34m,90.00)'"

