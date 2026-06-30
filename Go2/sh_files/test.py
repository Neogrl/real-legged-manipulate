import sys
import os

# 在代码开头添加系统Python路径
system_paths = [
    '/opt/ros/noetic/lib/python3/dist-packages',  # ROS Noetic的路径
    '/usr/lib/python3/dist-packages'
]

for path in system_paths:
    if os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)
        print(f"✅ 添加系统路径: {path}")

try:
    import PyKDL
    import tf2_geometry_msgs
    print("✅ PyKDL和tf2_geometry_msgs导入成功！")
except ImportError as e:
    print(f"❌ 导入失败: {e}")