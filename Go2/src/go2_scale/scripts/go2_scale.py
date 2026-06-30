#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy, sys, threading, json, traceback, numpy as np, cv2, tf, copy
from sensor_msgs.msg import Image as ROSImage
from std_msgs.msg import String, Float64MultiArray, Float32
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge, CvBridgeError
from nav_msgs.msg import OccupancyGrid
from PIL import Image
from time import sleep as sleep
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu



import torch
from transformers import AutoModel, AutoTokenizer


def ensure_model_loaded(func):
    def wrapper(self, *args, **kw):
        if self.model is None or self.tokenizer is None:
            rospy.logwarn("模型未加载，跳过调用。")
            return
        return func(self, *args, **kw)
    return wrapper


class ImageProcessorNode:
    def __init__(self, default_bbox_prompt="请处理图像并返回结果"):
        rospy.loginfo("Python exec: %s", sys.executable)

        self.model, self.tokenizer = None, None
        self._load_model("/root/gpufree-data/model/FM9G4B-V")

        self.bridge            = CvBridge()
        self.latest_cv_image   = None           
        self.current_map_image = None           
        self.frame_lock        = threading.Lock()
        self.map_lock          = threading.Lock()

        # 发发布器
        self.model_output_pub = rospy.Publisher("/model_output", String, queue_size=10)
        self.nav_goal_pub     = rospy.Publisher("/llm_nav_goal", String, queue_size=10)
        self.line_ctrl_pub    = rospy.Publisher("/line_follow_control", String, queue_size=10)
        # 新增
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.cmd_vel_x_pub = rospy.Publisher('/cmd_vel_x', Float32, queue_size=10)
        self.cmd_vel_y_pub = rospy.Publisher('/cmd_vel_y', Float32, queue_size=10)
        self.cmd_vel_yaw_pub = rospy.Publisher('/cmd_vel_yaw', Float32, queue_size=10)
        # self.target_pose_pub  = rospy.Publisher('/end_effector/target_pose', PoseStamped, queue_size=10)
        self.gripper_pub      = rospy.Publisher('/gripper/target', Float32, queue_size=10)

        # 订阅器
        rospy.Subscriber("/camera/front",        ROSImage,       self._camera_front_cb, queue_size=1)
        rospy.Subscriber("/yolo_annotated_image", ROSImage,       self._yolo_image_cb,   queue_size=1)
        rospy.Subscriber("/map",                 OccupancyGrid,  self._map_cb)
        # 新增
        self.current_odom = None
        self.current_imu = None
        rospy.Subscriber("/odom", Odometry, self._odom_cb)
        rospy.Subscriber("/imu/data", Imu, self._imu_cb)
        rospy.Subscriber("end_effector/pose",    PoseStamped,    self._end_effector_pose_cb, queue_size=1)

        threading.Thread(target=self._command_thread, daemon=True).start()
        rospy.on_shutdown(lambda: rospy.loginfo("Shutting down node ..."))

    def _load_model(self, model_dir):
        try:
            rospy.loginfo("加载模型 %s ...", model_dir)
            self.model = (AutoModel.from_pretrained(
                model_dir, trust_remote_code=True,
                attn_implementation="sdpa",
                torch_dtype=torch.bfloat16
            ).eval().to("cuda", dtype=torch.bfloat16))
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
            rospy.loginfo("模型 & tokenizer 就绪。")
        except Exception as e:
            rospy.logerr("模型加载失败: %s\n%s", e, traceback.format_exc())

    def _camera_front_cb(self, msg):
        self._update_latest_frame(msg)

    def _yolo_image_cb(self, msg):
        self._update_latest_frame(msg)

    def _end_effector_pose_cb(self, msg):
        """接收末端执行器当前位姿"""
        self.current_end_effector_pose = msg

    def _update_latest_frame(self, ros_img):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(ros_img, "bgr8")
            with self.frame_lock:
                self.latest_cv_image = cv_img
        except CvBridgeError as e:
            rospy.logerr("CvBridge 转换错误: %s", e)

    def _map_cb(self, data):
        try:
            w, h = data.info.width, data.info.height
            arr  = np.array(data.data, dtype=np.int8).reshape((h, w))       # data数组
            gray = np.zeros((h, w), dtype=np.uint8)                         # gray数组
            gray[arr == 100] = 255                                          # data中有的部分在gray里面设为最高
            with self.map_lock:
                self.current_map_image = Image.fromarray(gray)              # gray转为图像, 叫做current map image
        except Exception as e:
            rospy.logerr("地图处理错误: %s\n%s", e, traceback.format_exc())

    @ensure_model_loaded
    def _process_line_command(self, user_cmd: str):                         # 只要出现巡线关键字就开始巡线，除非出现停止巡线
        if "停止" in user_cmd:
            act = "stop"
        else:
            act = "start"
        self.line_ctrl_pub.publish(String(data=act))
        rospy.loginfo("巡线控制发布: %s", act)

        
        # rospy.Timer(rospy.Duration(20), self._publish_nav_goal_after_line, oneshot=True)

    def _publish_nav_goal_after_line(self,event):
        """巡线结束后发布导航目标"""
        txt = '{"x":4.01,"y":0.11,"yaw":0}'
        rospy.loginfo("巡线结束，前往通道入口: %s", txt)
        goal = json.loads(txt)
        self.nav_goal_pub.publish(String(data=json.dumps(goal)))
        self.model_output_pub.publish(String(data=f"导航结果: {txt}"))


    @ensure_model_loaded
    def _process_nav_command(self, user_cmd: str):                          # 导航指令，没有那个gray image就会报错
        with self.map_lock:
            if self.current_map_image is None:
                rospy.logwarn("暂无地图，无法导航。")
                return
            map_img = self.current_map_image

        # granade (0.05, 1.70)
        # corner (5.90, 2.12)
        kb = """
            已知导航点:
            - "通道/障碍/拐角区/拐角": (5.60, 1.01), yaw=1.57
            - "手榴弹/手榴弹桌子/手榴弹物资点": (-0.40, 1.90), yaw=3.14                                                
            - "手电筒/手电筒桌子/手榴弹物资点": (5.30, 3.90), yaw=1.57
            - "烟雾弹/烟雾弹桌子/烟雾弹物资点": (0.00,6.90), yaw=1.57
            - "终点/战术终点": (2.23, 8.13), yaw=0
            """
        prompt = (f"你是机器人导航助手。\n{kb}\n"
                  f"指令:我希望前往{user_cmd}这个地点,请帮我生成对应目标点坐标(yaw=1.57,除非指定其他数值)\n"
                  "务必不返回任何思考过程,只返回JSON,结果格式为(\"x\":1.0,\"y\":2.0,\"yaw\":1.57)")
        

        try:
            res = self.model.chat(                                                # 返回的导航结果，json结果
                image=map_img,
                msgs=[{"role":"user", "content": prompt}],
                tokenizer=self.tokenizer
            )
            txt = str(res).strip()                                                  # 选一行出来
            if "```json" in txt:
                txt = txt.split("```json")[1].split("```")[0].strip()               # 作分离

            rospy.loginfo("导航决策: %s", txt)                                      # 把导航决策输出给rospy
            goal = json.loads(txt)                                                  # 设定导航点目标
            
            self.nav_goal_pub.publish(String(data=json.dumps(goal)))                # 实际导航操作开始
            self.model_output_pub.publish(String(data=f"导航结果: {txt}"))

        except Exception as e:
            rospy.logerr("导航解析失败: %s\n%s", e, traceback.format_exc())


    @ensure_model_loaded
    def _custom(self, prompt: str):
        with self.frame_lock:
            cv_img = None if self.latest_cv_image is None else self.latest_cv_image.copy()      # 锁定最后一帧的图像

        pil_img = None
        if cv_img is not None:
            pil_img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))                  # BGR2RGB转为正常图像
        else:
            rospy.logwarn("当前无相机帧，改用纯文本模式。")

        try:
            res = self.model.chat(
                image=pil_img,
                msgs=[{"role": "user", 
                       "content": prompt+"返回四元组供抓取(格式如(250, 180, 0.8m, -30.5))"}],
                tokenizer=self.tokenizer
            )
            out = str(res).strip()
            print(out)
            # self.model_output_pub.publish(String(data=out))
            # rospy.loginfo("模型输出发布。")
            print("模型输出发布。")                                                                                 # 取消了尝试抓取
            
        except Exception as e:
            rospy.logerr("视觉/抓取处理失败: %s\n%s", e, traceback.format_exc())

        # 试图恢复移动力
        # self._recover_mobility()


    # 新增微调功能支撑函数
    def _odom_cb(self, msg):
        """里程计回调，获取当前位置"""
        self.current_odom = msg

    def _imu_cb(self, msg):
        """IMU回调，获取姿态信息"""
        self.current_imu = msg

    def fine_adjustment(self, direction, distance=0.1, timeout=10.0):
        """
        精细调整位置 - 修复左右方向
        """
        try:
            # 修复左右方向映射
            direction_fixed = direction
            if direction == "left":
                direction_fixed = "right"
            elif direction == "right": 
                direction_fixed = "left"
            elif direction == "rotate_left":
                direction_fixed = "rotate_right"
            elif direction == "rotate_right":
                direction_fixed = "rotate_left"
                
            if direction_fixed in ['forward', 'backward']:
                return self._move_linear(direction_fixed, distance, timeout)
            elif direction_fixed in ['left', 'right']:
                return self._move_lateral(direction_fixed, distance, timeout)
            elif direction_fixed in ['rotate_left', 'rotate_right']:
                return self._rotate(direction_fixed, distance, timeout)
            else:
                rospy.logerr(f"未知的移动方向: {direction}")
                return False
                
        except Exception as e:
            rospy.logerr(f"精细调整失败: {e}")
            return False

    def _move_linear(self, direction, distance, timeout):
        """前后移动 - 支持任意距离"""
        speed = 0.3  

        if direction == 'backward':
            speed = -speed
        
        twist = Twist()
        twist.linear.x = speed
        twist.linear.y = 0.0
        twist.angular.z = 0.0
        
        start_time = rospy.Time.now()
        move_time = abs(distance / speed)
        
        rospy.loginfo(f"开始{direction}移动 {distance}米，预计时间: {move_time:.1f}秒")
        
        while (rospy.Time.now() - start_time).to_sec() < move_time and (rospy.Time.now() - start_time).to_sec() < timeout:
            self.cmd_vel_pub.publish(twist)
            rospy.sleep(0.1)
        
        # 停止
        twist.linear.x = 0.0
        self.cmd_vel_pub.publish(twist)
        rospy.loginfo(f"{direction}移动 {distance}米 完成")
        return True

    def _move_lateral(self, direction, distance, timeout):
        """横向移动 - 支持任意距离"""
        speed = 0.2  # 横向移动稍慢一些
        
        if direction == 'left':
            speed = -speed
        
        vel_msg = Float32()
        vel_msg.data = speed
        
        start_time = rospy.Time.now()
        move_time = abs(distance / speed)
        
        rospy.loginfo(f"开始{direction}横向移动 {distance}米，预计时间: {move_time:.1f}秒")
        
        while (rospy.Time.now() - start_time).to_sec() < move_time and (rospy.Time.now() - start_time).to_sec() < timeout:
            self.cmd_vel_y_pub.publish(vel_msg)
            rospy.sleep(0.1)
        
        # 停止
        vel_msg.data = 0.0
        self.cmd_vel_y_pub.publish(vel_msg)
        rospy.loginfo(f"{direction}横向移动 {distance}米 完成")
        return True

    def _rotate(self, direction, angle, timeout):
        """旋转 - 修复版本"""
        # 1. 先确保机器狗处于移动模式
        if not self._ensure_mobile_mode():
            rospy.logwarn("机器狗可能处于站立模式，无法旋转")
            return False
        
        # 2. 增加角速度
        speed = 0.8  # 增加到0.8弧度/秒（约45度/秒）
        
        # 修复左右方向
        if direction == 'rotate_left':
            speed = -speed
        
        twist = Twist()
        twist.angular.z = speed
        
        start_time = rospy.Time.now()
        rotate_time = abs(angle / speed)
        
        rospy.loginfo(f"开始{direction}旋转 {angle:.2f}弧度，速度: {speed:.1f} rad/s")
        
        # 3. 持续发布速度指令
        rate = rospy.Rate(10)  # 10Hz
        elapsed = 0.0
        
        while elapsed < rotate_time and elapsed < timeout:
            self.cmd_vel_pub.publish(twist)
            rate.sleep()
            elapsed = (rospy.Time.now() - start_time).to_sec()
            
            # 实时反馈
            if self.current_odom:
                actual_angular = self.current_odom.twist.twist.angular.z
                if abs(actual_angular) > 0.01:  # 如果有实际角速度
                    rospy.loginfo(f"实际角速度: {actual_angular:.3f} rad/s")
        
        # 4. 平滑停止
        for i in range(3):
            twist.angular.z = speed * (1.0 - (i+1)/3.0)
            self.cmd_vel_pub.publish(twist)
            rospy.sleep(0.1)
        
        # 完全停止
        twist.angular.z = 0.0
        self.cmd_vel_pub.publish(twist)
        rospy.loginfo(f"{direction}旋转完成")
        return True


    def _ensure_mobile_mode(self):
        """确保机器狗处于移动模式"""
        try:
            # 方法1: 发送一个小的初始脉冲
            twist = Twist()
            twist.linear.x = 0.05
            self.cmd_vel_pub.publish(twist)
            rospy.sleep(0.2)
            
            # 停止
            twist.linear.x = 0.0
            self.cmd_vel_pub.publish(twist)
            rospy.sleep(0.1)
            
            rospy.loginfo("✅ 移动模式检查完成")
            return True
            
        except Exception as e:
            rospy.logwarn(f"移动模式检查失败: {e}")
            return False

    def _stop_all_movement(self):
        """停止所有运动"""
        try:
            # 停止基础运动
            twist = Twist()
            twist.linear.x = 0.0
            twist.linear.y = 0.0
            twist.angular.z = 0.0
            self.cmd_vel_pub.publish(twist)
            
            # 停止分量运动
            zero_msg = Float32()
            zero_msg.data = 0.0
            self.cmd_vel_x_pub.publish(zero_msg)
            self.cmd_vel_y_pub.publish(zero_msg)
            self.cmd_vel_yaw_pub.publish(zero_msg)
            
            rospy.loginfo("所有运动已停止")
            
        except Exception as e:
            rospy.logerr(f"停止运动失败: {e}")

    def _recover_mobility(self):
        """恢复机器狗移动能力"""
        try:
            rospy.loginfo("恢复机器狗移动状态...")
            
            # 1. 先停止所有运动
            self._stop_all_movement()
            rospy.sleep(0.5)
            
            # 2. 发送小的移动指令"唤醒"运动系统
            twist = Twist()
            twist.linear.x = 0.05  # 很小的前向速度
            self.cmd_vel_pub.publish(twist)
            rospy.sleep(0.3)
            
            # 3. 发送小的旋转指令
            twist.linear.x = 0.0
            twist.angular.z = 0.1
            self.cmd_vel_pub.publish(twist)
            rospy.sleep(0.3)
            
            # 4. 完全停止
            self._stop_all_movement()
            rospy.sleep(0.2)
            
            rospy.loginfo("✅ 移动状态恢复完成")
            
        except Exception as e:
            rospy.logerr(f"恢复移动状态失败: {e}")


    def _normalize_quat(self, q):
        """Normalize quaternion-like array [x,y,z,w]"""
        import math
        q = np.array(q, dtype=np.float64)
        norm = np.linalg.norm(q)
        if norm < 1e-8:
            return q
        return (q / norm).tolist()


    def _command_thread(self):
        grab_kw = ["抓取", "拿取", "拾取", "位置", "识别"]
        line_kw = ["巡线", "沿线", "停止巡线", "四足机器狗"]
        nav_kw  = ["导航", "到达", "穿越", "穿过", "终点", "桌子", "手榴弹", "烟雾弹", "手电", "通道", "障碍"]
        adjust_kw = ["前进", "后退", "向左", "向右", "左转", "右转", "微调"]  # 新增微调关键词
        corner_kw = ["入口"]


        while not rospy.is_shutdown():
            try:
                cmd = input("\n请输入指令: ").strip()
                if not cmd:
                    continue

                if any(k in cmd for k in grab_kw):
                    rospy.loginfo("→ 抓取/视觉")
                    self._custom(cmd)
                elif any(k in cmd for k in line_kw):
                    rospy.loginfo("→ 巡线")
                    self._process_line_command(cmd)
                elif any(k in cmd for k in nav_kw):
                    rospy.loginfo("→ 导航")
                    self._process_nav_command(cmd)
                elif any(k in cmd for k in adjust_kw):
                    rospy.loginfo("→ 位置微调")
                    self._process_adjust_command(cmd)
                else:
                    # rospy.loginfo("→ 默认（视觉）")
                    # self._custom(cmd)
                    print("不认识,重新输入prompt吧.")

                rospy.sleep(0.05)
            except Exception as e:
                rospy.logerr("输入线程错误: %s\n%s", e, traceback.format_exc())


    # 微调指令
    def _process_adjust_command(self, cmd):
        """处理微调指令 - 支持距离参数"""
        import re
        
        # 解析指令中的数字和单位
        distance_match = re.search(r'([\d.]+)(米|m|厘米|cm|度|°|弧度|rad)?', cmd)
        distance = 0.1  # 默认距离
        unit = "米"
        
        if distance_match:
            distance = float(distance_match.group(1))
            if distance_match.group(2):
                unit = distance_match.group(2)
            
            # 单位转换
            if unit in ["厘米", "cm"]:
                distance = distance / 100.0  # 厘米转米
            elif unit in ["度", "°"]:
                distance = distance * 3.14159 / 180.0  # 度转弧度
        
        adjustments = {
            "前进": "forward",
            "后退": "backward", 
            "向前": "forward",
            "向后": "backward",
            "向左": "left",
            "向右": "right",
            "左转": "rotate_left",
            "右转": "rotate_right",
        }
        
        for keyword, direction in adjustments.items():
            if keyword in cmd:
                self.fine_adjustment(direction, distance)
                return
        
        rospy.logwarn(f"未知的微调指令: {cmd}")

    # def simple_grasp_test(self):
    #     """简单的抓娃娃测试 - 直接在当前位置垂直下落"""
    #     rospy.loginfo("🎮 开始抓娃娃测试（垂直下落）...")
        
    #     try:
    #         # 1. 张开夹爪 (20cm = 0.2米)
    #         rospy.loginfo("1. 张开夹爪20cm")
    #         gripper_msg = Float32()
    #         gripper_msg.data = 0.20
    #         self.gripper_pub.publish(gripper_msg)
    #         rospy.sleep(2.0)
            
    #         # 2. 获取当前机械臂位置（如果可用）
    #         current_pose = None
    #         if self.current_end_effector_pose:
    #             current_pose = self.current_end_effector_pose
    #             rospy.loginfo(f"当前机械臂位置: x={current_pose.pose.position.x:.3f}, y={current_pose.pose.position.y:.3f}, z={current_pose.pose.position.z:.3f}")
    #         else:
    #             rospy.logwarn("无法获取当前机械臂位置，使用默认位置")
            
    #         # 3. 垂直向下移动到抓取高度
    #         rospy.loginfo("3. 垂直向下移动到抓取高度")
    #         grasp_pose = PoseStamped()
    #         grasp_pose.header.frame_id = "base_link"
    #         grasp_pose.header.stamp = rospy.Time.now()
            
    #         if current_pose:
    #             # 使用当前位置，只降低高度
    #             grasp_pose.pose.position.x = current_pose.pose.position.x
    #             grasp_pose.pose.position.y = current_pose.pose.position.y
    #             grasp_pose.pose.position.z = 0.05  # 抓取高度5cm
    #         else:
    #             # 使用默认位置（机械臂初始位置附近）
    #             grasp_pose.pose.position.x = -0.03   # 初始x位置
    #             grasp_pose.pose.position.y = 0.25    # 初始y位置（左侧）
    #             grasp_pose.pose.position.z = 0.05    # 抓取高度5cm
            
    #         # 设置垂直向下的姿态
    #         q = tf.transformations.quaternion_from_euler(0, 1.57, 0)  # 向下倾斜
    #         grasp_pose.pose.orientation.x = q[0]
    #         grasp_pose.pose.orientation.y = q[1]
    #         grasp_pose.pose.orientation.z = q[2]
    #         grasp_pose.pose.orientation.w = q[3]
            
    #         rospy.loginfo(f"抓取位置: x={grasp_pose.pose.position.x:.3f}, y={grasp_pose.pose.position.y:.3f}, z={grasp_pose.pose.position.z:.3f}")
            
    #         self.target_pose_pub.publish(grasp_pose)
    #         rospy.sleep(2.0)
            
    #         # 4. 闭合夹爪
    #         rospy.loginfo("4. 闭合夹爪")
    #         gripper_msg.data = 0.02  # 闭合到2cm
    #         self.gripper_pub.publish(gripper_msg)
    #         rospy.sleep(1.0)
            
    #         # 5. 垂直抬起物体
    #         rospy.loginfo("5. 垂直抬起物体")
    #         lift_pose = copy.deepcopy(grasp_pose)
    #         lift_pose.pose.position.z = 0.25  # 抬起到25cm高度
    #         lift_pose.header.stamp = rospy.Time.now()
            
    #         self.target_pose_pub.publish(lift_pose)
    #         rospy.sleep(2.0)
            
    #         # 6. 回到初始安全位置（可选）
    #         rospy.loginfo("6. 回到初始安全位置")
    #         if current_pose:
    #             # 回到原来的高度
    #             home_pose = copy.deepcopy(current_pose)
    #             home_pose.header.stamp = rospy.Time.now()
    #             self.target_pose_pub.publish(home_pose)
    #         else:
    #             # 使用默认home位置
    #             home_pose = PoseStamped()
    #             home_pose.header.frame_id = "base_link"
    #             home_pose.header.stamp = rospy.Time.now()
    #             home_pose.pose.position.x = -0.03
    #             home_pose.pose.position.y = 0.25
    #             home_pose.pose.position.z = 0.27
    #             q_home = tf.transformations.quaternion_from_euler(0, 0, 0)
    #             home_pose.pose.orientation.x = q_home[0]
    #             home_pose.pose.orientation.y = q_home[1]
    #             home_pose.pose.orientation.z = q_home[2]
    #             home_pose.pose.orientation.w = q_home[3]
    #             self.target_pose_pub.publish(home_pose)
            
    #         rospy.sleep(2.0)
            
    #         rospy.loginfo("🎉 垂直抓取测试完成！")

    #         # 7. 恢复移动状态
    #         rospy.loginfo("7. 恢复移动状态")
    #         self._recover_mobility()
            
    #     except Exception as e:
    #         rospy.logerr(f"垂直抓取测试失败: {e}\n{traceback.format_exc()}")
    #         # 失败时也要尝试恢复
    #         self._recover_mobility()


if __name__ == '__main__':
    rospy.init_node("ros_image_processor", anonymous=True)
    ImageProcessorNode()
    rospy.spin()
