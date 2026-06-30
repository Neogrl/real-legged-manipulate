#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IBVS visual servoing refinment node.

Subscribes to:
  - /camera/wrist/info (sensor_msgs/CameraInfo)
  - /mycaryolo (go_arm/Mycaryolo) or custom detection topic
  - /tf (for wrist_camera -> base_link transform, implicit through TF buffer)

Publishes:
  - /ibvs/end_effector_twist (geometry_msgs/TwistStamped) in base frame

Usage:
  rosrun go_arm ibvs_refiner.py _detection_topic:=/mycaryolo _camera_frame:=wrist_camera
"""
import math
from typing import Optional

import numpy as np
import rospy
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import CameraInfo
from go_arm.msg import Mycaryolo
import tf2_ros
import tf2_geometry_msgs  # noqa: F401  (needed so tf2 can register conversions)
from geometry_msgs.msg import Vector3Stamped
from tf.transformations import quaternion_matrix


def _normalize_quat(quat):
    norm = math.sqrt(sum(q * q for q in quat))
    return [q / norm for q in quat] if norm > 0 else [0.0, 0.0, 0.0, 1.0]


class IBVSRefinerNode:
    """
    Visual servo controller which generates end-effector twist commands
    keeping the detected target at the image centre.
    """

    def __init__(self) -> None:
        rospy.init_node("ibvs_refiner", anonymous=True)

        # Parameters
        self.detection_topic = rospy.get_param("~detection_topic", "/mycaryolo")
        self.camera_info_topic = rospy.get_param("~camera_info", "/camera/wrist/info")
        self.output_topic = rospy.get_param("~output_twist_topic", "/ibvs/end_effector_twist")
        self.camera_frame = rospy.get_param("~camera_frame", "wrist_camera")
        self.base_frame = rospy.get_param("~base_frame", "base_link")
        self.lambda_gain = rospy.get_param("~lambda_gain", 0.6)
        self.depth_min = rospy.get_param("~depth_min", 0.12)
        self.depth_max = rospy.get_param("~depth_max", 1.2)
        self.linear_limit = rospy.get_param("~linear_limit", 0.15)  # m/s
        self.angular_limit = rospy.get_param("~angular_limit", 0.8)  # rad/s
        self.pixel_deadband = rospy.get_param("~pixel_deadband", 2.0)

        # Camera intrinsics populated from CameraInfo
        self.fx: Optional[float] = None
        self.fy: Optional[float] = None
        self.cx: Optional[float] = None
        self.cy: Optional[float] = None
        self.desired_u: Optional[float] = rospy.get_param("~desired_u", None)
        self.desired_v: Optional[float] = rospy.get_param("~desired_v", None)

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(2.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.twist_pub = rospy.Publisher(self.output_topic, TwistStamped, queue_size=1)
        rospy.Subscriber(self.camera_info_topic, CameraInfo, self._camera_info_cb, queue_size=1)
        rospy.Subscriber(self.detection_topic, Mycaryolo, self._detection_cb, queue_size=1)

        rospy.loginfo("IBVSRefiner node ready. Listening to %s", self.detection_topic)

    def _camera_info_cb(self, msg: CameraInfo) -> None:
        self.fx = msg.K[0]
        self.fy = msg.K[4]
        self.cx = msg.K[2]
        self.cy = msg.K[5]
        if self.desired_u is None or self.desired_v is None:
            self.desired_u = self.cx
            self.desired_v = self.cy

    def _detection_cb(self, msg: Mycaryolo) -> None:
        if None in (self.fx, self.fy, self.cx, self.cy, self.desired_u, self.desired_v):
            rospy.logwarn_throttle(5.0, "Camera intrinsics not ready; skipping IBVS step.")
            return

        # bounding box centre
        u = 0.5 * (msg.xmin + msg.xmax)
        v = 0.5 * (msg.ymin + msg.ymax)

        depth = msg.pose.position.z
        if math.isnan(depth) or depth <= 0.0:
            rospy.logwarn_throttle(2.0, "Invalid depth from detection; skipping IBVS step.")
            return
        depth = np.clip(depth, self.depth_min, self.depth_max)

        err = np.array([u - self.desired_u, v - self.desired_v], dtype=np.float64).reshape(2, 1)
        if np.linalg.norm(err) < self.pixel_deadband:
            # optional: publish zero twist to let upstream know IBVS is satisfied
            zero_twist = TwistStamped()
            zero_twist.header.stamp = rospy.Time.now()
            zero_twist.header.frame_id = self.base_frame
            self.twist_pub.publish(zero_twist)
            return

        # Convert pixel to camera coordinates (metres)
        x = (u - self.cx) * depth / self.fx
        y = (v - self.cy) * depth / self.fy

        # Interaction matrix (2x6)
        L = np.array([
            [-self.fx / depth, 0.0, x / depth,
             (x * y) / self.fx, -(self.fx**2 + x**2) / self.fx, y],
            [0.0, -self.fy / depth, y / depth,
             (self.fy**2 + y**2) / self.fy, -(x * y) / self.fy, -x]
        ], dtype=np.float64)

        try:
            L_pinv = np.linalg.pinv(L)
        except np.linalg.LinAlgError as exc:
            rospy.logwarn("Failed to invert interaction matrix: %s", exc)
            return

        v_cam = (-self.lambda_gain * (L_pinv @ err)).flatten()
        v_linear = np.array(v_cam[:3])
        v_angular = np.array(v_cam[3:])

        # Clamp velocities
        lin_norm = np.linalg.norm(v_linear)
        if lin_norm > self.linear_limit > 0:
            v_linear *= self.linear_limit / lin_norm
        ang_norm = np.linalg.norm(v_angular)
        if ang_norm > self.angular_limit > 0:
            v_angular *= self.angular_limit / ang_norm

        twist_cam = TwistStamped()
        twist_cam.header.stamp = rospy.Time.now()
        twist_cam.header.frame_id = self.camera_frame
        twist_cam.twist.linear.x = float(v_linear[0])
        twist_cam.twist.linear.y = float(v_linear[1])
        twist_cam.twist.linear.z = float(v_linear[2])
        twist_cam.twist.angular.x = float(v_angular[0])
        twist_cam.twist.angular.y = float(v_angular[1])
        twist_cam.twist.angular.z = float(v_angular[2])

        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.camera_frame,
                rospy.Time(0),
                rospy.Duration(0.05),
            )
        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(1.0, "TF lookup failed: %s", exc)
            return

        # Rotate twist into base frame (ignore translational coupling for velocities)
        rot = transform.transform.rotation
        rot_matrix = quaternion_matrix([rot.x, rot.y, rot.z, rot.w])[:3, :3]
        v_linear_base = rot_matrix @ v_linear
        v_angular_base = rot_matrix @ v_angular

        twist_base = TwistStamped()
        twist_base.header.stamp = twist_cam.header.stamp
        twist_base.header.frame_id = self.base_frame
        twist_base.twist.linear.x = float(v_linear_base[0])
        twist_base.twist.linear.y = float(v_linear_base[1])
        twist_base.twist.linear.z = float(v_linear_base[2])
        twist_base.twist.angular.x = float(v_angular_base[0])
        twist_base.twist.angular.y = float(v_angular_base[1])
        twist_base.twist.angular.z = float(v_angular_base[2])

        self.twist_pub.publish(twist_base)


if __name__ == "__main__":
    try:
        IBVSRefinerNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
