#!/usr/bin/env python3

import numpy as np
import os
import sys
import yaml

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node

from robot import Robot
from relaxed_ik_ros2.msg import EEPoseGoals, EEVelGoals
from relaxed_ik_ros2.srv import IKPose
from sensor_msgs.msg import JointState

PACKAGE_SHARE = get_package_share_directory("relaxed_ik_ros2")
CORE_PATH = os.path.join(PACKAGE_SHARE, "relaxed_ik_core")
sys.path.insert(0, os.path.join(CORE_PATH, "wrappers"))
from python_wrapper import RelaxedIKRust


def _resolve_setting_path(value):
    if value:
        value = os.path.expanduser(str(value))
        if os.path.isabs(value):
            return value
        return os.path.join(CORE_PATH, "configs", value)
    return os.path.join(CORE_PATH, "configs", "settings.yaml")


def _load_settings(setting_file_path):
    with open(setting_file_path, "r", encoding="utf-8") as setting_file:
        return yaml.safe_load(setting_file)


def _load_urdf(settings):
    urdf_path = os.path.join(CORE_PATH, "configs", "urdfs", settings["urdf"])
    with open(urdf_path, "r", encoding="utf-8") as urdf_file:
        return urdf_file.read()


def _pose_goal_arrays(ee_poses, tolerances):
    positions = []
    orientations = []
    tolerance_values = []

    for index, pose in enumerate(ee_poses):
        positions.extend([pose.position.x, pose.position.y, pose.position.z])
        orientations.extend(
            [
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ]
        )
        if index < len(tolerances):
            tolerance = tolerances[index]
            tolerance_values.extend(
                [
                    tolerance.linear.x,
                    tolerance.linear.y,
                    tolerance.linear.z,
                    tolerance.angular.x,
                    tolerance.angular.y,
                    tolerance.angular.z,
                ]
            )
        else:
            tolerance_values.extend([0.0] * 6)

    return positions, orientations, tolerance_values


def _velocity_goal_arrays(ee_vels, tolerances):
    linear_vels = []
    angular_vels = []
    tolerance_values = []

    for index, twist in enumerate(ee_vels):
        linear_vels.extend([twist.linear.x, twist.linear.y, twist.linear.z])
        angular_vels.extend([twist.angular.x, twist.angular.y, twist.angular.z])
        if index < len(tolerances):
            tolerance = tolerances[index]
            tolerance_values.extend(
                [
                    tolerance.linear.x,
                    tolerance.linear.y,
                    tolerance.linear.z,
                    tolerance.angular.x,
                    tolerance.angular.y,
                    tolerance.angular.z,
                ]
            )
        else:
            tolerance_values.extend([0.0] * 6)

    return linear_vels, angular_vels, tolerance_values


class RelaxedIK(Node):
    def __init__(self):
        super().__init__("relaxed_ik")
        self.declare_parameter("setting_file_path", "")
        self.declare_parameter("use_visualization", False)

        setting_file_path = _resolve_setting_path(self.get_parameter("setting_file_path").value)
        self.use_visualization = bool(self.get_parameter("use_visualization").value)

        os.chdir(CORE_PATH)

        self.get_logger().info(f"Using setting file {setting_file_path}")
        settings = _load_settings(setting_file_path)
        self.declare_parameter("robot_description", _load_urdf(settings))

        self.relaxed_ik = RelaxedIKRust(setting_file_path)

        self.ik_pose_service = self.create_service(
            IKPose,
            "relaxed_ik/solve_pose",
            self.handle_ik_pose,
        )
        self.angles_pub = self.create_publisher(
            JointState,
            "relaxed_ik/joint_angle_solutions",
            1,
        )
        if self.use_visualization:
            self.vis_ee_pub = self.create_publisher(EEPoseGoals, "relaxed_ik/vis_ee_poses", 1)

        self.robot = Robot(setting_file_path)

        self.js_msg = JointState()
        self.js_msg.name = self.robot.articulated_joint_names
        starting_config = settings.get("starting_config", [0.0] * len(self.js_msg.name))
        if len(starting_config) != len(self.js_msg.name):
            raise RuntimeError(
                "Starting config length does not match the number of articulated joints "
                f"({len(starting_config)} != {len(self.js_msg.name)})."
            )
        self.js_msg.position = list(starting_config)

        self.create_subscription(EEPoseGoals, "/relaxed_ik/ee_pose_goals", self.pose_goals_cb, 1)
        self.create_subscription(EEVelGoals, "/relaxed_ik/ee_vel_goals", self.pose_vels_cb, 1)
        self.create_subscription(JointState, "/relaxed_ik/reset", self.reset_cb, 1)

        self.get_logger().info("RelaxedIK solver initialized")

    def get_ee_pose(self):
        ee_poses = self.relaxed_ik.get_ee_positions()
        ee_poses = np.array(ee_poses)
        ee_poses = ee_poses.reshape((len(ee_poses) // 3, 3))
        ee_poses = ee_poses.tolist()
        return ee_poses

    def handle_ik_pose(self, req, res):
        positions, orientations, tolerances = _pose_goal_arrays(req.ee_poses, req.tolerances)

        if self.use_visualization:
            vis_msg = EEPoseGoals()
            vis_msg.ee_poses = req.ee_poses
            vis_msg.tolerances = req.tolerances
            self.vis_ee_pub.publish(vis_msg)

        ik_solution = self.relaxed_ik.solve_position(positions, orientations, tolerances)

        self.js_msg.header.stamp = self.get_clock().now().to_msg()
        self.js_msg.position = list(ik_solution)
        self.angles_pub.publish(self.js_msg)
        res.joint_state = list(ik_solution)

        return res

    def reset_cb(self, msg):
        self.relaxed_ik.reset(list(msg.position))

    def pose_goals_cb(self, msg):
        positions, orientations, tolerances = _pose_goal_arrays(msg.ee_poses, msg.tolerances)
        ik_solution = self.relaxed_ik.solve_position(positions, orientations, tolerances)

        self.js_msg.header.stamp = self.get_clock().now().to_msg()
        self.js_msg.position = list(ik_solution)
        self.angles_pub.publish(self.js_msg)

    def pose_vels_cb(self, msg):
        linear_vels, angular_vels, tolerances = _velocity_goal_arrays(
            msg.ee_vels,
            msg.tolerances,
        )
        ik_solution = self.relaxed_ik.solve_velocity(linear_vels, angular_vels, tolerances)

        if len(ik_solution) != len(self.robot.articulated_joint_names):
            raise RuntimeError(
                "RelaxedIK returned an unexpected number of joints "
                f"({len(ik_solution)} != {len(self.robot.articulated_joint_names)})."
            )

        self.js_msg.header.stamp = self.get_clock().now().to_msg()
        self.js_msg.position = list(ik_solution)
        self.angles_pub.publish(self.js_msg)


def main():
    rclpy.init()
    relaxed_ik = RelaxedIK()
    try:
        rclpy.spin(relaxed_ik)
    finally:
        relaxed_ik.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
