#!/usr/bin/env python3

import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from pynput import keyboard
from rclpy.node import Node
from relaxed_ik_ros2.msg import EEVelGoals
from robot import Robot

CORE_PATH = os.path.join(get_package_share_directory("relaxed_ik_ros2"), "relaxed_ik_core")


def _resolve_setting_path(value):
    if value:
        value = os.path.expanduser(str(value))
        if os.path.isabs(value):
            return value
        return os.path.join(CORE_PATH, "configs", value)
    return os.path.join(CORE_PATH, "configs", "settings.yaml")


class KeyboardInput(Node):
    def __init__(self):
        super().__init__("keyboard_input")

        self.declare_parameter("setting_file_path", "")
        setting_file_path = _resolve_setting_path(self.get_parameter("setting_file_path").value)
        self.robot = Robot(setting_file_path)

        self.ee_vel_goals_pub = self.create_publisher(EEVelGoals, "relaxed_ik/ee_vel_goals", 5)

        self.pos_stride = 0.005
        self.rot_stride = 0.010

        self.seq = 1

        self.linear = [0.0, 0.0, 0.0]
        self.angular = [0.0, 0.0, 0.0]

        self.keyboard_listener = keyboard.Listener(
            on_press=self.on_press,
            on_release=self.on_release,
        )

        self.create_timer(0.033, self.timer_callback)

        self.keyboard_listener.start()

    def on_press(self, key):
        char = getattr(key, "char", None)
        if char is None:
            return

        self.linear = [0.0, 0.0, 0.0]
        self.angular = [0.0, 0.0, 0.0]

        if char == 'w':
            self.linear[0] += self.pos_stride
        elif char == 'x':
            self.linear[0] -= self.pos_stride
        elif char == 'a':
            self.linear[1] += self.pos_stride
        elif char == 'd':
            self.linear[1] -= self.pos_stride
        elif char == 'q':
            self.linear[2] += self.pos_stride
        elif char == 'z':
            self.linear[2] -= self.pos_stride
        elif char == '1':
            self.angular[0] += self.rot_stride
        elif char == '2':
            self.angular[0] -= self.rot_stride
        elif char == '3':
            self.angular[1] += self.rot_stride
        elif char == '4':
            self.angular[1] -= self.rot_stride
        elif char == '5':
            self.angular[2] += self.rot_stride
        elif char == '6':
            self.angular[2] -= self.rot_stride
        elif char == 'c':
            rclpy.shutdown()

        self.get_logger().info("Linear Vel: {}, Angular Vel: {}".format(self.linear, self.angular))

    def on_release(self, key):
        self.linear = [0.0, 0.0, 0.0]
        self.angular = [0.0, 0.0, 0.0]

    def timer_callback(self):
        msg = EEVelGoals()

        for i in range(self.robot.num_chain):
            twist = Twist()
            twist.linear.x = self.linear[0]
            twist.linear.y = self.linear[1]
            twist.linear.z = self.linear[2]

            twist.angular.x = self.angular[0]
            twist.angular.y = self.angular[1]
            twist.angular.z = self.angular[2]

            tolerance = Twist()
            tolerance.linear.x = 0.0
            tolerance.linear.y = 0.0
            tolerance.linear.z = 0.0
            tolerance.angular.x = 0.0
            tolerance.angular.y = 0.0
            tolerance.angular.z = 0.0

            msg.ee_vels.append(twist)
            msg.tolerances.append(tolerance)

        self.seq += 1
        self.ee_vel_goals_pub.publish(msg)


def main():
    rclpy.init()
    keyboard_input = KeyboardInput()
    try:
        rclpy.spin(keyboard_input)
    finally:
        keyboard_input.keyboard_listener.stop()
        keyboard_input.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
