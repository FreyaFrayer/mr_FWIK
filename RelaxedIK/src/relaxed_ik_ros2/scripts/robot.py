#! /usr/bin/env python3

import os
import yaml

import PyKDL
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose
from kdl_parser import kdl_tree_from_urdf_model
from sensor_msgs.msg import JointState
from urdf_parser_py.urdf import URDF

CORE_PATH = os.path.join(get_package_share_directory("relaxed_ik_ros2"), "relaxed_ik_core")


def _resolve_setting_path(setting_path):
    if setting_path:
        setting_path = os.path.expanduser(str(setting_path))
        if os.path.isabs(setting_path):
            return setting_path
        return os.path.join(CORE_PATH, "configs", setting_path)
    return os.path.join(CORE_PATH, "configs", "settings.yaml")


class Robot():
    def __init__(self, setting_path = None):
        setting_file_path = _resolve_setting_path(setting_path)
        os.chdir(CORE_PATH)

        with open(setting_file_path, "r", encoding="utf-8") as setting_file:
            settings = yaml.safe_load(setting_file)

        urdf_name = settings["urdf"]
        urdf_path = os.path.join(CORE_PATH, "configs", "urdfs", urdf_name)

        print("[ROBOT.PY] loading urdf at " + urdf_path)
        self.robot = URDF.from_xml_file(urdf_path)
        self.kdl_tree = kdl_tree_from_urdf_model(self.robot)

        self.joint_lower_limits = []
        self.joint_upper_limits = []
        self.joint_vel_limits = []
        self.all_joint_names = []
        for j in self.robot.joints:
            if j.type != 'fixed':
                self.joint_lower_limits.append(j.limit.lower)
                self.joint_upper_limits.append(j.limit.upper)
                self.joint_vel_limits.append(j.limit.velocity)
                self.all_joint_names.append(j.name)

        self.articulated_joint_names = []
        assert len(settings['base_links']) == len(settings['ee_links']) 
        self.num_chain = len(settings['base_links'])

        for i in range(self.num_chain):
            arm_chain = self.kdl_tree.getChain( settings['base_links'][i],
                                                settings['ee_links'][i])
            for j in range(arm_chain.getNrOfSegments()):
                joint = arm_chain.getSegment(j).getJoint()
                if joint.getType() != 8:
                    self.articulated_joint_names.append(joint.getName())

        if 'starting_config' in settings:
            assert len(self.articulated_joint_names) == len(settings['starting_config']), \
                        "Number of joints parsed from urdf should be the same with the starting config in the setting file."

        self.arm_chains = []
        self.fk_p_kdls = []
        self.fk_v_kdls = []
        self.ik_p_kdls = []
        self.ik_v_kdls = []
        self.num_jnts = []
        for i in range(self.num_chain):
            arm_chain = self.kdl_tree.getChain( settings['base_links'][i],
                                                settings['ee_links'][i])
            self.arm_chains.append(arm_chain)
            self.fk_p_kdls.append(PyKDL.ChainFkSolverPos_recursive(arm_chain))
            self.fk_v_kdls.append(PyKDL.ChainFkSolverVel_recursive(arm_chain))
            self.ik_v_kdls.append(PyKDL.ChainIkSolverVel_pinv(arm_chain))
            self.ik_p_kdls.append(PyKDL.ChainIkSolverPos_NR(arm_chain, 
                                                            self.fk_p_kdls[i],
                                                            self.ik_v_kdls[i]))
            self.num_jnts.append(arm_chain.getNrOfJoints())

    def fk_single_chain(self, fk_p_kdl, joint_angles, num_jnts):
        assert len(joint_angles) == num_jnts, "length of input: {}, number of joints: {}".format(len(joint_angles), num_jnts)
    
        kdl_array = PyKDL.JntArray(num_jnts)
        for idx in range(num_jnts):
            kdl_array[idx] = joint_angles[idx]

        end_frame = PyKDL.Frame()
        fk_p_kdl.JntToCart(kdl_array, end_frame)

        pos = end_frame.p
        rot = PyKDL.Rotation(end_frame.M)
        rot = rot.GetQuaternion()
        pose = Pose()
        pose.position.x = pos[0]
        pose.position.y = pos[1]
        pose.position.z = pos[2]
        pose.orientation.x = rot[0]
        pose.orientation.y = rot[1]
        pose.orientation.z = rot[2]
        pose.orientation.w = rot[3]
        return pose

    def fk(self, joint_angles):
        l = 0
        r = 0
        poses = []
        for i in range(self.num_chain):
            r += self.num_jnts[i]
            pose = self.fk_single_chain(self.fk_p_kdls[i], joint_angles[l:r], self.num_jnts[i])
            l = r
            poses.append(pose)
        
        return poses

    def get_joint_state_msg(self, joint_angles):
        js = JointState()
        js.name = self.articulated_joint_names
        js.position = joint_angles
        return js
