#! /usr/bin/env python3

import ctypes
import os


class Opt(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(ctypes.c_double)), ("length", ctypes.c_int)]


class RelaxedIKS(ctypes.Structure):
    pass


dir_path = os.path.dirname(os.path.realpath(__file__))
core_path = os.path.abspath(os.path.join(dir_path, ".."))
library_candidates = [
    os.environ.get("RELAXED_IK_CORE_LIB", ""),
    os.path.join(core_path, "target", "debug", "librelaxed_ik_lib.so"),
    os.path.join(core_path, "target", "release", "librelaxed_ik_lib.so"),
]
library_path = next((path for path in library_candidates if path and os.path.exists(path)), None)
if library_path is None:
    raise FileNotFoundError(
        "Could not find librelaxed_ik_lib.so. Run `cargo build` in relaxed_ik_core "
        "or set RELAXED_IK_CORE_LIB to the shared library path."
    )

lib = ctypes.cdll.LoadLibrary(library_path)

lib.relaxed_ik_new.argtypes = [ctypes.c_char_p]
lib.relaxed_ik_new.restype = ctypes.POINTER(RelaxedIKS)
lib.relaxed_ik_free.argtypes = [ctypes.POINTER(RelaxedIKS)]
lib.relaxed_ik_free.restype = None
lib.solve.argtypes = [
    ctypes.POINTER(RelaxedIKS),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
]
lib.solve.restype = Opt
lib.solve_position.argtypes = [
    ctypes.POINTER(RelaxedIKS),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
]
lib.solve_position.restype = Opt
lib.solve_velocity.argtypes = [
    ctypes.POINTER(RelaxedIKS),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
]
lib.solve_velocity.restype = Opt
lib.reset.argtypes = [
    ctypes.POINTER(RelaxedIKS),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
]
lib.reset.restype = None
lib.get_ee_positions.argtypes = [ctypes.POINTER(RelaxedIKS)]
lib.get_ee_positions.restype = Opt


def _double_array(values):
    arr = (ctypes.c_double * len(values))()
    for idx, value in enumerate(values):
        arr[idx] = value
    return arr


class RelaxedIKRust:
    def __init__(self, setting_file_path = None):
        '''
        setting_file_path (string): path to the setting file
                                    if no path is given, the default setting file will be used
                                    /configs/settings.yaml
        '''
        if setting_file_path is None:
            self.obj = lib.relaxed_ik_new(None)
        else:
            self.obj = lib.relaxed_ik_new(ctypes.c_char_p(setting_file_path.encode('utf-8')))

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        self.close()

    def close(self):
        if getattr(self, "obj", None):
            lib.relaxed_ik_free(self.obj)
            self.obj = None

    def solve_position(self, positions, orientations, tolerances):
        '''
        Assuming the robot has N end-effectors
        positions (1D array with length as 3*N): list of end-effector positions
        orientations (1D array with length as 4*N): list of end-effector orientations (in quaternion xyzw format)
        tolerances (1D array with length as 6*N): list of tolerances for each end-effector (x, y, z, rx, ry, rz)
        '''
        pos_arr = _double_array(positions)
        quat_arr = _double_array(orientations)
        tole_arr = _double_array(tolerances)
        xopt = lib.solve_position(self.obj, pos_arr, len(pos_arr), quat_arr, len(quat_arr), tole_arr, len(tole_arr))
        return xopt.data[:xopt.length]

    def solve_velocity(self, linear_velocities, angular_velocities, tolerances):
        '''
        Assuming the robot has N end-effectors
        linear_velocities (1D array with length as 3*N): list of end-effector linear velocities
        angular_velocities (1D array with length as 3*N): list of end-effector angular velocities
        tolerances (1D array with length as 6*N): list of tolerances for each end-effector (x, y, z, rx, ry, rz)
        '''
        linear_arr = _double_array(linear_velocities)
        angular_arr = _double_array(angular_velocities)
        tole_arr = _double_array(tolerances)
        xopt = lib.solve_velocity(self.obj, linear_arr, len(linear_arr), angular_arr, len(angular_arr), tole_arr, len(tole_arr))
        return xopt.data[:xopt.length]

    def get_ee_positions(self):
        ee_positions = lib.get_ee_positions(self.obj)
        return ee_positions.data[:ee_positions.length]

    def reset(self, joint_state):
        js_arr = _double_array(joint_state)
        lib.reset(self.obj, js_arr, len(js_arr))


if __name__ == '__main__':
    pass
