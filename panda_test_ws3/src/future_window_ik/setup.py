from glob import glob
import os

from setuptools import find_packages, setup

package_name = "future_window_ik"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.rviz")),
    ],
    install_requires=["setuptools", "numpy", "h5py"],
    zip_safe=True,
    maintainer="you",
    maintainer_email="you@example.com",
    description="Panda 7-DoF future-window IK candidate selector with sliding cost reuse.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "future_window_ik_dataset_demo = future_window_ik.dataset_demo_node:main",
            "future_window_ik_build_ik_database = future_window_ik.ik_database_node:main",
            "future_window_ik_select_from_database = future_window_ik.ik_database_selector_node:main",
            "future_window_ik_generate_self_collision_dataset = future_window_ik.self_collision_dataset_node:main",
            "future_window_ik_performance = future_window_ik.performance_node:main",
            "future_window_ik_edge_collision_performance = future_window_ik.edge_collision_window_performance_node:main",
            "future_window_ik_visualization = future_window_ik.visualization_node:main",
            "future_window_ik_visualize_ik_solutions_h5 = future_window_ik.ik_solutions_h5_visualization_node:main",
            "future_window_ik_visualize_collision_edge_h5 = future_window_ik.collision_edge_h5_visualization_node:main",
            "future_window_ik_convert_edge_angles_to_points = future_window_ik.angle_to_joint_points_node:main",
        ],
    },
)
