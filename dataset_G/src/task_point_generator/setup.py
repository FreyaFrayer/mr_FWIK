from glob import glob
import os

from setuptools import find_packages, setup

package_name = "task_point_generator"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools", "h5py"],
    zip_safe=True,
    maintainer="you",
    maintainer_email="you@example.com",
    description="Configurable robot task point generator and RViz visualizer.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "generate_one_point = task_point_generator.generate_one_point:main",
            "generate_50_points = task_point_generator.generate_50_points:main",
            "generate_h5_dataset = task_point_generator.generate_h5_dataset:main",
            "visualize_points_rviz = task_point_generator.visualize_points_rviz:main",
            "animate_points_rviz = task_point_generator.animate_points_rviz:main",
            "visualize_h5_task_point_rviz = task_point_generator.visualize_h5_task_point_rviz:main",
        ],
    },
)
