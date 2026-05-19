from glob import glob
import os

from setuptools import find_packages, setup

package_name = "mcc_performance"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools", "numpy", "h5py"],
    zip_safe=True,
    maintainer="you",
    maintainer_email="you@example.com",
    description="MoveIt Cartesian Controller performance benchmark for Panda.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mcc_performance = mcc_performance.performance_node:main",
            "mcc_pilz_summary_performance = mcc_performance.pilz_summary_performance_node:main",
            "mcc_edge_filtered_performance = mcc_performance.edge_filtered_performance_node:main",
        ],
    },
)
