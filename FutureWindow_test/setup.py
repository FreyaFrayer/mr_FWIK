from glob import glob
import os

from setuptools import find_packages, setup


package_name = "future_window_pipeline"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name, glob("model_92.pt")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml") + glob("config/*.rviz")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="you",
    maintainer_email="you@example.com",
    description="Resident three-stream FutureWindowIK pipeline benchmark.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "future_window_pipeline = future_window_pipeline.pipeline_node:main",
            "visual_trace_rviz_player = future_window_pipeline.visual_trace_rviz_player:main",
        ],
    },
)
