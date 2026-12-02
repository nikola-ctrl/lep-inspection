from glob import glob
import os
from setuptools import find_packages, setup

package_name = "lep_inspection"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "web"), glob("web/*")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="NTO Flying Robotics Team",
    maintainer_email="team@nto-robotics.local",
    description="Autonomous power line (LEP) inspection for Klever 5",
    license="MIT",
    entry_points={
        "console_scripts": [
            "inspect_lep = lep_inspection.inspect_lep:main",
            "web_app = lep_inspection.web_app:main",
        ],
    },
)
