from setuptools import find_packages, setup

package_name = 'offboard_py'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='luke',
    maintainer_email='zsh456256@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'vision_offboard = offboard_py.vision_offboard:main',
            'simple_takeoff_hover = offboard_py.simple_takeoff_hover:main',
            'flight_and_vision = offboard_py.flight_and_vision:main',
            'vision_triggered_stop = offboard_py.vision_triggered_stop:main',
            'vision_debug = offboard_py.vision_debug:main',
            'vision_search_grid = offboard_py.vision_search_grid:main',
        ],
    },
)