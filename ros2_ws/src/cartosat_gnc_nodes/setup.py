from setuptools import setup

package_name = 'cartosat_gnc_nodes'
setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/cartosat_sil.launch.py']),
    ],
    install_requires=['setuptools', 'numpy', 'sgp4'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'ephemeris_node = cartosat_gnc_nodes.flight_nodes:main_ephemeris',
            'truth_plant_node = cartosat_gnc_nodes.flight_nodes:main_plant',
            'mekf_navigation_node = cartosat_gnc_nodes.flight_nodes:main_mekf',
            'fdir_monitor_node = cartosat_gnc_nodes.flight_nodes:main_fdir',
            'guidance_control_node = cartosat_gnc_nodes.flight_nodes:main_control',
        ],
    },
)
