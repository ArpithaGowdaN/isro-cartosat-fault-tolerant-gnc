from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(package='cartosat_gnc_nodes', executable='ephemeris_node', name='ephemeris_node'),
        Node(package='cartosat_gnc_nodes', executable='truth_plant_node', name='truth_plant_node'),
        Node(package='cartosat_gnc_nodes', executable='mekf_navigation_node', name='mekf_navigation_node'),
        Node(package='cartosat_gnc_nodes', executable='fdir_monitor_node', name='fdir_monitor_node'),
        Node(package='cartosat_gnc_nodes', executable='guidance_control_node', name='guidance_control_node'),
    ])
