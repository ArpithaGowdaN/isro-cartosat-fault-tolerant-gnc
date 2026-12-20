"""Dual-mode ROS 2 middleware adapter: uses native rclpy on Ubuntu/ROS 2, or featherweight SIL pub/sub bus on Windows."""

from collections import defaultdict

try:
    import rclpy
    from rclpy.node import Node as BaseNode
    from std_msgs.msg import Float64MultiArray
    HAS_RCLPY = True
except ImportError:
    HAS_RCLPY = False

    class Float64MultiArray:
        """Drop-in match for std_msgs/msg/Float64MultiArray.data."""
        def __init__(self, data=None):
            self.data = list(data) if data is not None else []

    class LiteTopicBus:
        """Deterministic zero-overhead ROS 2 topic broker for Software-in-the-Loop (SIL) testing."""
        def __init__(self):
            self.subs = defaultdict(list)
            self.timers = []
            self.msg_counts = defaultdict(int)

        def publish(self, topic, msg):
            self.msg_counts[topic] += 1
            for cb in self.subs[topic]:
                cb(msg)

        def step_timers(self):
            for cb in self.timers:
                cb()

    GLOBAL_SIL_BUS = LiteTopicBus()

    class _LitePublisher:
        def __init__(self, bus, topic):
            self._bus = bus
            self._topic = topic

        def publish(self, msg):
            self._bus.publish(self._topic, msg)

    class BaseNode:
        """rclpy.node.Node-compatible base class backed by LiteTopicBus."""
        def __init__(self, node_name, bus=None):
            self.node_name = node_name
            self._bus = bus if bus is not None else GLOBAL_SIL_BUS

        def create_publisher(self, _msg_type, topic, _qos=10):
            return _LitePublisher(self._bus, topic)

        def create_subscription(self, _msg_type, topic, callback, _qos=10):
            self._bus.subs[topic].append(callback)
            return callback

        def create_timer(self, _period_sec, callback):
            self._bus.timers.append(callback)
            return callback