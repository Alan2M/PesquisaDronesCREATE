import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from px4_msgs.msg import VehicleLocalPosition


class DroneMonitor(Node):

    def __init__(self):
        super().__init__('drone_monitor')

        self.subscription = self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self.receber_posicao,
            qos_profile_sensor_data
        )

    def receber_posicao(self, msg):
        altitude = -msg.z

        self.get_logger().info(
            f'Altitude do drone: {altitude:.2f} metros'
        )


def main(args=None):
    rclpy.init(args=args)

    node = DroneMonitor()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()  