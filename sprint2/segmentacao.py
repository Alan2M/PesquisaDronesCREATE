import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO


class Segmentacao(Node):

    def __init__(self):
        super().__init__('segmentacao')

        self.bridge = CvBridge()
        self.model = YOLO('yolo26n-sem-ade20k.pt')

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        self.subscriber = self.create_subscription(
            Image,
            '/drone/camera/image_raw',
            self.processar_imagem,
            qos
        )

        self.publisher = self.create_publisher(
            Image,
            '/drone/camera/segmented',
            qos
        )

        self.get_logger().info('Nó de segmentação iniciado!')

    def processar_imagem(self, msg):

        imagem = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='bgr8'
        )

        resultado = self.model.predict(
            imagem,
            device=0,
            imgsz=640,
            verbose=False
        )[0]

        imagem_segmentada = resultado.plot()

        mensagem = self.bridge.cv2_to_imgmsg(
            imagem_segmentada,
            encoding='bgr8'
        )

        mensagem.header = msg.header

        self.publisher.publish(mensagem)


def main():
    rclpy.init()
    node = Segmentacao()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

