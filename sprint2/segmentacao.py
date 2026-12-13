import argparse
import time
from pathlib import Path

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge
from ultralytics import YOLO


class Segmentacao(Node):
    def __init__(self, opcoes):
        super().__init__('segmentacao')
        self.opcoes = opcoes
        self.bridge = CvBridge()
        self.model = None
        self.ativo = True
        self.ultimo_inicio = -float('inf')
        self.intervalo = 1.0 / opcoes.fps
        cv2.setNumThreads(1)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.publisher = self.create_publisher(Image, '/drone/camera/segmented', qos)
        self.subscriber = self.create_subscription(
            Image, '/drone/camera/image_raw', self.processar_imagem, qos)
        self.sub_estado = self.create_subscription(
            Bool, '/drone/segmentation/enabled', self.receber_estado, 1)
        self.get_logger().info(f'Segmentacao pronta: limite {opcoes.fps} FPS, imgsz={opcoes.imgsz}')

    def receber_estado(self, msg):
        if self.ativo != msg.data:
            self.ativo = msg.data
            self.get_logger().info('IA ativada' if self.ativo else 'IA pausada')

    def processar_imagem(self, msg):
        agora = time.monotonic()
        if not self.ativo or agora - self.ultimo_inicio < self.intervalo:
            return
        self.ultimo_inicio = agora
        try:
            if self.model is None:
                self.model = YOLO(self.opcoes.model)
            imagem = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            resultado = self.model.predict(
                imagem, device=0, imgsz=self.opcoes.imgsz,
                half=self.opcoes.fp16, verbose=False)[0]
            segmentada = resultado.plot()
            mensagem = self.bridge.cv2_to_imgmsg(segmentada, encoding='bgr8')
            mensagem.header = msg.header
            self.publisher.publish(mensagem)
        except Exception as erro:
            self.get_logger().error(f'Erro de segmentacao: {erro}', throttle_duration_sec=5.0)


def main():
    parser = argparse.ArgumentParser(description='Segmentacao semantica ROS 2')
    parser.add_argument('--fps', type=float, default=5.0)
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--model', default=str(Path(__file__).resolve().parent / 'yolo26n-sem-ade20k.pt'))
    opcoes, ros_args = parser.parse_known_args()
    if not 0 < opcoes.fps <= 60 or opcoes.imgsz <= 0 or opcoes.imgsz % 32:
        parser.error('Use FPS entre 0 e 60 e imgsz positivo multiplo de 32.')
    rclpy.init(args=ros_args)
    node = Segmentacao(opcoes)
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
