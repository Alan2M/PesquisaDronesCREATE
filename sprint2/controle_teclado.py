import math
import time
from pathlib import Path
from datetime import datetime
import pygame
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleLandDetected,
    VehicleStatus,
)


class ControleDrone(Node):
    def __init__(self):
        super().__init__('controle_drone')
        qos = qos_profile_sensor_data

        self.pub_modo = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos)
        self.pub_posicao = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos)
        self.pub_comando = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command_v1', qos)

        self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1',
            self.receber_posicao, qos)
        self.create_subscription(
            VehicleLandDetected, '/fmu/out/vehicle_land_detected',
            self.receber_pouso, qos)
        self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status_v5',
            self.receber_status, qos)

        self.posicao = None
        self.heading = 0.0
        self.ultima_posicao = 0.0
        self.status = None
        self.ultimo_status = 0.0
        self.pousado = None
        self.ultimo_pouso = 0.0
        self.origem = None
        self.alvo = None
        self.estado = 'aguardando'
        self.inicio_preparacao = 0.0
        self.ultimo_comando = 0.0
        self.inicio_pouso = 0.0
        self.aviso_falha = False

        self.yaw_alvo = 0.0
        self.bridge = CvBridge()
        self.frame = None
        self.ultimo_frame = 0.0
        self.video = None
        self.pasta = Path(__file__).resolve().parent
        for nome in ('imagens', 'videos'):
            (self.pasta / nome).mkdir(exist_ok=True)
        self.create_subscription(Image, '/drone/camera/image_raw',
                                 self.receber_imagem, qos)
        pygame.init()
        self.tela = pygame.display.set_mode((1000, 740))
        pygame.display.set_caption('Sprint 2 - Controle e camera do drone')
        self.fonte = pygame.font.Font(None, 25)
        self.timer = self.create_timer(0.1, self.executar)
        print('Aguardando telemetria do PX4 e imagens da camera...')

    def timestamp(self):
        return int(self.get_clock().now().nanoseconds // 1000)

    def receber_posicao(self, msg):
        if msg.xy_valid and msg.z_valid and all(
                math.isfinite(v) for v in (msg.x, msg.y, msg.z)):
            self.posicao = [msg.x, msg.y, msg.z]
            self.ultima_posicao = time.monotonic()
            if math.isfinite(msg.heading):
                self.heading = msg.heading

    def receber_pouso(self, msg):
        self.pousado = msg.landed
        self.ultimo_pouso = time.monotonic()

    def receber_status(self, msg):
        self.status = msg
        self.ultimo_status = time.monotonic()

    def conectado(self):
        agora = time.monotonic()
        return (
            self.posicao is not None and self.status is not None
            and agora - self.ultima_posicao < 2.0
            and agora - self.ultimo_status < 2.0
            and agora - self.ultimo_pouso < 2.0
        )

    def offboard_armado(self):
        return self.status is not None and (
            self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
            and self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        )

    def enviar_comando(self, comando, p1=0.0, p2=0.0):
        msg = VehicleCommand()
        msg.timestamp = self.timestamp()
        msg.command = comando
        msg.param1 = float(p1)
        msg.param2 = float(p2)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 191
        msg.from_external = True
        self.pub_comando.publish(msg)

    def publicar_controle(self):
        modo = OffboardControlMode()
        modo.timestamp = self.timestamp()
        modo.position = True
        self.pub_modo.publish(modo)

        alvo = TrajectorySetpoint()
        alvo.timestamp = self.timestamp()
        alvo.position = list(self.alvo)
        alvo.velocity = [float('nan')] * 3
        alvo.acceleration = [float('nan')] * 3
        alvo.jerk = [float('nan')] * 3
        alvo.yaw = self.yaw_alvo
        alvo.yawspeed = float('nan')
        self.pub_posicao.publish(alvo)

    def iniciar(self):
        if self.estado != 'aguardando':
            return
        if not self.conectado():
            print('Sem telemetria recente do PX4. Confira o Agent e o Gazebo.')
            return
        if not self.status.pre_flight_checks_pass or self.status.failsafe:
            print('PX4 não está pronto para voo. Confira o QGroundControl.')
            return
        if self.pousado is not True or self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED:
            print('Aguardando confirmação de que o drone está no chão.')
            return

        self.origem = list(self.posicao)
        self.alvo = list(self.origem)
        self.alvo[2] -= 2.0
        self.yaw_alvo = self.heading
        self.inicio_preparacao = time.monotonic()
        self.ultimo_comando = 0.0
        self.aviso_falha = False
        self.estado = 'preparando'
        print('Enviando referências Offboard antes da decolagem...')

    def movimentar(self, tecla):
        if self.estado != 'voando' or not self.conectado() or not self.offboard_armado():
            print('Movimento indisponível: aguardando Offboard armado.')
            return

        passo = 0.5
        frente_x, frente_y = math.cos(self.heading), math.sin(self.heading)
        direita_x, direita_y = -math.sin(self.heading), math.cos(self.heading)

        if tecla == 'w':
            self.alvo[0] += passo * frente_x
            self.alvo[1] += passo * frente_y
        elif tecla == 's':
            self.alvo[0] -= passo * frente_x
            self.alvo[1] -= passo * frente_y
        elif tecla == 'a':
            self.alvo[0] -= passo * direita_x
            self.alvo[1] -= passo * direita_y
        elif tecla == 'd':
            self.alvo[0] += passo * direita_x
            self.alvo[1] += passo * direita_y
        elif tecla == ' ':
            self.alvo[2] -= passo
        elif tecla == 'x':
            self.alvo[2] += passo

        elif tecla == 'j':
            self.yaw_alvo -= math.radians(10)
        elif tecla == 'k':
            self.yaw_alvo += math.radians(10)
        self.yaw_alvo = math.atan2(math.sin(self.yaw_alvo), math.cos(self.yaw_alvo))

        altura = max(1.0, min(30.0, self.origem[2] - self.alvo[2]))
        self.alvo[2] = self.origem[2] - altura
        dx = self.alvo[0] - self.origem[0]
        dy = self.alvo[1] - self.origem[1]
        distancia = math.hypot(dx, dy)
        if distancia > 100.0:
            self.alvo[0] = self.origem[0] + dx * 100.0 / distancia
            self.alvo[1] = self.origem[1] + dy * 100.0 / distancia

        print(f'Alvo: X={self.alvo[0]:.2f}, Y={self.alvo[1]:.2f}, altura={altura:.2f} m')

    def pousar(self):
        if self.estado not in ('preparando', 'voando', 'pousando', 'falha'):
            return
        self.enviar_comando(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.ultimo_comando = time.monotonic()
        self.inicio_pouso = time.monotonic()
        self.estado = 'pousando'
        print('Pouso solicitado. Aguarde a confirmação de pouso.')

    def receber_imagem(self, msg):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.ultimo_frame = time.monotonic()
            if self.video is not None:
                self.video.write(self.frame)
        except Exception as erro:
            self.get_logger().error(str(erro))

    def camera_disponivel(self):
        return self.frame is not None and time.monotonic() - self.ultimo_frame < 2.0

    def fotografar(self):
        if not self.camera_disponivel():
            print('Camera sem imagens recentes.')
            return
        nome = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.jpg'
        caminho = self.pasta / 'imagens' / nome
        if cv2.imwrite(str(caminho), self.frame):
            print(f'Imagem salva: {caminho}')
        else:
            print('Falha ao salvar imagem.')

    def gravar(self):
        if self.video is not None:
            self.video.release()
            self.video = None
            print('Gravacao encerrada.')
            return
        if not self.camera_disponivel():
            print('Camera sem imagens recentes.')
            return
        nome = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.mp4'
        caminho = self.pasta / 'videos' / nome
        h, w = self.frame.shape[:2]
        video = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*'mp4v'), 15.0, (w, h))
        if video.isOpened():
            self.video = video
            print(f'Gravando: {caminho}')
        else:
            video.release()
            print('Falha ao iniciar gravacao.')

    def solicitar_saida(self):
        if self.conectado() and self.pousado is True and self.status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
            self.estado = 'finalizado'
            return
        print('Pouse e aguarde desarmar antes de sair (L).')

    def ler_teclado(self):
        movimentos = {
            pygame.K_w: 'w',
            pygame.K_s: 's',
            pygame.K_a: 'a',
            pygame.K_d: 'd',
            pygame.K_SPACE: ' ',
            pygame.K_x: 'x',
            pygame.K_j: 'j',
            pygame.K_k: 'k'
        }

        for evento in pygame.event.get():

            if evento.type == pygame.QUIT:
                self.solicitar_saida()

            elif evento.type == pygame.KEYDOWN:

                if evento.key == pygame.K_t:
                    self.iniciar()

                elif evento.key == pygame.K_l:
                    self.pousar()

                elif evento.key in (pygame.K_q, pygame.K_ESCAPE):
                    self.solicitar_saida()

                elif evento.key == pygame.K_f:
                    self.fotografar()

                elif evento.key == pygame.K_r:
                    self.gravar()

        # Movimentacao continua
        if self.estado == 'voando' and self.conectado() \
                and self.offboard_armado() and pygame.key.get_focused():

            teclas = pygame.key.get_pressed()

            for tecla, movimento in movimentos.items():
                if teclas[tecla]:
                    self.movimentar(movimento)

    def desenhar(self):
        self.tela.fill((25, 30, 40))
        if self.frame is not None:
            rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            escala = min(960 / w, 540 / h)
            tamanho = (max(1, int(w * escala)), max(1, int(h * escala)))
            imagem = pygame.image.frombuffer(rgb.tobytes(), (w, h), 'RGB')
            imagem = pygame.transform.scale(imagem, tamanho)
            self.tela.blit(imagem, ((1000 - tamanho[0]) // 2, (560 - tamanho[1]) // 2))
        altura = '--' if self.origem is None or self.posicao is None else f'{self.origem[2] - self.posicao[2]:.1f} m'
        textos = [
            f'Estado: {self.estado} | Altura relativa: {altura} | PX4: {"OK" if self.conectado() else "sem telemetria"}',
            f'Camera: {"OK" if self.camera_disponivel() else "sem imagens recentes"} | Gravacao: {"REC" if self.video is not None else "parada"}',
            'T: decolar | L: pousar | WASD: mover | Espaco: subir | X: descer',
            'J/K: girar | F: fotografar | R: iniciar/parar video | Q/ESC: sair pousado',
            'Cada toque: 0,5 m ou 10 graus. Limites: 30 m de altura e 100 m de raio.'
        ]
        for i, texto in enumerate(textos):
            self.tela.blit(self.fonte.render(texto, True, (240, 240, 240)), (20, 565 + i * 31))
        pygame.display.flip()

    def executar(self):
        self.ler_teclado()
        self.desenhar()
        if self.estado == 'finalizado':
            return
        agora = time.monotonic()

        if self.estado in ('preparando', 'voando') and not self.conectado():
            if not self.aviso_falha:
                print('ATENÇÃO: telemetria perdida! PX4 deverá aplicar seu failsafe.')
                self.estado = 'falha'
                self.aviso_falha = True
            return

        if self.estado == 'preparando':
            self.publicar_controle()
            decorrido = agora - self.inicio_preparacao
            if decorrido >= 2.0 and agora - self.ultimo_comando >= 1.0:
                self.enviar_comando(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.enviar_comando(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
                self.ultimo_comando = agora

            if self.offboard_armado():
                self.estado = 'voando'
                print('Offboard ARMADO! Use WASD. Pressione L para pousar.')
            elif decorrido > 10.0:
                self.estado = 'falha'
                print('Decolagem não confirmada. Confira avisos do PX4.')

        elif self.estado == 'voando':
            if not self.offboard_armado():
                self.estado = 'falha'
                print('PX4 saiu do Offboard/armado. Controle WASD suspenso.')
                return
            self.publicar_controle()

        elif self.estado == 'pousando':
            if self.conectado() and self.pousado is True and self.status is not None and \
                    self.status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                self.estado = 'aguardando'
                print('Pouso concluído. Pressione Q para sair.')
            elif self.conectado() and agora - self.ultimo_comando >= 2.0:
                self.enviar_comando(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.ultimo_comando = agora
                if agora - self.inicio_pouso > 15:
                    print('Pouso ainda não confirmado: confira o Gazebo/PX4.')
                    self.inicio_pouso = agora

    def fechar(self):
        if self.video is not None:
            self.video.release()
        pygame.quit()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ControleDrone()
        while rclpy.ok() and node.estado != 'finalizado':
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        print('\nControle interrompido. Confira o estado do drone no PX4.')
    finally:
        if node is not None:
            node.fechar()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()