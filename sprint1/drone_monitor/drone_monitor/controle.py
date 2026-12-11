import sys
import math
import time
import select
import termios
import tty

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
        self.origem = None
        self.alvo = None
        self.estado = 'aguardando'
        self.inicio_preparacao = 0.0
        self.ultimo_comando = 0.0
        self.inicio_pouso = 0.0
        self.aviso_falha = False

        self.terminal = sys.stdin.fileno()
        if not sys.stdin.isatty():
            raise RuntimeError('Execute o controle em um terminal interativo.')
        self.config_original = termios.tcgetattr(self.terminal)
        tty.setcbreak(self.terminal)
        self.timer = self.create_timer(0.1, self.executar)

        print('\n=== X500 — CONTROLE ROS 2 (GAZEBO) ===')
        print('T: decolar | WASD: mover | Espaço: subir | X: descer')
        print('L: pousar | Q: sair (somente pousado)')
        print('Cada toque muda o alvo em 0,5 m. Use o terminal em foco.')
        print('Aguardando posição e estado do PX4...\n')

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

    def receber_status(self, msg):
        self.status = msg
        self.ultimo_status = time.monotonic()

    def conectado(self):
        agora = time.monotonic()
        return (
            self.posicao is not None and self.status is not None
            and agora - self.ultima_posicao < 2.0
            and agora - self.ultimo_status < 2.0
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
        alvo.yaw = float('nan')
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
        if self.pousado is not True:
            print('Aguardando confirmação de que o drone está no chão.')
            return

        self.origem = list(self.posicao)
        self.alvo = list(self.origem)
        self.alvo[2] -= 2.0
        self.inicio_preparacao = time.monotonic()
        self.ultimo_comando = 0.0
        self.aviso_falha = False
        self.estado = 'preparando'
        print('Enviando referências Offboard antes da decolagem...')

    def movimentar(self, tecla):
        if self.estado != 'voando' or not self.offboard_armado():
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

        altura = max(1.0, min(3.5, self.origem[2] - self.alvo[2]))
        self.alvo[2] = self.origem[2] - altura
        dx = self.alvo[0] - self.origem[0]
        dy = self.alvo[1] - self.origem[1]
        distancia = math.hypot(dx, dy)
        if distancia > 5.0:
            self.alvo[0] = self.origem[0] + dx * 5.0 / distancia
            self.alvo[1] = self.origem[1] + dy * 5.0 / distancia

        print(f'Alvo: X={self.alvo[0]:.2f}, Y={self.alvo[1]:.2f}, altura={altura:.2f} m')

    def pousar(self):
        if self.estado not in ('preparando', 'voando', 'pousando'):
            return
        self.enviar_comando(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.ultimo_comando = time.monotonic()
        self.inicio_pouso = time.monotonic()
        self.estado = 'pousando'
        print('Pouso solicitado. Aguarde a confirmação de pouso.')

    def ler_teclado(self):
        if not select.select([sys.stdin], [], [], 0)[0]:
            return
        tecla = sys.stdin.read(1).lower()
        if tecla == 't':
            self.iniciar()
        elif tecla == 'l':
            self.pousar()
        elif tecla == 'q':
            if self.pousado is True and self.status is not None and \
                    self.status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                self.estado = 'finalizado'
                rclpy.shutdown()
            else:
                print('Pouse e aguarde desarmar antes de sair (L).')
        elif tecla in ('w', 'a', 's', 'd', ' ', 'x'):
            self.movimentar(tecla)

    def executar(self):
        self.ler_teclado()
        agora = time.monotonic()

        if self.estado in ('preparando', 'voando') and not self.conectado():
            if not self.aviso_falha:
                print('ATENÇÃO: telemetria perdida! PX4 deverá aplicar seu failsafe.')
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
                self.estado = 'aguardando'
                print('Decolagem não confirmada. Confira avisos do PX4.')

        elif self.estado == 'voando':
            if not self.offboard_armado():
                self.estado = 'falha'
                print('PX4 saiu do Offboard/armado. Controle WASD suspenso.')
                return
            self.publicar_controle()

        elif self.estado == 'pousando':
            if self.pousado is True and self.status is not None and \
                    self.status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                self.estado = 'aguardando'
                print('Pouso concluído. Pressione Q para sair.')
            elif self.conectado() and agora - self.ultimo_comando >= 2.0:
                self.enviar_comando(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.ultimo_comando = agora
                if agora - self.inicio_pouso > 15:
                    print('Pouso ainda não confirmado: confira o Gazebo/PX4.')
                    self.inicio_pouso = agora

    def restaurar_terminal(self):
        termios.tcsetattr(self.terminal, termios.TCSADRAIN, self.config_original)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ControleDrone()
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\nControle interrompido. Confira o estado do drone no PX4.')
    finally:
        if node is not None:
            node.restaurar_terminal()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
