import json
import math
import os
import time
from pathlib import Path
from datetime import datetime
import pygame
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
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
        self.frame_segmentado = None
        self.ultimo_frame_segmentado = 0.0
        self.fps_original = 0.0
        self.fps_segmentado = 0.0
        self.reinicio_permitido = os.environ.get("SPRINT2_LAUNCHER") == "1"
        self.confirmar_reinicio_ate = 0.0
        self.botao_reinicio = pygame.Rect(970, 650, 290, 45)
        self.legendas = {}
        self.stamp_segmentado = None
        self.pagina_legenda = 0
        self.ia_ativa = True
        self.cache_imagens = {}
        self.ultimo_video = 0.0
        self.ultimo_monitor = 0.0
        self.memoria = '--' 
        self.video = None
        self.pasta = Path(__file__).resolve().parent
        for nome in ('imagens', 'videos'):
            (self.pasta / nome).mkdir(exist_ok=True)
        qos_imagem = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, '/drone/camera/image_raw',
                                 self.receber_imagem, qos_imagem)
        self.create_subscription(Image, '/drone/camera/segmented',
                                 self.receber_imagem_segmentada, qos_imagem)
        self.create_subscription(String, '/drone/camera/segmentation_info',
                                 self.receber_legenda, qos_imagem)
        self.pub_ia = self.create_publisher(Bool, '/drone/segmentation/enabled', 1)
        self.create_timer(1.0, self.publicar_estado_ia)
        # Evita criar threads de processamento OpenCV em excesso.
        cv2.setNumThreads(1)
        pygame.display.init()
        pygame.font.init()
        self.tela = pygame.display.set_mode((1280, 720))
        pygame.display.set_caption('Sprint 2 - Controle e segmentacao')
        self.fonte = pygame.font.Font(None, 25)
        self.fonte_legenda = pygame.font.Font(None, 21)
        self.timer = self.create_timer(0.1, self.executar)
        self.timer_interface = self.create_timer(0.1, self.desenhar)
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
        if self.estado not in ('aguardando', 'falha'):
            print(f'Decolagem indisponivel: estado {self.estado}.')
            return
        if not self.conectado():
            print('Sem telemetria recente do PX4. Confira o Agent e o Gazebo.')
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

        altura = max(1.0, min(100.0, self.origem[2] - self.alvo[2]))
        self.alvo[2] = self.origem[2] - altura
        dx = self.alvo[0] - self.origem[0]
        dy = self.alvo[1] - self.origem[1]
        distancia = math.hypot(dx, dy)
        if distancia > 500.0:
            self.alvo[0] = self.origem[0] + dx * 500.0 / distancia
            self.alvo[1] = self.origem[1] + dy * 500.0 / distancia

        # Evita imprimir a cada movimento e sobrecarregar o terminal.

    def pousar(self):
        if self.estado not in ('preparando', 'voando', 'pousando', 'falha'):
            return
        self.enviar_comando(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.ultimo_comando = time.monotonic()
        self.inicio_pouso = time.monotonic()
        self.estado = 'pousando'
        print('Pouso solicitado. Aguarde a confirmação de pouso.')

    @staticmethod
    def atualizar_fps(anterior, ultimo, agora):
        intervalo = agora - ultimo
        if ultimo == 0 or intervalo > 2.0 or intervalo <= 0:
            return 0.0
        instantaneo = 1.0 / intervalo
        return instantaneo if anterior == 0 else 0.85 * anterior + 0.15 * instantaneo

    def receber_imagem(self, msg):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            agora = time.monotonic()
            self.fps_original = self.atualizar_fps(self.fps_original, self.ultimo_frame, agora)
            self.ultimo_frame = agora
            if self.video is not None and agora - self.ultimo_video >= 1.0 / 15:
                self.video.write(self.frame)
                self.ultimo_video = agora
        except Exception as erro:
            self.get_logger().error(str(erro), throttle_duration_sec=2.0)

    def receber_imagem_segmentada(self, msg):
        if not self.ia_ativa:
            return
        try:
            self.frame_segmentado = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.stamp_segmentado = (msg.header.stamp.sec, msg.header.stamp.nanosec)
            agora = time.monotonic()
            self.fps_segmentado = self.atualizar_fps(
                self.fps_segmentado, self.ultimo_frame_segmentado, agora)
            self.ultimo_frame_segmentado = agora
        except Exception as erro:
            self.get_logger().error(str(erro), throttle_duration_sec=2.0)

    def receber_legenda(self, msg):
        if not self.ia_ativa:
            return
        try:
            info = json.loads(msg.data)
            stamp = tuple(info['stamp'])
            self.legendas[stamp] = info['classes']
            while len(self.legendas) > 8:
                self.legendas.pop(next(iter(self.legendas)))
        except (ValueError, TypeError, KeyError) as erro:
            self.get_logger().warning(f'Legenda invalida: {erro}', throttle_duration_sec=5.0)

    def publicar_estado_ia(self):
        msg = Bool()
        msg.data = self.ia_ativa
        self.pub_ia.publish(msg)

    def alternar_ia(self):
        self.ia_ativa = not self.ia_ativa
        self.frame_segmentado = None
        self.ultimo_frame_segmentado = 0.0
        self.fps_segmentado = 0.0
        self.cache_imagens.pop('segmentada', None)
        self.legendas.clear()
        self.stamp_segmentado = None
        self.pagina_legenda = 0
        self.publicar_estado_ia()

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
            self.ultimo_video = 0.0
            print(f'Gravando: {caminho}')
        else:
            video.release()
            print('Falha ao iniciar gravacao.')

    def solicitar_saida(self):
        if self.conectado() and self.pousado is True and self.status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
            self.estado = 'finalizado'
            return
        print('Pouse e aguarde desarmar antes de sair (L).')

    def solicitar_reinicio(self):
        if not self.reinicio_permitido:
            print('Reinicio disponivel somente pelo iniciar_simulacao.py (SITL).')
            return
        agora = time.monotonic()
        if agora >= self.confirmar_reinicio_ate:
            self.confirmar_reinicio_ate = agora + 5.0
            print('Pressione B ou clique novamente em ate 5 s para confirmar o reset SITL.')
            return
        if self.video is not None:
            self.video.release()
            self.video = None
        self.estado = 'reiniciar'
        print('Reinicio da simulacao solicitado.')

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

            elif evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
                if self.botao_reinicio.collidepoint(evento.pos):
                    self.solicitar_reinicio()
                    if self.estado == 'reiniciar':
                        return

            elif evento.type == pygame.KEYDOWN:

                if evento.key == pygame.K_b:
                    self.solicitar_reinicio()
                    if self.estado == 'reiniciar':
                        return

                elif evento.key == pygame.K_t:
                    self.iniciar()

                elif evento.key == pygame.K_l:
                    self.pousar()

                elif evento.key in (pygame.K_q, pygame.K_ESCAPE):
                    self.solicitar_saida()

                elif evento.key == pygame.K_f:
                    self.fotografar()

                elif evento.key == pygame.K_r:
                    self.gravar()

                elif evento.key == pygame.K_PAGEUP:
                    self.pagina_legenda = max(0, self.pagina_legenda - 1)

                elif evento.key == pygame.K_PAGEDOWN:
                    self.pagina_legenda += 1

                elif evento.key == pygame.K_y:
                    self.alternar_ia()

        # Movimentacao continua
        if self.estado == 'voando' and self.conectado() \
                and self.offboard_armado() and pygame.key.get_focused():

            teclas = pygame.key.get_pressed()

            for tecla, movimento in movimentos.items():
                if teclas[tecla]:
                    self.movimentar(movimento)

    def desenhar_imagem(self, chave, frame, instante, x, y, aviso):
        largura, altura = 610, 390
        pygame.draw.rect(self.tela, (15, 18, 25), (x, y, largura, altura))
        if frame is None:
            self.cache_imagens.pop(chave, None)
            texto = self.fonte.render(aviso, True, (180, 180, 180))
            self.tela.blit(texto, (x + (largura - texto.get_width()) // 2, y + altura // 2))
            return
        cache = self.cache_imagens.get(chave)
        if cache is None or cache[0] != instante:
            h, w = frame.shape[:2]
            escala = min(largura / w, altura / h)
            tamanho = (max(1, int(w * escala)), max(1, int(h * escala)))
            reduzida = cv2.resize(frame, tamanho, interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(reduzida, cv2.COLOR_BGR2RGB)
            # convert() cria superficie independente do buffer temporario.
            imagem = pygame.image.frombuffer(rgb.data, tamanho, 'RGB').convert()
            cache = (instante, imagem)
            self.cache_imagens[chave] = cache
        imagem = cache[1]
        self.tela.blit(imagem, (x + (largura - imagem.get_width()) // 2,
                               y + (altura - imagem.get_height()) // 2))

    def atualizar_memoria(self, agora):
        if agora - self.ultimo_monitor < 2.0:
            return
        self.ultimo_monitor = agora
        try:
            with open('/proc/meminfo', encoding='ascii') as arquivo:
                valores = {linha.split(':')[0]: int(linha.split()[1])
                           for linha in arquivo if linha.startswith(('MemTotal:', 'MemAvailable:', 'SwapTotal:', 'SwapFree:'))}
            total = valores['MemTotal'] / 1048576
            usado = (valores['MemTotal'] - valores['MemAvailable']) / 1048576
            swap = (valores['SwapTotal'] - valores['SwapFree']) / 1048576
            self.memoria = f'RAM: {usado:.1f}/{total:.1f} GiB | Swap: {swap:.1f} GiB'
        except (OSError, KeyError, ValueError):
            self.memoria = 'RAM: indisponivel'

    def desenhar_legenda(self, yolo_ok):
        pygame.draw.rect(self.tela, (34, 41, 54), (20, 438, 1240, 106), border_radius=6)
        classes = self.legendas.get(self.stamp_segmentado, []) if yolo_ok else []
        total = len(classes)
        por_pagina = 12
        paginas = max(1, (total + por_pagina - 1) // por_pagina)
        self.pagina_legenda = min(self.pagina_legenda, paginas - 1)
        titulo = f'Classes identificadas ({total}) | Cobertura da imagem (%)'
        if paginas > 1:
            titulo += f' | Pagina {self.pagina_legenda + 1}/{paginas} (PgUp/PgDn)'
        self.tela.blit(self.fonte.render(titulo, True, (240, 240, 240)), (30, 443))
        if not classes:
            aviso = 'IA pausada' if not self.ia_ativa else 'Aguardando classes da imagem...'
            self.tela.blit(self.fonte_legenda.render(aviso, True, (180, 180, 180)), (30, 475))
            return
        inicio = self.pagina_legenda * por_pagina
        for i, classe in enumerate(classes[inicio:inicio + por_pagina]):
            x, y = 30 + (i % 4) * 305, 468 + (i // 4) * 24
            cor = tuple(classe['cor'])
            pygame.draw.rect(self.tela, cor, (x, y + 1, 16, 16), border_radius=2)
            nome = str(classe['nome'])
            percentual = f" {classe['percentual']:.1f}%"
            texto = nome + percentual
            while self.fonte_legenda.size(texto)[0] > 275 and len(nome) > 1:
                nome = nome[:-1]
                texto = nome + '...' + percentual
            self.tela.blit(self.fonte_legenda.render(texto, True, (240, 240, 240)), (x + 23, y))

    def desenhar(self):
        if self.estado in ('finalizado', 'reiniciar'):
            return
        agora = time.monotonic()
        self.atualizar_memoria(agora)
        self.tela.fill((25, 30, 40))
        camera_ok = self.camera_disponivel()
        yolo_ok = (self.ia_ativa and self.frame_segmentado is not None
                   and agora - self.ultimo_frame_segmentado < 2.0)
        for titulo, x in [('Camera original', 20), ('Segmentacao semantica', 650)]:
            self.tela.blit(self.fonte.render(titulo, True, (240, 240, 240)), (x, 15))
        self.desenhar_imagem('original', self.frame if camera_ok else None,
                             self.ultimo_frame, 20, 45, 'Aguardando camera...')
        self.desenhar_imagem('segmentada', self.frame_segmentado if yolo_ok else None,
                             self.ultimo_frame_segmentado, 650, 45,
                             'Aguardando YOLO...' if self.ia_ativa else 'IA pausada (Y para ativar)')
        self.desenhar_legenda(yolo_ok)
        altura = '--' if self.origem is None or self.posicao is None else f'{self.origem[2] - self.posicao[2]:.1f} m'
        px4 = 'OK' if self.conectado() else 'Sem telemetria'
        yolo = 'OK' if yolo_ok else ('Aguardando' if self.ia_ativa else 'Pausado')
        gravacao = 'REC' if self.video is not None else 'Parada'
        textos = [
            f'Estado: {self.estado} | Altura: {altura} | PX4: {px4} | YOLO: {yolo} | Gravacao: {gravacao}',
            f'FPS recebidos: camera {self.fps_original if camera_ok else 0:.1f} | YOLO {self.fps_segmentado if yolo_ok else 0:.1f} | {self.memoria}',
            'T: decolar | L: pousar | WASD: mover | Espaco: subir | X: descer | J/K: girar',
            'F: fotografar | R: gravar camera original | Y: pausar/ativar IA | Q/ESC: sair pousado',
            'Limites: 100 m de altura e 500 m de raio | Fluxos independentes, nao sincronizados'
        ]
        for i, texto in enumerate(textos):
            self.tela.blit(self.fonte.render(texto, True, (240, 240, 240)), (20, 550 + i * 30))
        confirmando = agora < self.confirmar_reinicio_ate
        cor = (145, 75, 35) if confirmando else (50, 78, 110)
        if not self.reinicio_permitido:
            cor = (65, 65, 65)
        pygame.draw.rect(self.tela, cor, self.botao_reinicio, border_radius=7)
        rotulo = ('Confirmar reset SITL (B)' if confirmando else 'Reiniciar simulacao (B)')
        if not self.reinicio_permitido:
            rotulo = 'Reset: use o inicializador'
        texto = self.fonte.render(rotulo, True, (240, 240, 240))
        self.tela.blit(texto, texto.get_rect(center=self.botao_reinicio.center))
        pygame.display.flip()

    def executar(self):
        self.ler_teclado()
        if self.estado in ('finalizado', 'reiniciar'):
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
            if self.offboard_armado():
                self.estado = 'voando'
                print('Offboard ARMADO! Use WASD. Pressione L para pousar.')

            elif decorrido > 15.0:
                self.estado = 'falha'
                print('Decolagem não confirmada. Confira avisos do PX4.')

            elif decorrido >= 2.0 and agora - self.ultimo_comando >= 1.0:

                if self.status is not None and \
                        self.status.pre_flight_checks_pass and \
                        not self.status.failsafe:

                    self.enviar_comando(
                        VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                        1.0, 6.0
                    )

                    self.enviar_comando(
                        VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                        1.0
                    )

                else:
                    print('Aguardando aprovação das verificações pré-voo...')

                self.ultimo_comando = agora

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
                self.alvo = None
                self.aviso_falha = False
                print('Pouso concluido. Pressione T para decolar ou Q para sair.')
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
        while rclpy.ok() and node.estado not in ('finalizado', 'reiniciar'):
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        print('\nControle interrompido. Confira o estado do drone no PX4.')
    finally:
        if node is not None:
            node.fechar()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 42 if node is not None and node.estado == 'reiniciar' else 0


if __name__ == '__main__':
    raise SystemExit(main())