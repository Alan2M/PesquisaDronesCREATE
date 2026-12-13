"""Inicia os componentes da Sprint 2 no Ubuntu (somente SITL)."""
import argparse
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

PASTA = Path(__file__).resolve().parent
PX4 = Path.home() / 'PX4-Autopilot'
ROS = Path('/opt/ros/jazzy/setup.bash')
WORKSPACE = PASTA.parent / 'install/setup.bash'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world', default='baylands')
    parser.add_argument('--gui', action='store_true', help='Abre a janela do Gazebo')
    parser.add_argument('--sem-yolo', action='store_true')
    args = parser.parse_args()
    if os.name != 'posix':
        parser.error('Execute no Ubuntu, nao no Windows.')
    controle = PASTA / '.venv/bin/python'
    yolo = PASTA / '.venv_yolo/bin/python'
    necessarios = [PX4 / 'Makefile', ROS, WORKSPACE, controle,
                   PASTA / 'controle_teclado.py']
    if not args.sem_yolo:
        necessarios += [yolo, PASTA / 'segmentacao.py']
    for arquivo in necessarios:
        if not arquivo.exists():
            parser.error(f'Arquivo nao encontrado: {arquivo}')
    logs = PASTA / 'logs_simulacao'
    logs.mkdir(exist_ok=True)
    processos = {}
    env = os.environ.copy()
    env["SPRINT2_LAUNCHER"] = "1"
    # Impede a mistura com outra simulacao Gazebo em execucao.
    env['GZ_PARTITION'] = f'sprint2_{os.getpid()}'
    env['PX4_GZ_WORLD'] = args.world
    env.pop('HEADLESS', None)
    if not args.gui:
        env['HEADLESS'] = '1'
    q = shlex.quote
    ros = f'source {q(str(ROS))} && '
    ws = ros + f'source {q(str(WORKSPACE))} && '

    def iniciar(nome, comando, cwd=PASTA):
        caminho = logs / f'{nome}.log'
        with caminho.open('a', encoding='utf-8') as log:
            log.write(f'\n--- Inicio {time.strftime("%Y-%m-%d %H:%M:%S")} ---\n')
            log.flush()
            p = subprocess.Popen(['bash', '-c', comando], cwd=cwd, env=env,
                                 stdin=subprocess.PIPE, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        processos[nome] = p
        print(f'{nome}: iniciado (PID {p.pid}). Log: {caminho}', flush=True)
        return p

    def verificar(excluir=None):
        for nome, p in processos.items():
            if nome == excluir:
                continue
            if p.poll() is not None:
                raise RuntimeError(f'{nome} encerrou (codigo {p.returncode}). Veja {logs / (nome + ".log")}')

    def parar():
        # Sinaliza somente os grupos criados por este launcher.
        for sig, espera in [(signal.SIGINT, 5), (signal.SIGTERM, 3), (signal.SIGKILL, 0)]:
            ativos = []
            for p in reversed(list(processos.values())):
                try:
                    os.killpg(p.pid, sig)
                    ativos.append(p)
                except ProcessLookupError:
                    pass
            if ativos and espera:
                fim = time.monotonic() + espera
                while time.monotonic() < fim:
                    for p in ativos:
                        p.poll()
                    time.sleep(0.1)
                    vivos = []
                    for p in ativos:
                        try:
                            os.killpg(p.pid, 0)
                            vivos.append(p)
                        except ProcessLookupError:
                            pass
                    if not vivos:
                        break
        for p in processos.values():
            if p.stdin:
                p.stdin.close()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                print(f'Nao foi possivel confirmar encerramento de {p.pid}.')

    ciclo = 0
    try:
        while True:
            env["GZ_PARTITION"] = f"sprint2_{os.getpid()}_{ciclo}"
            iniciar('agent', 'exec MicroXRCEAgent udp4 -p 8888')
            iniciar('px4', 'exec make px4_sitl gz_x500_mono_cam', PX4)
            print('Aguardando topico da camera...', flush=True)
            limite = time.monotonic() + 240
            camera = None
            while time.monotonic() < limite:
                verificar()
                try:
                    resultado = subprocess.run(['gz', 'topic', '-l'], env=env,
                                               capture_output=True, text=True, timeout=8)
                    candidatos = [t.strip() for t in resultado.stdout.splitlines()
                                  if t.startswith(f'/world/{args.world}/model/x500_mono_cam')
                                  and t.endswith('/camera/image')]
                    if len(candidatos) == 1:
                        camera = candidatos[0]
                        break
                    if len(candidatos) > 1:
                        raise RuntimeError('Mais de uma camera encontrada: ' + str(candidatos))
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(1)
            if camera is None:
                raise RuntimeError('Camera nao encontrada. Confira px4.log.')
            print(f'Camera: {camera}', flush=True)
            iniciar('camera', ros + f'exec ros2 run ros_gz_image image_bridge {q(camera)} --ros-args -r {q(camera + ":=/drone/camera/image_raw")}')
            if not args.sem_yolo:
                iniciar('yolo', ros + f'exec {q(str(yolo))} -u segmentacao.py')
            painel = iniciar('controle', ws + f'exec {q(str(controle))} -u controle_teclado.py')
            print('Simulacao iniciada. Aguarde a telemetria no Pygame.', flush=True)
            while painel.poll() is None:
                if painel.poll() is not None:
                    break
                verificar(excluir='controle')
                time.sleep(0.5)
            if painel.returncode == 42:
                print('Reiniciando todos os componentes SITL...', flush=True)
                parar()
                processos.clear()
                ciclo += 1
                continue
            if painel.returncode:
                raise RuntimeError(f'Controle encerrou com codigo {painel.returncode}. Veja controle.log.')
            break
    except KeyboardInterrupt:
        print('\nEncerramento solicitado (somente simulacao SITL).')
    except (RuntimeError, OSError) as erro:
        print(f'Erro: {erro}')
        return 1
    finally:
        parar()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
