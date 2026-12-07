"""Manage the existing VM and run VKR/PY scripts remotely. Standard library only."""
import argparse
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.parse
import uuid
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
REMOTE = '/content/VKR'
PYTHON = '/home/yc-user/.venvs/vkr/bin/python'
INSTANCE = 'fhmd3724mjutf2m5n405'
FOLDER = 'b1g998bjgasbfgi6hqsv'
GROUP = 'enp18qcji5i1tv6hc4o1'
YC = str(Path.home() / 'yandex-cloud/bin/yc')
KEY = str(Path.home() / '.ssh/id_ed25519_yc_cv')
SOCKET = str(Path(tempfile.gettempdir()) / 'vkr-vm.sock')


def yc(*args):
    command = [YC, *args, '--folder-id', FOLDER, '--format', 'json']
    for attempt in range(3):
        try:
            value = subprocess.check_output(command, text=True, stderr=subprocess.PIPE)
            return json.loads(value) if value.strip() else None
        except subprocess.CalledProcessError as error:
            message = error.stderr or ''
            transient = any(code in message for code in ('DeadlineExceeded', 'Unavailable'))
            # Initialization failed before the service request; reads are also safe to repeat.
            retryable = 'failed to initialize SDK' in message or args[2:3] in (('get',), ('list',))
            if not transient or not retryable or attempt == 2:
                print(message, end='', file=sys.stderr)
                raise
            delay = 2 ** (attempt + 1)
            print(f'API Yandex Cloud временно недоступен; повтор {attempt + 2}/3 через {delay} с.', flush=True)
            time.sleep(delay)


def ssh_options():
    return ['ssh', '-i', KEY, '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=accept-new',
            '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3',
            '-S', SOCKET, '-o', 'ControlMaster=auto', '-o', 'ControlPersist=yes']


def remote(ip, code, data=None, timeout=None):
    command = 'python3 -c ' + shlex.quote(code)
    return subprocess.check_output(ssh_options() + [f'yc-user@{ip}', command],
                                   input=data, text=True, timeout=timeout)


def _fetch_ipv4_via_interface(interface):
    for url in ('https://api.ipify.org', 'https://ipv4.icanhazip.com'):
        try:
            raw = subprocess.check_output(
                ['curl', '--interface', interface, '-4', '-s', '--max-time', '4', url],
                stderr=subprocess.DEVNULL, text=True, timeout=6
            ).strip()
            ip = ipaddress.IPv4Address(raw)
            return str(ipaddress.IPv4Network(f'{ip}/24', strict=False))
        except Exception:
            continue
    return None


def _fetch_yandex_ipv4():
    """Detect the public IPv4 as seen by Yandex (handles split-route / multi-exit VPNs)."""
    try:
        req = urllib.request.Request('https://yandex.ru/internet', headers={'User-Agent': 'curl/8.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            body = response.read().decode('utf-8', errors='replace')
        for match in re.findall(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', body):
            try:
                ip = ipaddress.IPv4Address(match)
            except ValueError:
                continue
            if ip.is_global:
                return str(ipaddress.IPv4Network(f'{ip}/24', strict=False))
    except Exception:
        pass
    return None


def current_public_cidrs():
    urls = (
        'https://api.ipify.org',
        'https://ipv4.icanhazip.com',
        'https://ifconfig.me/ip',
        'https://checkip.amazonaws.com',
    )
    cidrs = []
    errors = []
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'curl/8.0'})
            with urllib.request.urlopen(req, timeout=5) as response:
                raw = response.read().decode('utf-8', errors='replace').strip()
            ip = ipaddress.IPv4Address(raw)
            cidrs.append(str(ipaddress.IPv4Network(f'{ip}/24', strict=False)))
            break
        except Exception as err:
            errors.append(f'{url}: {err}')
    # Detect both Yandex-routed VPN exit IP and direct Wi-Fi (en0) IP for split-tunnel VPNs.
    for extra in (_fetch_yandex_ipv4(), _fetch_ipv4_via_interface('en0')):
        if extra and extra not in cidrs:
            cidrs.append(extra)
    if not cidrs:
        raise SystemExit('Не удалось определить текущий внешний IPv4:\n' + '\n'.join(errors))
    return sorted(set(cidrs))


def allow_current_ip():
    cidrs = current_public_cidrs()
    group = yc('vpc', 'security-group', 'get', GROUP)
    rules = [r for r in group.get('rules', []) if r.get('direction') == 'INGRESS'
             and r.get('protocol_name') == 'TCP'
             and r.get('ports', {}).get('from_port') == '22'
             and r.get('ports', {}).get('to_port') == '22']
    existing_cidrs = sorted({c for r in rules for c in r.get('cidr_blocks', {}).get('v4_cidr_blocks', [])})
    if existing_cidrs != cidrs:
        args = ['vpc', 'security-group', 'update-rules', GROUP]
        for rule in rules:
            args += ['--delete-rule-id', rule['id']]
        for cidr in cidrs:
            args += ['--add-rule', f'direction=ingress,port=22,protocol=tcp,v4-cidrs={cidr},description=vkr-client-ssh']
        yc(*args)
    print(f'SSH-правило в группе безопасности обновлено для {", ".join(cidrs)}.', flush=True)


def close_control_socket():
    """Close and remove any existing SSH ControlMaster socket."""
    sock = Path(SOCKET)
    if sock.exists():
        subprocess.run(['ssh', '-S', SOCKET, '-O', 'exit', 'yc-user@localhost'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        subprocess.run(['pkill', '-f', SOCKET], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            sock.unlink()
        except OSError:
            pass


def cleanup_stale_connections():
    """Remove dead sockets and orphaned multiplex masters before connecting."""
    sock = Path(SOCKET)
    if sock.exists():
        res = subprocess.run(['ssh', '-S', SOCKET, '-O', 'check', 'yc-user@localhost'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode != 0:
            close_control_socket()


def refresh_public_ip():
    """Replace the VM's ephemeral one-to-one NAT IPv4 without rebooting."""
    close_control_socket()
    yc('compute', 'instance', 'remove-one-to-one-nat', INSTANCE, '--network-interface-index', '0')
    vm = yc('compute', 'instance', 'add-one-to-one-nat', INSTANCE, '--network-interface-index', '0')
    return vm['network_interfaces'][0]['primary_v4_address']['one_to_one_nat']['address']


def connect():
    cleanup_stale_connections()
    vm = yc('compute', 'instance', 'get', INSTANCE)
    just_started = False
    if vm['status'] == 'STOPPED':
        close_control_socket()
        print('Запускаю существующую ВМ; время работы ВМ оплачивается.', flush=True)
        yc('compute', 'instance', 'start', INSTANCE)
        vm = yc('compute', 'instance', 'get', INSTANCE)
        just_started = True
    if vm['status'] != 'RUNNING':
        raise SystemExit('ВМ пока в состоянии ' + vm['status'] + '; повторите команду после завершения операции.')
    ip = vm['network_interfaces'][0]['primary_v4_address']['one_to_one_nat']['address']
    allow_current_ip()
    if just_started:
        print('Ожидаю инициализацию SSH-сервера на ВМ...', flush=True)
        time.sleep(8)
    max_rotations = 2
    for rotation in range(max_rotations + 1):
        max_attempts = (6 if just_started else 3) if rotation == 0 else 3
        delay = 5 if (just_started and rotation == 0) else 2
        for attempt in range(1, max_attempts + 1):
            try:
                remote(ip, 'print("SSH OK")', timeout=15)
                return ip
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                close_control_socket()
                if attempt < max_attempts:
                    print(f'SSH пока не отвечает (попытка {attempt}/{max_attempts}), жду {delay} с...', flush=True)
                    time.sleep(delay)
                elif rotation < max_rotations:
                    print(f'Внешний IP {ip} не отвечает по SSH; перевыдаю эфемерный IP ВМ ({rotation + 1}/{max_rotations})...', flush=True)
                    ip = refresh_public_ip()
                    print(f'Новый внешний IP ВМ: {ip}.', flush=True)
                    allow_current_ip()
                    time.sleep(2)
                else:
                    raise


def sync_sources(ip):
    remote(ip, "from pathlib import Path; p=Path('/content/VKR'); "
               "[(p/name).mkdir(parents=True,exist_ok=True) for name in ('PY','ipynb','outputs')]")
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    transport = shlex.join(ssh_options())
    sources = [*sorted((ROOT / 'PY').glob('*.py')),
               *sorted((ROOT / 'PY').glob('*.json')),
               *sorted((ROOT / 'ipynb').glob('0[123]_finn*.ipynb'))]
    for folder in ('PY', 'ipynb'):
        subprocess.run(['rsync', '-azc', '--backup',
                        '--backup-dir=' + REMOTE + '/.source_history/' + stamp + '/' + folder,
                        '-e', transport, *(str(p) for p in sources if p.parent.name == folder),
                        f'yc-user@{ip}:{REMOTE}/{folder}/'], check=True)
    subprocess.run(['scp', '-i', KEY, '-o', 'ControlPath=' + SOCKET,
                    str(ROOT / 'requirements.txt'), str(ROOT / 'setup_vm.sh'), str(ROOT / 'vm_job.py'),
                    f'yc-user@{ip}:{REMOTE}/'], check=True)
    expected = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    actual = json.loads(remote(ip,
        "from pathlib import Path; import hashlib,json,sys; root=Path('/content/VKR'); "
        "print(json.dumps({name:hashlib.sha256((root/name).read_bytes()).hexdigest() "
        "for name in json.load(sys.stdin)}))", data=json.dumps(list(expected))))
    if any(actual.get(name) != digest for name, digest in expected.items()):
        raise RuntimeError('SHA-256 переданных исходников не совпадает')
    print(f'Переданы и проверены {len(expected)} файлов: Python-модули и рабочие ноутбуки.', flush=True)


def upload(ip, relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or not path.exists():
        raise SystemExit('Путь должен существовать внутри VKR: ' + str(relative))
    rel = path.relative_to(ROOT).as_posix()
    parent = str(Path(rel).parent)
    remote(ip, 'from pathlib import Path; Path(' + repr(REMOTE + '/' + parent) + ').mkdir(parents=True,exist_ok=True)')
    # Existing remote checkpoints/results take precedence; never overwrite them.
    subprocess.run(['rsync', '-az', '--ignore-existing', '-e', shlex.join(ssh_options()),
                    str(path), f'yc-user@{ip}:{REMOTE}/{parent}/'], check=True)
    return rel


def run_script(ip, script, arguments):
    path = (ROOT / script).resolve()
    if not path.is_relative_to(ROOT / 'PY') or not path.is_file() or path.suffix != '.py':
        raise SystemExit('Укажите существующий .py внутри VKR/PY')
    arguments = arguments[1:] if arguments[:1] == ['--'] else arguments
    # Translate local --study paths and upload their existing files without replacing remote results.
    in_studies = False
    for i, argument in enumerate(arguments):
        if argument == '--study':
            in_studies = True
            continue
        if argument.startswith('--'):
            in_studies = False
        if in_studies:
            candidate = (ROOT / argument).resolve()
            if candidate.is_dir() and candidate.is_relative_to(ROOT):
                if not (candidate / 'study.json').is_file():
                    raise SystemExit('В выбранной папке нет study.json: ' + str(candidate))
                rel = candidate.relative_to(ROOT).as_posix()
                exists = remote(ip, 'from pathlib import Path; print(Path(' + repr(REMOTE + '/' + rel) + ').exists())').strip() == 'True'
                if not exists:
                    upload(ip, rel)
                expected = hashlib.sha256((candidate / 'study.json').read_bytes()).hexdigest()
                actual = remote(ip, 'from pathlib import Path; import hashlib; print(hashlib.sha256(Path(' + repr(REMOTE + '/' + rel + '/study.json') + ').read_bytes()).hexdigest())').strip()
                if actual != expected:
                    raise SystemExit('study.json на ВМ отличается от локального; существующая серия не перезаписана.')
                arguments[i] = rel
    job = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:6]
    request = {'job': job, 'script': path.relative_to(ROOT).as_posix(), 'args': arguments}
    launch = '''import hashlib,json,shutil,subprocess,sys
from pathlib import Path
r=json.load(sys.stdin); root=Path('/content/VKR'); job=root/'.vm_jobs'/r['job']; job.mkdir(parents=True)
shutil.copytree(root/'PY',job/'source'/'PY')
shutil.copy2(root/'vm_job.py',job/'runner.py')
script=job/'source'/r['script']; log=job/'output.log'
state={'id':r['job'],'status':'starting','cwd':str(root),'script':r['script'],'args':r['args'],'source_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'command':['/home/yc-user/.venvs/vkr/bin/python','-u',str(script),*r['args']]}
state_path=job/'job.json'; state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2))
with log.open('ab') as f:
 p=subprocess.Popen(['/home/yc-user/.venvs/vkr/bin/python',str(job/'runner.py'),str(state_path)],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'job':r['job'],'pid':p.pid,'log':str(log)}))
'''
    result = json.loads(remote(ip, launch, json.dumps(request)))
    print('Задача на ВМ:', result['job'])
    print('Лог:', result['log'])
    print('Просмотр: python3 ' + str(Path(__file__).resolve()) + ' logs ' + result['job'] + ' --follow')


def job_id(value):
    if not re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{6}', value):
        raise argparse.ArgumentTypeError('Некорректный ID задачи')
    return value


def connect_notebook(ip, copy_url=False):
    """Expose the loopback-only Jupyter server and ask the current editor to select VKR."""
    kernel_setup = '''from pathlib import Path
import importlib.util,json,subprocess
python='/home/yc-user/.venvs/vkr/bin/python'
if subprocess.call([python,'-c','import ipykernel'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL):
 subprocess.run([python,'-m','pip','install','--quiet','ipykernel'],check=True)
if subprocess.call([python,'-c','import tensorboard'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL):
 subprocess.run([python,'-m','pip','install','--quiet','tensorboard'],check=True)
subprocess.run([python,'-m','ipykernel','install','--user','--name','vkr-t4','--display-name','Python (VKR, Yandex T4)'],check=True,stdout=subprocess.DEVNULL)
p=Path.home()/'.local/share/jupyter/kernels/vkr-t4/kernel.json'
s=json.loads(p.read_text()); s['env']={'PYTHONPATH':'/content/VKR/PY','IPYTHONDIR':str(Path.home()/'.ipython-vkr')}
p.write_text(json.dumps(s,indent=2)+'\\n')
startup=Path.home()/'.ipython-vkr/profile_default/startup'; startup.mkdir(parents=True,exist_ok=True)
(startup/'00-vkr-project.py').write_text("import os\\nos.chdir('/content/VKR')\\n")
'''
    remote(ip, kernel_setup)
    server_code = '''import json,subprocess
s=subprocess.check_output(['/home/yc-user/.venvs/cv-dz3/bin/jupyter','server','list','--json'],text=True)
print(json.dumps([json.loads(line) for line in s.splitlines() if line.strip()][0]))
'''
    server = json.loads(remote(ip, server_code))
    query = urllib.parse.urlencode({'token': server['token']})
    api_url = 'http://127.0.0.1:8888/api/kernelspecs?' + query
    try:
        with urllib.request.urlopen(api_url, timeout=3) as response:
            kernels = json.load(response)['kernelspecs']
    except OSError:
        forwarding = ['-L', '127.0.0.1:8888:127.0.0.1:8888', f'yc-user@{ip}']
        # A tunnel to the VM's previous address can still own the local port after a restart.
        for socket in (SOCKET, str(Path(tempfile.gettempdir()) / f'cv-dz3-{os.getuid()}.sock')):
            if Path(socket).exists():
                subprocess.run(['ssh', '-S', socket, '-O', 'cancel', *forwarding],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        subprocess.run(['ssh', '-S', SOCKET, '-O', 'forward', *forwarding], check=True)
        with urllib.request.urlopen(api_url, timeout=15) as response:
            kernels = json.load(response)['kernelspecs']
    tb_forwarding = ['-L', '127.0.0.1:6006:127.0.0.1:6006', f'yc-user@{ip}']
    for socket in (SOCKET, str(Path(tempfile.gettempdir()) / f'cv-dz3-{os.getuid()}.sock')):
        if Path(socket).exists():
            subprocess.run(['ssh', '-S', socket, '-O', 'cancel', *tb_forwarding],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    tb_res = subprocess.run(['ssh', '-S', SOCKET, '-O', 'forward', *tb_forwarding],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if tb_res.returncode != 0:
        print('Предупреждение: не удалось пробросить порт 6006 для TensorBoard (порт занят локально).', flush=True)
    if kernels.get('vkr-t4', {}).get('spec', {}).get('argv', [None])[0] != PYTHON:
        raise SystemExit('Удалённое ядро VKR не найдено или использует другой Python.')
    connection_url = 'http://127.0.0.1:8888/?' + query
    if copy_url:
        subprocess.run(['pbcopy'], input=connection_url, text=True, check=True)
        print('URL Jupyter скопирован в буфер обмена. В текущем VS Code выберите Existing Jupyter Server и вставьте его.')
        print('Затем выберите Python (VKR, Yandex T4). Ячейки не запускались; ВМ включена.')
        return
    directory = ROOT / '.vm_notebook'
    directory.mkdir(mode=0o700, exist_ok=True)
    request = {'request': uuid.uuid4().hex, 'url': connection_url,
               'kernel': 'vkr-t4', 'notebook': str(ROOT / 'ipynb/01_finn_gbm.ipynb')}
    connection = directory / 'connection.json'
    temporary = directory / 'connection.tmp'
    temporary.write_text(json.dumps(request) + '\n')
    temporary.chmod(0o600)
    temporary.replace(connection)
    print('SSH-туннель и ядро Python (VKR, Yandex T4) готовы. Ожидаю выбор ядра в текущем VS Code.', flush=True)
    for _ in range(100):
        state_path = directory / 'status.json'
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get('request') == request['request']:
                if state['status'] == 'selected':
                    print('01_finn_gbm.ipynb: выбрано облачное ядро', state['label'])
                    print('Ячейки и обучение не запускались. ВМ оставлена включённой.')
                    return
                if state['status'] == 'failed':
                    raise SystemExit('Не удалось выбрать ядро в VS Code: ' + state['error'])
        time.sleep(1)
    raise SystemExit('Ядро на ВМ готово, но VS Code не подтвердил выбор. Проверьте расширение VKR Cloud Kernel.')


def archive_download(directory):
    """Keep the verified download as one ZIP, including its provenance receipt."""
    archive = ROOT / 'archive' / f'downloads_{directory.name}.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix('.zip.tmp')
    hashes = {}
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for path in sorted(p for p in directory.rglob('*') if p.is_file()):
            name = path.relative_to(directory).as_posix()
            data = path.read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            bundle.writestr(name, data)
    with ZipFile(temporary) as bundle:
        for name, digest in hashes.items():
            if hashlib.sha256(bundle.read(name)).hexdigest() != digest:
                raise RuntimeError('Archive verification failed: ' + name)
    temporary.replace(archive)
    shutil.rmtree(directory)
    return archive


def download_results(ip):
    manifest_code = '''from pathlib import Path
import hashlib,json,re
items=[]
for root in [Path('/content/VKR/outputs'),Path('/content/outputs')]:
 if not root.is_dir(): continue
 for study in sorted(root.iterdir()):
  if not study.is_dir() or not re.fullmatch(r'(gbm_table9|merton_call|merton_gamma_call|merton_hedge_step)_[a-f0-9]+',study.name): continue
  status=study/'training_status.json'
  if not status.exists() or json.loads(status.read_text()).get('status')!='complete': continue
  if study.name.startswith('gbm_table9_') and not all((study/name).exists() for name in ['metrics_runs.csv','table9.csv','article_comparison.csv']): continue
  files={}
  for p in study.rglob('*'):
   if p.is_file() and not p.is_symlink():
    if not p.resolve().is_relative_to(study.resolve()): raise ValueError('Path outside study')
    files[p.relative_to(study).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
  items.append({'path':str(study),'name':study.name,'files':files})
print(json.dumps(items))
'''
    items = json.loads(remote(ip, manifest_code))
    if not items:
        print('Нет завершённых серий, готовых к выгрузке. GBM передаётся после обучения и итоговой оценки.')
        return
    destination = ROOT / 'downloads_from_vm' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination.mkdir(parents=True)
    imported, conflicts = 0, 0
    # Separate source roots also stay separate if they contain studies with the same name.
    for number, item in enumerate(items, 1):
        target = destination / str(number) / item['name']
        target.mkdir(parents=True)
        subprocess.run(['rsync', '-az', '-e', shlex.join(ssh_options()),
                        f'yc-user@{ip}:{item["path"]}/', str(target) + '/'], check=True)
        for name, digest in item['files'].items():
            file = (target / name).resolve()
            if not file.is_relative_to(target.resolve()) or not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                raise RuntimeError('Не совпал SHA-256 скачанного файла: ' + name)
        local = ROOT / 'outputs' / item['name']
        local_files = {name: (local / name).resolve() for name in item['files']}
        if any(not file.is_relative_to((ROOT / 'outputs').resolve()) for file in local_files.values()):
            raise RuntimeError('Локальный путь результатов выходит за outputs')
        # A conflicting study is kept entirely separate: never combine metrics from one
        # execution with checkpoint bytes from another execution with the same folder name.
        if any(file.exists() and (not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != item['files'][name])
               for name, file in local_files.items()):
            conflicts += 1
            continue
        for name in sorted(item['files'], key=lambda name: Path(name).name in ('complete.json', 'training_status.json')):
            file = local_files[name]
            if not file.exists():
                file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target / name, file)
                if hashlib.sha256(file.read_bytes()).hexdigest() != item['files'][name]:
                    raise RuntimeError('Не прошла проверка локальной копии: ' + name)
                imported += 1
    (destination / 'download_verified.json').write_text(json.dumps(items, ensure_ascii=False, indent=2) + '\n')
    archive = archive_download(destination)
    print('Скачано и проверено серий:', len(items))
    print('Рабочие результаты:', ROOT / 'outputs')
    print('Архив скачанной копии:', archive)
    print('Новых файлов добавлено в VKR/outputs:', imported)
    print('Существующие файлы и принятые архивы не перезаписаны.')
    if conflicts:
        print('Серий с отличиями:', conflicts, '— их входящие версии сохранены в ZIP отдельно от outputs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ['start', 'setup', 'sync', 'status', 'stop', 'jobs', 'progress', 'download', 'notebook', 'url']:
        actions.add_parser(action)
    p = actions.add_parser('upload'); p.add_argument('path')
    p = actions.add_parser('run'); p.add_argument('script'); p.add_argument('arguments', nargs=argparse.REMAINDER)
    p = actions.add_parser('logs'); p.add_argument('job', type=job_id); p.add_argument('--follow', action='store_true')
    options = parser.parse_args()
    if options.action == 'status':
        vm = yc('compute', 'instance', 'get', INSTANCE)
        print(vm['name'], vm['status'])
        return
    if options.action == 'stop':
        vm = yc('compute', 'instance', 'get', INSTANCE)
        if vm['status'] != 'STOPPED':
            yc('compute', 'instance', 'stop', INSTANCE)
        if Path(SOCKET).exists():
            subprocess.run(['ssh', '-S', SOCKET, '-O', 'exit', 'yc-user@localhost'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print('ВМ остановлена. Хранение диска продолжает оплачиваться.')
        return
    if options.action in ('jobs', 'progress'):
        vm = yc('compute', 'instance', 'get', INSTANCE)
        if vm['status'] != 'RUNNING':
            print('ВМ:', vm['status'], '— активных задач на ней сейчас нет.')
            return
    ip = connect()
    if options.action in ('start', 'sync', 'setup', 'run', 'notebook', 'url'):
        sync_sources(ip)
    if options.action == 'setup':
        subprocess.run(ssh_options() + [f'yc-user@{ip}', 'bash /content/VKR/setup_vm.sh'], check=True)
    elif options.action == 'run':
        run_script(ip, options.script, options.arguments)
    elif options.action == 'notebook':
        connect_notebook(ip)
    elif options.action == 'url':
        connect_notebook(ip, copy_url=True)
    elif options.action == 'upload':
        print('Передано:', upload(ip, options.path))
    elif options.action == 'logs':
        command = ['tail', '-n', '40'] + (['-f'] if options.follow else []) + [REMOTE + '/.vm_jobs/' + options.job + '/output.log']
        subprocess.run(ssh_options() + [f'yc-user@{ip}', shlex.join(command)], check=True)
    elif options.action == 'jobs':
        code = '''from pathlib import Path
import json
for p in sorted(Path('/content/VKR/.vm_jobs').glob('*/job.json'))[-10:]:
 s=json.loads(p.read_text()); status=s.get('status')
 if status in ['starting','running']:
  proc=Path('/proc')/str(s.get('pid',0))/'cmdline'
  if not proc.exists() or str(p.parent/'runner.py').encode() not in proc.read_bytes(): status='interrupted'
 print(p.parent.name,status,s.get('returncode',''))
'''
        print(remote(ip, code), end='')
    elif options.action == 'progress':
        code = '''from pathlib import Path
import json, subprocess
root = Path('/content/VKR/outputs')
gbm_studies = sorted(root.glob('gbm_table9_*/study.json'), key=lambda x: x.stat().st_mtime)
if gbm_studies:
 print("=== GBM (Table 9) ===")
 for p in gbm_studies[-3:]:
  d = p.parent
  plan = json.loads(p.read_text())
  cfgs = plan.get('configurations', [])
  expected = len(cfgs)
  c0 = cfgs[0] if cfgs else {}
  n_tr = c0.get('train_paths', 0) * c0.get('transitions_per_path', 0)
  n_va = c0.get('validation_paths', 0) * c0.get('transitions_per_path', 0)
  max_ep = c0.get('epochs', 250)
  trained = len(list(d.glob('*/*/training_summary.json')))
  completed = len(list(d.glob('*/*/complete.json')))
  in_prog = []
  for hist in d.glob('*/*/history.csv'):
   if not (hist.parent / 'training_summary.json').is_file():
    lines = [ln for ln in hist.read_text(encoding='utf-8').splitlines() if ln.strip()]
    if len(lines) > 1:
     try:
      in_prog.append(int(lines[-1].split(',')[0]))
     except ValueError:
      pass
  extra = f", в процессе {len(in_prog)} (эпохи {min(in_prog)}..{max(in_prog)}/{max_ep})" if in_prog else ""
  print(f"{d.name} (train={n_tr}, val={n_va}): обучено {trained:2d}/{expected}, оценено {completed:2d}/{expected}{extra}")
by_lmbd = {}
for p in sorted(root.glob('merton_gamma_call_*/study.json'), key=lambda x: x.stat().st_mtime):
 d = p.parent
 plan = json.loads(p.read_text())
 lmbd = float(plan['configurations'][0]['jump_intensity'])
 trained = len(list(d.glob('*/*/best_model.pt')))
 completed = len(list(d.glob('*/*/complete.json')))
 by_lmbd.setdefault(lmbd, []).append((trained, completed, p.stat().st_mtime, d))
if by_lmbd:
 print("\\n=== Merton Gamma ===")
 for lmbd in sorted(by_lmbd):
  entries = sorted(by_lmbd[lmbd], key=lambda x: (x[1], x[0], x[2]), reverse=True)
  best_tr, best_co, _, best_d = entries[0]
  print(f"lambda={lmbd:<4g} ({best_d.name}): обучено {best_tr:2d}/30, оценено {best_co:2d}/30")
ps = subprocess.check_output(['ps', '-eo', 'pid,etimes,cmd'], text=True)
active = [line for line in ps.splitlines() if ('finn_gbm' in line or 'finn_merton' in line) and 'python' in line]
print("\\nАктивных процессов обучения на ВМ:", len(active))
for line in active[:15]:
 print(" ", line[:110])
'''
        print(remote(ip, code), end='')
    elif options.action == 'download':
        download_results(ip)
    else:
        print('ВМ подключена. Рабочая папка на ВМ:', REMOTE)
        print('Локальные файлы редактируются в:', ROOT)
        print('Для запуска .py используйте команду run; обучение автоматически не запускается.')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit('Команда завершилась с ошибкой; подробности приведены выше. Код: ' + str(error.returncode))
    except KeyboardInterrupt:
        raise SystemExit(130)
