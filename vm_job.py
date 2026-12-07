"""Run one explicitly requested script on the VM and keep its exit status."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    path = Path(sys.argv[1])
    state = json.loads(path.read_text())
    state.update(status='running', pid=os.getpid(), started=time.time())

    def save():
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(path)

    cancelled = False

    def terminate(signum, frame):
        nonlocal cancelled
        cancelled = True
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.killpg(os.getpgrp(), signal.SIGTERM)

    signal.signal(signal.SIGTERM, terminate)
    save()
    try:
        environment = dict(os.environ, PYTHONUNBUFFERED='1')
        code = subprocess.call(state['command'], cwd=state['cwd'], env=environment,
                               stdin=subprocess.DEVNULL)
        state.update(returncode=code, status='cancelled' if cancelled else ('complete' if code == 0 else 'failed'))
    except BaseException as error:
        state.update(status='failed', error=str(error))
        raise
    finally:
        state['elapsed_seconds'] = round(time.time() - state['started'], 1)
        save()


if __name__ == '__main__':
    main()
