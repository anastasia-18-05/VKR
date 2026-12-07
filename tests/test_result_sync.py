"""VM download/archive checks with local fixtures; no network or model execution."""
import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('vkr_vm', ROOT / 'vm.py')
vm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vm)
RUN = 'gbm_table9_0123456789abcdef'


class ResultSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.local = self.root / 'local'
        self.remote = self.root / 'remote'
        self.local.mkdir()
        self.remote.mkdir()
        self.files = {
            'training_status.json': b'{"status":"complete"}',
            'metrics_runs.csv': b'seed,value\n42,0.12\n',
            'table9.csv': b'quantity,mean\nprice,0.12\n',
            'article_comparison.csv': b'quantity,current\nprice,0.12\n',
            'sigma_0.150/seed_42/best_model.pt': b'opaque weights\x00\xff',
            'sigma_0.150/seed_42/complete.json': b'{}',
        }
        for name, data in self.files.items():
            path = self.remote / 'outputs' / RUN / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.addCleanup(patch.stopall)
        patch.object(vm, 'ROOT', self.local).start()
        self.ssh = patch.object(vm, 'remote', side_effect=self.manifest).start()
        self.rsync = patch.object(vm.subprocess, 'run', side_effect=self.copy).start()

    def manifest(self, ip, code):
        """Run only the actual manifest reader against an isolated temporary tree."""
        destinations = {'/content/VKR/outputs': str(self.remote / 'outputs'),
                        '/content/outputs': str(self.remote / 'legacy_outputs')}
        class LocalPaths(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, str) and node.value in destinations:
                    node.value = destinations[node.value]
                return node
        tree = LocalPaths().visit(ast.parse(code))
        output = io.StringIO()
        with redirect_stdout(output):
            exec(compile(tree, 'manifest fixture', 'exec'), {})
        return output.getvalue()

    def copy(self, command, **kwargs):
        self.assertEqual(command[0], 'rsync')
        source = Path(command[-2].split(':', 1)[1])
        target = Path(command[-1])
        shutil.copytree(source, target, dirs_exist_ok=True)
        return subprocess.CompletedProcess(command, 0)

    def download(self):
        with redirect_stdout(io.StringIO()):
            vm.download_results('fixture-host')

    def archive(self):
        return next((self.local / 'archive').glob('*.zip'))

    def test_roundtrip_keeps_working_files_and_one_verified_archive(self):
        self.download()
        for name, data in self.files.items():
            self.assertEqual((self.local / 'outputs' / RUN / name).read_bytes(), data)
        with ZipFile(self.archive()) as bundle:
            receipt = json.loads(bundle.read('download_verified.json'))
            for name, digest in receipt[0]['files'].items():
                data = bundle.read(f'1/{RUN}/{name}')
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
                self.assertEqual(data, self.files[name])
        self.assertEqual(list((self.local / 'downloads_from_vm').iterdir()), [])

    def test_corrupt_transfer_is_rejected_before_import(self):
        copy = self.copy
        def corrupt(command, **kwargs):
            result = copy(command, **kwargs)
            (Path(command[-1]) / 'metrics_runs.csv').write_bytes(b'corrupt')
            return result
        self.rsync.side_effect = corrupt
        with self.assertRaisesRegex(RuntimeError, 'SHA-256'):
            self.download()
        self.assertFalse((self.local / 'outputs' / RUN).exists())
        self.assertFalse((self.local / 'archive').exists())
        self.assertTrue(list((self.local / 'downloads_from_vm').rglob('metrics_runs.csv')))

    def test_conflicting_study_stays_whole_in_archive(self):
        local = self.local / 'outputs' / RUN
        local.mkdir(parents=True)
        (local / 'metrics_runs.csv').write_bytes(b'accepted old result')
        self.download()
        self.assertEqual((local / 'metrics_runs.csv').read_bytes(), b'accepted old result')
        self.assertFalse((local / 'sigma_0.150').exists())
        with ZipFile(self.archive()) as bundle:
            for name, data in self.files.items():
                self.assertEqual(bundle.read(f'1/{RUN}/{name}'), data)

    def test_repeated_download_never_replaces_existing_results(self):
        self.download()
        paths = list((self.local / 'outputs').rglob('*'))
        original = {p: p.stat().st_mtime_ns for p in paths if p.is_file()}
        self.download()
        self.assertEqual(original, {p: p.stat().st_mtime_ns for p in original})
        self.assertEqual(len(list((self.local / 'archive').glob('*.zip'))), 2)

    def test_incomplete_study_is_not_downloaded(self):
        (self.remote / 'outputs' / RUN / 'article_comparison.csv').unlink()
        self.download()
        self.rsync.assert_not_called()
        self.assertEqual(list(self.local.iterdir()), [])

    def test_archive_failure_preserves_unpacked_copy(self):
        stage = self.local / 'downloads_from_vm' / 'fixture'
        stage.mkdir(parents=True)
        (stage / 'weights.pt').write_bytes(b'opaque weights')
        def corrupt_read(path, mode='r', **kwargs):
            archive = ZipFile(path, mode, **kwargs)
            if mode == 'r':
                archive.read = lambda name: b'corrupt archive'
            return archive
        with patch.object(vm, 'ZipFile', side_effect=corrupt_read), self.assertRaisesRegex(RuntimeError, 'Archive verification'):
            vm.archive_download(stage)
        self.assertEqual((stage / 'weights.pt').read_bytes(), b'opaque weights')
        self.assertEqual(list((self.local / 'archive').glob('*.zip')), [])

    def test_progress_has_no_cleanup_and_notebook_path_exists(self):
        tree = ast.parse((ROOT / 'vm.py').read_text())
        progress = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                        and isinstance(n.value, str) and 'by_lmbd = {}' in n.value)
        for node in ast.walk(ast.parse(progress)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, {'unlink', 'rmtree', 'remove', 'rmdir'})
        self.assertTrue((ROOT / 'ipynb/01_finn_gbm.ipynb').is_file())
        self.assertIn("'ipynb/01_finn_gbm.ipynb'", (ROOT / 'vm.py').read_text())
        self.assertIn("'01_finn_gbm.ipynb'", (ROOT / 'vscode_kernel/extension.js').read_text())


class SourceSyncTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.local = Path(temporary.name) / 'local'
        self.remote = Path(temporary.name) / 'remote'
        self.files = ['PY/finn_common.py', 'PY/01_finn_gbm_train.py', 'PY/paper_benchmarks.json',
                      'ipynb/01_finn_gbm.ipynb', 'ipynb/02_finn_merton.ipynb',
                      'ipynb/03_finn_merton_gamma.ipynb',
                      'requirements.txt', 'setup_vm.sh', 'vm_job.py']
        for name in self.files:
            path = self.local / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        self.addCleanup(patch.stopall)
        patch.object(vm, 'ROOT', self.local).start()
        patch.object(vm, 'remote', side_effect=self.execute_remote).start()
        self.transfer = patch.object(vm.subprocess, 'run', side_effect=self.copy).start()

    def execute_remote(self, ip, code, data=None):
        remote_root = str(self.remote)
        class LocalPaths(ast.NodeTransformer):
            def visit_Constant(self, node):
                if node.value == '/content/VKR':
                    node.value = remote_root
                return node
        tree = LocalPaths().visit(ast.parse(code))
        output = io.StringIO()
        with redirect_stdout(output), patch('sys.stdin', io.StringIO(data or '')):
            exec(compile(tree, 'source sync fixture', 'exec'), {})
        return output.getvalue()

    def copy(self, command, **kwargs):
        start = command.index('-e') + 2 if command[0] == 'rsync' else 5
        destination = self.remote / Path(command[-1].split(':', 1)[1]).relative_to('/content/VKR')
        for source in command[start:-1]:
            shutil.copy2(source, destination)
        return subprocess.CompletedProcess(command, 0)

    def test_fresh_vm_receives_all_notebooks_and_modules(self):
        with redirect_stdout(io.StringIO()):
            vm.sync_sources('fixture-host')
        for name in self.files:
            self.assertEqual((self.remote / name).read_bytes(), (self.local / name).read_bytes())
        self.assertEqual(list((self.remote / 'outputs').iterdir()), [])

    def test_corrupted_notebook_transfer_fails_hash_verification(self):
        def corrupt(command, **kwargs):
            result = self.copy(command, **kwargs)
            if command[-1].endswith('/ipynb/'):
                (self.remote / 'ipynb/01_finn_gbm.ipynb').write_text('corrupt')
            return result
        self.transfer.side_effect = corrupt
        with self.assertRaisesRegex(RuntimeError, 'SHA-256'):
            vm.sync_sources('fixture-host')


class CloudRetryTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.call = patch.object(vm.subprocess, 'check_output').start()
        self.sleep = patch.object(vm.time, 'sleep').start()
        patch('sys.stdout', new=io.StringIO()).start()
        patch('sys.stderr', new=io.StringIO()).start()

    def failure(self, message):
        return subprocess.CalledProcessError(1, ['yc'], stderr=message)

    def test_sdk_connection_timeout_then_success(self):
        self.call.side_effect = [self.failure('failed to initialize SDK: code = DeadlineExceeded'),
                                 '{"status":"RUNNING"}']
        self.assertEqual(vm.yc('compute', 'instance', 'get', 'fixture'), {'status': 'RUNNING'})
        self.assertEqual(self.call.call_count, 2)
        self.sleep.assert_called_once_with(2)

    def test_mutation_can_retry_only_if_sdk_initialization_failed(self):
        self.call.side_effect = [self.failure('failed to initialize SDK: code = Unavailable'), '{}']
        self.assertEqual(vm.yc('compute', 'instance', 'start', 'fixture'), {})
        self.assertEqual(self.call.call_count, 2)

    def test_mutation_timeout_after_request_is_not_replayed(self):
        self.call.side_effect = self.failure('rpc error: code = DeadlineExceeded')
        with self.assertRaises(subprocess.CalledProcessError):
            vm.yc('vpc', 'security-group', 'update-rules', 'fixture')
        self.assertEqual(self.call.call_count, 1)
        self.sleep.assert_not_called()

    def test_permission_error_is_not_retried(self):
        self.call.side_effect = self.failure('rpc error: code = PermissionDenied')
        with self.assertRaises(subprocess.CalledProcessError):
            vm.yc('vpc', 'security-group', 'get', 'fixture')
        self.assertEqual(self.call.call_count, 1)
        self.sleep.assert_not_called()

    def test_reads_stop_after_three_failed_attempts(self):
        self.call.side_effect = self.failure('rpc error: code = Unavailable')
        with self.assertRaises(subprocess.CalledProcessError):
            vm.yc('vpc', 'security-group', 'get', 'fixture')
        self.assertEqual(self.call.call_count, 3)
        self.assertEqual([call.args for call in self.sleep.call_args_list], [(2,), (4,)])


if __name__ == '__main__':
    unittest.main()
