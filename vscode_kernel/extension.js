const vscode = require('vscode');
const fs = require('fs');
const path = require('path');
const os = require('os');

exports.activate = async function (context) {
    const folder = vscode.workspace.workspaceFolders?.find(folder =>
        fs.existsSync(path.join(folder.uri.fsPath, 'VKR', 'vm.py')));
    if (!folder) return;
    const root = folder.uri.fsPath;
    const directory = path.join(root, 'VKR', '.vm_notebook');
    const requestPath = path.join(directory, 'connection.json');
    const statusPath = path.join(directory, 'status.json');
    let busy = false;
    let lastRequest;
    const status = (request, value) => fs.writeFileSync(statusPath,
        JSON.stringify({request: request.request, ...value}, null, 2), {mode: 0o600});
    async function connect() {
        if (busy || !fs.existsSync(requestPath)) return;
        const request = JSON.parse(fs.readFileSync(requestPath, 'utf8'));
        if (request.request === lastRequest) return;
        busy = true;
        lastRequest = request.request;
        try {
            const notebookPath = path.join(root, 'VKR', 'ipynb', '01_finn_gbm.ipynb');
            if (request.notebook !== notebookPath || request.kernel !== 'vkr-t4') {
                throw new Error('Unexpected notebook or kernel');
            }
            const url = new URL(request.url);
            if (url.hostname !== '127.0.0.1' || url.port !== '8888') {
                throw new Error('Expected the local SSH tunnel on port 8888');
            }
            status(request, {status: 'selecting'});
            const extension = vscode.extensions.getExtension('ms-toolsai.jupyter');
            const api = await extension.activate();
            await api.ready;
            await vscode.commands.executeCommand('jupyter.selectjupyteruri', vscode.Uri.parse(request.url));
            const cachePath = path.join(os.homedir(), 'Library', 'Application Support', 'Code',
                'User', 'globalStorage', 'ms-toolsai.jupyter', 'remoteKernelSpecCache.json');
            const deadline = Date.now() + 90000;
            let selected;
            while (Date.now() < deadline && !selected) {
                let entries = [];
                if (fs.existsSync(cachePath)) {
                    entries = Object.values(JSON.parse(fs.readFileSync(cachePath, 'utf8')).data || {}).flat();
                }
                const candidates = entries.filter(item => item.kind === 'startUsingRemoteKernelSpec'
                    && item.kernelSpec?.name === request.kernel
                    && new URL(item.baseUrl).origin === url.origin);
                for (const candidate of candidates) {
                    try {
                        const notebook = await api.openNotebook(vscode.Uri.file(notebookPath), candidate.id);
                        selected = {notebook, candidate};
                        break;
                    } catch (error) {
                        if (!String(error.message).includes('not found')) throw error;
                    }
                }
                if (!selected) await new Promise(resolve => setTimeout(resolve, 1000));
            }
            if (!selected) throw new Error('Remote vkr-t4 kernel was not discovered within 90 seconds');
            // Selecting and saving the controller never runs notebook cells.
            await selected.notebook.save();
            status(request, {status: 'selected', notebook: notebookPath,
                kernel: request.kernel, controller: selected.candidate.id,
                label: selected.candidate.kernelSpec.display_name});
        } catch (error) {
            // Never include the server URL or its authentication token in status/logs.
            status(request, {status: 'failed', error: String(error.message).replace(/token=[^&\s]+/g, 'token=<private>')});
        } finally {
            busy = false;
        }
    }
    const watcher = vscode.workspace.createFileSystemWatcher(
        new vscode.RelativePattern(folder, 'VKR/.vm_notebook/connection.json'));
    context.subscriptions.push(watcher, watcher.onDidCreate(connect), watcher.onDidChange(connect));
    await connect();
};
