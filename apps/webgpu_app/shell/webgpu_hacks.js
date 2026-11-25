const JS_MAX_TOUCHES = 3;

class WeBIGeoHacks {

  constructor(webgpuCanvas, logWrapper, logElement, spinnerElement, loadingStatusElement) {
    this.logWrapper = logWrapper;
    this.logElement = logElement;
    this.webgpuCanvas = webgpuCanvas;
    this.spinnerElement = spinnerElement;
    this.loadingStatusElement = loadingStatusElement;
    this._readyCallback = null;
    this.busyFolderTags = new Set();

    logWrapper.querySelector('#butclearlog').onclick = () => this.clearLog();
    logWrapper.querySelector('#buthidelog').onclick = () => this.hideLog();
    logWrapper.querySelector('#buttouchemulator').onclick = () => {
      // import touch-emulator.js
      const script = document.createElement('script');
      script.src = 'touch-emulator.js';
      document.head.appendChild(script);
      script.onload = () => { TouchEmulator(); }
      logWrapper.querySelector('#buttouchemulator').style.display = 'none';
    };

    window.addEventListener('keydown', (event) => this.handleKeydownEvent(event));

    // Not implemented with SDL yet. Also maybe there is a better way to handle this. (create SDL events?)
    // webgpuCanvas.addEventListener('mousedown', (event) => this.handleMousedownEvent(event));

    // Prevent right-click context menu
    webgpuCanvas.addEventListener('contextmenu', (event) => { event.preventDefault(); event.stopPropagation(); });
    this.hideLog();
  }

  async handleKeydownEvent(event) {
    // Toggle display of the log by pressing F10
    if (event.key === 'Dead') this.toggleLog();
  }

  async setEminstance(eminstance) {
    this.eminstance = eminstance;
    this.debugBuild = eminstance.hasOwnProperty("getCallStack") || eminstance.hasOwnProperty("getCallstack");
  }

  async checkWebGPU() {
    this.webgpuAvailable = true;
    this.webgpuTimingsAvailable = false;

    if (navigator.gpu === undefined) {
      this.webgpuAvailable = false;
      return;
    }

    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      this.webgpuAvailable = false;
      return;
    }
    let device = null;
    if (adapter.features.has('timestamp-query')) {
      try {
        device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
      } catch (e) {
      }
    }
    if (!device) {
      try {
        device = await adapter.requestDevice();
      } catch (e) {
      }
    }
    if (!device) {
      this.webgpuAvailable = false;
      return;
    }

    if (!device.features.has('timestamp-query'))
      return;

    const commandEncoder = device.createCommandEncoder();
    if (typeof commandEncoder.writeTimestamp === 'undefined')
      return;
    this.webgpuTimingsAvailable = true;
  }

  // Opens the browser picker and resolves with the chosen files, empty if cancelled.
  pickFiles({ accept = '', multiple = false, directory = false } = {}) {
    return new Promise(resolve => {
      const input = document.createElement('input');
      input.type = 'file';
      input.accept = accept;
      input.multiple = multiple;
      input.webkitdirectory = directory;
      input.style.display = 'none';
      const finish = () => { input.remove(); resolve(Array.from(input.files)); };
      input.addEventListener('change', finish);
      input.addEventListener('cancel', finish);
      document.body.appendChild(input);
      input.click();
    });
  }

  // Copies a picked file into MEMFS below dir, keeps subfolders, returns the new path.
  async copyToMemfs(file, dir) {
    const dst = dir + '/' + (file.webkitRelativePath || file.name);
    const data = new Uint8Array(await file.arrayBuffer());
    eminstance.FS.mkdirTree(dst.substring(0, dst.lastIndexOf('/')));
    eminstance.FS.writeFile(dst, data);
    return dst;
  }

  notifyUploaded(path, tag) {
    return eminstance.ccall('global_file_uploaded', null,
      ['string', 'string'], [path, tag], { async: true });
  }

  async uploadFilesWithDialog(filter, tag, multiple) {
    try {
      for (const file of await this.pickFiles({ accept: filter, multiple }))
        await this.notifyUploaded(await this.copyToMemfs(file, '/upload'), tag);
    } catch (e) {
      console.error('file upload failed:', e);
    }
  }

  // Copies a whole local folder with subfolders into MEMFS, then reports the
  // folder root once. Each tag holds one folder, a new pick replaces the old one.
  async uploadFolderWithDialog(tag) {
    const files = await this.pickFiles({ directory: true });
    if (files.length === 0) return;

    if (this.busyFolderTags.has(tag)) {
      console.warn('folder upload still copying, ignored:', tag);
      return;
    }
    this.busyFolderTags.add(tag);
    const dir = '/upload_folders/' + tag;
    try {
      this.removeTree(dir);
      for (const file of files) await this.copyToMemfs(file, dir);
      await this.notifyUploaded(dir + '/' + files[0].webkitRelativePath.split('/')[0], tag);
    } catch (e) {
      console.error('folder upload failed:', e);
      this.removeTree(dir);
    } finally {
      this.busyFolderTags.delete(tag);
    }
  }

  removeTree(path) {
    const FS = eminstance.FS;
    if (!FS.analyzePath(path).exists) return;
    if (!FS.isDir(FS.stat(path).mode)) { FS.unlink(path); return; }
    for (const name of FS.readdir(path))
      if (name !== '.' && name !== '..') this.removeTree(path + '/' + name);
    FS.rmdir(path);
  }

  downloadFile(path, mime) {
    try {
      const data = eminstance.FS.readFile(path);
      const blob = new Blob([data], { type: mime || 'application/octet-stream' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = path.split('/').pop();
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (e) {
      console.error('downloadFile failed:', e);
    }
  }

  onWasmLoaded(readyCallback) {
    this._readyCallback = readyCallback;
  }

  _stripAnsi(text) {
    return text.replace(/\x1b\[\d+m/g, '');
  }

  _fadeOutSpinner(callback) {
    if (!this.spinnerElement) { callback(); return; }
    this.spinnerElement.addEventListener('transitionend', () => callback(), { once: true });
    this.spinnerElement.classList.add('fade-out');
  }

  log(text) {
    if (this.debug) console.log(text);
    if (this.logElement) {
      let htmlText = this.prepareAnsiLogString(text + '\n');
      this.logElement.innerHTML += htmlText;
      this.logElement.scrollTop = this.logElement.scrollHeight; // focus on bottom
    }
    if (this._readyCallback) {
      const isError = text.includes('\x1b[31m') || text.includes('\x1b[33m');
      if (!isError && this.loadingStatusElement) {
        this.loadingStatusElement.textContent = this._stripAnsi(text).trim();
      }
      if (text.includes('webgpu_app ready')) {
        const cb = this._readyCallback;
        this._readyCallback = null;
        setTimeout(() => this._fadeOutSpinner(cb), 1000);
      }
    }
  }

  showLog() { this.logWrapper.style.display = 'block'; }
  hideLog() { this.logWrapper.style.display = 'none'; }

  toggleLog() {
    if (this.logWrapper.style.display === 'none') this.showLog();
    else this.hideLog();
  }
  clearLog() { this.logElement.innerHTML = ''; }

  prepareAnsiLogString(text) {
    const replacementMap = {
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '\n': '<br>',
      ' ': '&nbsp;',
      '\x1b[30m': '<font color="black">',
      '\x1b[31m': '<font color="#ed4e4c">',
      '\x1b[32m': '<font color="green">',
      '\x1b[33m': '<font color="#d2c057">',
      '\x1b[34m': '<font color="#2774f0">',
      '\x1b[35m': '<font color="magenta">',
      '\x1b[36m': '<font color="#12b5cb">',
      '\x1b[37m': '<font color="white">',
      '\x1b[0m': '</font>' // Reset code to close the font tag
    };

    for (const char in replacementMap) {
      if (replacementMap.hasOwnProperty(char)) {
        const replacement = replacementMap[char];
        text = text.split(char).join(replacement);
      }
    }

    return text;
  }

}
