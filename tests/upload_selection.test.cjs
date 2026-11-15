const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const web = path.join(__dirname, '../server/web');
const source = fs.readFileSync(path.join(web, 'app.js'), 'utf8');
const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');

function setup() {
  const elements = new Map(), readers = [], requests = [], timers = new Map();
  let nextTimer = 0;
  function element() {
    const listeners = {};
    return {
      hidden: false, disabled: false, textContent: '', value: '', files: [],
      children: [], classList: { toggle() {} },
      addEventListener(name, callback) { (listeners[name] ||= []).push(callback); },
      emit(name, data = {}) {
        for (const callback of listeners[name] || []) callback({ target: this, preventDefault() {}, ...data });
      },
      pause() {}, load() {}, removeAttribute(name) { delete this[name]; },
      replaceChildren() { this.children = []; },
      append(...children) { this.children.push(...children); },
    };
  }
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) elements.set(id, element());
  elements.get('submit-review').disabled = true;
  const get = id => { assert(elements.has(id), `Unknown HTML id: ${id}`); return elements.get(id); };
  const context = {
    document: { getElementById: get, createElement: element, querySelectorAll: () => [] },
    window: { history: { replaceState() {} } },
    localStorage: { getItem: () => '[]', setItem() {} },
    location: { search: '' }, URLSearchParams,
    URL: { createObjectURL: () => 'blob:preview', revokeObjectURL() {} },
    setTimeout(callback, delay) { const id = ++nextTimer; timers.set(id, { callback, delay }); return id; },
    clearTimeout(id) { timers.delete(id); },
    fetch: async () => ({ ok: true, json: async () => ({ filename: 'clip.mp4', status: 'processing', stage: 'queued', progress: 0 }) }),
    FileReader: class {
      constructor() { readers.push(this); }
      readAsArrayBuffer(bytes) { this.bytes = bytes; }
      abort() { this.aborted = true; this.onloadend?.(); }
      finish() { this.onload?.(); this.onloadend?.(); }
      fail() { this.onerror?.(); this.onloadend?.(); }
    },
    XMLHttpRequest: class {
      constructor() { this.upload = {}; this.headers = {}; requests.push(this); }
      open(method, url) { this.method = method; this.url = url; }
      setRequestHeader(name, value) { this.headers[name] = value; }
      send(file) { if (context.sendThrows) throw new Error('unreadable'); this.file = file; }
    },
  };
  // Embedded hosts may already define global names such as history and $.
  vm.createContext(context);
  vm.runInContext('let history = "host"; const $ = "host";', context);
  vm.runInContext(source, context);
  return {
    get, readers, requests, timers, context,
    choose(file, event = 'change') { get('video-file').files = file ? [file] : []; get('video-file').emit(event); },
    ready(file = clip()) { this.choose(file); readers.at(-1).finish(); return file; },
    submit() { get('upload-form').emit('submit'); return requests.at(-1); },
  };
}
function clip(name = 'clip.mp4', size = 1024) {
  return { name, size, type: 'video/mp4', slice: (start, end) => ({ start, end }) };
}

test('initializes despite host globals; upload starts disabled with explicit validation', () => {
  const h = setup();
  assert.equal(h.get('boot-note').hidden, true);
  assert.equal(h.get('submit-review').disabled, true);
  h.submit();
  assert.match(h.get('notice').textContent, /Choose a video first/);
  assert.equal(h.requests.length, 0);
  assert.match(html, /<form id="upload-form" novalidate>/);
  assert.doesNotMatch(html, /<input[^>]+\brequired\b/);
});

test('shows filename immediately and accepts input-only pickers without double reads', () => {
  const h = setup(), file = clip('phone.MOV');
  h.choose(file, 'input');
  assert.equal(h.get('file-title').textContent, 'phone.MOV');
  assert.equal(h.get('file-status').textContent, 'Checking file access...');
  assert.equal(h.get('submit-review').disabled, true);
  h.choose(file);
  assert.equal(h.readers.length, 1);
  h.readers[0].finish();
  assert.equal(h.get('file-status').textContent, 'Video selected');
  assert.equal(h.get('submit-review').disabled, false);
  assert.equal(h.timers.size, 0);
});

test('invalid selection clears previous preview and keeps the rejected name visible', () => {
  for (const file of [clip('clip.exe'), clip('empty.mp4', 0), clip('large.mp4', 129 * 1024 ** 2)]) {
    const h = setup(); h.ready(); h.choose(file);
    assert.equal(h.get('file-title').textContent, file.name);
    assert.equal(h.get('source-preview').hidden, true);
    assert.equal(h.get('submit-review').disabled, true);
    h.submit(); assert.equal(h.requests.length, 0);
  }
});

test('missing file and cancelled picker produce a visible notice', () => {
  const h = setup(); h.choose(null);
  assert.match(h.get('notice').textContent, /No file reached/);
  h.get('video-file').emit('cancel');
  assert.match(h.get('notice').textContent, /No video was selected/);
  const file = h.ready();
  h.get('video-file').emit('cancel');
  assert.equal(h.submit().file, file);
});

test('read errors and timeouts never leave upload enabled or silently pending', () => {
  const h = setup(); h.choose(clip()); h.readers[0].fail();
  assert.match(h.get('notice').textContent, /could not be read/);
  assert.equal(h.get('submit-review').disabled, true);
  h.choose(clip('cloud.mp4'));
  [...h.timers.values()].find(t => t.delay === 15000).callback();
  assert.equal(h.readers[1].aborted, true);
  assert.match(h.get('notice').textContent, /timed out/);
  assert.equal(h.get('submit-review').disabled, true);
});

test('late file read cannot replace a newer selection or restore a cleared selection', () => {
  const h = setup(); h.choose(clip('old.mp4')); h.choose(clip('new.mp4'));
  h.readers[0].finish();
  assert.equal(h.get('submit-review').disabled, true);
  h.readers[1].finish();
  assert.equal(h.get('file-title').textContent, 'new.mp4');
  h.get('new-review').emit('click'); h.readers[1].finish();
  assert.equal(h.get('submit-review').disabled, true);
});

test('drop works without assigning the browser FileList', () => {
  const h = setup(), file = clip('dropped.mp4');
  Object.defineProperty(h.get('video-file'), 'files', { set() { throw new Error('unsupported setter'); } });
  h.get('dropzone').emit('drop', { dataTransfer: { files: [file] } });
  h.readers[0].finish();
  assert.equal(h.get('file-title').textContent, 'dropped.mp4');
  assert.equal(h.submit().file, file);
});

test('unsupported preview does not prevent upload, but excessive duration does', () => {
  const h = setup(); h.ready(); h.get('source-preview').emit('error');
  assert.equal(h.get('preview-note').hidden, false);
  assert.equal(h.get('submit-review').disabled, false);
  Object.assign(h.get('source-preview'), { currentSrc: 'blob:preview', duration: 121 });
  h.get('source-preview').emit('loadedmetadata');
  assert.equal(h.get('submit-review').disabled, true);
  assert.match(h.get('notice').textContent, /2 minutes/);
});

test('upload sends raw selected bytes and recovers from transport failures', () => {
  for (const event of ['onerror', 'ontimeout', 'onabort', 'throw']) {
    const h = setup(), file = h.ready();
    h.context.sendThrows = event === 'throw';
    const xhr = h.submit();
    assert.equal(xhr.timeout, 120000);
    assert.equal(xhr.method, 'POST');
    if (event !== 'throw') { assert.equal(xhr.file, file); xhr[event](); }
    assert.equal(h.get('new-review').disabled, false);
    assert.equal(h.get('stage-name').textContent, 'Upload failed');
    assert.equal(h.get('notice').hidden, false);
  }
});

test('server acceptance opens and polls the review', async () => {
  const h = setup(); h.ready(); const xhr = h.submit();
  xhr.status = 202; xhr.responseText = JSON.stringify({ id: 'a'.repeat(32) }); xhr.onload();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(h.get('stage-name').textContent, 'Waiting to start');
  assert.equal(h.get('new-review').disabled, false);
});
