import { validateFile, validateDuration, mixToMono, formatDuration, downloadName, fileKey, combineTranscripts, MAX_FILES, NEEDS_WEBGPU } from './audio-utils.mjs';
const $ = id => document.getElementById(id);
let items = [], selected = null, worker = null, objectUrl = null, busy = false, job = 0, autoFollow = true, pending = null, nextId = 1;
let jobHandler = null, modelState = 'idle';
const downloads = new Map();
const languages = new Set(['japanese','english-us','english-uk']);
const EMPTY_TITLE = 'ここに、あなたの言葉が並びます。';
const EMPTY_TEXT = '音声ファイルを選んで（複数可）、文字起こしを始めましょう。\n結果はそのまま編集して、コピー・保存できます。';
const STATUS = { waiting: '待機', running: '処理中', done: '完了', error: 'エラー', cancelled: '中止' };
const isProcessable = item => !item.blocked && ['waiting', 'error', 'cancelled'].includes(item.status);
const hasText = item => item.status === 'done' && !!item.text.trim();
function notify(message, error = false) {
  $('notice').hidden = false;
  $('notice').classList.toggle('error', error);
  $('notice').textContent = `${error ? '⚠ ' : '✓ '}${message}`;
  $('notice').setAttribute('role', error ? 'alert' : 'status');
}
function count() {
  const text = $('transcript').value;
  $('character-count').textContent = `${Array.from(text).length.toLocaleString('ja-JP')} 文字`;
  $('copy').disabled = !text.trim();
  $('download').disabled = !text.trim();
  $('download-all').disabled = items.filter(hasText).length < 2;
}
function renderList() {
  const active = document.activeElement;
  const focusId = $('file-list').contains(active) ? active.dataset.id : null;
  const focusRole = active?.dataset?.role;
  $('file-list').replaceChildren(...items.map(item => {
    const li = document.createElement('li');
    li.className = 'file-item' + (item === selected ? ' selected' : '');
    const pick = document.createElement('button');
    pick.type = 'button'; pick.className = 'file-select'; pick.dataset.id = item.id; pick.dataset.role = 'select';
    pick.setAttribute('aria-pressed', String(item === selected));
    const name = document.createElement('strong'); name.textContent = item.file.name; name.title = item.file.name;
    const meta = document.createElement('span'); meta.className = 'file-meta';
    const info = document.createElement('span');
    info.textContent = `${(item.file.size / 1024 / 1024).toFixed(1)} MB` + (item.duration ? ` · ${formatDuration(item.duration)}` : '');
    const badge = document.createElement('span'); badge.className = `badge ${item.status}`; badge.textContent = STATUS[item.status];
    meta.append(info, badge); pick.append(name, meta);
    if (item.error) { const err = document.createElement('span'); err.className = 'file-error'; err.textContent = item.error; pick.append(err); }
    pick.onclick = () => selectItem(item, true);
    const remove = document.createElement('button');
    remove.type = 'button'; remove.className = 'icon-button'; remove.textContent = '×'; remove.dataset.id = item.id; remove.dataset.role = 'remove';
    remove.setAttribute('aria-label', `${item.file.name} をリストから取り除く`);
    remove.disabled = item.status === 'running';
    remove.onclick = () => removeItem(item);
    li.append(pick, remove);
    return li;
  }));
  if (!focusId) return;
  const target = $('file-list').querySelector(`[data-id="${focusId}"][data-role="${focusRole}"]`);
  // A disabled remove button cannot hold focus, so fall back to the row itself.
  (target && !target.disabled ? target : $('file-list').querySelector(`[data-id="${focusId}"][data-role="select"]`))?.focus();
}
function renderResult() {
  const item = selected;
  const show = !!item && item.status === 'done';
  const text = show ? item.text : '';
  if ($('transcript').value !== text) $('transcript').value = text;
  $('transcript').hidden = !show; $('empty-result').hidden = show;
  $('result-filename').textContent = item ? item.file.name : 'TRANSCRIPT';
  $('result-status').textContent = item ? STATUS[item.status] : busy ? '処理中' : '待機中';
  $('result-status').classList.toggle('done', show);
  // Failed or stopped files explain why in place of the empty-state copy.
  const failed = item?.status === 'error', stopped = item?.status === 'cancelled';
  $('empty-result').classList.toggle('error', failed);
  $('empty-title').textContent = failed ? 'このファイルは文字起こしできませんでした。' : stopped ? '文字起こしを中止しました。' : EMPTY_TITLE;
  $('empty-text').textContent = failed ? item.error + (item.blocked ? '' : '\n「文字起こしを開始」で再試行できます。') : stopped ? '「文字起こしを開始」で、このファイルから再開できます。' : EMPTY_TEXT;
  count();
}
function render() {
  const has = items.length > 0;
  $('file-panel').hidden = !has;
  $('dropzone').classList.toggle('compact', has);
  $('dropzone-title').textContent = has ? 'ファイルを追加（複数選択可）' : '音声ファイルをドロップ（複数選択可）';
  $('dropzone-sub').textContent = has ? 'ドロップまたはクリック' : 'またはクリックしてファイルを選択';
  $('file-count').textContent = `${items.length} / ${MAX_FILES} ファイル`;
  $('player').hidden = !selected;
  const todo = items.filter(isProcessable).length;
  $('start').disabled = busy || !todo;
  $('start').querySelector('span').textContent = busy ? '文字起こし中…' : '文字起こしを開始';
  for (const id of ['dropzone','clear-files','language','words','file-input']) $(id).disabled = busy;
  $('cancel').hidden = !busy;
  $('processing').hidden = !busy;
  renderList(); renderResult();
}
function releaseAudio() {
  $('player').pause(); $('player').removeAttribute('src'); $('player').load();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
}
function selectItem(item, byUser = false) {
  if (byUser) autoFollow = false;
  if (item === selected) return render();
  selected = item;
  releaseAudio();
  if (item) { objectUrl = URL.createObjectURL(item.file); $('player').src = objectUrl; }
  render();
}
function removeItem(item) {
  if (item.status === 'running') return;
  const index = items.indexOf(item);
  if (index < 0) return;
  items.splice(index, 1);
  if (selected === item) { selected = null; releaseAudio(); }
  render();
  // Move focus to the row that took this one's place, or back to the drop zone.
  const next = items[Math.min(index, items.length - 1)];
  (next ? $('file-list').querySelector(`[data-id="${next.id}"][data-role="select"]`) : $('dropzone'))?.focus();
}
function loadDuration(item) {
  // Metadata only; the temporary object URL is revoked as soon as it is read.
  const probe = new Audio(); const url = URL.createObjectURL(item.file);
  const finish = duration => {
    probe.onloadedmetadata = probe.onerror = null; probe.removeAttribute('src'); URL.revokeObjectURL(url);
    if (!Number.isFinite(duration)) return;
    item.duration = duration;
    const error = validateDuration(duration);
    if (error) {
      item.blocked = true; item.error = error;
      if (item.status !== 'running' && item.status !== 'done') item.status = 'error';
    }
    render();
  };
  probe.preload = 'metadata';
  probe.onloadedmetadata = () => finish(probe.duration);
  probe.onerror = () => finish(NaN);
  probe.src = url;
}
function addFiles(fileList) {
  const files = Array.from(fileList || []);
  if (busy || !files.length) return;
  const keys = new Set(items.map(i => i.key));
  const rejected = []; let overflow = 0; const added = [];
  for (const file of files) {
    const key = fileKey(file);
    if (keys.has(key)) continue;
    const problem = validateFile(file);
    if (problem) { rejected.push(`${file.name}: ${problem}`); continue; }
    if (items.length >= MAX_FILES) { overflow++; continue; }
    keys.add(key);
    const item = { id: String(nextId++), file, key, status: 'waiting', text: '', error: '', duration: 0, blocked: false };
    items.push(item); added.push(item);
  }
  if (added.length && !selected) selectItem(added[0]); else render();
  added.forEach(loadDuration);
  const messages = [];
  if (rejected.length) messages.push(rejected.length === 1 ? rejected[0] : `${rejected[0]} ほか${rejected.length - 1}件のファイルを追加できませんでした。`);
  if (overflow) messages.push(`1回に扱えるのは${MAX_FILES}ファイルまでです。超えた${overflow}件は追加しませんでした。`);
  if (messages.length) notify(messages.join(' '), true); else $('notice').hidden = true;
}
$('dropzone').onclick = () => $('file-input').click();
$('file-input').onchange = event => { addFiles(event.target.files); event.target.value = ''; };
for (const event of ['dragenter','dragover']) $('dropzone').addEventListener(event, e => { e.preventDefault(); if (!busy) $('dropzone').classList.add('dragover'); });
for (const event of ['dragleave','drop']) $('dropzone').addEventListener(event, e => { e.preventDefault(); $('dropzone').classList.remove('dragover'); });
$('dropzone').addEventListener('drop', e => addFiles(e.dataTransfer.files));
$('clear-files').onclick = () => {
  if (busy) return;
  items = []; selected = null; releaseAudio(); render();
  $('notice').hidden = true; $('dropzone').focus();
};
async function decodeAudio(selectedFile) {
  if (!window.AudioContext || !window.OfflineAudioContext) throw new Error('このブラウザーでは音声の読み込みに対応していません。最新版のChromeまたはEdgeでお試しください。');
  const context = new AudioContext();
  try {
    let decoded;
    try { decoded = await context.decodeAudioData(await selectedFile.arrayBuffer()); }
    catch { throw new Error('音声を読み込めませんでした。ファイルが壊れていないか確認し、MP3またはWAV形式でもう一度お試しください。'); }
    const durationError = validateDuration(decoded.duration);
    if (durationError) throw new Error(durationError);
    const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
    const mono = offline.createBuffer(1, decoded.length, decoded.sampleRate);
    mono.copyToChannel(mixToMono(Array.from({ length: decoded.numberOfChannels }, (_, i) => decoded.getChannelData(i))), 0);
    const source = offline.createBufferSource(); source.buffer = mono; source.connect(offline.destination); source.start();
    return (await offline.startRendering()).getChannelData(0);
  } finally { await context.close(); }
}
const MB = bytes => (bytes / 1024 / 1024).toLocaleString('ja-JP', { maximumFractionDigits: 0 });
function downloadTotals() {
  const values = [...downloads.values()];
  return { loaded: values.reduce((n, p) => n + p.loaded, 0), total: values.reduce((n, p) => n + p.total, 0) };
}
// The model line under the start button: idle → loading (download / warm-up) → ready, or unsupported / error.
function renderModel(detail = '') {
  const text = {
    loading: detail || '認識モデルを準備しています…',
    warming: '認識モデルを準備しています…（ダウンロード済み）',
    ready: isPhone && !testTiny ? '準備ができました。音声はCloudflareのサーバーに送って文字起こしします（パソコン版と同じ認識モデル）。' : '認識モデルの準備ができました。すぐに文字起こしを始められます。',
    unsupported: NEEDS_WEBGPU,
    error: `認識モデルを準備できませんでした（止まった所: ${lastStep()}／エラー: ${lastError || '不明'}）。「文字起こしを開始」を押すと、もう一度試します。`,
    tiny: '【テスト】とても小さい認識モデル（約76 MB）で動くかを試します。精度は低いです。「文字起こしを開始」を押したときに準備します。',
    crashed: `前回、認識モデルの準備中にページが止まりました（止まった所: ${lastStep()}）。自動では準備しません。「文字起こしを開始」を押すと、もう一度試します。`,
  }[modelState];
  $('model-status').hidden = !text;
  $('model-status').textContent = text || '';
  $('model-status').dataset.state = modelState;
}
// Set while the worker builds the model and cleared once it is ready or has failed normally. If it is still set
// when the page opens, the browser killed the tab mid-build (iPhone Safari's memory limit), so do not preload again.
// The value names the model, so a crash with the big model does not block the phone's light one.
const BUILDING_KEY = 'mozi-model-building';
const STEP_KEY = 'mozi-model-step';
const buildingModel = () => testTiny ? 'tiny' : 'full';
const building = {
  get() { try { return localStorage.getItem(BUILDING_KEY) === buildingModel(); } catch { return false; } },
  set(on) { try { on ? localStorage.setItem(BUILDING_KEY, buildingModel()) : localStorage.removeItem(BUILDING_KEY); } catch {} },
};
// Phones (iPhone Safari above all) cannot hold the fp16 model: they send each speech segment to the server
// (whisper-worker.js?cloud, Workers AI) and only run the VAD here. The old on-device light model (?phone) is not used now.
const isPhone = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
let lastError = '';
function lastStep() { try { return localStorage.getItem(STEP_KEY) || '不明'; } catch { return '不明'; } }
const testTiny = new URLSearchParams(location.search).get('test') === 'tiny';
// One worker holds the model for the whole visit. It starts loading as soon as the page opens, so the model is
// usually ready by the time files are chosen; messages go to the model line and to the running job, if any.
function getWorker() {
  if (worker) return worker;
  const current = worker = new Worker(testTiny ? './whisper-worker.js?test=tiny' : isPhone ? './whisper-worker.js?cloud' : './whisper-worker.js', { type: 'module' });
  downloads.clear();
  current.onmessage = ({ data }) => {
    if (worker !== current) return;
    if (data.type === 'download') {
      downloads.set(data.file, { loaded: data.loaded || 0, total: data.total || 0 });
      const { loaded, total } = downloadTotals();
      if (modelState === 'loading') renderModel(`認識モデルを読み込み中 · ${MB(loaded)}${total ? ' / ' + MB(total) : ''} MB`);
    } else if (data.type === 'building') { if (!isPhone || testTiny) building.set(true); }
    else if (data.type === 'step') { console.info('[mozi] step', data.name); try { localStorage.setItem(STEP_KEY, data.name); } catch {} }
    else if (data.type === 'loading') { if (modelState !== 'loading') { modelState = 'loading'; renderModel(); } }
    else if (data.type === 'warming') { modelState = 'warming'; renderModel(); }
    else if (data.type === 'ready') { building.set(false); modelState = 'ready'; renderModel(); }
    else if (data.type === 'error') { building.set(false); lastError = data.detail; }
    else if (data.type === 'preload-error') { building.set(false); lastError = data.detail; modelState = data.unsupported ? 'unsupported' : 'error'; renderModel(); }
    jobHandler?.onmessage(data);
  };
  current.onerror = event => {
    if (worker !== current) return;
    console.error('[mozi] Worker unavailable', { message: event.message });
    current.terminate(); worker = null;
    modelState = 'error'; renderModel();
    jobHandler?.onerror();
  };
  modelState = 'loading'; renderModel();
  current.postMessage({ type: 'preload' });
  return current;
}
function transcribeOne(audio, currentJob, settings, onStage) {
  return new Promise((resolve, reject) => {
    const current = getWorker();
    let loaded = false;
    const settle = fn => value => { if (pending?.resolve === done) pending = null; fn(value); };
    const done = settle(resolve), fail = settle(reject);
    pending = { resolve: done };
    jobHandler = {
      onmessage: data => {
        if (currentJob !== job) return;
        if (data.type === 'complete') done({ text: typeof data.text === 'string' ? data.text.trim() : '' });
        else if (data.type === 'error') {
          // A failed server request (phones) says nothing about the model, so the model line is just cleared.
          current.terminate(); if (worker === current) { worker = null; modelState = data.cloud ? 'idle' : data.message === NEEDS_WEBGPU ? 'unsupported' : 'error'; renderModel(); }
          // Once the day's free allocation is used up, every remaining file would fail the same way.
          fail(Object.assign(new Error(data.message), { loadFailed: !loaded || !!data.fatal }));
        }
        else { if (data.type === 'transcribing') loaded = true; onStage(data); }
      },
      onerror: () => {
        if (currentJob !== job) return;
        fail(Object.assign(new Error('文字起こしを開始できませんでした。接続とブラウザーの設定を確認し、最新版のChromeまたはEdgeでお試しください。'), { loadFailed: true }));
      },
    };
    current.postMessage({ type: 'transcribe', audio, language: settings.language, words: settings.words }, [audio.buffer]);
  });
}
async function startTranscription() {
  const targets = items.filter(isProcessable);
  if (busy || !targets.length) throw new Error('文字起こしできる音声ファイルがありません。');
  const settings = { language: $('language').value, words: $('words').value };
  if (!languages.has(settings.language)) throw new Error('言語の設定が正しくありません。ページを再読み込みしてください。');
  const currentJob = ++job, total = targets.length;
  let succeeded = 0, failed = 0, processed = 0;
  autoFollow = true; busy = true;
  $('notice').hidden = true;
  $('progress').max = total; $('progress').value = 0;
  for (const item of targets) { item.status = 'waiting'; item.error = ''; }
  render();
  for (const [index, item] of targets.entries()) {
    if (currentJob !== job) return { status: 'cancelled' };
    if (!items.includes(item)) { processed++; $('progress').value = processed; continue; }
    const label = `${index + 1} / ${total} 件目: ${item.file.name}`;
    item.status = 'running'; item.error = '';
    $('process-label').textContent = label;
    $('process-detail').textContent = isPhone && !testTiny ? '音声を区間に分けています。' : '音声を端末内で処理する準備をしています。';
    render();
    try {
      const audio = await decodeAudio(item.file);
      if (currentJob !== job) return { status: 'cancelled' };
      const { text } = await transcribeOne(audio, currentJob, settings, data => {
        if (data.type === 'loading') {
          $('process-detail').textContent = '認識モデルを準備しています。初回のダウンロードには数分かかる場合があります。' + (data.device ? `（WebGPUで実行）` : '');
        } else if (data.type === 'download') {
          // New model files may appear; this tracks bytes, not overall inference progress.
          const { loaded, total } = downloadTotals();
          $('process-detail').textContent = `モデルをダウンロード中 · ${MB(loaded)} MB${total ? ' / ' + MB(total) + ' MB（取得中のファイル）' : ''}`;
        } else if (data.type === 'warming') {
          $('process-detail').textContent = '認識モデルを準備しています（ダウンロード済み）。';
        } else if (data.type === 'progress') {
          $('process-detail').textContent = `音声を文字にしています（${Math.min(data.done + 1, data.total)} / ${data.total} 区間）`;
        } else if (data.type === 'transcribing') {
          $('process-detail').textContent = isPhone && !testTiny ? '音声を文字にしています。サーバーとの通信のため、音声の長さと回線の速さによって時間が変わります。このページを開いたままお待ちください。' : '音声を文字にしています。処理時間は音声の長さと端末の性能によって変わります。このページを開いたままお待ちください。';
        }
      });
      if (currentJob !== job) return { status: 'cancelled' };
      if (text) { item.status = 'done'; item.text = text; succeeded++; if (autoFollow) selectItem(item); }
      else { item.status = 'error'; item.error = '言葉を認識できませんでした。話し声のある、より明瞭な録音でお試しください。'; failed++; }
    } catch (error) {
      if (currentJob !== job) return { status: 'cancelled' };
      console.error('[mozi] Transcription failed', { name: error.name });
      item.status = 'error'; item.error = error.message || '処理できませんでした。もう一度お試しください。'; failed++;
      // Without a loaded model every remaining file would fail the same way, so stop the batch here.
      if (error.message === NEEDS_WEBGPU || error.loadFailed) {
        busy = false; render();
        notify(`${error.message}${succeeded ? `（${succeeded}件は完了済み）` : ''}`, true);
        return { status: 'error' };
      }
    }
    processed++; $('progress').value = processed;
    render();
  }
  busy = false; render();
  notify(`${succeeded}件完了${failed ? `、${failed}件エラー` : ''}。${succeeded ? '結果を編集・コピー・保存できます。' : ''}`, failed > 0);
  return { status: 'finished' };
}
$('start').onclick = () => startTranscription().catch(error => { busy = false; render(); notify(error.message, true); });
$('cancel').onclick = () => {
  ++job; pending?.resolve({ cancelled: true }); pending = null;
  worker?.terminate(); worker = null;
  for (const item of items) if (item.status === 'running') item.status = 'cancelled';
  busy = false; render(); notify('文字起こしをキャンセルしました。完了した結果は残っています。');
  getWorker(); // reload the model (from the browser cache) so the next run starts at once
};
$('transcript').oninput = () => { autoFollow = false; if (selected?.status === 'done') selected.text = $('transcript').value; count(); };
$('copy').onclick = async () => {
  try { await navigator.clipboard.writeText($('transcript').value); notify('文字起こし結果をコピーしました。'); }
  catch { $('transcript').focus(); $('transcript').select(); notify('自動コピーを利用できません。選択した文章を Ctrl+C（Macは⌘C）でコピーしてください。', true); }
};
function saveText(text, name) {
  try {
    const url = URL.createObjectURL(new Blob(['\ufeff' + text], { type: 'text/plain;charset=utf-8' }));
    const link = document.createElement('a'); link.href = url; link.download = name;
    document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    notify('テキストファイルの保存を開始しました。');
  } catch (error) { console.error('[mozi] Export failed', { name: error.name }); notify('保存を開始できませんでした。コピー機能をお試しください。', true); }
}
$('download').onclick = () => saveText($('transcript').value, downloadName(selected?.file.name || 'transcript.wav'));
$('download-all').onclick = () => saveText(combineTranscripts(items.filter(hasText).map(i => ({ name: i.file.name, text: i.text }))), 'transcripts.txt');
window.addEventListener('beforeunload', e => { if (busy || items.some(i => i.text)) { e.preventDefault(); e.returnValue = ''; } });
// Optional WebMCP shares the visible UI state. File access stays with the user.
if (document.modelContext?.registerTool) {
  const lifecycle = new AbortController();
  const tool = { name: 'read_transcription', description: 'Read the selected editable transcription, the state of every queued file, and the processing state.', inputSchema: { type: 'object', properties: {}, additionalProperties: false }, annotations: { readOnlyHint: true, untrustedContentHint: true }, execute: input => {
    if (!input || typeof input !== 'object' || Array.isArray(input) || Object.keys(input).length) throw new Error('Expected empty object');
    return { status: busy ? 'processing' : items.some(i => i.text) ? 'complete' : 'waiting', text: $('transcript').value, files: items.map(i => ({ name: i.file.name, status: i.status, text: i.text })) };
  } };
  try { Promise.resolve(document.modelContext.registerTool(tool, { signal: lifecycle.signal })).catch(error => console.warn('[mozi] WebMCP registration failed', { name: error.name })); }
  catch (error) { console.warn('[mozi] WebMCP unavailable', { name: error.name }); }
  window.addEventListener('pagehide', () => lifecycle.abort(), { once: true });
}
render();
// Ask the browser not to evict the ~1.6 GB cached model under storage pressure (it may still decline).
if (!isPhone) navigator.storage?.persist?.().catch(() => {});
// Phones tell the user their audio goes to the server; the PC keeps the text in index.html.
if (isPhone && !testTiny) {
  $('privacy-title').textContent = 'スマートフォンでは、音声をサーバーに送ります。';
  $('privacy-text').textContent = 'スマートフォンでは、音声をCloudflareのサーバーに送って文字起こしします。このサイトは音声も結果も保存しません。';
  $('model-note').textContent = 'Whisper Large v3 Turbo（パソコン版と同じ認識モデル）· スマートフォンではモデルのダウンロードはありません。無料枠は1日に音声約3時間半ぶんです。';
}
if (building.get()) { modelState = 'crashed'; renderModel(); }
else if (testTiny) { modelState = 'tiny'; renderModel(); }
else getWorker();
