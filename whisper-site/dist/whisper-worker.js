// Inference runs in a dedicated worker; no audio is uploaded.
import { MODEL, MODEL_PHONE, NEEDS_WEBGPU, languageSpec, joinSegments, convertSpelling, wordPrompt } from './audio-utils.mjs';
import { US_TO_UK, UK_TO_US } from './spelling-data.mjs';
import { speechProbs, groupSegments, fixedSegments, peakLevel } from './vad.mjs';
import { modelFileUrls, downloadToCache, modelCache, removeOtherModels } from './model-download.mjs';
// The page opens this worker as whisper-worker.js?phone on phones, which load the light model.
// ?test=tiny (from the page's ?test=tiny) loads whisper-tiny fp16 (~76 MB) to tell a memory limit apart from
// WebGPU itself failing on a device; nothing else is deleted in that mode.
const params = new URL(self.location.href).searchParams;
const TINY = params.get('test') === 'tiny';
const ACTIVE = TINY ? { ...MODEL, id: 'onnx-community/whisper-tiny' } : params.has('phone') ? MODEL_PHONE : MODEL;
let transcriber, T, hasWebGPU, loading = null;
let busy = false;
// Greedy decoding per VAD group (measured better than beam search here); a segment that cannot be decoded counts as empty.
// A word list goes in as Whisper's previous-text prompt (<|startofprev|> words), which steers spelling of names and terms.
// A prompt can also make Whisper skip most of the speech, so the segment is decoded with and without it (one encoder pass)
// and the prompted text is kept only if it is not much shorter (measured: fixes the English drop-outs, keeps the Japanese gain).
const PROMPT_GUARD = 0.85;
async function promptTranscribe(segment, language, prompt) {
  const { model, processor, tokenizer } = transcriber;
  const gc = model.generation_config;
  const head = [gc.decoder_start_token_id, gc.lang_to_id[language === 'japanese' ? '<|ja|>' : '<|en|>'], gc.task_to_id.transcribe, gc.no_timestamps_token_id];
  const promptIds = tokenizer.encode(' ' + prompt, { add_special_tokens: false }).slice(0, 223);
  const { input_features } = await processor(segment);
  const { encoder_outputs } = await model._prepare_encoder_decoder_kwargs_for_generation({
    inputs_tensor: input_features, model_inputs: { input_features }, model_input_name: 'input_features', generation_config: gc,
  });
  const decode = async (init) => {
    const out = await model.generate({ inputs: input_features, encoder_outputs, decoder_input_ids: init, max_new_tokens: Math.min(224, 448 - init.length) });
    return tokenizer.decode(out.tolist()[0].slice(init.length).map(Number), { skip_special_tokens: true }).trim();
  };
  const withWords = await decode([gc.prev_sot_token_id, ...promptIds, ...head]);
  const plain = await decode(head);
  const len = t => t.replace(/[\s\p{P}]/gu, '').length;
  return len(withWords) < PROMPT_GUARD * len(plain) ? plain : withWords;
}
async function transcribeSegment(segment, language, prompt) {
  try {
    if (prompt) return await promptTranscribe(segment, language, prompt);
    const r = await transcriber(segment, { task: 'transcribe', language }); return typeof r?.text === 'string' ? r.text : '';
  }
  catch (error) { console.warn('[mozi] segment skipped', { name: error?.name, message: error?.message }); return ''; }
}
// Loads Whisper and the VAD once, then runs both on a second of silence so the first real file
// does not wait for GPU shader compilation. The page asks for this as soon as it opens ('preload').
// Transformers.js reads every model file before ONNX Runtime builds the sessions one by one, so the decoder's
// files would sit in memory while the encoder is built. The decoder's files are held back until the encoder's
// weights have reached the GPU: ONNX Runtime uploads each weight through a mappedAtCreation buffer, so the
// bytes of those buffers tell how far the encoder is (measured on the phone model: 695 MB in total for 693 MB of files).
let gpuUploaded = 0;
const sizes = new Map();
function countGpuUploads() {
  if (!self.GPUDevice || GPUDevice.prototype.createBuffer.counted) return;
  const create = GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer = function (desc) { if (desc?.mappedAtCreation) gpuUploaded += desc.size; return create.call(this, desc); };
  GPUDevice.prototype.createBuffer.counted = true;
}
async function encoderFirst(key) {
  if (!/decoder_model/.test(key)) return;
  const encoder = [...sizes].filter(([url]) => /encoder_model/.test(url)).reduce((n, [, size]) => n + size, 0);
  const until = Date.now() + 120000;
  while (gpuUploaded < 0.95 * encoder && Date.now() < until) await new Promise(r => setTimeout(r, 100));
}
// Named steps of the model setup go to the page, which keeps the last one so a crash shows where it stopped.
const step = name => self.postMessage({ type: 'step', name });
function ensureModel() {
  loading ??= (async () => {
    if (hasWebGPU === undefined) { try { hasWebGPU = !!(await navigator.gpu?.requestAdapter?.()); } catch { hasWebGPU = false; } }
    if (!hasWebGPU) throw new Error(NEEDS_WEBGPU);
    self.postMessage({ type: 'loading', device: ACTIVE.device });
    // The big ONNX files are fetched one at a time in resumable chunks first (see model-download.mjs).
    if (navigator.storage?.getDirectory && self.FileSystemFileHandle?.prototype.createSyncAccessHandle) {
      if (!TINY) await removeOtherModels(modelFileUrls(ACTIVE, self.location.origin)).catch(() => {});
      step('ダウンロード');
      for (const url of modelFileUrls(ACTIVE, self.location.origin)) {
        const file = 'onnx/' + url.split('/').pop();
        await downloadToCache(url, (loaded, total) => { sizes.set(url, total); self.postMessage({ type: 'download', file, loaded, total }); }, { pieces: !!ACTIVE.local });
      }
    }
    // Building the GPU sessions is the step that needs the most memory; the page remembers it started,
    // so a tab the browser kills here does not retry automatically on every reopen.
    self.postMessage({ type: 'building' });
    step('ライブラリーの読み込み');
    T = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js');
    T.env.allowLocalModels = false;
    T.env.useCustomCache = true;
    countGpuUploads();
    T.env.customCache = modelCache(encoderFirst);
    T.env.backends.onnx.wasm.numThreads = 1;
    T.env.backends.onnx.wasm.proxy = false;
    // A `local` model lives under this site's /models/; the VAD model loaded later still comes from Hugging Face.
    const hub = { remoteHost: T.env.remoteHost, remotePathTemplate: T.env.remotePathTemplate };
    if (ACTIVE.local) Object.assign(T.env, { remoteHost: `${self.location.origin}/models/`, remotePathTemplate: '{model}/' });
    const pipe = await T.pipeline('automatic-speech-recognition', ACTIVE.id, {
      revision: ACTIVE.revision, device: ACTIVE.device, dtype: ACTIVE.dtype,
      ...(ACTIVE.externalData ? { use_external_data_format: ACTIVE.externalData } : {}),
      progress_callback: (p) => {
        if (p.status === 'progress') self.postMessage({ type: 'download', file: p.file, loaded: p.loaded, total: p.total });
        else if (p.status === 'initiate' && /\.onnx(_data)?$/.test(p.file)) step(`ファイルの読み出し開始: ${p.file}`);
        else if (p.status === 'done' && /\.onnx(_data)?$/.test(p.file)) step(`ファイルの読み出し完了: ${p.file}（このあとGPUに載せる）`);
      },
    });
    Object.assign(T.env, hub);
    step('GPUへの読み込み完了・試運転');
    self.postMessage({ type: 'warming' });
    await pipe(new Float32Array(16000), { task: 'transcribe', language: 'japanese' });
    step('音声区間検出の試運転');
    await speechProbs(new Float32Array(512), T);
    transcriber = pipe;
    self.postMessage({ type: 'ready' });
  })().catch(error => { loading = null; throw error; });
  return loading;
}
self.onmessage = async ({ data }) => {
  if (data.type === 'preload') {
    try { await ensureModel(); }
    catch (error) {
      console.error('[mozi] Model preload failed', { name: error?.name, message: error?.message });
      self.postMessage({ type: 'preload-error', unsupported: error?.message === NEEDS_WEBGPU });
    }
    return;
  }
  if (busy || data.type !== 'transcribe') return;
  busy = true;
  const { audio } = data;
  try {
    if (!(audio instanceof Float32Array) || !audio.length || audio.length > 16000 * 1200) throw new Error('Invalid audio');
    const { whisper: language, spelling } = languageSpec(data.language);
    const prompt = wordPrompt(data.words, language);
    await ensureModel();
    self.postMessage({ type: 'transcribing' });
    const probs = await speechProbs(audio, T);
    let groups = groupSegments(probs, audio.length);
    // Anything above digital silence (-80 dBFS) is still transcribed when the VAD finds no speech.
    if (!groups.length && peakLevel(audio) > 1e-4) groups = fixedSegments(audio.length);
    const texts = [];
    for (const [i, [a, b]] of groups.entries()) {
      self.postMessage({ type: 'progress', done: i, total: groups.length });
      texts.push(await transcribeSegment(audio.slice(a, b), language, prompt));
    }
    if (groups.length) self.postMessage({ type: 'progress', done: groups.length, total: groups.length });
    let text = joinSegments(texts, language);
    if (spelling === 'uk') text = convertSpelling(text, US_TO_UK);
    else if (spelling === 'us') text = convertSpelling(text, UK_TO_US);
    self.postMessage({ type: 'complete', text });
  } catch (error) {
    console.error('[mozi] Whisper worker failed', { name: error?.name, message: error?.message });
    self.postMessage({ type: 'error', message: error?.message === NEEDS_WEBGPU ? error.message : '認識モデルの読み込み、または文字起こしに失敗しました。接続を確認し、短い音声でもう一度お試しください。' });
  } finally { busy = false; }
};
