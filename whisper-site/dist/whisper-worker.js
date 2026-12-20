// Inference runs in a dedicated worker. On the PC the audio stays on the device; with ?cloud (phones) each speech segment is sent to /api/transcribe.
import { MODEL, MODEL_PHONE, NEEDS_WEBGPU, languageSpec, joinSegments, convertSpelling, wordPrompt, encodeWav, toBase64 } from './audio-utils.mjs';
import { US_TO_UK, UK_TO_US } from './spelling-data.mjs';
import { speechProbs, groupSegments, fixedSegments, peakLevel } from './vad.mjs';
import { modelFileUrls, downloadToCache, modelCache, removeOtherModels } from './model-download.mjs';
// The page opens this worker as whisper-worker.js?cloud on phones: no Whisper model is loaded, only the VAD runs here
// and the segments are transcribed by Workers AI. (?phone, the old light on-device model, is no longer used by the page.)
// ?test=tiny (from the page's ?test=tiny) loads whisper-tiny fp16 (~76 MB) to tell a memory limit apart from
// WebGPU itself failing on a device; nothing else is deleted in that mode.
const params = new URL(self.location.href).searchParams;
const TINY = params.get('test') === 'tiny';
const CLOUD = params.has('cloud') && !TINY;
const ACTIVE = TINY ? { ...MODEL, id: 'onnx-community/whisper-tiny' } : params.has('phone') ? MODEL_PHONE : MODEL;
let transcriber, T, hasWebGPU, loading = null;
let busy = false;
// Greedy decoding per VAD group (measured better than beam search here); a segment that cannot be decoded counts as empty.
// A word list goes in as Whisper's previous-text prompt (<|startofprev|> words), which steers spelling of names and terms.
// A prompt can also make Whisper skip most of the speech, so the segment is decoded with and without it (one encoder pass)
// and the prompted text is kept only if it is not much shorter (measured: fixes the English drop-outs, keeps the Japanese gain).
const PROMPT_GUARD = 0.85;
let encoderPieces = null;
// The encoder output for one segment: the model's own encoder, or on phones the chain of encoder pieces.
async function encode(input_features) {
  const { model } = transcriber;
  if (!encoderPieces) {
    const { encoder_outputs } = await model._prepare_encoder_decoder_kwargs_for_generation({
      inputs_tensor: input_features, model_inputs: { input_features }, model_input_name: 'input_features', generation_config: model.generation_config,
    });
    return encoder_outputs;
  }
  let hidden = input_features;
  for (const piece of encoderPieces) {
    const { inputNames: [input], outputNames: [output] } = piece.sessions.model;
    hidden = (await piece({ [input]: hidden }))[output];
  }
  return hidden;
}
// Decodes one segment from its encoder output, with the word-list prompt when there is one (see PROMPT_GUARD).
// Without a prompt it decodes as the pipeline would (up to 448 tokens in all); the pipeline is used directly
// except on phones, whose model has no real encoder for it to run.
async function decodeSegment(segment, language, prompt) {
  const { model, processor, tokenizer } = transcriber;
  const gc = model.generation_config;
  const head = [gc.decoder_start_token_id, gc.lang_to_id[language === 'japanese' ? '<|ja|>' : '<|en|>'], gc.task_to_id.transcribe, gc.no_timestamps_token_id];
  const { input_features } = await processor(segment);
  const encoder_outputs = await encode(input_features);
  const decode = async (init, max) => {
    const out = await model.generate({ inputs: input_features, encoder_outputs, decoder_input_ids: init, max_new_tokens: max });
    return tokenizer.decode(out.tolist()[0].slice(init.length).map(Number), { skip_special_tokens: true }).trim();
  };
  if (!prompt) return decode(head, 448 - head.length);
  const promptIds = tokenizer.encode(' ' + prompt, { add_special_tokens: false }).slice(0, 223);
  const init = [gc.prev_sot_token_id, ...promptIds, ...head];
  const withWords = await decode(init, Math.min(224, 448 - init.length));
  const plain = await decode(head, Math.min(224, 448 - head.length));
  const len = t => t.replace(/[\s\p{P}]/gu, '').length;
  return len(withWords) < PROMPT_GUARD * len(plain) ? plain : withWords;
}
async function transcribeSegment(segment, language, prompt) {
  try {
    if (prompt || encoderPieces) return await decodeSegment(segment, language, prompt);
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
  if (!/decoder_model/.test(key) || ACTIVE.encoderPieces) return; // phones: the stand-in encoder uploads nothing
  const encoder = [...sizes].filter(([url]) => /encoder_model/.test(url)).reduce((n, [, size]) => n + size, 0);
  const until = Date.now() + 120000;
  while (gpuUploaded < 0.95 * encoder && Date.now() < until) await new Promise(r => setTimeout(r, 100));
}
// A pause between model builds, so the browser can collect the file buffers of the previous one before the next
// is built (Chrome, phone model: peak about 1.9 GB without pauses, 1.5 to 1.8 GB with them). ?pause=ms overrides it.
const PAUSE_MS = Number(params.get('pause') ?? 3000);
const settle = () => new Promise(r => setTimeout(r, PAUSE_MS));
// Shown on the page so a failure on a phone can be reported (ONNX Runtime sometimes throws a bare number).
const errorDetail = error => String(error?.message ?? error ?? '').slice(0, 200) || String(error?.name ?? '不明');
// Named steps of the model setup go to the page, which keeps the last one so a crash shows where it stopped.
const step = name => self.postMessage({ type: 'step', name });
// Cloud mode (phones): no WebGPU and no Whisper model; only transformers.js and the VAD are prepared.
async function ensureCloud() {
  self.postMessage({ type: 'loading' });
  // A model left from the old on-device phone mode is no use any more.
  if (navigator.storage?.getDirectory) await removeOtherModels([]).catch(() => {});
  step('ライブラリーの読み込み');
  T = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js');
  T.env.allowLocalModels = false;
  T.env.backends.onnx.wasm.numThreads = 1;
  T.env.backends.onnx.wasm.proxy = false;
  self.postMessage({ type: 'warming' });
  step('音声区間検出の試運転');
  await speechProbs(new Float32Array(512), T);
  self.postMessage({ type: 'ready' });
}
function ensureModel() {
  loading ??= (async () => {
    if (CLOUD) return ensureCloud();
    if (hasWebGPU === undefined) { try { hasWebGPU = !!(await navigator.gpu?.requestAdapter?.()); } catch { hasWebGPU = false; } }
    if (!hasWebGPU) throw new Error(NEEDS_WEBGPU);
    self.postMessage({ type: 'loading', device: ACTIVE.device });
    // The big ONNX files are fetched one at a time in resumable chunks first (see model-download.mjs).
    if (navigator.storage?.getDirectory && self.FileSystemFileHandle?.prototype.createSyncAccessHandle) {
      if (!TINY) await removeOtherModels(modelFileUrls(ACTIVE, self.location.origin)).catch(() => {});
      step('ダウンロード');
      for (const url of modelFileUrls(ACTIVE, self.location.origin)) {
        const file = url.split('/').slice(-3).join('/');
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
    // generate() keeps only the kwargs named in forward_params, so without this it drops the encoder output passed
    // to it and runs the encoder again (on phones, the stand-in encoder).
    if (!pipe.model.forward_params.includes('encoder_outputs')) pipe.model.forward_params.push('encoder_outputs');
    // Phones: the encoder pieces are built one after another once the decoder is on the GPU.
    if (ACTIVE.encoderPieces) {
      const pieces = [];
      for (let k = 0; k < ACTIVE.encoderPieces.count; k++) {
        await settle();
        step(`エンコーダーの部品 ${k + 1}/${ACTIVE.encoderPieces.count} をGPUに載せる`);
        pieces.push(await T.AutoModel.from_pretrained(`${ACTIVE.encoderPieces.id}${k}`, {
          config: { model_type: 'custom' }, dtype: 'fp32', device: ACTIVE.device, use_external_data_format: 1,
        }));
      }
      encoderPieces = pieces;
    }
    Object.assign(T.env, hub);
    step('GPUへの読み込み完了・試運転');
    self.postMessage({ type: 'warming' });
    transcriber = pipe;
    if (encoderPieces) await decodeSegment(new Float32Array(16000), 'japanese', '');
    else await pipe(new Float32Array(16000), { task: 'transcribe', language: 'japanese' });
    step('音声区間検出の試運転');
    await speechProbs(new Float32Array(512), T);
    transcriber = pipe;
    self.postMessage({ type: 'ready' });
  })().catch(error => { loading = null; transcriber = undefined; encoderPieces = null; throw error; });
  return loading;
}
// Cloud mode: one segment goes to the server as a base64 WAV; a failed request is retried (1, 2, 4 s).
class DailyLimit extends Error {}
const langCode = language => language === 'japanese' ? 'ja' : 'en';
async function cloudRequest(audio, language, prompt) {
  let failure;
  for (let attempt = 0; attempt < 4; attempt++) {
    if (attempt) await new Promise(r => setTimeout(r, 1000 * 2 ** (attempt - 1)));
    try {
      const response = await fetch(new URL('/api/transcribe', self.location.origin), {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ audio, language: langCode(language), ...(prompt ? { prompt } : {}) }),
      });
      if (response.status === 429) throw new DailyLimit();
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const { text } = await response.json();
      return typeof text === 'string' ? text.trim() : '';
    } catch (error) {
      if (error instanceof DailyLimit) throw error;
      failure = error;
    }
  }
  throw failure;
}
// Same prompt guard as decodeSegment: with a word list the segment is sent with and without it.
async function cloudSegment(segment, language, prompt) {
  const audio = toBase64(encodeWav(segment));
  const plain = await cloudRequest(audio, language, '');
  if (!prompt) return plain;
  const withWords = await cloudRequest(audio, language, prompt);
  const len = t => t.replace(/[\s\p{P}]/gu, '').length;
  return len(withWords) < PROMPT_GUARD * len(plain) ? plain : withWords;
}
const CLOUD_LIMIT_MESSAGE = '今日の無料枠（音声 約3時間半ぶん）を使い切りました。日本時間の朝9時に戻ります。';
const CLOUD_FAILED_MESSAGE = 'サーバーでの文字起こしに失敗しました。通信状況を確認して、もう一度お試しください。';
self.onmessage = async ({ data }) => {
  if (data.type === 'preload') {
    try { await ensureModel(); }
    catch (error) {
      console.error('[mozi] Model preload failed', { name: error?.name, message: error?.message });
      self.postMessage({ type: 'preload-error', unsupported: error?.message === NEEDS_WEBGPU, detail: errorDetail(error) });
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
      if (!CLOUD) { texts.push(await transcribeSegment(audio.slice(a, b), language, prompt)); continue; }
      try { texts.push(await cloudSegment(audio.slice(a, b), language, prompt)); }
      catch (error) {
        console.error('[mozi] Cloud transcription failed', { name: error?.name, message: error?.message });
        self.postMessage({ type: 'error', cloud: true, fatal: error instanceof DailyLimit, detail: errorDetail(error), message: error instanceof DailyLimit ? CLOUD_LIMIT_MESSAGE : CLOUD_FAILED_MESSAGE });
        return;
      }
    }
    if (groups.length) self.postMessage({ type: 'progress', done: groups.length, total: groups.length });
    let text = joinSegments(texts, language);
    if (spelling === 'uk') text = convertSpelling(text, US_TO_UK);
    else if (spelling === 'us') text = convertSpelling(text, UK_TO_US);
    self.postMessage({ type: 'complete', text });
  } catch (error) {
    console.error('[mozi] Whisper worker failed', { name: error?.name, message: error?.message });
    self.postMessage({ type: 'error', detail: errorDetail(error), message: error?.message === NEEDS_WEBGPU ? error.message : '認識モデルの読み込み、または文字起こしに失敗しました。接続を確認し、短い音声でもう一度お試しください。' });
  } finally { busy = false; }
};
