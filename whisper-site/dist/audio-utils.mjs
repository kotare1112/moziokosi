export const MAX_BYTES = 50 * 1024 * 1024;
export const MAX_SECONDS = 20 * 60;
export function validateFile(file) {
  if (!file || !Number.isFinite(file.size) || file.size <= 0) return '空のファイルは選択できません。音声が入ったファイルを選んでください。';
  if (file.size > MAX_BYTES) return 'ファイルが50 MBを超えています。音声を分割するか、圧縮してからお試しください。';
  if (!/\.(mp3|wav|m4a|aac|ogg|oga|flac|webm|mp4|mpeg|mpga|opus)$/i.test(file.name)) return '対応する音声ファイル（MP3・WAV・M4Aなど）を選んでください。';
  return null;
}
export function validateDuration(duration) {
  return !Number.isFinite(duration) || duration <= 0 ? '音声の長さを読み取れませんでした。別のファイルをお試しください。' : duration > MAX_SECONDS ? '音声は20分以内にしてください。長い録音は分割してお試しください。' : null;
}
export function mixToMono(channels) {
  if (!channels.length || channels.some(c => c.length !== channels[0].length)) throw new Error('Invalid audio channels');
  const mono = new Float32Array(channels[0].length);
  for (const channel of channels) for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / channels.length;
  return mono;
}
export function formatDuration(seconds) {
  const rounded = Math.floor(seconds);
  return `${Math.floor(rounded / 60)}:${String(rounded % 60).padStart(2, '0')}`;
}
export function downloadName(filename) {
  return filename.replace(/\.[^.]+$/, '').replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').slice(0, 150) + '.txt';
}
export const NEEDS_WEBGPU = 'この文字起こしにはWebGPU対応ブラウザー（最新のChrome/Edge）が必要です。お使いの環境では利用できません。';
export const MODEL = { id: 'onnx-community/whisper-large-v3-turbo', revision: 'main', device: 'webgpu', dtype: { encoder_model: 'fp16', decoder_model_merged: 'fp16' } };
// Phones (iPhone Safari) are killed while building the fp16 sessions, so they get the 4-bit weights.
// Measured error vs MODEL: ja 5.28 vs 4.79 %, ja long 7.22 vs 6.78, en 4.39 vs 4.31, en long 5.25 vs 4.35, Hear Here 0.53 vs 0.37.
// The stock q4f16 files still crashed an iPhone 17 Pro Max while loading, so phones load the same weights rebuilt
// by tools/build-mobile-model.py from this site's /models/: external data (less copying), and the encoder cut into
// 4 models of 8 layers built one after another and run in a chain (local/whisper-mobile only has a stand-in encoder).
export const MODEL_PHONE = {
  id: 'local/whisper-mobile', revision: 'main', device: 'webgpu', local: true,
  dtype: { encoder_model: 'q4f16', decoder_model_merged: 'q4f16' },
  externalData: { decoder_model_merged: 1 },
  encoderPieces: { id: 'local/whisper-mobile-enc', count: 4 },
};
// UI language value -> Whisper language and spelling variant.
const LANGUAGES = { japanese: { whisper: 'japanese', spelling: null }, 'english-us': { whisper: 'english', spelling: 'us' }, 'english-uk': { whisper: 'english', spelling: 'uk' } };
export function languageSpec(language) {
  if (!Object.hasOwn(LANGUAGES, language)) throw new Error('Unknown language');
  return LANGUAGES[language];
}
// Japanese has no word spaces; English segments are joined with a space.
// Whisper can get stuck repeating one phrase ("はっはっはっ…" dozens of times); keep at most `max` consecutive copies.
export function collapseRepeats(text, max = 4) {
  return text.replace(new RegExp(`(.{1,20}?)\\1{${max},}`, 'gsu'), (_, unit) => unit.repeat(max));
}
export function joinSegments(texts, whisperLanguage) {
  const text = texts.map(t => collapseRepeats(t.trim())).filter(Boolean).join(whisperLanguage === 'japanese' ? '' : ' ');
  // Whisper sometimes emits spaces inside Japanese; drop them unless both sides are ASCII (e.g. English words).
  return whisperLanguage === 'japanese' ? text.replace(/\s+/g, (space, at) => /[\x21-\x7e]/.test(text[at - 1] ?? '') && /[\x21-\x7e]/.test(text[at + space.length] ?? '') ? ' ' : '') : text;
}
// Word list typed by the user (one per line or comma-separated) -> Whisper prompt text, or '' when empty.
export const MAX_WORDS_CHARS = 300;
export function wordPrompt(text, whisperLanguage) {
  const words = [...new Set(String(text ?? '').split(/[\n,、，;；]/).map(w => w.trim()).filter(Boolean))];
  let out = '';
  for (const w of words) {
    const next = out ? out + (whisperLanguage === 'japanese' ? '、' : ', ') + w : w;
    if (next.length > MAX_WORDS_CHARS) break;
    out = next;
  }
  return out;
}
export const MAX_FILES = 20;
export function fileKey(file) {
  return `${file.name}|${file.size}|${file.lastModified}`;
}
// Joins finished transcripts under "■ filename" headings; entries without text are skipped.
export function combineTranscripts(entries) {
  const parts = entries.filter(e => typeof e.text === 'string' && e.text.trim()).map(e => `■ ${e.name}\n\n${e.text.trim()}\n\n`);
  return parts.length ? parts.join('').trimEnd() + '\n' : '';
}
// Rewrites whole words using a lower-case spelling map, keeping the original capitalisation.
export function convertSpelling(text, map) {
  return text.replace(/[A-Za-z]+/g, word => {
    const lower = word.toLowerCase();
    if (!Object.hasOwn(map, lower)) return word;
    const next = map[lower];
    if (word.length > 1 && word === word.toUpperCase()) return next.toUpperCase();
    return word[0] === word[0].toUpperCase() ? next[0].toUpperCase() + next.slice(1) : next;
  });
}
// 16 kHz mono float samples -> 16-bit PCM WAV bytes (44-byte header), the format sent to the server for phones.
export function encodeWav(samples, sampleRate = 16000) {
  const bytes = new Uint8Array(44 + samples.length * 2);
  const view = new DataView(bytes.buffer);
  const text = (at, s) => { for (let i = 0; i < s.length; i++) bytes[at + i] = s.charCodeAt(i); };
  text(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); text(8, 'WAVE'); text(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, 'data'); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
  }
  return bytes;
}
// Bytes -> base64, in chunks so String.fromCharCode never overflows the call stack on big arrays.
export function toBase64(bytes) {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}
