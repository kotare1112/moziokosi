import test from 'node:test';
import assert from 'node:assert/strict';
import { encodeWav, toBase64, validateFile, validateDuration, mixToMono, downloadName, fileKey, combineTranscripts, convertSpelling, languageSpec, joinSegments, collapseRepeats, wordPrompt, MAX_WORDS_CHARS, MODEL, NEEDS_WEBGPU, MAX_FILES, MAX_BYTES, MAX_SECONDS } from '../dist/audio-utils.mjs';
import { US_TO_UK, UK_TO_US } from '../dist/spelling-data.mjs';
import { groupSegments, fixedSegments, peakLevel } from '../dist/vad.mjs';
test('reject empty, oversized, and unsupported files before decoding', () => {
  assert.ok(validateFile({ name:'empty.wav',size:0 }));
  assert.ok(validateFile({ name:'large.wav',size:MAX_BYTES + 1 }));
  assert.ok(validateFile({ name:'image.png',size:100 }));
  assert.equal(validateFile({ name:'録音.M4A',size:MAX_BYTES }),null);
});
test('reject unsupported durations without rejecting the limit', () => {
  for (const duration of [0,NaN,Infinity,MAX_SECONDS + 0.1]) assert.ok(validateDuration(duration));
  assert.equal(validateDuration(MAX_SECONDS),null);
});
test('mix stereo channels equally, including opposite-phase samples', () => {
  assert.deepEqual([...mixToMono([Float32Array.from([1,0,-1]),Float32Array.from([-1,1,1])])],[0,0.5,0]);
  assert.throws(() => mixToMono([new Float32Array(2),new Float32Array(1)]));
});
test('safe export filenames retain Japanese text', () => {
  assert.equal(downloadName('会議/録音:10.mp3'),'会議_録音_10.txt');
});
test('single model spec is the fp16 turbo on WebGPU', () => {
  assert.deepEqual(MODEL,{ id:'onnx-community/whisper-large-v3-turbo',revision:'main',device:'webgpu',dtype:{ encoder_model:'fp16',decoder_model_merged:'fp16' } });
  assert.match(NEEDS_WEBGPU,/WebGPU/);
});
test('language values map to Whisper language and spelling variant', () => {
  assert.deepEqual(languageSpec('japanese'),{ whisper:'japanese',spelling:null });
  assert.deepEqual(languageSpec('english-us'),{ whisper:'english',spelling:'us' });
  assert.deepEqual(languageSpec('english-uk'),{ whisper:'english',spelling:'uk' });
  for (const l of ['auto','english','__proto__','toString']) assert.throws(() => languageSpec(l));
});
test('join segments without spaces for Japanese and with spaces for English', () => {
  assert.equal(joinSegments([' こんにちは。','','世界。 '],'japanese'),'こんにちは。世界。');
  assert.equal(joinSegments([' Hello.','','World. '],'english'),'Hello. World.');
  assert.equal(joinSegments(['されています もちろん銀や Wi-Fi ルーター と New York です'],'japanese'),'されていますもちろん銀やWi-FiルーターとNew Yorkです');
  assert.equal(joinSegments([],'english'),'');
});
test('collapseRepeats trims runaway repetition but keeps short natural repeats', () => {
  assert.equal(collapseRepeats('はっ'.repeat(40)), 'はっ'.repeat(4));
  assert.equal(collapseRepeats('ハハハハハハハ。'), 'ハハハハ。');
  assert.equal(collapseRepeats('Thank you. '.repeat(10).trim()), 'Thank you. '.repeat(4) + 'Thank you.');
  assert.equal(collapseRepeats('no no no, I said no.'), 'no no no, I said no.');
  assert.equal(joinSegments(['あ'.repeat(30)], 'japanese'), 'ああああ');
});
test('convertSpelling keeps capitalisation and leaves ambiguous words alone', () => {
  assert.equal(convertSpelling('Color, COLOR and color',US_TO_UK),'Colour, COLOUR and colour');
  assert.equal(convertSpelling('practice the program',US_TO_UK),'practice the program');
  assert.equal(convertSpelling('A grey day',UK_TO_US),'A gray day');
  assert.equal(convertSpelling('日本語 text',US_TO_UK),'日本語 text');
});
const FS = 512 / 16000;
const probsOf = runs => { // runs: [[startSec,endSec]...] -> per-frame probabilities
  const n = Math.ceil(Math.max(...runs.map(r => r[1])) / FS) + 40, p = new Float32Array(n);
  for (const [a,b] of runs) for (let i = Math.floor(a / FS); i < Math.ceil(b / FS); i++) p[i] = 0.9;
  return p;
};
test('groupSegments merges speech runs separated by a short pause', () => {
  const probs = probsOf([[1,4],[5,8]]);
  const g = groupSegments(probs,probs.length * 512);
  assert.equal(g.length,1);
  assert.ok(g[0][0] <= 16000 && g[0][1] >= 8 * 16000);
  assert.equal(groupSegments(new Float32Array(100),100 * 512).length,0);
});
test('groupSegments splits unbroken speech so no group exceeds maxSec plus padding', () => {
  const probs = probsOf([[0.5,70]]);
  const total = probs.length * 512, maxSec = 28;
  const g = groupSegments(probs,total,{ maxSec });
  assert.ok(g.length >= 3);
  for (const [a,b] of g) { assert.ok(b > a); assert.ok(b - a <= 30 * 16000); assert.ok(a >= 0 && b <= total); }
  // Pieces of one unbroken run abut exactly: nothing is dropped or transcribed twice.
  for (let i = 1; i < g.length; i++) assert.equal(g[i][0],g[i - 1][1]);
});
test('groupSegments keeps a tail after speech but stops at the middle of the pause', () => {
  const probs = probsOf([[1,3],[40,42]]);
  const g = groupSegments(probs,probs.length * 512,{ maxSec:10 });
  assert.equal(g.length,2);
  assert.ok(g[0][1] >= 3.9 * 16000 && g[0][1] <= 4.1 * 16000);
  assert.ok(g[1][0] >= 39.4 * 16000 && g[1][0] <= 39.6 * 16000);
  const close = probsOf([[1,9.5],[10.2,19]]);
  const h = groupSegments(close,close.length * 512,{ maxSec:10 });
  assert.equal(h.length,2);
  assert.equal(h[1][0],h[0][1]);
});
test('file keys distinguish name, size, and modified time', () => {
  const a = { name:'a.mp3',size:10,lastModified:1 };
  assert.equal(fileKey(a),fileKey({ ...a }));
  assert.notEqual(fileKey(a),fileKey({ ...a,size:11 }));
  assert.notEqual(fileKey(a),fileKey({ ...a,lastModified:2 }));
  assert.notEqual(fileKey(a),fileKey({ ...a,name:'b.mp3' }));
  assert.equal(MAX_FILES,20);
});
test('combine transcripts with filename headings and skip empty ones', () => {
  assert.equal(combineTranscripts([{ name:'a.mp3',text:' one \n' },{ name:'empty.mp3',text:'  ' },{ name:'録音.wav',text:'二つ目' }]),'■ a.mp3\n\none\n\n■ 録音.wav\n\n二つ目\n');
  assert.equal(combineTranscripts([]),'');
  assert.equal(combineTranscripts([{ name:'a',text:'' }]),'');
});
test('fixed windows cover the whole file and peak level ignores sign', () => {
  assert.deepEqual(fixedSegments(16000 * 60, 28), [[0, 448000], [448000, 896000], [896000, 960000]]);
  assert.deepEqual(fixedSegments(100, 28), [[0, 100]]);
  assert.equal(peakLevel(Float32Array.from([0.1, -0.5, 0.2])), 0.5);
});
test('groupSegments ends a full group at its longest pause, not at a breath', () => {
  // 8 s sentence, 1.5 s pause, then two 7 s halves split by a 0.4 s breath, then 6 s more.
  const probs = probsOf([[0,8],[9.5,16.5],[16.9,23.9],[25.5,31.5]]);
  const g = groupSegments(probs,probs.length * 512,{ maxSec:28 });
  // The first group must not end at the 0.4 s breath (16.5-16.9 s).
  for (const [a,b] of g) assert.ok(!(b > 16.4 * 16000 && b < 17 * 16000));
});
test('wordPrompt joins a typed word list and caps its length', () => {
  assert.equal(wordPrompt('シェンゲン\n ブレジンスキー 、細心\n\nシェンゲン', 'japanese'), 'シェンゲン、ブレジンスキー、細心');
  assert.equal(wordPrompt('Goma, Kundalini\nmosasaurs', 'english'), 'Goma, Kundalini, mosasaurs');
  assert.equal(wordPrompt('  \n ', 'english'), '');
  assert.equal(wordPrompt(undefined, 'japanese'), '');
  assert.ok(wordPrompt(Array.from({ length: 200 }, (_, i) => 'word' + i).join('\n'), 'english').length <= MAX_WORDS_CHARS);
});
test('encodeWav writes a 16 kHz mono 16-bit PCM WAV with clamped samples', () => {
  const wav = encodeWav(Float32Array.from([0, 1, -1, 2, -2, 0.5]));
  const view = new DataView(wav.buffer);
  const tag = at => String.fromCharCode(...wav.subarray(at, at + 4));
  assert.equal(wav.length, 44 + 12);
  assert.deepEqual([tag(0), tag(8), tag(12), tag(36)], ['RIFF', 'WAVE', 'fmt ', 'data']);
  assert.equal(view.getUint32(4, true), 36 + 12);
  assert.deepEqual([view.getUint16(20, true), view.getUint16(22, true), view.getUint32(24, true), view.getUint16(34, true), view.getUint32(40, true)], [1, 1, 16000, 16, 12]);
  assert.deepEqual([0, 1, 2, 3, 4, 5].map(i => view.getInt16(44 + i * 2, true)), [0, 32767, -32768, 32767, -32768, 16384]);
});
test('toBase64 matches Buffer and handles arrays larger than one chunk', () => {
  assert.equal(toBase64(new Uint8Array(0)), '');
  assert.equal(toBase64(Uint8Array.from([1, 2, 3, 4])), 'AQIDBA==');
  const big = Uint8Array.from({ length: 0x8000 * 5 + 7 }, (_, i) => i % 251);
  assert.equal(toBase64(big), Buffer.from(big).toString('base64'));
});
