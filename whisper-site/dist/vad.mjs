// Silero VAD v5 + pause-aligned grouping into <=maxSec windows.
let vadModel, T;
export async function speechProbs(audio, transformers) {
  T = transformers;
  vadModel ??= await T.AutoModel.from_pretrained('onnx-community/silero-vad', { config: { model_type: 'custom' }, dtype: 'fp32', device: 'wasm' });
  // Silero misses quiet recordings, so it sees a peak-normalised copy (gain capped at 100x / +40 dB).
  const gain = Math.min(100, 0.9 / (peakLevel(audio) || 1));
  const N = 512, probs = new Float32Array(Math.ceil(audio.length / N));
  let state = new T.Tensor('float32', new Float32Array(2 * 128), [2, 1, 128]);
  const sr = new T.Tensor('int64', [16000n], []);
  for (let i = 0; i < probs.length; i++) {
    const frame = new Float32Array(N); frame.set(audio.subarray(i * N, i * N + N));
    if (gain !== 1) for (let j = 0; j < N; j++) frame[j] *= gain;
    const { output, stateN } = await vadModel({ input: new T.Tensor('float32', frame, [1, N]), sr, state });
    probs[i] = output.data[0]; state = stateN;
  }
  return probs;
}
export function peakLevel(audio) {
  let peak = 0;
  for (let i = 0; i < audio.length; i++) { const v = Math.abs(audio[i]); if (v > peak) peak = v; }
  return peak;
}
// Fixed windows for audio the VAD rejected entirely, so nothing audible is silently dropped.
export function fixedSegments(total, maxSec = 28) {
  const step = maxSec * 16000, out = [];
  for (let a = 0; a < total; a += step) out.push([a, Math.min(total, a + step)]);
  return out;
}
// Speech runs as [startFrame, endFrame) with hysteresis; a run ends after `minSilence` s below `off`.
export function speechRuns(probs, { on = 0.5, off = 0.35, minSilence = 0.3 } = {}) {
  const fs = 512 / 16000, runs = [];
  let start = -1, lastSpeech = -1;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] >= on) { if (start < 0) start = i; lastSpeech = i; }
    else if (start >= 0 && probs[i] < off && (i - lastSpeech) * fs >= minSilence) { runs.push([start, lastSpeech + 1]); start = -1; }
  }
  if (start >= 0) runs.push([start, lastSpeech + 1]);
  return runs;
}
// Returns [start,end) sample ranges. Cuts only inside pauses; long unbroken speech is cut at its quietest frame.
// Each group keeps `lead` s before and `tail` s after its speech (quiet sentence endings, e.g. Japanese, score low),
// but never past the middle of the pause, so neighbouring groups do not overlap.
export function groupSegments(probs, total, { on = 0.5, off = 0.35, minSilence = 0.3, lead = 0.5, tail = 1.0, maxSec = 28 } = {}) {
  const fs = 512 / 16000, segs = speechRuns(probs, { on, off, minSilence });
  const leadF = Math.round(lead / fs), tailF = Math.round(tail / fs), maxF = Math.floor(maxSec / fs);
  // split over-long segments at the lowest-probability frame
  const split = [];
  const cut = ([a, b]) => {
    if (b - a <= maxF) return split.push([a, b]);
    let m = a + Math.floor(maxF / 2), lo = Infinity;
    for (let i = a + Math.floor(maxF / 4); i < a + maxF; i++) if (probs[i] < lo) { lo = probs[i]; m = i; }
    cut([a, m]); cut([m, b]);
  };
  segs.forEach(cut);
  // Fill each group up to maxSec, but end it at the longest pause in reach: that is usually a sentence
  // boundary, whereas a group that ends on a breath mid-sentence makes Whisper drop the next group's opening words.
  const groups = [];
  for (let i = 0; i < split.length;) {
    let last = i;
    while (last + 1 < split.length && split[last + 1][1] - split[i][0] + leadF + tailF <= maxF) last++;
    let end = last;
    if (last < split.length - 1) {
      let best = -1;
      for (let k = i; k <= last; k++) { const gap = split[k + 1][0] - split[k][1]; if (gap >= best) { best = gap; end = k; } }
    }
    groups.push([split[i][0], split[end][1]]);
    i = end + 1;
  }
  return groups.map(([a, b], i) => {
    const prev = groups[i - 1], next = groups[i + 1];
    const start = Math.max(a - leadF, prev ? Math.ceil((prev[1] + a) / 2) : 0);
    const end = Math.min(b + tailF, next ? Math.ceil((b + next[0]) / 2) : Infinity);
    return [Math.max(0, start * 512), Math.min(total, end * 512)];
  });
}
