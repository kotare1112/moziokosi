// Serves the static site and one API: POST /api/transcribe sends a speech segment to Workers AI (phones only).
const MODEL = '@cf/openai/whisper-large-v3-turbo';
const MAX_AUDIO_CHARS = 4_000_000;
const MAX_PROMPT_CHARS = 300;
// Decode like the PC (greedy, each segment on its own, nothing dropped as silence or low confidence); the defaults
// (beam 5, conditioning on previous text, no-speech and log-prob filters) measured worse on Japanese:
// CER 13.06 % vs 9.20 % with these on 5 long test files (PC 7.87 %).
const DECODE = { beam_size: 1, condition_on_previous_text: false, no_speech_threshold: 1, log_prob_threshold: -100, compression_ratio_threshold: 100 };
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store' } });
// The free allocation (10,000 neurons a day) is used up: Workers AI error 4006.
const isDailyLimit = error => /4006|daily free allocation|neurons/i.test(String(error?.message ?? error ?? ''));
async function transcribe(request, env) {
  if (request.method !== 'POST') return json({ error: 'method-not-allowed' }, 405);
  let body;
  try { body = await request.json(); } catch { return json({ error: 'bad-request' }, 400); }
  const { audio, language, prompt } = body ?? {};
  if (typeof audio !== 'string' || !audio || audio.length > MAX_AUDIO_CHARS || (language !== 'ja' && language !== 'en')
    || (prompt !== undefined && (typeof prompt !== 'string' || prompt.length > MAX_PROMPT_CHARS))) return json({ error: 'bad-request' }, 400);
  try {
    // The client already sends base64, so nothing heavy is done here (free plan CPU time is 10 ms).
    const result = await env.AI.run(MODEL, { audio, task: 'transcribe', language, ...DECODE, ...(prompt ? { initial_prompt: prompt } : {}) });
    return json({ text: (result?.text ?? '').trim() });
  } catch (error) {
    if (isDailyLimit(error)) return json({ error: 'daily-limit' }, 429);
    console.error('[mozi] Workers AI failed', { name: error?.name, message: error?.message });
    return json({ error: 'ai-failed' }, 502);
  }
}
export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    if (pathname === '/api/transcribe') return transcribe(request, env);
    if (pathname.startsWith('/api/')) return json({ error: 'not-found' }, 404);
    return env.ASSETS.fetch(request);
  },
};
