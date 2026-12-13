#!/usr/bin/env node
// 文字起こし結果（サイトの「TXT保存」「すべて保存」のファイル）を Claude Code（claude -p）で手直しする。
// 使い方: node tools/tenaoshi.mjs 入力.txt [--words 単語リスト.txt] [--model opus] [--out 出力.txt]
// 実測で Sonnet より Opus の方が誤りが少なかったので、既定は opus。
// 音声は送らず、文章だけを送る。Claude Code の有料プランのログインで動く（API キーは不要）。
import { readFileSync, writeFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const JA_CHAR = /[\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Han}]/u;
const SEGMENT_CHARS = 300; // 1つの区切りの目安の長さ
const BATCH_CHARS = 6000;  // 1回の claude -p で送る量の目安
const MAX_CHANGE = 0.3;    // これより大きく書き換えた区切りは元に戻す（作文・要約の防止）

export const SYSTEM_PROMPT = `あなたは音声認識（Whisper）の文字起こし結果の校正者です。
入力は文字起こしの区切りを並べた JSON 配列です。各区切りについて、音声の聞き違いによる誤りだけを直してください。
- 直すもの: 同音異義語・漢字の誤変換（例: 細心→最新の取り違え）、聞き違えた固有名詞・専門用語、明らかな誤字。
- 直さないもの: 言い回し・語順・文体・句読点・数字の書き方・フィラー（えー、あの等）。要約・言い換え・補足をしない。
- 判断に迷う箇所はそのまま残す。
- 単語リストが与えられたら、音が近い箇所はその表記を優先する。
出力は、入力と同じ個数・同じ順番の文字列の JSON 配列だけにしてください（説明やコードブロックは不要）。`;

export const isJapanese = (text) => JA_CHAR.test(text);

// 1行を文の切れ目で区切り、目安の長さごとにまとめる。
export function splitLine(line, max = SEGMENT_CHARS) {
  const sentences = line.split(/(?<=[。．！？!?](?![。．！？!?])|\.\s+)/u).filter(Boolean);
  const out = [];
  for (const s of sentences) {
    if (out.length && out[out.length - 1].length + s.length <= max) out[out.length - 1] += s;
    else out.push(s);
  }
  return out.length ? out : [line];
}

// ファイルを行に分け、見出し（■）と空行はそのまま、本文の行は区切りの並びにする。
export function parseTranscript(text) {
  return text.split('\n').map(line => (!line.trim() || line.startsWith('■ ')) ? { keep: line } : { segments: splitLine(line) });
}

export function joinTranscript(lines) {
  return lines.map(l => l.keep ?? l.segments.join('')).join('\n');
}

// 編集距離（文字単位）。
export function editDistance(a, b) {
  const A = [...a], B = [...b];
  let prev = Array.from({ length: B.length + 1 }, (_, j) => j);
  for (let i = 1; i <= A.length; i++) {
    const cur = [i];
    for (let j = 1; j <= B.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (A[i - 1] === B[j - 1] ? 0 : 1));
    prev = cur;
  }
  return prev[B.length];
}

// 手直し後の区切りを採用するか。空になった・大きく書き換えた場合は元のまま。
export function acceptEdit(original, edited, maxChange = MAX_CHANGE) {
  if (typeof edited !== 'string' || !edited.trim()) return original;
  const lead = original.match(/^\s*/)[0], trail = original.match(/\s*$/)[0];
  const e = lead + edited.trim() + trail;
  return editDistance(original, e) <= Math.max(2, original.length * maxChange) ? e : original;
}

// claude の返事から JSON 配列を取り出す。個数が合わなければ null。
export function parseReply(reply, count) {
  const m = reply.match(/\[[\s\S]*\]/);
  if (!m) return null;
  try { const arr = JSON.parse(m[0]); return Array.isArray(arr) && arr.length === count ? arr : null; } catch { return null; }
}

function runClaude(prompt, { model } = {}) {
  const args = ['-p', '--tools', '', '--no-session-persistence', '--system-prompt', SYSTEM_PROMPT];
  if (model) args.push('--model', model);
  return new Promise((resolve, reject) => {
    const child = spawn('claude', args, { stdio: ['pipe', 'pipe', 'pipe'] });
    let out = '', err = '';
    child.stdout.on('data', d => { out += d; });
    child.stderr.on('data', d => { err += d; });
    child.on('error', reject);
    child.on('close', code => code === 0 ? resolve(out) : reject(new Error(`claude が終了コード ${code} で止まりました: ${err.trim().slice(0, 300)}`)));
    child.stdin.end(prompt);
  });
}

// 区切りの配列を手直しして同じ個数の配列を返す。失敗したまとまりは元のまま。
export async function correctSegments(segments, { words = [], model, onProgress } = {}) {
  const result = [...segments];
  const batches = [];
  let cur = [];
  for (let i = 0; i < segments.length; i++) {
    if (cur.length && cur.reduce((n, j) => n + segments[j].length, 0) + segments[i].length > BATCH_CHARS) { batches.push(cur); cur = []; }
    cur.push(i);
  }
  if (cur.length) batches.push(cur);
  const wordNote = words.length ? `単語リスト: ${words.join('、')}\n\n` : '';
  for (const [b, idx] of batches.entries()) {
    onProgress?.(b, batches.length);
    const input = idx.map(i => segments[i].trim());
    let fixed = null;
    for (let attempt = 0; attempt < 2 && !fixed; attempt++) {
      try { fixed = parseReply(await runClaude(`${wordNote}${JSON.stringify(input, null, 1)}`, { model }), input.length); }
      catch (error) { console.error(error.message); }
    }
    if (!fixed) { console.error(`まとまり ${b + 1} は手直しできなかったので元のままにします。`); continue; }
    idx.forEach((i, k) => { result[i] = acceptEdit(segments[i], fixed[k]); });
  }
  onProgress?.(batches.length, batches.length);
  return result;
}

export async function correctTranscript(text, options) {
  const lines = parseTranscript(text);
  const flat = lines.flatMap(l => l.segments ?? []);
  const fixed = await correctSegments(flat, options);
  let k = 0;
  for (const l of lines) if (l.segments) l.segments = l.segments.map(() => fixed[k++]);
  return joinTranscript(lines);
}

async function main() {
  const argv = process.argv.slice(2);
  const opt = (name) => { const i = argv.indexOf(name); if (i < 0) return undefined; const v = argv[i + 1]; argv.splice(i, 2); return v; };
  const wordsFile = opt('--words'), model = opt('--model') ?? 'opus', outFile = opt('--out');
  const [input] = argv;
  if (!input) {
    console.error('使い方: node tools/tenaoshi.mjs 入力.txt [--words 単語リスト.txt] [--model opus] [--out 出力.txt]');
    process.exit(1);
  }
  const words = wordsFile ? readFileSync(wordsFile, 'utf8').split(/[\n,、]/).map(w => w.trim()).filter(Boolean) : [];
  const out = outFile ?? input.replace(/(\.txt)?$/, '.手直し.txt');
  const text = readFileSync(input, 'utf8');
  const fixed = await correctTranscript(text, { words, model, onProgress: (d, t) => process.stderr.write(`\r手直し中… ${d} / ${t}`) });
  process.stderr.write('\n');
  writeFileSync(out, fixed);
  console.log(`保存しました: ${out}`);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) main().catch(e => { console.error(e.message); process.exit(1); });
