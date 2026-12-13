import test from 'node:test';
import assert from 'node:assert/strict';
import { splitLine, parseTranscript, joinTranscript, acceptEdit, parseReply, editDistance } from '../tools/tenaoshi.mjs';

test('splitLine keeps every character and splits at sentence ends', () => {
  for (const s of ['今日は晴れ。明日は雨！本当？', 'Hello there. How are you? Fine.', 'あ。。い！？う', ''])
    assert.equal(splitLine(s, 1).join(''), s);
  assert.deepEqual(splitLine('今日は晴れ。明日は雨！本当？', 6), ['今日は晴れ。', '明日は雨！', '本当？']);
  assert.equal(splitLine('一文目。二文目。').length, 1);
});
test('parseTranscript keeps headings and blank lines as they are', () => {
  const text = '■ a.mp3\n\n本文です。続きです。\n\n■ b.mp3\n\nEnglish text.\n';
  const lines = parseTranscript(text);
  assert.equal(joinTranscript(lines), text);
  assert.equal(lines[0].keep, '■ a.mp3');
  assert.ok(lines[2].segments);
});
test('acceptEdit takes small fixes and rejects rewrites or empty replies', () => {
  assert.equal(acceptEdit('安全上の警告に最新の注意を払う。', '安全上の警告に細心の注意を払う。'), '安全上の警告に細心の注意を払う。');
  assert.equal(acceptEdit('あいうえお', '全く別の長い文章になってしまった'), 'あいうえお');
  assert.equal(acceptEdit(' Hello there. ', 'Hello, there.'), ' Hello, there. ');
  assert.equal(acceptEdit('元の文', ''), '元の文');
  assert.equal(acceptEdit('元の文', null), '元の文');
});
test('parseReply needs a JSON array with the same count', () => {
  assert.deepEqual(parseReply('```json\n["a","b"]\n```', 2), ['a', 'b']);
  assert.equal(parseReply('["a"]', 2), null);
  assert.equal(parseReply('すみません', 1), null);
  assert.equal(editDistance('kitten', 'sitting'), 3);
});
