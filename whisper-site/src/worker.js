// Static assets are served by Cloudflare directly; only /models/* runs this script (run_worker_first).
// Model files over Workers' 25 MiB asset limit are stored as name.part000… with name.parts.json, built by
// tools/build-mobile-model.py; they are served here as one file. The page downloads model files with single Range
// requests, so every file under /models/ answers those itself: the asset server may ignore Range and answers the
// browser's revalidation with a bodiless 304, which the downloader cannot use.

// "bytes=a-b" / "bytes=a-" / "bytes=-n" → { start, end, partial }; no header → the whole file; anything else → null.
function parseRange(header, size) {
  if (!header) return { start: 0, end: size - 1, partial: false };
  const m = /^bytes=(\d*)-(\d*)$/.exec(header.trim());
  if (!m || (!m[1] && !m[2])) return null;
  let start, end;
  if (m[1]) { start = Number(m[1]); end = m[2] ? Math.min(Number(m[2]), size - 1) : size - 1; }
  else { start = Math.max(0, size - Number(m[2])); end = size - 1; }
  return start <= end && start < size ? { start, end, partial: true } : null;
}

// Copies bytes [skip, skip + count) of a stream into writable, leaving writable open.
async function copySlice(body, writable, skip, count) {
  const reader = body.getReader();
  const writer = writable.getWriter();
  try {
    while (count > 0) {
      const { done, value } = await reader.read();
      if (done) throw new Error('part ended early');
      if (skip >= value.length) { skip -= value.length; continue; }
      const piece = value.subarray(skip, Math.min(value.length, skip + count));
      skip = 0; count -= piece.length;
      await writer.write(piece);
    }
  } finally { writer.releaseLock(); reader.cancel().catch(() => {}); }
}

function headersFor(r, size, type = 'application/octet-stream') {
  const headers = { 'Content-Type': type, 'Content-Length': String(r.end - r.start + 1), 'Accept-Ranges': 'bytes', 'Cache-Control': 'no-cache' };
  if (r.partial) headers['Content-Range'] = `bytes ${r.start}-${r.end}/${size}`;
  return headers;
}

export default {
  async fetch(request, env) {
    if (request.method !== 'GET' && request.method !== 'HEAD') return new Response(null, { status: 405 });
    const url = new URL(request.url);
    const manifest = await env.ASSETS.fetch(new URL(url.pathname + '.parts.json', url));
    if (!manifest.ok) {
      // A file that fits in one asset (≤ 25 MiB): read it and answer the range here.
      const asset = await env.ASSETS.fetch(new URL(url.pathname, url));
      if (!asset.ok) return asset;
      const bytes = new Uint8Array(await asset.arrayBuffer());
      const r = parseRange(request.headers.get('Range'), bytes.length);
      if (!r) return new Response(null, { status: 416, headers: { 'Content-Range': `bytes */${bytes.length}` } });
      const headers = headersFor(r, bytes.length, asset.headers.get('Content-Type') || undefined);
      return new Response(request.method === 'HEAD' ? null : bytes.slice(r.start, r.end + 1), { status: r.partial ? 206 : 200, headers });
    }
    const { size, parts } = await manifest.json();
    const r = parseRange(request.headers.get('Range'), size);
    if (!r) return new Response(null, { status: 416, headers: { 'Content-Range': `bytes */${size}` } });
    const headers = headersFor(r, size);
    const status = r.partial ? 206 : 200;
    if (request.method === 'HEAD') return new Response(null, { status, headers });
    const { readable, writable } = new FixedLengthStream(r.end - r.start + 1);
    (async () => {
      let offset = 0;
      for (const [i, length] of parts.entries()) {
        const a = Math.max(r.start, offset), b = Math.min(r.end, offset + length - 1);
        if (a <= b) {
          const name = `${url.pathname}.part${String(i).padStart(3, '0')}`;
          const part = await env.ASSETS.fetch(new URL(name, url), { headers: { Range: `bytes=${a - offset}-${b - offset}` } });
          if (part.status === 206) await part.body.pipeTo(writable, { preventClose: true });
          else if (part.ok) await copySlice(part.body, writable, a - offset, b - a + 1); // the binding may ignore Range
          else throw new Error(`part ${name}: ${part.status}`);
        }
        offset += length;
      }
      await writable.close();
    })().catch(error => writable.abort(error));
    return new Response(readable, { status, headers });
  },
};
