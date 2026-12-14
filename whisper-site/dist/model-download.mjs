// Downloads the large model files into Transformers.js' browser cache before the pipeline asks for them.
// The stock loader holds the whole file in memory while downloading and keeps nothing if the page dies,
// which on iPhone Safari (per-page memory limit) means a reload and a fresh 1.6 GB download every time.
// Here each file arrives in ranged chunks written straight to disk (OPFS), so memory stays at one chunk
// and a reload resumes where it stopped. The finished file stays in OPFS and Transformers.js reads it from there
// through modelCache() (env.customCache); copying it into the Cache API made iPhone Safari load the whole file into
// memory and kill the page. The model bytes are identical, only the way they arrive and are stored changes.
export const CACHE_NAME = 'transformers-cache';
export const CHUNK_BYTES = 16 * 1024 * 1024;

// Model files as Transformers.js requests them: from Hugging Face, or for a `local` model from <origin>/models/<id>/.
export function modelBase(model, origin) {
  return model.local ? `${origin}/models/${model.id}/` : `https://huggingface.co/${model.id}/resolve/${encodeURIComponent(model.revision ?? 'main')}/`;
}
export function modelFileUrls(model, origin) {
  const suffix = { fp32: '', fp16: '_fp16', q8: '_quantized', int8: '_int8', uint8: '_uint8', q4: '_q4', q4f16: '_q4f16', bnb4: '_bnb4' };
  return Object.entries(model.dtype).flatMap(([name, dtype]) => {
    const url = `${modelBase(model, origin)}onnx/${name}${suffix[dtype] ?? ''}.onnx`;
    return model.externalData?.[name] ? [url, url + '_data'] : [url];
  });
}

// Parses "bytes 0-9/1274342603" → 1274342603.
export function totalFromContentRange(value) {
  const m = /\/(\d+)\s*$/.exec(value ?? '');
  return m ? Number(m[1]) : NaN;
}

export function partName(url) {
  let h = 0;
  for (const c of url) h = (h * 31 + c.codePointAt(0)) >>> 0;
  return `part-${h.toString(36)}-${url.split('/').pop()}`;
}

async function fetchRange(url, start, end) {
  for (let attempt = 0; ; attempt++) {
    try {
      // no-store: a revalidation would turn the ranged request into a 304 without bytes.
      const r = await fetch(url, { headers: { Range: `bytes=${start}-${end}` }, cache: 'no-store' });
      if (r.status !== 206) throw Object.assign(new Error(`Range request failed (${r.status})`), { fatal: r.status >= 400 && r.status < 500 && r.status !== 408 && r.status !== 429 });
      const bytes = new Uint8Array(await r.arrayBuffer());
      if (bytes.length !== end - start + 1) throw new Error('Short model chunk');
      return { bytes, range: r.headers.get('Content-Range') };
    } catch (error) {
      // Phones drop connections; wait up to ~4 minutes in total before giving up (what is on disk is kept).
      if (error.fatal || attempt >= 9) throw error;
      await new Promise(res => setTimeout(res, Math.min(30000, 1000 * 2 ** attempt)));
    }
  }
}

async function opfsFile(url) {
  const name = partName(url);
  try {
    const root = await navigator.storage.getDirectory();
    const total = Number(await (await (await root.getFileHandle(name + '.size')).getFile()).text());
    const file = await (await root.getFileHandle(name)).getFile();
    return total > 0 && file.size === total ? file : null;
  } catch { return null; }
}

// A Cache API look-alike for Transformers.js: finished downloads come from OPFS, everything else (small config
// files, and model files an earlier version of the site put in the browser cache) from the browser cache.
// gate(key), if given, is awaited before a model file is handed out (used to load the models one after another).
export function modelCache(gate = async () => {}) {
  const browser = caches.open(CACHE_NAME);
  return {
    async match(key) {
      if (typeof key === 'string' && /\.onnx(_data)?$/.test(key)) await gate(key);
      const file = typeof key === 'string' && /\.onnx(_data)?$/.test(key) ? await opfsFile(key) : null;
      if (file) return new Response(file, { headers: { 'Content-Length': String(file.size), 'Content-Type': 'application/octet-stream' } });
      return (await browser).match(key);
    },
    async put(key, response) { return (await browser).put(key, response); },
  };
}

// onProgress(loaded, total) is called after every chunk (and once at the start when resuming or already stored).
export async function downloadToCache(url, onProgress = () => {}) {
  const cached = (await opfsFile(url)) ?? (await (await caches.open(CACHE_NAME)).match(url));
  if (cached) {
    const size = cached.size ?? (Number(cached.headers.get('Content-Length')) || 0);
    onProgress(size, size);
    return;
  }
  const root = await navigator.storage.getDirectory();
  const name = partName(url);
  const total = totalFromContentRange((await fetchRange(url, 0, 0)).range);
  if (!Number.isFinite(total)) throw new Error('Unknown model file size');
  const sizeAccess = await (await root.getFileHandle(name + '.size', { create: true })).createSyncAccessHandle();
  try { const bytes = new TextEncoder().encode(String(total)); sizeAccess.truncate(0); sizeAccess.write(bytes, { at: 0 }); sizeAccess.flush(); }
  finally { sizeAccess.close(); }
  const handle = await root.getFileHandle(name, { create: true });
  const access = await handle.createSyncAccessHandle();
  try {
    let offset = access.getSize();
    if (offset > total) { access.truncate(0); offset = 0; }
    onProgress(offset, total);
    while (offset < total) {
      const end = Math.min(offset + CHUNK_BYTES, total) - 1;
      const { bytes } = await fetchRange(url, offset, end);
      access.write(bytes, { at: offset });
      access.flush();
      offset += bytes.length;
      onProgress(offset, total);
    }
  } finally { access.close(); }
}

// Deletes downloads (finished or partial) of model files that are not in keepUrls, e.g. the 1.6 GB fp16 files
// a phone fetched before it switched to the light model.
export async function removeOtherModels(keepUrls) {
  const keep = new Set(keepUrls.flatMap(u => [partName(u), partName(u) + '.size']));
  const root = await navigator.storage.getDirectory();
  const names = [];
  for await (const name of root.keys()) if (name.startsWith('part-') && !keep.has(name)) names.push(name);
  for (const name of names) await root.removeEntry(name).catch(() => {});
}
