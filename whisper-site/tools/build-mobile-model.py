"""Builds the phone model served by this site (dist/models/local/whisper-mobile).

iPhone Safari is killed while ONNX Runtime builds the stock q4f16 sessions (it copies every weight several times).
This writes the same q4f16 weights in ONNX external-data form (the runtime then skips most of those copies) and
stores the decoder's transposed token embedding as a weight instead of a Transpose inside both If branches
(each branch otherwise folds its own 133 MB copy at load). The arithmetic is unchanged.
Files over 24 MB are cut into .partNNN pieces plus a .parts.json manifest (Workers assets allow 25 MiB per file);
the page downloads the pieces one by one and writes them back into one file (dist/model-download.mjs).

Usage: oxvenv/bin/python tools/build-mobile-model.py   (needs: pip install onnx numpy)
"""
import json, os, shutil, sys, urllib.request
import numpy as np
import onnx
from onnx import numpy_helper

REPO = 'https://huggingface.co/onnx-community/whisper-large-v3-turbo/resolve/main/'
OUT = os.path.join(os.path.dirname(__file__), '..', 'dist', 'models', 'local', 'whisper-mobile')
CACHE = os.path.join(os.path.dirname(__file__), '..', '.model-cache')
CONFIGS = ['config.json', 'generation_config.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json',
           'special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'merges.txt', 'normalizer.json']
PART = 24 * 1024 * 1024
EMBED = 'model.decoder.embed_tokens.weight_merged_0'
EMBED_T = 'model.decoder.embed_tokens.weight_transposed'

def fetch(name):
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print('download', name)
        with urllib.request.urlopen(REPO + name) as r, open(path + '.tmp', 'wb') as f: shutil.copyfileobj(r, f, 1 << 20)
        os.replace(path + '.tmp', path)
    return path

def transpose_embedding(m):
    w = next(t for t in m.graph.initializer if t.name == EMBED)
    m.graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(numpy_helper.to_array(w).T), EMBED_T))
    removed = 0
    for n in m.graph.node:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                keep = [x for x in a.g.node if not (x.op_type == 'Transpose' and list(x.output) == [EMBED_T])]
                removed += len(a.g.node) - len(keep)
                del a.g.node[:]; a.g.node.extend(keep)
    assert removed == 2, removed

def split(path):
    size = os.path.getsize(path)
    if size <= PART: return
    parts = []
    with open(path, 'rb') as f:
        while chunk := f.read(PART):
            name = f'{os.path.basename(path)}.part{len(parts):03d}'
            with open(os.path.join(os.path.dirname(path), name), 'wb') as p: p.write(chunk)
            parts.append(len(chunk))
    with open(path + '.parts.json', 'w') as f: json.dump({'size': size, 'parts': parts}, f)
    os.remove(path)

def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(os.path.join(OUT, 'onnx'))
    for c in CONFIGS: shutil.copy(fetch(c), os.path.join(OUT, c))
    # Tensors under 1 MB stay inline (the runtime rejects the merged decoder when tiny If-branch constants are external).
    for name, fix, threshold in [('encoder_model_q4f16', False, 1024), ('decoder_model_merged_q4f16', True, 1024 * 1024)]:
        m = onnx.load(fetch(f'onnx/{name}.onnx'))
        if fix: transpose_embedding(m)
        dst = os.path.join(OUT, 'onnx', f'{name}.onnx')
        onnx.save_model(m, dst, save_as_external_data=True, all_tensors_to_one_file=True, location=f'{name}.onnx_data', size_threshold=threshold)
        for f in (dst, dst + '_data'): split(f)
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs)
    print('done', OUT, round(total / 1e6), 'MB')

if __name__ == '__main__':
    sys.exit(main())
