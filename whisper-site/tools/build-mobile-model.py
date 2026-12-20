"""Builds the phone model served by this site (dist/models/local/whisper-mobile).

iPhone Safari is killed while ONNX Runtime builds the stock q4f16 sessions (it copies every weight several times).
This writes the same q4f16 weights in ONNX external-data form (the runtime then skips most of those copies) and
computes the decoder's logits with Gemm(transB=1) on the token embedding instead of MatMul on a Transpose of it
(which the runtime would fold into a second 133 MB copy at load). The arithmetic is unchanged.
Files over 24 MB are cut into .partNNN pieces plus a .parts.json manifest (Workers assets allow 25 MiB per file);
the page downloads the pieces one by one and writes them back into one file (dist/model-download.mjs).

The encoder still killed the page on an iPhone 17 Pro Max when built as one session, so it is cut at layer
boundaries into ENCODER_PIECES models (local/whisper-mobile-enc0…), built one after another by the page and run in
a chain; local/whisper-mobile then carries a stand-in encoder that is never run (Transformers.js loads one).

Usage: oxvenv/bin/python tools/build-mobile-model.py   (needs: pip install onnx numpy)
"""
import json, os, shutil, sys, urllib.request
import numpy as np
import onnx
import onnx.utils
from onnx import numpy_helper

REPO = 'https://huggingface.co/onnx-community/whisper-large-v3-turbo/resolve/main/'
MODELS = os.path.join(os.path.dirname(__file__), '..', 'dist', 'models', 'local')
OUT = os.path.join(MODELS, 'whisper-mobile')
ENCODER_PIECES = 4
ENCODER_LAYERS = 32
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

def gemm_lm_head(m):
    # Both If branches compute logits as MatMul(hidden, Transpose(embed_tokens)); the runtime folds that Transpose
    # into a second 133 MB copy of the table at load. Gemm(transB=1) reads the table as it is (logits measured
    # identical on CPU).
    w = next(t for t in m.graph.initializer if t.name == EMBED)
    vocab, dim = w.dims
    m.graph.initializer.extend([numpy_helper.from_array(np.array([-1, dim], np.int64), 'lm_flat_shape'), numpy_helper.from_array(np.array([vocab], np.int64), 'lm_vocab'),
                                numpy_helper.from_array(np.array([0], np.int64), 'lm_zero'), numpy_helper.from_array(np.array([2], np.int64), 'lm_two')])
    replaced = 0
    for n in m.graph.node:
        for a in n.attribute:
            if a.type != onnx.AttributeProto.GRAPH: continue
            nodes = []
            for x in a.g.node:
                if x.op_type == 'Transpose' and list(x.output) == [EMBED_T]: continue
                if x.op_type == 'MatMul' and x.input[1] == EMBED_T:
                    h, out, p = x.input[0], x.output[0], a.name + '_lm_'
                    nodes += [onnx.helper.make_node('Shape', [h], [p + 'shape']),
                              onnx.helper.make_node('Slice', [p + 'shape', 'lm_zero', 'lm_two'], [p + 'lead']),
                              onnx.helper.make_node('Concat', [p + 'lead', 'lm_vocab'], [p + 'outshape'], axis=0),
                              onnx.helper.make_node('Reshape', [h, 'lm_flat_shape'], [p + 'flat']),
                              onnx.helper.make_node('Gemm', [p + 'flat', EMBED], [p + 'logits2d'], transB=1),
                              onnx.helper.make_node('Reshape', [p + 'logits2d', p + 'outshape'], [out])]
                    replaced += 1
                    continue
                nodes.append(x)
            del a.g.node[:]; a.g.node.extend(nodes)
    assert replaced == 2, replaced
    onnx.checker.check_model(m)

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

def save(m, dst, threshold):
    onnx.save_model(m, dst, save_as_external_data=True, all_tensors_to_one_file=True, location=os.path.basename(dst) + '_data', size_threshold=threshold)
    for f in (dst, dst + '_data'): split(f)

def stand_in_encoder(real):
    # Same input and output (name, type, shape) as the real encoder, no weights: Transformers.js insists on loading
    # an encoder. It is never run; it would output zeros.
    i, o = real.graph.input[0], real.graph.output[0]
    dims = [d.dim_value or 1 for d in o.type.tensor_type.shape.dim]
    shape = numpy_helper.from_array(np.array(dims, dtype=np.int64), 'shape')
    zero = onnx.helper.make_tensor('zero', o.type.tensor_type.elem_type, [1], [0])
    g = onnx.helper.make_graph([onnx.helper.make_node('ConstantOfShape', ['shape'], [o.name], value=zero)], 'stand_in', [i], [o], [shape])
    return onnx.helper.make_model(g, opset_imports=real.opset_import, ir_version=real.ir_version)

def main():
    for d in os.listdir(MODELS) if os.path.isdir(MODELS) else []:
        if d.startswith('whisper-mobile'): shutil.rmtree(os.path.join(MODELS, d))
    os.makedirs(os.path.join(OUT, 'onnx'))
    for c in CONFIGS: shutil.copy(fetch(c), os.path.join(OUT, c))
    # Tensors under 1 MB stay inline (the runtime rejects the merged decoder when tiny If-branch constants are external).
    decoder = onnx.load(fetch('onnx/decoder_model_merged_q4f16.onnx'))
    gemm_lm_head(decoder)
    save(decoder, os.path.join(OUT, 'onnx', 'decoder_model_merged_q4f16.onnx'), 1024 * 1024)
    encoder = onnx.load(fetch('onnx/encoder_model_q4f16.onnx'))
    onnx.save_model(stand_in_encoder(encoder), os.path.join(OUT, 'onnx', 'encoder_model_q4f16.onnx'))
    per = ENCODER_LAYERS // ENCODER_PIECES
    bounds = [encoder.graph.input[0].name] + [f'/layers.{per * (k + 1) - 1}/Add_1_output_0' for k in range(ENCODER_PIECES - 1)] + [encoder.graph.output[0].name]
    extractor = onnx.utils.Extractor(encoder)
    for k in range(ENCODER_PIECES):
        piece = extractor.extract_model([bounds[k]], [bounds[k + 1]])
        assert [x.name for x in piece.graph.input] == [bounds[k]], piece.graph.input
        d = os.path.join(MODELS, f'whisper-mobile-enc{k}')
        os.makedirs(os.path.join(d, 'onnx'))
        with open(os.path.join(d, 'config.json'), 'w') as f: json.dump({'model_type': 'custom'}, f)
        save(piece, os.path.join(d, 'onnx', 'model.onnx'), 1024)
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(MODELS) for f in fs)
    print('done', MODELS, round(total / 1e6), 'MB')

if __name__ == '__main__':
    sys.exit(main())
