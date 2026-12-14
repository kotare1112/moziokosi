import test from 'node:test';
import assert from 'node:assert/strict';
import { modelFileUrls, totalFromContentRange } from '../dist/model-download.mjs';
import { MODEL, MODEL_PHONE } from '../dist/audio-utils.mjs';

test('modelFileUrls matches the files Transformers.js loads', () => {
  assert.deepEqual(modelFileUrls(MODEL), [
    'https://huggingface.co/onnx-community/whisper-large-v3-turbo/resolve/main/onnx/encoder_model_fp16.onnx',
    'https://huggingface.co/onnx-community/whisper-large-v3-turbo/resolve/main/onnx/decoder_model_merged_fp16.onnx',
  ]);
});

test('totalFromContentRange', () => {
  assert.equal(totalFromContentRange('bytes 0-0/1274342603'), 1274342603);
  assert.ok(Number.isNaN(totalFromContentRange(null)));
  assert.ok(Number.isNaN(totalFromContentRange('bytes 0-0/*')));
});

test('modelFileUrls for the phone model', () => {
  assert.deepEqual(modelFileUrls(MODEL_PHONE).map(u => u.split('/').pop()), ['encoder_model_q4f16.onnx', 'decoder_model_merged_q4f16.onnx']);
});
