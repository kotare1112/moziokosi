import test from 'node:test';
import assert from 'node:assert/strict';
import { modelFileUrls, totalFromContentRange } from '../dist/model-download.mjs';
import { MODEL } from '../dist/audio-utils.mjs';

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
