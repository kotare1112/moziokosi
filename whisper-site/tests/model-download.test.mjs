import test from 'node:test';
import assert from 'node:assert/strict';
import { modelFileUrls, totalFromContentRange } from '../dist/model-download.mjs';
import { MODEL, MODEL_PHONE } from '../dist/audio-utils.mjs';

test('modelFileUrls matches the files Transformers.js loads', () => {
  assert.deepEqual(modelFileUrls(MODEL, 'https://example.com'), [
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
  const base = 'https://example.com/models/local/';
  assert.deepEqual(modelFileUrls(MODEL_PHONE, 'https://example.com'), [
    base + 'whisper-mobile/onnx/encoder_model_q4f16.onnx',
    base + 'whisper-mobile/onnx/decoder_model_merged_q4f16.onnx',
    base + 'whisper-mobile/onnx/decoder_model_merged_q4f16.onnx_data',
    ...[0, 1, 2, 3].flatMap(k => [base + `whisper-mobile-enc${k}/onnx/model.onnx`, base + `whisper-mobile-enc${k}/onnx/model.onnx_data`]),
  ]);
});
