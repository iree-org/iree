// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Runs DISPATCH constants through the bridge on a real Dawn device: a WGSL
// shader reads them from var<immediate>.
//
// Needs the 'webgpu' npm package, found through IREE_WEBGPU_PACKAGE_ROOT:
//   npm install --prefix /tmp/iree-webgpu-validator webgpu
//   bazel test --test_env=IREE_WEBGPU_PACKAGE_ROOT=/tmp/iree-webgpu-validator \
//     --test_env=VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
//     //runtime/src/iree/hal/drivers/webgpu/test:webgpu_dawn_immediates_test

import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import test from 'node:test';
import {pathToFileURL} from 'node:url';

import {createImports} from '../webgpu_imports.mjs';

const OP_ENCODER_BEGIN = 0x10;
const OP_ENCODER_END = 0x11;
const OP_DISPATCH = 0x15;
const OP_RETURN = 0xFF;

const OUT_HANDLE_PTR = 0;
const LIMITS_PTR = 64;
const WGSL_PTR = 256;
const ENTRY_POINT_PTR = 2048;
const BLOCK_TABLE_PTR = 4096;
const BINDING_TABLE_PTR = 4352;
const BUILTINS_PTR = 4608;
const BLOCK_PTR = 8192;

const INVOCATIONS = 4;
const WGSL = `
var<immediate> scale: i32;
@group(0) @binding(0) var<storage, read_write> out: array<i32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  out[id.x] = scale * 10 + i32(id.x);
}
`;

async function importWebGpu() {
  const root = process.env.IREE_WEBGPU_PACKAGE_ROOT;
  if (!root) throw new Error('IREE_WEBGPU_PACKAGE_ROOT is not set');
  const require = createRequire(import.meta.url);
  return import(pathToFileURL(require.resolve('webgpu', {paths: [root]})));
}

function header(opcode, sizeWords) {
  return (opcode | (sizeWords << 16)) >>> 0;
}

// A one-dispatch stream writing |scale| * 10 + i to binding table slot 0.
function stream(pipelineHandle, layoutHandle, scale) {
  return [
    header(OP_ENCODER_BEGIN, 1),
    header(OP_DISPATCH, 8 + 3 + 1),
    pipelineHandle,
    layoutHandle,
    INVOCATIONS,
    1,
    1,
    /*binding_count=*/ 1,
    /*constant_word_count=*/ 1,
    /*slot=*/ 0,
    /*offset=*/ 0,
    /*length=*/ INVOCATIONS * 4,
    scale >>> 0,
    header(OP_ENCODER_END, 1),
    header(OP_RETURN, 1),
  ];
}

function expected(scale) {
  return Array.from({length: INVOCATIONS}, (_, i) => scale * 10 + i);
}

async function createFixture() {
  const {create, globals} = await importWebGpu();
  Object.assign(globalThis, globals);
  const dawn = create([]);

  // Records what the bridge asks Dawn for.
  const spy = {descriptor: null, device: null};
  const gpu = {
    wgslLanguageFeatures: dawn.wgslLanguageFeatures,
    async requestAdapter(options) {
      const adapter = await dawn.requestAdapter(options);
      return {
        limits: adapter.limits,
        async requestDevice(descriptor) {
          spy.descriptor = descriptor;
          spy.device = await adapter.requestDevice(descriptor);
          return spy.device;
        },
      };
    },
  };

  const memory = new WebAssembly.Memory({initial: 1});
  let completed = null;
  const context = {
    memory,
    gpu,
    complete: (token, status) => completed(status),
  };
  const imports = createImports(context);
  const u32 = () => new Uint32Array(memory.buffer);
  const awaitCompletion = (start) => new Promise((resolve) => {
    completed = resolve;
    start();
  });

  assert.equal(
      await awaitCompletion(
          () => imports.request_adapter(0, OUT_HANDLE_PTR, /*token=*/ 1)),
      0);
  const adapterHandle = u32()[OUT_HANDLE_PTR >> 2];
  assert.equal(
      await awaitCompletion(
          () => imports.adapter_request_device(
              adapterHandle, OUT_HANDLE_PTR, /*token=*/ 2)),
      0);
  const deviceHandle = u32()[OUT_HANDLE_PTR >> 2];
  imports.device_get_limits(deviceHandle, LIMITS_PTR);
  const maxImmediateSize = u32()[(LIMITS_PTR >> 2) + 8];

  const encoder = new TextEncoder();
  const wgsl = encoder.encode(WGSL);
  const entryPoint = encoder.encode('main');
  new Uint8Array(memory.buffer).set(wgsl, WGSL_PTR);
  new Uint8Array(memory.buffer).set(entryPoint, ENTRY_POINT_PTR);
  const device = spy.device;
  device.pushErrorScope('validation');
  const pipelineHandle = imports.device_create_compute_pipeline(
      deviceHandle, /*layoutHandle=*/ 0, WGSL_PTR, wgsl.length, ENTRY_POINT_PTR,
      entryPoint.length);
  const layoutHandle =
      imports.pipeline_get_bind_group_layout(pipelineHandle, 0);
  const queueHandle = imports.device_get_queue(deviceHandle);

  const output = device.createBuffer({
    size: INVOCATIONS * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
  });
  const outputHandle = context.insertWebGPUHandle(output);
  u32()[BINDING_TABLE_PTR >> 2] = outputHandle;
  u32()[(BINDING_TABLE_PTR >> 2) + 1] = 0;
  u32()[BLOCK_TABLE_PTR >> 2] = BLOCK_PTR;

  function writeStream(scale) {
    const words = stream(pipelineHandle, layoutHandle, scale);
    u32().set(words, BLOCK_PTR >> 2);
    return words.length;
  }

  async function readOutput() {
    const readback = device.createBuffer({
      size: INVOCATIONS * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const commands = device.createCommandEncoder();
    commands.copyBufferToBuffer(output, 0, readback, 0, INVOCATIONS * 4);
    device.queue.submit([commands.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const values = Array.from(new Int32Array(readback.getMappedRange()));
    readback.unmap();
    readback.destroy();
    device.queue.writeBuffer(output, 0, new Int32Array(INVOCATIONS));
    return values;
  }

  return {
    imports,
    spy,
    device,
    deviceHandle,
    queueHandle,
    maxImmediateSize,
    writeStream,
    readOutput,
  };
}

test('dispatch constants reach var<immediate> on Dawn', async (t) => {
  const fixture = await createFixture();
  const {imports, device, deviceHandle, queueHandle} = fixture;

  await t.test('the device requests and reports the immediates', () => {
    assert.ok(fixture.maxImmediateSize >= 4, `${fixture.maxImmediateSize}`);
    assert.deepEqual(
        fixture.spy.descriptor,
        {requiredLimits: {maxImmediateSize: fixture.maxImmediateSize}});
  });

  await t.test('immediate execution sees each constant', async () => {
    for (const scale of [7, -3]) {
      const wordCount = fixture.writeStream(scale);
      imports.execute_instructions(
          deviceHandle, queueHandle, BLOCK_TABLE_PTR, /*blockCount=*/ 1,
          wordCount, wordCount, BINDING_TABLE_PTR, /*bindingCount=*/ 1,
          BUILTINS_PTR);
      assert.deepEqual(await fixture.readOutput(), expected(scale));
    }
  });

  await t.test('each recording replays its own constant', async () => {
    const recordings = new Map();
    for (const scale of [5, 9]) {
      const wordCount = fixture.writeStream(scale);
      recordings.set(
          scale,
          imports.create_recording(
              deviceHandle, BLOCK_TABLE_PTR, /*blockCount=*/ 1, wordCount,
              wordCount, /*staticBindingTablePtr=*/ 0,
              /*staticBindingCount=*/ 0, /*dynamicBindingCount=*/ 1,
              BUILTINS_PTR));
    }
    // Overwriting the stream must not reach the recordings.
    fixture.writeStream(0);
    for (const scale of [5, 9, 5]) {
      assert.equal(
          imports.execute_recording(
              recordings.get(scale), queueHandle, BINDING_TABLE_PTR),
          0);
      assert.deepEqual(await fixture.readOutput(), expected(scale));
    }
  });

  assert.equal(await device.popErrorScope(), null);
  device.destroy();
});
