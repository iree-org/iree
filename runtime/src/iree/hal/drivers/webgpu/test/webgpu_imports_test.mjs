// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Decodes DISPATCH instructions against a recording mock of the WebGPU API.

import assert from 'node:assert/strict';
import test from 'node:test';

import {createImports} from '../webgpu_imports.mjs';

const OP_ENCODER_BEGIN = 0x10;
const OP_ENCODER_END = 0x11;
const OP_DISPATCH = 0x15;
const OP_PAD = 0x21;
const OP_RETURN = 0xFF;

const BLOCK_TABLE_PTR = 0;
const BINDING_TABLE_PTR = 256;
const BUILTINS_PTR = 512;
const BLOCK_PTR = 1024;

function header(opcode, sizeWords) {
  return (opcode | (sizeWords << 16)) >>> 0;
}

function dispatchWords(constants) {
  return [
    header(OP_DISPATCH, 8 + 3 + constants.length),
    0,  // pipeline handle, patched by run().
    0,  // bind group layout handle, patched by run().
    2,
    3,
    5,
    1,
    constants.length,
    0,
    4,
    16,
    ...constants,
  ];
}

// Executes ENCODER_BEGIN, the DISPATCH, ENCODER_END and RETURN, directly or
// through a recording; returns the bridge result and the calls the encoder and
// compute pass saw.
function run(
    constants,
    {withSetImmediates = true, recorded = false, padWords = 0} = {}) {
  const memory = new WebAssembly.Memory({initial: 1});
  const context = {memory, complete() {}};
  const imports = createImports(context);

  const calls = [];
  const pass = {
    setPipeline(pipeline) {
      calls.push(['setPipeline', pipeline]);
    },
    setBindGroup(index, group) {
      calls.push(['setBindGroup', index]);
    },
    dispatchWorkgroups(x, y, z) {
      calls.push(['dispatchWorkgroups', x, y, z]);
    },
    end() {
      calls.push(['end']);
    },
  };
  if (withSetImmediates) {
    pass.setImmediates = (offset, data) => {
      calls.push(['setImmediates', offset, Array.from(data)]);
    };
  }
  const device = {
    createCommandEncoder() {
      return {
        beginComputePass() {
          calls.push(['beginComputePass']);
          return pass;
        },
        finish: () => ({}),
      };
    },
    createBindGroup(descriptor) {
      return descriptor;
    },
  };
  const queue = {submit() {}};

  const deviceHandle = context.insertWebGPUHandle(device);
  const queueHandle = context.insertWebGPUHandle(queue);
  const pipelineHandle = context.insertWebGPUHandle({name: 'pipeline'});
  const layoutHandle = context.insertWebGPUHandle({name: 'layout'});
  const bufferHandle = context.insertWebGPUHandle({name: 'buffer'});

  const dispatch = dispatchWords(constants);
  dispatch[1] = pipelineHandle;
  dispatch[2] = layoutHandle;
  // A PAD's contents are never read; poison them.
  const pad = padWords > 0 ?
      [header(OP_PAD, padWords), ...new Array(padWords - 1).fill(0xFFFFFFFF)] :
      [];
  const words = [
    header(OP_ENCODER_BEGIN, 1),
    ...pad,
    ...dispatch,
    header(OP_ENCODER_END, 1),
    header(OP_RETURN, 1),
  ];
  const view = new Uint32Array(memory.buffer);
  view.set(words, BLOCK_PTR >> 2);
  view[BLOCK_TABLE_PTR >> 2] = BLOCK_PTR;
  view[BINDING_TABLE_PTR >> 2] = bufferHandle;
  view[(BINDING_TABLE_PTR >> 2) + 1] = 0;

  let result;
  if (recorded) {
    const recording = imports.create_recording(
        deviceHandle, BLOCK_TABLE_PTR, /*blockCount=*/ 1,
        /*blockWordCapacity=*/ words.length,
        /*lastBlockWordCount=*/ words.length, /*staticBindingTablePtr=*/ 0,
        /*staticBindingCount=*/ 0, /*dynamicBindingCount=*/ 1, BUILTINS_PTR);
    result =
        imports.execute_recording(recording, queueHandle, BINDING_TABLE_PTR);
  } else {
    result = imports.execute_instructions(
        deviceHandle, queueHandle, BLOCK_TABLE_PTR, /*blockCount=*/ 1,
        /*blockWordCapacity=*/ words.length,
        /*lastBlockWordCount=*/ words.length, BINDING_TABLE_PTR,
        /*bindingCount=*/ 1, BUILTINS_PTR);
  }
  return {result, calls: calls.map((call) => call[0]), details: calls};
}

test('setImmediates receives the constant bytes before the dispatch', () => {
  const {result, calls, details} = run([0x04030201, 0x08070605]);
  assert.equal(result, 0);
  assert.deepEqual(calls, [
    'beginComputePass',
    'setPipeline',
    'setBindGroup',
    'setImmediates',
    'dispatchWorkgroups',
    'end',
  ]);
  assert.deepEqual(details[3], ['setImmediates', 0, [1, 2, 3, 4, 5, 6, 7, 8]]);
  assert.deepEqual(details[4], ['dispatchWorkgroups', 2, 3, 5]);
});

test('a dispatch without constants makes no setImmediates call', () => {
  const {result, calls} = run([]);
  assert.equal(result, 0);
  assert.deepEqual(calls, [
    'beginComputePass',
    'setPipeline',
    'setBindGroup',
    'dispatchWorkgroups',
    'end',
  ]);
});

test('a PAD is skipped whole', () => {
  const {result, calls} = run([], {padWords: 3});
  assert.equal(result, 0);
  assert.deepEqual(calls, [
    'beginComputePass',
    'setPipeline',
    'setBindGroup',
    'dispatchWorkgroups',
    'end',
  ]);
});

test('constants without setImmediates fail without dispatching', () => {
  for (const recorded of [false, true]) {
    const {result, calls} = run([7], {withSetImmediates: false, recorded});
    assert.notEqual(result, 0, `recorded=${recorded}`);
    assert.deepEqual(
        calls, ['beginComputePass', 'setPipeline', 'setBindGroup', 'end'],
        `recorded=${recorded}`);
  }
});

// Requests a device from a mock adapter granting 64 immediate bytes; returns
// the requestDevice descriptor and limits word 8.
async function requestDevice(wgslFeatures) {
  const memory = new WebAssembly.Memory({initial: 1});
  let completed;
  const done = new Promise((resolve) => completed = resolve);
  const context = {
    memory,
    complete: (token, status) => completed(status),
    gpu: {wgslLanguageFeatures: new Set(wgslFeatures)},
  };
  const imports = createImports(context);
  const limits = {maxImmediateSize: 64};
  let descriptor;
  const adapter = {
    limits,
    requestDevice(requested) {
      descriptor = requested;
      return Promise.resolve({limits});
    },
  };
  const adapterHandle = context.insertWebGPUHandle(adapter);
  imports.adapter_request_device(adapterHandle, /*outDeviceHandlePtr=*/ 0, 1);
  assert.equal(await done, 0);
  const deviceHandle = new Uint32Array(memory.buffer)[0];
  imports.device_get_limits(deviceHandle, /*destPtr=*/ 64);
  return {descriptor, maxImmediateSize: new Uint32Array(memory.buffer)[16 + 8]};
}

test('a device requests and reports the adapter immediates', async () => {
  const {descriptor, maxImmediateSize} =
      await requestDevice(['immediate_address_space']);
  assert.deepEqual(descriptor, {requiredLimits: {maxImmediateSize: 64}});
  assert.equal(maxImmediateSize, 64);
});

test('without WGSL immediates a device reports none', async () => {
  const {descriptor, maxImmediateSize} = await requestDevice([]);
  assert.deepEqual(descriptor, {});
  assert.equal(maxImmediateSize, 0);
});

test('an encoder without setImmediates reports no immediates', async () => {
  const saved = globalThis.GPUComputePassEncoder;
  globalThis.GPUComputePassEncoder = class {};
  try {
    const {descriptor, maxImmediateSize} =
        await requestDevice(['immediate_address_space']);
    assert.deepEqual(descriptor, {});
    assert.equal(maxImmediateSize, 0);
  } finally {
    globalThis.GPUComputePassEncoder = saved;
  }
});

const OP_FILL_BUFFER = 0x13;

// Executes a FILL of |length| bytes at |offset| on a mock device whose error
// scopes report |scopeError|, then registers a completion; returns the
// ordered device and queue events and the completion status.
async function runFill({offset = 2, length = 6, scopeError = null} = {}) {
  const memory = new WebAssembly.Memory({initial: 1});
  let completed;
  const done = new Promise((resolve) => completed = resolve);
  const context = {memory, complete: (token, status) => completed(status)};
  const imports = createImports(context);

  const events = [];
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups() {},
    end() {},
  };
  const scopes = [];
  const device = {
    createCommandEncoder() {
      return {beginComputePass: () => pass, finish: () => ({})};
    },
    createBindGroup(descriptor) {
      return descriptor;
    },
    createBuffer() {
      return {
        getMappedRange: () => new ArrayBuffer(16),
        unmap() {},
        destroy() {
          events.push('destroy');
        },
      };
    },
    pushErrorScope(filter) {
      events.push(`push ${filter}`);
      scopes.push(filter);
    },
    popErrorScope() {
      const filter = scopes.pop();
      return Promise.resolve(filter === scopeError?.filter ? scopeError : null);
    },
  };
  const queue = {
    submit() {
      events.push('submit');
    },
    onSubmittedWorkDone: () => Promise.resolve(),
  };

  const deviceHandle = context.insertWebGPUHandle(device);
  const queueHandle = context.insertWebGPUHandle(queue);
  const bufferHandle = context.insertWebGPUHandle({name: 'buffer'});
  const pipelineHandle = context.insertWebGPUHandle({name: 'fill'});
  const layoutHandle = context.insertWebGPUHandle({name: 'fill layout'});

  const words = [
    header(OP_ENCODER_BEGIN, 1),
    header(OP_FILL_BUFFER, 6),
    0,
    offset,
    length,
    0x07070707,
    1,
    header(OP_ENCODER_END, 1),
    header(OP_RETURN, 1),
  ];
  const view = new Uint32Array(memory.buffer);
  view.set(words, BLOCK_PTR >> 2);
  view[BLOCK_TABLE_PTR >> 2] = BLOCK_PTR;
  view[BINDING_TABLE_PTR >> 2] = bufferHandle;
  view[(BINDING_TABLE_PTR >> 2) + 1] = 0;
  view[BUILTINS_PTR >> 2] = pipelineHandle;
  view[(BUILTINS_PTR >> 2) + 1] = layoutHandle;

  const result = imports.execute_instructions(
      deviceHandle, queueHandle, BLOCK_TABLE_PTR, /*blockCount=*/ 1,
      /*blockWordCapacity=*/ words.length,
      /*lastBlockWordCount=*/ words.length, BINDING_TABLE_PTR,
      /*bindingCount=*/ 1, BUILTINS_PTR);
  imports.queue_on_submitted_work_done(queueHandle, /*token=*/ 3);
  return {result, events, status: await done};
}

test('a fill destroys its parameter buffer after the submit', async () => {
  const {result, events} = await runFill();
  assert.equal(result, 0);
  const submitted = events.indexOf('submit');
  assert.notEqual(submitted, -1);
  assert.ok(submitted < events.indexOf('destroy'), events.join(', '));
});

test('a submit without errors completes OK', async () => {
  const {status} = await runFill();
  assert.equal(status, 0);
});

test('a validation error fails the completion', async () => {
  const {status} = await runFill({
    scopeError:
        {filter: 'validation', message: 'used in submit while destroyed'},
  });
  assert.equal(status, 13);  // INTERNAL
});

test('an out-of-memory error exhausts the completion', async () => {
  const {status} = await runFill(
      {scopeError: {filter: 'out-of-memory', message: 'out of memory'}});
  assert.equal(status, 8);  // RESOURCE_EXHAUSTED
});
