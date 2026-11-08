// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Entry point for the step-driven HAL immediates fixture under Node.js + dawn.
//
// Device set-up matches cts/webgpu_cts_main.mjs. The wasm is a WASI reactor:
// each case runs fixture_start, then fixture_poll between event-loop turns
// until it reports completion or the deadline passes, then fixture_check and
// fixture_cleanup.

import {mkdirSync, readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {dirname, resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {WASI} from 'node:wasi';

const require = createRequire(import.meta.url);
const scriptDirectory = dirname(fileURLToPath(import.meta.url));
const wasmPath = resolve(scriptDirectory, __IREE_WASM_BINARY);

async function importWebGpuPackage() {
  try {
    return await import('webgpu');
  } catch (primaryError) {
    const packageRoot = process.env.IREE_WEBGPU_PACKAGE_ROOT;
    if (packageRoot) {
      try {
        const packagePath = require.resolve('webgpu', {paths: [packageRoot]});
        return await import(pathToFileURL(packagePath));
      } catch (rootError) {
        throw new Error(
            primaryError.message + '\n' +
            `Failed to import webgpu from IREE_WEBGPU_PACKAGE_ROOT=${
                packageRoot}: ${rootError.message}`);
      }
    }
    throw primaryError;
  }
}

// Obtain a WebGPU device from dawn via the 'webgpu' npm package.
// This ships prebuilt dawn.node native addons for all major platforms.
let gpu;
try {
  const {create, globals} = await importWebGpuPackage();
  // Populate globalThis with WebGPU constants (GPUBufferUsage, etc.).
  Object.assign(globalThis, globals);
  gpu = create([]);
} catch (error) {
  console.error(
      'Failed to import webgpu package: ' + error.message + '\n' +
      'Install outside the checkout with:\n' +
      '  npm install --prefix /tmp/iree-webgpu-validator webgpu\n' +
      '  IREE_WEBGPU_PACKAGE_ROOT=/tmp/iree-webgpu-validator bazel test ' +
      '--config=wasm32_wasi //runtime/src/iree/hal/drivers/webgpu/cts/...');
  process.exit(1);
}

const adapter = await gpu.requestAdapter();
if (!adapter) {
  console.error('WebGPU adapter not available (no GPU or dawn not configured)');
  process.exit(1);
}

// Dispatch constants need the adapter's immediates.
const maxImmediateSize =
    gpu.wgslLanguageFeatures?.has('immediate_address_space') ?
    (adapter.limits.maxImmediateSize || 0) :
    0;
const device = await adapter.requestDevice(
    maxImmediateSize > 0 ? {requiredLimits: {maxImmediateSize}} : {});
if (!device) {
  console.error('WebGPU device creation failed');
  process.exit(1);
}

// Build preopens for directories the test needs to access. Bazel sets
// TEST_TMPDIR for scratch space and XML_OUTPUT_FILE for gtest XML output.
const preopens = {};
if (process.env.TEST_TMPDIR) {
  mkdirSync(process.env.TEST_TMPDIR, {recursive: true});
  preopens[process.env.TEST_TMPDIR] = process.env.TEST_TMPDIR;
}
if (process.env.XML_OUTPUT_FILE) {
  const xmlDirectory = dirname(process.env.XML_OUTPUT_FILE);
  mkdirSync(xmlDirectory, {recursive: true});
  preopens[xmlDirectory] = xmlDirectory;
}

// WASI provides the C runtime environment: stdio, filesystem, clocks.
const wasi = new WASI({
  version: 'preview1',
  args: [__IREE_WASM_BINARY, ...process.argv.slice(2)],
  env: process.env,
  preopens,
});

// Build the wasm import context. Inline mode — no workers, no
// SharedArrayBuffer, no Atomics.wait. Completions are delivered through
// the proactor inline queue via context.complete (set by proactor imports).
const context = {
  memory: null,
  exports: null,
  inline: true,
  gpu,
};

// Start with WASI imports, merge companion imports on top.
const imports = wasi.getImportObject();
const companionImports = createWasmImports(context);
for (const [moduleName, moduleImports] of Object.entries(companionImports)) {
  if (imports[moduleName]) {
    Object.assign(imports[moduleName], moduleImports);
  } else {
    imports[moduleName] = moduleImports;
  }
}

// Insert the pre-created GPUDevice into the WebGPU handle table. The driver's
// create_device_by_id will find this via get_preconfigured_device().
const deviceHandle = context.insertWebGPUHandle(device);
context.preConfiguredDevice = deviceHandle;

// Compile and instantiate the reactor.
const wasmBytes = readFileSync(wasmPath);
const {instance} = await WebAssembly.instantiate(wasmBytes, imports);
context.memory = instance.exports.memory;
context.exports = instance.exports;
wasi.initialize(instance);

const cases = [
  'hal_immediates_direct',
  'hal_immediates_delayed_ownership',
  'hal_immediates_recorded_replay',
  'hal_immediates_invalid_count',
];
const deadlineMs = 10000;
const fixture = instance.exports;
let failures = 0;
for (const [index, name] of cases.entries()) {
  let result = 'FAIL';
  let finished = false;
  try {
    if (fixture.fixture_start(index) === 0) {
      const deadline = Date.now() + deadlineMs;
      let polled = 0;
      while (polled === 0 && Date.now() < deadline) {
        // Yield so device promises and proactor completions can run.
        await new Promise((resolve) => setTimeout(resolve, 1));
        polled = fixture.fixture_poll();
      }
      finished = polled === 1;
      if (polled === 1 && fixture.fixture_check() === 0) {
        result = 'PASS';
      } else if (polled === 0) {
        console.error(`${name}: timed out after ${deadlineMs} ms`);
      }
    }
  } catch (error) {
    console.error(`${name}: ${error.stack || error}`);
  } finally {
    // Work a failed case left in flight completes on later event-loop turns.
    const settleDeadline = Date.now() + deadlineMs;
    while (!fixture.fixture_idle() && Date.now() < settleDeadline) {
      await new Promise((resolve) => setTimeout(resolve, 1));
    }
    if (fixture.fixture_idle()) {
      fixture.fixture_cleanup();
    } else {
      console.error(`${name}: work still in flight after ${deadlineMs} ms`);
      finished = false;
    }
  }
  console.log(`${name} ${result}`);
  if (result !== 'PASS') ++failures;
  // Callbacks left by an unfinished case could reach the next case's
  // proactor.
  if (!finished) {
    for (const skipped of cases.slice(index + 1)) {
      console.log(`${skipped} NOT RUN`);
      ++failures;
    }
    break;
  }
}

// Dawn's GPU object keeps the Node.js event loop alive.
device.destroy();
process.exit(failures === 0 ? 0 : 1);
