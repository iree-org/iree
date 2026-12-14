# Qualcomm Hexagon DSP HAL driver (`hexagon`)

**Experimental.** A HAL driver running programs on the Hexagon DSP of Qualcomm
Snapdragon SoCs from an Android aarch64 host via FastRPC.

Status:

- Devices: the driver lists the DSP domains of the device and creates devices,
  which opens a FastRPC session with the DSP.
- Buffers: allocated in RPCmem, which the host and the DSP share. The DSP maps
  them on demand. See [MEMORY_MODEL.md](MEMORY_MODEL.md).
- Executables: shared libraries built by the
  [Hexagon compiler target](../../../../../../compiler/plugins/target/Hexagon/README.md)
  (format `embedded-elf-hexagon`) are loaded on the DSP.
- Command buffers, semaphores, events and queue operations are not implemented
  yet and fail with `UNIMPLEMENTED`.

## Directory structure

- `.`: host side of the driver (Android aarch64).
- `registration/`: registration of the driver with the HAL driver registry.
- `interface/`: FastRPC interface definition (`hexagon_dsp.idl`). The Hexagon
  SDK `qaic` compiler generates the host stub and the DSP skeleton from it.
- `dsp/`: DSP side, built as `libhexagon_dsp_skel.so` for Hexagon v79.
- `cts/`: HAL conformance tests, run on the device.

## Prerequisites

- An Android device with a Snapdragon SoC whose compute DSP (CDSP) allows
  unsigned protection domains (e.g. Snapdragon 8 Elite / SM8750).
- [Android NDK r28](https://developer.android.com/ndk/downloads) (tested with
  r28c, `28.2.13676358`) with `ANDROID_NDK` set to its location.
- The [Qualcomm Hexagon SDK](https://github.com/snapdragon-toolchain/hexagon-sdk/releases)
  (free download, see its license). Tested with 6.7.0.0, which Bazel downloads
  automatically, and 6.4.0.2.

## Building

### Bazel

```shell
export ANDROID_NDK=/path/to/android-ndk-r28c
bazel build --config=hexagon \
  //tools:iree-run-module \
  //experimental/runtime/src/iree/hal/drivers/hexagon/dsp:hexagon_dsp_skel
```

`--config=hexagon` builds for Android aarch64 and links the driver into the
tools. To use an existing Hexagon SDK installation instead of downloading it,
add `--repo_env=HEXAGON_SDK_ROOT=/path/to/hexagon-sdk`.

### CMake

Build the host tools as described in the
[Android cross-compilation guide](https://iree.dev/building-from-source/android/),
then configure the Android build with the driver enabled:

```shell
cmake -GNinja -B ../iree-build-android/ \
  -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK?}/build/cmake/android.toolchain.cmake" \
  -DIREE_HOST_BIN_DIR="$PWD/../iree-build/install/bin" \
  -DANDROID_ABI="arm64-v8a" \
  -DANDROID_PLATFORM="android-28" \
  -DIREE_BUILD_COMPILER=OFF \
  -DIREE_EXTERNAL_HAL_DRIVERS=hexagon \
  -DHEXAGON_SDK_ROOT=/path/to/hexagon-sdk \
  .
cmake --build ../iree-build-android/ --target \
  iree-run-module iree_hal_drivers_hexagon_dsp_hexagon_dsp_skel
```

The DSP library is built at
`experimental/runtime/src/iree/hal/drivers/hexagon/dsp/libhexagon_dsp_skel.so`
in the build directory.

## Deployment

The driver loads the DSP library from `../lib/hexagon/` relative to the
directory of the running executable:

```text
<dir>/bin/iree-run-module
<dir>/lib/hexagon/libhexagon_dsp_skel.so
<dir>/lib/libc++_shared.so   (Bazel builds only, from the NDK sysroot)
```

```shell
adb shell mkdir -p /data/local/tmp/iree/bin /data/local/tmp/iree/lib/hexagon
adb push iree-run-module /data/local/tmp/iree/bin/
adb push libhexagon_dsp_skel.so /data/local/tmp/iree/lib/hexagon/
adb push "${ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" \
  /data/local/tmp/iree/lib/
```

## Devices

Each DSP domain that supports unsigned protection domains is a device:

```text
$ iree-run-module --list_devices=hexagon
hexagon://CDSP
```

Devices are selected by domain name (`hexagon://CDSP`) or domain ID
(`hexagon://3`). `hexagon://` selects the CDSP. Device parameters:

| Parameter | Description |
| --- | --- |
| `verbose=1` | Prints diagnostics such as the FastRPC session URI to stderr. |
| `dsp_status_notify=1` | Prints DSP protection domain status changes to stderr. |
| `dsp_residency_budget_mib=N` | Maximum MiB of buffers the DSP keeps mapped at once (default 3584). See [MEMORY_MODEL.md](MEMORY_MODEL.md). |

Example: `--device="hexagon://CDSP?verbose=1&dsp_status_notify=1"`.

To load an executable, the host writes its shared library to
`$TMPDIR/iree-hexagon-XXXXXX.so` (`/tmp` if `TMPDIR` is not set), and the DSP
loads it from there. The file is deleted as soon as the DSP has loaded it, so
no files are left behind if the process is killed. With
`--hexagon_keep_executable_files`, the file is kept until the executable is
destroyed, for tools that read symbols from it, such as debuggers and
profilers.

## Verification

There are no tests running in CI yet. On a device:

1. Listing devices:

    ```shell
    adb shell 'cd /data/local/tmp/iree && bin/iree-run-module --list_devices=hexagon'
    ```

    Expected output: `hexagon://CDSP`.

2. Buffers: the HAL conformance tests for allocators and buffer mapping. Build
   them with Bazel (target
   `//experimental/runtime/src/iree/hal/drivers/hexagon/cts:buffer_tests_bin`,
   output `buffer_tests_bin`) or CMake (target
   `iree_hal_drivers_hexagon_cts_buffer_tests`, output `buffer_tests`). The
   tests create devices, so deploy them next to `iree-run-module`:

    ```shell
    adb push buffer_tests /data/local/tmp/iree/bin/
    adb shell 'cd /data/local/tmp/iree && bin/buffer_tests'
    ```

    Expected output: all tests pass, apart from the import tests, which are
    skipped. `core_tests` also runs; the tests of features that are not
    implemented yet are skipped as expected failures.

3. Executables: compile the `write_42` dispatch with a Hexagon-enabled
   compiler as described in the
   [compiler target README](../../../../../../compiler/plugins/target/Hexagon/README.md#compile-a-handwritten-dispatch),
   then run it:

    ```shell
    adb push write42.vmfb /data/local/tmp/iree/
    adb shell 'cd /data/local/tmp/iree && bin/iree-run-module \
      --device=hexagon --module=write42.vmfb --function=run'
    ```

    Module initialization loads the executable on the DSP. The `run`
    function then creates a fence, which fails as semaphores are not
    implemented yet:

    ```text
    .../hexagon/device.c:...: UNIMPLEMENTED; hexagon semaphores not implemented; while invoking native function hal.fence.create; ...
    ```

    If loading the executable fails, the error says `loading the executable
    on the DSP failed` instead, and `adb logcat` shows the reason.
