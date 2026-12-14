// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// CTS backend registration for the Hexagon HAL driver. Creates a device on the
// default DSP domain (CDSP).

#include "iree/hal/api.h"
#include "iree/hal/cts/util/registry.h"
#include "iree/hal/drivers/hexagon/registration/driver_module.h"

namespace iree::hal::cts {

static iree_status_t CreateHexagonDevice(
    const iree_hal_device_create_params_t* create_params,
    iree_hal_driver_t** out_driver, iree_hal_device_t** out_device) {
  // Another CTS test may have registered the driver already.
  iree_status_t status = iree_hal_hexagon_driver_module_register(
      iree_hal_driver_registry_default());
  if (iree_status_is_already_exists(status)) {
    iree_status_free(status);
    status = iree_ok_status();
  }

  iree_hal_driver_t* driver = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_hal_driver_registry_try_create(
        iree_hal_driver_registry_default(), iree_make_cstring_view("hexagon"),
        iree_allocator_system(), &driver);
  }

  iree_hal_device_t* device = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_hal_driver_create_default_device(
        driver, create_params, iree_allocator_system(), &device);
  }

  if (iree_status_is_ok(status)) {
    *out_driver = driver;
    *out_device = device;
  } else {
    iree_hal_device_release(device);
    iree_hal_driver_release(driver);
  }
  return status;
}

// Registration at static init time. The comma operator evaluates
// RegisterBackend() for its side effect and yields true for the bool.
static bool hexagon_registered_ =
    (CtsRegistry::RegisterBackend({
         "hexagon",
         {"hexagon",
          CreateHexagonDevice,
          /*executable_format=*/nullptr,
          /*executable_data=*/nullptr,
          RecordingMode::kDirect,
          /*unsupported_tests=*/
          {
              {"FileTest.*", "the DSP cannot map file-backed memory"},
          },
          /*expected_failures=*/
          {
              {"DriverTest.RegroupDevice",
               "semaphores are not implemented yet"},
              {"EventTest.*", "events are not implemented yet"},
              {"Semaphore*Test.*", "semaphores are not implemented yet"},
              {"CommandBuffer*Test.*",
               "command buffers are not implemented yet"},
              {"Queue*Test.*", "queue operations are not implemented yet"},
              {"*TransientBufferTest.*",
               "queue operations are not implemented yet"},
          }},
         /*tags=*/{},
         /*executable_formats=*/{},
     }),
     true);

}  // namespace iree::hal::cts
