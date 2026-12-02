/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 ************************************************************************/

// Stand-in for librocm-core's getROCmVersion(), loaded by unit_capability to
// exercise the "rocm_core" source of the ROCm version chain. Reports 10.1.0, a
// release whose HIP version (7.16) differs from it.

extern "C" __attribute__((visibility("default"))) int getROCmVersion(
    unsigned int* major, unsigned int* minor, unsigned int* patch) {
  if (major == nullptr || minor == nullptr || patch == nullptr) return 1;
  *major = 10;
  *minor = 1;
  *patch = 0;
  return 0;
}
