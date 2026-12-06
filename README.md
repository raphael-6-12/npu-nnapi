# npu-nnapi

Open NNAPI implementation for the SM8150 NPU (HTA) on the raphael 6.12 kernel (`msm_npu`).

- `core/` NNAPI model -> NPU graph, through `libhta_hexagon_runtime.so`'s `hexagon_hta_nn_*` API
  (Qualcomm's model compiler; the only closed userspace piece left). Lowerings copy what
  Qualcomm's own HAL emits (captured with notes `tools/npu/htalog.c`).
- `frontend/nnapi_api.cpp` NNAPI C API on the core, device `oss-hta`; LD_PRELOAD it in front of
  libneuralnetworks to run unmodified NNAPI clients (notes `tools/nnbench`).
- `service/` AIDL `android.hardware.neuralnetworks` V4 IDevice `oss-hta`: a system NNAPI device every client
  (TFLite NNAPI delegate, apps) finds like qti-hta; preferred for quant8 graphs.
- `ksu-module/` installs it on KernelSU: VINTF fragment + service_contexts line via mounts, service run as
  `system` in `vendor_hal_neuralnetworks_default`. Disable: `touch /data/adb/modules/oss_npu/disable`, reboot.
- `tests/conv_test.cpp` core vs a CPU reference of NNAPI CONV_2D.

Build: `./build.sh` (NDK r27c, SDK build-tools `aidl`, phone on adb for libbinder_ndk.so); then copy `ksu-module/` to
`/data/adb/modules/oss_npu/`.

Supported (quant8 asymm, NHWC, implicit padding, fused NONE/RELU/RELU1/RELU6): CONV_2D, DEPTHWISE_CONV_2D (multiplier 1), FULLY_CONNECTED, AVERAGE_POOL_2D, MAX_POOL_2D, ADD (same shapes).

Without the service: `LD_LIBRARY_PATH=/vendor/lib64 LD_PRELOAD=$PWD/libnnapi_hta.so ./nnbench oss-hta 8`.
