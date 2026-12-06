# npu-nnapi

Open NNAPI implementation for the SM8150 NPU (HTA) on the raphael 6.12 kernel (`msm_npu`).

- `core/` NNAPI model -> NPU graph, through `libhta_hexagon_runtime.so`'s `hexagon_hta_nn_*` API
  (Qualcomm's model compiler; the only closed userspace piece left). Lowerings copy what
  Qualcomm's own HAL emits (captured with notes `tools/npu/htalog.c`).
- `frontend/nnapi_api.cpp` NNAPI C API on the core, device `oss-hta`; LD_PRELOAD it in front of
  libneuralnetworks to run unmodified NNAPI clients (notes `tools/nnbench`).
- `tests/conv_test.cpp` core vs a CPU reference of NNAPI CONV_2D.

Supported (quant8 asymm, NHWC, implicit padding, fused NONE/RELU/RELU1/RELU6): CONV_2D, DEPTHWISE_CONV_2D (multiplier 1), FULLY_CONNECTED, AVERAGE_POOL_2D, MAX_POOL_2D, ADD (same shapes).

Run on the phone: `LD_LIBRARY_PATH=/vendor/lib64 LD_PRELOAD=$PWD/libnnapi_hta.so ./nnbench oss-hta 8`.
