// NNAPI model -> TFLite flatbuffer -> TFLite interpreter with the GPU delegate (OpenCL only).
// The Adreno GPU as an NNAPI device ("oss-gpu") on any OpenCL stack, e.g. rusticl. The TFLite
// libraries (libtensorflowlite_jni.so, libtensorflowlite_gpu_jni.so, official Apache-2.0 builds)
// are dlopen'ed from the binary's directory or by name, so a missing library only disables this device.
#pragma once

#include "../core/hta.h"

#include <memory>
#include <string>
#include <vector>

namespace tfl {

// Whether operation `index` of `m` can be expressed for TFLite (FLOAT32, QUANT8 asymm/signed).
bool is_supported(const hta::Model &m, size_t index, std::string *why = nullptr);

// The whole model as a TFLite flatbuffer (every operation must be supported).
bool to_flatbuffer(const hta::Model &m, std::vector<uint8_t> *out, std::string *err);

// Loads the TFLite libraries once; false with `err` when they are missing.
bool available(std::string *err);

class Network {
public:
	// `fp16`: the model allows relaxed float32 -> float16 (quantized models always run in fp16 on the GPU).
	static std::unique_ptr<Network> compile(const hta::Model &m, bool fp16, std::string *err);
	~Network();
	// One buffer per model input/output, model order, NHWC; buffers may be larger than the tensor.
	int execute(const std::vector<hta::Buffer> &in, const std::vector<hta::Buffer> &out);
	size_t inputs() const { return n_in_; }

private:
	Network() = default;
	std::vector<uint8_t> fb_; // the model data must outlive the TfLiteModel
	void *model_ = nullptr, *opts_ = nullptr, *interp_ = nullptr, *delegate_ = nullptr;
	size_t n_in_ = 0;
	std::string log_; // TFLite error reporter output (bounded)
};

} // namespace tfl
