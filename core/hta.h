// NNAPI model -> sm8150 NPU (HTA) through libhta_hexagon_runtime's hexagon_hta_nn_* API.
// Operand and operation codes are the NNAPI ones (android/NeuralNetworksTypes.h), which the
// AIDL HAL types share, so a frontend only copies fields.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hta {

struct Operand {
	int32_t type = 0;                 // ANEURALNETWORKS_* operand type
	std::vector<uint32_t> dims;
	float scale = 0.f;
	int32_t zero_point = 0;
	std::vector<uint8_t> value;       // constant data; empty for graph inputs and intermediates
};

struct Operation {
	int32_t type = 0;                 // ANEURALNETWORKS_* operation type
	std::vector<uint32_t> inputs, outputs;
};

struct Model {
	std::vector<Operand> operands;
	std::vector<Operation> operations;
	std::vector<uint32_t> inputs, outputs;  // operand indices
};

// Whether operation `index` of `m` can run on the NPU; `why` gets the reason when not.
bool is_supported(const Model &m, size_t index, std::string *why = nullptr);

struct Buffer {
	void *data;
	size_t size;
};

class Network {
public:
	// Builds and compiles the whole model for the NPU; nullptr with `err` set on failure.
	static std::unique_ptr<Network> compile(const Model &m, std::string *err);
	~Network();
	// One buffer per model input/output, in model order, NNAPI (NHWC, u8) layout; buffers may be larger than the tensor.
	int execute(const std::vector<Buffer> &in, const std::vector<Buffer> &out);
	size_t inputs() const { return in_dims_.size(); }
	// hexagon_nn op ids and node counts of the compiled graph, for logs.
	const std::string &summary() const { return summary_; }

private:
	Network() = default;
	uint32_t graph_ = 0;
	std::vector<std::vector<uint32_t>> in_dims_, out_dims_;
	std::string summary_;
};

} // namespace hta
