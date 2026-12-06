// Lowering follows what Qualcomm's own NNAPI HAL emits for the same model, captured with
// notes tools/npu/htalog.c (see notes NPU-HTA.md): e.g. CONV_2D ->
// Supernode_8x8p32to8 + Requantize_8to8 into the output tensor's range.
#include "hta.h"

#include <android/NeuralNetworksTypes.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>

namespace hta {
namespace {

// nnlib hexagon_nn structs (layouts verified against the runtime, 0x30 / 0x28 bytes)
struct NnInput { uint32_t src_id, output_idx; };
struct NnOutput { uint32_t rank, max_sizes[8], elementsize; int32_t zero_offset; float stepsize; };
struct NnTensorDef {
	uint32_t batches, height, width, depth;
	uint8_t *data;
	int32_t data_len, data_valid_len;
	uint32_t unused;
};
static_assert(sizeof(NnOutput) == 0x30 && sizeof(NnTensorDef) == 0x28, "hexagon_nn ABI");

enum : uint32_t {
	OP_INPUT = 0, OP_OUTPUT = 1, OP_QUANTIZED_MATMUL_8X8TO32 = 17, OP_QUANTIZED_RELU_8 = 21, OP_QUANTIZED_RELUX_8 = 23,
	OP_QUANTIZED_MAXPOOL_8 = 25, OP_QUANTIZED_AVGPOOL_8 = 27, OP_QUANTIZED_RESHAPE = 60, OP_REQUANTIZE_32TO8 = 70,
	OP_QUANTIZED_SOFTMAX_8 = 119, OP_QUANTIZED_ADD_8P8TO8 = 140,
	OP_QUANTIZED_CLAMP_8 = 167, OP_QUANTIZED_BIASADD_32P32TO32 = 176, OP_SUPERNODE_8X8P32TO8 = 180,
	OP_DEPTHWISE_SUPERNODE_8X8P32TO8 = 181, OP_REQUANTIZE_8TO8 = 403,
};
enum : uint32_t { PAD_NA = 0, PAD_SAME = 1, PAD_VALID = 2 };

struct Runtime {
	int (*init)(uint32_t *);
	int (*set_config)(uint32_t, uint32_t, const void *, uint32_t);
	int (*append_node)(uint32_t, uint32_t, uint32_t, uint32_t, const NnInput *, uint32_t, const NnOutput *, uint32_t);
	int (*append_const)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint8_t *, uint32_t);
	int (*prepare)(uint32_t);
	int (*execute_new)(uint32_t, const NnTensorDef *, uint32_t, NnTensorDef *, uint32_t);
	int (*teardown)(uint32_t);
	bool ok = false;
};

const Runtime &rt()
{
	static Runtime r;
	static std::once_flag once;
	std::call_once(once, [] {
		void *h = dlopen("libhta_hexagon_runtime.so", RTLD_NOW);
		if (!h) return;
		auto get = [h](auto &fn, const char *name) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(h, name)); return fn != nullptr; };
		r.ok = get(r.init, "hexagon_hta_nn_init") && get(r.set_config, "hexagon_hta_nn_set_config_params") &&
		       get(r.append_node, "hexagon_hta_nn_append_node") && get(r.append_const, "hexagon_hta_nn_append_const_node") &&
		       get(r.prepare, "hexagon_hta_nn_prepare") && get(r.execute_new, "hexagon_hta_nn_execute_new") &&
		       get(r.teardown, "hexagon_hta_nn_teardown");
	});
	return r;
}

int32_t scalar_i32(const Operand &o)
{
	int32_t v = 0;
	memcpy(&v, o.value.data(), std::min(o.value.size(), sizeof(v)));
	return v;
}

bool is_const(const Operand &o) { return !o.value.empty(); }

// Real-valued range covered by a u8 asymmetric tensor.
void q8_range(const Operand &o, float *mn, float *mx)
{
	*mn = (0 - o.zero_point) * o.scale;
	*mx = (255 - o.zero_point) * o.scale;
}

// 4-D NHWC dims (lower ranks padded at the front).
std::vector<uint32_t> dims4(const std::vector<uint32_t> &d)
{
	std::vector<uint32_t> r(4, 1);
	for (size_t i = 0; i < d.size() && i < 4; i++) r[4 - d.size() + i] = d[i];
	return r;
}

bool fail(std::string *why, const std::string &msg)
{
	if (why) *why = msg;
	return false;
}

bool check_conv2d(const Model &m, const Operation &op, std::string *why)
{
	const auto &in = op.inputs;
	if (in.size() != 7 && in.size() != 8 && in.size() != 10) return fail(why, "CONV_2D: only the implicit-padding form");
	const Operand &x = m.operands[in[0]], &w = m.operands[in[1]], &b = m.operands[in[2]], &y = m.operands[op.outputs[0]];
	if (x.type != ANEURALNETWORKS_TENSOR_QUANT8_ASYMM || y.type != ANEURALNETWORKS_TENSOR_QUANT8_ASYMM)
		return fail(why, "CONV_2D: input/output must be TENSOR_QUANT8_ASYMM");
	if (w.type != ANEURALNETWORKS_TENSOR_QUANT8_ASYMM || !is_const(w)) return fail(why, "CONV_2D: filter must be constant QUANT8_ASYMM");
	if (b.type != ANEURALNETWORKS_TENSOR_INT32 || !is_const(b)) return fail(why, "CONV_2D: bias must be constant INT32");
	if (x.dims.size() != 4 || w.dims.size() != 4 || y.dims.size() != 4) return fail(why, "CONV_2D: rank 4 only");
	for (size_t i = 3; i < in.size(); i++)
		if (!is_const(m.operands[in[i]])) return fail(why, "CONV_2D: scalar parameters must be constant");
	int32_t pad = scalar_i32(m.operands[in[3]]), act = scalar_i32(m.operands[in[6]]);
	if (pad != ANEURALNETWORKS_PADDING_SAME && pad != ANEURALNETWORKS_PADDING_VALID) return fail(why, "CONV_2D: bad padding scheme");
	if (act < ANEURALNETWORKS_FUSED_NONE || act > ANEURALNETWORKS_FUSED_RELU6) return fail(why, "CONV_2D: bad activation");
	if (in.size() >= 8 && scalar_i32(m.operands[in[7]])) return fail(why, "CONV_2D: NCHW layout not supported");
	if (in.size() == 10 && (scalar_i32(m.operands[in[8]]) != 1 || scalar_i32(m.operands[in[9]]) != 1))
		return fail(why, "CONV_2D: dilation not supported");
	return true;
}

bool is_q8(const Operand &o) { return o.type == ANEURALNETWORKS_TENSOR_QUANT8_ASYMM; }

// Common checks: q8 data in/out, constant scalar parameters from `first_scalar` on, act in range.
bool check_common(const Model &m, const Operation &op, size_t first_scalar, int32_t act, const char *name, std::string *why)
{
	if (!is_q8(m.operands[op.inputs[0]]) || !is_q8(m.operands[op.outputs[0]]))
		return fail(why, std::string(name) + ": input/output must be TENSOR_QUANT8_ASYMM");
	for (size_t i = first_scalar; i < op.inputs.size(); i++)
		if (!is_const(m.operands[op.inputs[i]])) return fail(why, std::string(name) + ": scalar parameters must be constant");
	if (act < ANEURALNETWORKS_FUSED_NONE || act > ANEURALNETWORKS_FUSED_RELU6) return fail(why, std::string(name) + ": bad activation");
	return true;
}

bool check_dwconv(const Model &m, const Operation &op, std::string *why)
{
	const auto &in = op.inputs;
	if (in.size() != 8 && in.size() != 9 && in.size() != 11) return fail(why, "DEPTHWISE_CONV_2D: only the implicit-padding form");
	const Operand &w = m.operands[in[1]], &b = m.operands[in[2]];
	if (!check_common(m, op, 3, is_const(m.operands[in[7]]) ? scalar_i32(m.operands[in[7]]) : -1, "DEPTHWISE_CONV_2D", why)) return false;
	if (!is_q8(w) || !is_const(w) || w.dims.size() != 4) return fail(why, "DEPTHWISE_CONV_2D: filter must be constant QUANT8_ASYMM");
	if (b.type != ANEURALNETWORKS_TENSOR_INT32 || !is_const(b)) return fail(why, "DEPTHWISE_CONV_2D: bias must be constant INT32");
	if (m.operands[in[0]].dims.size() != 4) return fail(why, "DEPTHWISE_CONV_2D: rank 4 only");
	int32_t pad = scalar_i32(m.operands[in[3]]);
	if (pad != ANEURALNETWORKS_PADDING_SAME && pad != ANEURALNETWORKS_PADDING_VALID) return fail(why, "DEPTHWISE_CONV_2D: bad padding scheme");
	if (scalar_i32(m.operands[in[6]]) != 1) return fail(why, "DEPTHWISE_CONV_2D: depth multiplier must be 1");
	if (in.size() >= 9 && scalar_i32(m.operands[in[8]])) return fail(why, "DEPTHWISE_CONV_2D: NCHW layout not supported");
	if (in.size() == 11 && (scalar_i32(m.operands[in[9]]) != 1 || scalar_i32(m.operands[in[10]]) != 1))
		return fail(why, "DEPTHWISE_CONV_2D: dilation not supported");
	return true;
}

bool check_fc(const Model &m, const Operation &op, std::string *why)
{
	const auto &in = op.inputs;
	if (in.size() != 4) return fail(why, "FULLY_CONNECTED: 4 inputs expected");
	const Operand &x = m.operands[in[0]], &w = m.operands[in[1]], &b = m.operands[in[2]];
	if (!check_common(m, op, 3, is_const(m.operands[in[3]]) ? scalar_i32(m.operands[in[3]]) : -1, "FULLY_CONNECTED", why)) return false;
	if (!is_q8(w) || !is_const(w) || w.dims.size() != 2) return fail(why, "FULLY_CONNECTED: weights must be constant 2-D QUANT8_ASYMM");
	if (b.type != ANEURALNETWORKS_TENSOR_INT32 || !is_const(b)) return fail(why, "FULLY_CONNECTED: bias must be constant INT32");
	// shortcut: the NPU MatMul contracts over the last dim; inputs NNAPI would flatten differently are refused.
	if (x.dims.empty() || x.dims.back() != w.dims[1]) return fail(why, "FULLY_CONNECTED: input's last dim must equal input_size");
	return true;
}

bool check_pool(const Model &m, const Operation &op, const char *name, std::string *why)
{
	const auto &in = op.inputs;
	if (in.size() != 7 && in.size() != 8) return fail(why, std::string(name) + ": only the implicit-padding form");
	if (!check_common(m, op, 1, is_const(m.operands[in[6]]) ? scalar_i32(m.operands[in[6]]) : -1, name, why)) return false;
	if (m.operands[in[0]].dims.size() != 4) return fail(why, std::string(name) + ": rank 4 only");
	int32_t pad = scalar_i32(m.operands[in[1]]);
	if (pad != ANEURALNETWORKS_PADDING_SAME && pad != ANEURALNETWORKS_PADDING_VALID) return fail(why, std::string(name) + ": bad padding scheme");
	if (in.size() == 8 && scalar_i32(m.operands[in[7]])) return fail(why, std::string(name) + ": NCHW layout not supported");
	return true;
}

bool check_add(const Model &m, const Operation &op, std::string *why)
{
	if (op.inputs.size() != 3) return fail(why, "ADD: 3 inputs expected");
	if (!check_common(m, op, 2, is_const(m.operands[op.inputs[2]]) ? scalar_i32(m.operands[op.inputs[2]]) : -1, "ADD", why)) return false;
	const Operand &a = m.operands[op.inputs[0]], &b = m.operands[op.inputs[1]];
	if (!is_q8(b)) return fail(why, "ADD: inputs must be TENSOR_QUANT8_ASYMM");
	if (a.dims != b.dims) return fail(why, "ADD: broadcasting not supported");
	return true;
}

bool check_reshape(const Model &m, const Operation &op, std::string *why)
{
	if (op.inputs.size() != 2) return fail(why, "RESHAPE: 2 inputs expected");
	const Operand &x = m.operands[op.inputs[0]], &y = m.operands[op.outputs[0]];
	if (!is_q8(x) || !is_q8(y)) return fail(why, "RESHAPE: input/output must be TENSOR_QUANT8_ASYMM");
	if (!is_const(m.operands[op.inputs[1]])) return fail(why, "RESHAPE: shape must be constant");
	if (y.dims.empty() || y.dims.size() > 4) return fail(why, "RESHAPE: output rank 1..4 only");
	if (x.scale != y.scale || x.zero_point != y.zero_point) return fail(why, "RESHAPE: input/output quantization differ");
	// The HTA compiler rejects graphs with no compute ("Unsupported sub graph"): claim RESHAPE only next to real ops.
	for (const Operation &o : m.operations)
		if (o.type != ANEURALNETWORKS_RESHAPE && o.type != op.type) return true;
	return fail(why, "RESHAPE: graph has no compute op for the NPU");
}

bool check_softmax(const Model &m, const Operation &op, std::string *why)
{
	const auto &in = op.inputs;
	if (in.size() != 2 && in.size() != 3) return fail(why, "SOFTMAX: 2 or 3 inputs expected");
	const Operand &x = m.operands[in[0]], &y = m.operands[op.outputs[0]];
	if (!is_q8(x) || !is_q8(y)) return fail(why, "SOFTMAX: input/output must be TENSOR_QUANT8_ASYMM");
	if (x.dims.size() != 2 && x.dims.size() != 4) return fail(why, "SOFTMAX: rank 2 or 4 only");
	const Operand &beta = m.operands[in[1]];
	if (beta.type != ANEURALNETWORKS_FLOAT32 || !is_const(beta)) return fail(why, "SOFTMAX: beta must be a constant FLOAT32");
	if (in.size() == 3) {
		if (!is_const(m.operands[in[2]])) return fail(why, "SOFTMAX: axis must be constant");
		int32_t axis = scalar_i32(m.operands[in[2]]);
		if (axis != -1 && axis != static_cast<int32_t>(x.dims.size()) - 1) return fail(why, "SOFTMAX: last axis only");
	}
	return true;
}

// Whether clamping to the q8 range [mn, mx] already applies the fused activation (Qualcomm then emits no node).
bool act_implied(int32_t act, float mn, float mx)
{
	switch (act) {
	case ANEURALNETWORKS_FUSED_RELU: return mn >= 0.f;
	case ANEURALNETWORKS_FUSED_RELU1: return mn >= -1.f && mx <= 1.f;
	case ANEURALNETWORKS_FUSED_RELU6: return mn >= 0.f && mx <= 6.f;
	default: return true;
	}
}

class Builder {
public:
	Builder(const Model &m, uint32_t g) : m_(m), g_(g) {}

	bool build(std::string *err)
	{
		const Runtime &r = rt();
		int one = 1; // the two config values Qualcomm's HAL sets on every graph
		if (r.set_config(g_, 0, nullptr, 0) || r.set_config(g_, 1, &one, sizeof(one))) return fail(err, "set_config_params failed");

		std::vector<NnOutput> in_desc;
		for (uint32_t idx : m_.inputs) {
			src_[idx] = { next_, static_cast<uint32_t>(in_desc.size()) };
			in_desc.push_back(desc(m_.operands[idx].dims, 1));
		}
		if (check(add_node(next_++, OP_INPUT, PAD_NA, nullptr, 0, in_desc.data(), in_desc.size()), "INPUT", err)) return false;

		for (size_t i = 0; i < m_.operations.size(); i++) {
			const Operation &op = m_.operations[i];
			if (!is_supported(m_, i, err)) return false;
			bool ok = false;
			switch (op.type) {
			case ANEURALNETWORKS_CONV_2D: ok = conv2d(op, false, err); break;
			case ANEURALNETWORKS_DEPTHWISE_CONV_2D: ok = conv2d(op, true, err); break;
			case ANEURALNETWORKS_FULLY_CONNECTED: ok = fc(op, err); break;
			case ANEURALNETWORKS_AVERAGE_POOL_2D: ok = pool(op, OP_QUANTIZED_AVGPOOL_8, err); break;
			case ANEURALNETWORKS_MAX_POOL_2D: ok = pool(op, OP_QUANTIZED_MAXPOOL_8, err); break;
			case ANEURALNETWORKS_ADD: ok = add(op, err); break;
			case ANEURALNETWORKS_RESHAPE: ok = reshape(op, err); break;
			case ANEURALNETWORKS_SOFTMAX: ok = softmax(op, err); break;
			}
			if (!ok) return false;
		}

		std::vector<NnInput> outs;
		for (uint32_t idx : m_.outputs) {
			auto it = src_.find(idx);
			if (it == src_.end()) return fail(err, "model output is not produced by an operation");
			outs.push_back(it->second);
		}
		return !check(add_node(next_++, OP_OUTPUT, PAD_NA, outs.data(), outs.size(), nullptr, 0), "OUTPUT", err);
	}

	std::string summary() const
	{
		std::string s;
		for (const auto &kv : ops_) s += " #" + std::to_string(kv.first) + "x" + std::to_string(kv.second);
		return s;
	}

private:
	static NnOutput desc(const std::vector<uint32_t> &dims, uint32_t esize)
	{
		NnOutput o{};
		o.rank = 4;
		auto d = dims4(dims);
		std::copy(d.begin(), d.end(), o.max_sizes);
		o.elementsize = esize;
		return o;
	}

	static bool check(int rc, const char *what, std::string *err)
	{
		if (rc && err) *err = std::string(what) + " rejected by the HTA runtime (" + std::to_string(rc) + ")";
		return rc != 0;
	}

	int add_node(uint32_t id, uint32_t op, uint32_t pad, const NnInput *in, uint32_t nin, const NnOutput *out, uint32_t nout)
	{
		ops_[op]++;
		return rt().append_node(g_, id, op, pad, in, nin, out, nout);
	}

	NnInput fconst(float v)
	{
		uint32_t id = next_++;
		rt().append_const(g_, id, 1, 1, 1, 1, reinterpret_cast<const uint8_t *>(&v), sizeof(v));
		return { id, 0 };
	}

	NnInput tconst(const std::vector<uint32_t> &d4, const void *data, size_t len)
	{
		uint32_t id = next_++;
		rt().append_const(g_, id, d4[0], d4[1], d4[2], d4[3], static_cast<const uint8_t *>(data), len);
		return { id, 0 };
	}

	// Requantize_8to8 of (node, 0..2) into operand `y`'s range; `y` is then produced by it.
	bool requantize_into(uint32_t node, uint32_t y_idx, std::string *err)
	{
		const Operand &y = m_.operands[y_idx];
		float mn, mx;
		q8_range(y, &mn, &mx);
		NnInput in[5] = { { node, 0 }, { node, 1 }, { node, 2 }, fconst(mn), fconst(mx) };
		NnOutput out[3] = { desc(y.dims, 1), desc({}, 4), desc({}, 4) };
		uint32_t id = next_++;
		if (check(add_node(id, OP_REQUANTIZE_8TO8, PAD_NA, in, 5, out, 3), "Requantize_8to8", err)) return false;
		src_[y_idx] = { id, 0 };
		return true;
	}

	// Fused activation node after `node`, whose output range is [mn, mx]; `*out_node` gets the new node.
	bool activation(int32_t act, uint32_t node, const std::vector<uint32_t> &dims, float mn, float mx, uint32_t *out_node,
			std::string *err)
	{
		NnInput in[5] = { { node, 0 }, fconst(mn), fconst(mx) };
		uint32_t n = 3, op = OP_QUANTIZED_RELU_8;
		if (act == ANEURALNETWORKS_FUSED_RELU6) {
			in[n++] = fconst(6.f);
			op = OP_QUANTIZED_RELUX_8;
		} else if (act == ANEURALNETWORKS_FUSED_RELU1) {
			in[n++] = fconst(-1.f);
			in[n++] = fconst(1.f);
			op = OP_QUANTIZED_CLAMP_8;
		}
		NnOutput out[3] = { desc(dims, 1), desc({}, 4), desc({}, 4) };
		*out_node = next_++;
		return !check(add_node(*out_node, op, PAD_NA, in, n, out, 3), "activation", err);
	}

	// Producer of operand `idx`; constant q8 tensors become const nodes on first use.
	bool source(uint32_t idx, NnInput *in, std::string *err)
	{
		auto it = src_.find(idx);
		if (it != src_.end()) return *in = it->second, true;
		const Operand &o = m_.operands[idx];
		if (!is_const(o)) return fail(err, "operand " + std::to_string(idx) + " has no producer");
		*in = tconst(dims4(o.dims), o.value.data(), o.value.size());
		src_[idx] = *in;
		return true;
	}

	// Fused activation on `node`, whose output range is [mn, mx], then Requantize_8to8 into `y`. Like Qualcomm,
	// skips the activation when y's range already implies it and the requantize when the ranges match.
	bool finish(uint32_t node, int32_t act, float mn, float mx, uint32_t y, std::string *err)
	{
		float ymn, ymx;
		q8_range(m_.operands[y], &ymn, &ymx);
		bool act_node = !act_implied(act, ymn, ymx);
		if (act_node && !activation(act, node, m_.operands[y].dims, mn, mx, &node, err)) return false;
		if (!act_node && mn == ymn && mx == ymx) { // activation nodes rescale (Relu_8 -> [0, max]): always requantize after them
			src_[y] = { node, 0 };
			return true;
		}
		return requantize_into(node, y, err);
	}

	// CONV_2D -> Supernode_8x8p32to8, DEPTHWISE_CONV_2D -> DepthwiseSupernode_8x8p32to8 (13th input: 0.f, as Qualcomm).
	bool conv2d(const Operation &op, bool dw, std::string *err)
	{
		const Operand &x = m_.operands[op.inputs[0]], &w = m_.operands[op.inputs[1]], &b = m_.operands[op.inputs[2]];
		const Operand &y = m_.operands[op.outputs[0]];
		int32_t pad = scalar_i32(m_.operands[op.inputs[3]]);
		int32_t sw = scalar_i32(m_.operands[op.inputs[4]]), sh = scalar_i32(m_.operands[op.inputs[5]]);
		int32_t act = scalar_i32(m_.operands[op.inputs[dw ? 7 : 6]]);
		NnInput xs;
		if (!source(op.inputs[0], &xs, err)) return false;

		std::vector<uint32_t> wdims;
		std::vector<uint8_t> wt;
		if (dw) { // NNAPI [1][fh][fw][c] is already hexagon_nn [fh][fw][c][1] in memory (depth multiplier 1)
			wdims = { w.dims[1], w.dims[2], w.dims[3], 1 };
			wt = w.value;
		} else { // NNAPI filter [co][fh][fw][ci] -> hexagon_nn [fh][fw][ci][co]
			uint32_t co = w.dims[0], fh = w.dims[1], fw = w.dims[2], ci = w.dims[3];
			wdims = { fh, fw, ci, co };
			wt.resize(w.value.size());
			for (uint32_t o = 0; o < co; o++)
				for (uint32_t i = 0; i < fh * fw * ci; i++) wt[i * co + o] = w.value[o * fh * fw * ci + i];
		}
		uint32_t co = dw ? w.dims[3] : w.dims[0];

		float xmin, xmax, wmin, wmax, ymin, ymax;
		q8_range(x, &xmin, &xmax);
		q8_range(w, &wmin, &wmax);
		q8_range(y, &ymin, &ymax);
		// Fused activation as Qualcomm lowers it: RELU keeps y's range and adds QuantizedRelu_8; RELU6/RELU1
		// narrow the supernode range to [0,6]/[-1,1] and add QuantizedReluX_8/QuantizedClamp_8.
		if (!act_implied(act, ymin, ymax)) {
			if (act == ANEURALNETWORKS_FUSED_RELU6) ymin = 0.f, ymax = 6.f;
			if (act == ANEURALNETWORKS_FUSED_RELU1) ymin = -1.f, ymax = 1.f;
		}
		const float bias_range = 2147483648.f * b.scale;
		uint32_t zero = 0;

		NnInput in[13] = { xs,
				   tconst(wdims, wt.data(), wt.size()),
				   fconst(xmin), fconst(xmax), fconst(wmin), fconst(wmax),
				   tconst({ 1, static_cast<uint32_t>(sh), static_cast<uint32_t>(sw), 1 }, &zero, sizeof(zero)),
				   tconst({ 1, 1, 1, co }, b.value.data(), b.value.size()),
				   fconst(-bias_range), fconst(bias_range), fconst(ymin), fconst(ymax), fconst(0.f) };
		NnOutput out[3] = { desc(y.dims, 1), desc({}, 4), desc({}, 4) };
		uint32_t id = next_++;
		uint32_t hpad = pad == ANEURALNETWORKS_PADDING_SAME ? PAD_SAME : PAD_VALID;
		if (check(add_node(id, dw ? OP_DEPTHWISE_SUPERNODE_8X8P32TO8 : OP_SUPERNODE_8X8P32TO8, hpad, in,
					   dw ? 13 : 12, out, 3), dw ? "DepthwiseSupernode_8x8p32to8" : "Supernode_8x8p32to8", err))
			return false;
		return finish(id, act, ymin, ymax, op.outputs[0], err);
	}

	// FULLY_CONNECTED -> QuantizedMatMul_8x8to32 + QuantizedBiasAdd_32p32to32 + Requantize_32to8 (y range).
	bool fc(const Operation &op, std::string *err)
	{
		const Operand &x = m_.operands[op.inputs[0]], &w = m_.operands[op.inputs[1]], &b = m_.operands[op.inputs[2]];
		const Operand &y = m_.operands[op.outputs[0]];
		int32_t act = scalar_i32(m_.operands[op.inputs[3]]);
		NnInput xs;
		if (!source(op.inputs[0], &xs, err)) return false;
		uint32_t n = w.dims[0], k = w.dims[1];
		std::vector<uint8_t> wt(w.value.size()); // NNAPI [n][k] -> hexagon_nn [k][n]
		for (uint32_t o = 0; o < n; o++)
			for (uint32_t i = 0; i < k; i++) wt[i * n + o] = w.value[o * k + i];
		float xmin, xmax, wmin, wmax, ymin, ymax;
		q8_range(x, &xmin, &xmax);
		q8_range(w, &wmin, &wmax);
		q8_range(y, &ymin, &ymax);
		const float bias_range = 2147483648.f * b.scale;

		NnInput mm_in[6] = { xs, tconst({ 1, 1, k, n }, wt.data(), wt.size()), fconst(xmin), fconst(xmax), fconst(wmin), fconst(wmax) };
		NnOutput o32[3] = { desc(y.dims, 4), desc({}, 4), desc({}, 4) };
		uint32_t mm = next_++;
		if (check(add_node(mm, OP_QUANTIZED_MATMUL_8X8TO32, PAD_NA, mm_in, 6, o32, 3), "QuantizedMatMul_8x8to32", err))
			return false;
		NnInput ba_in[6] = { { mm, 0 }, tconst({ 1, 1, 1, n }, b.value.data(), b.value.size()), { mm, 1 }, { mm, 2 },
				     fconst(-bias_range), fconst(bias_range) };
		uint32_t ba = next_++;
		if (check(add_node(ba, OP_QUANTIZED_BIASADD_32P32TO32, PAD_NA, ba_in, 6, o32, 3), "QuantizedBiasAdd_32p32to32", err))
			return false;
		NnInput rq_in[5] = { { ba, 0 }, { ba, 1 }, { ba, 2 }, fconst(ymin), fconst(ymax) };
		NnOutput o8[3] = { desc(y.dims, 1), desc({}, 4), desc({}, 4) };
		uint32_t rq = next_++;
		if (check(add_node(rq, OP_REQUANTIZE_32TO8, PAD_NA, rq_in, 5, o8, 3), "Requantize_32to8", err)) return false;
		return finish(rq, act, ymin, ymax, op.outputs[0], err);
	}

	// AVERAGE_POOL_2D / MAX_POOL_2D -> QuantizedAvgPool_8 / QuantizedMaxPool_8 (x, min, max, window 1xHxWx1, stride 1xHxWx1).
	bool pool(const Operation &op, uint32_t hop, std::string *err)
	{
		const Operand &x = m_.operands[op.inputs[0]], &y = m_.operands[op.outputs[0]];
		int32_t pad = scalar_i32(m_.operands[op.inputs[1]]);
		uint32_t sw = scalar_i32(m_.operands[op.inputs[2]]), sh = scalar_i32(m_.operands[op.inputs[3]]);
		uint32_t fw = scalar_i32(m_.operands[op.inputs[4]]), fh = scalar_i32(m_.operands[op.inputs[5]]);
		int32_t act = scalar_i32(m_.operands[op.inputs[6]]);
		NnInput xs;
		if (!source(op.inputs[0], &xs, err)) return false;
		float xmin, xmax;
		q8_range(x, &xmin, &xmax);
		uint32_t zero = 0;
		NnInput in[5] = { xs, fconst(xmin), fconst(xmax), tconst({ 1, fh, fw, 1 }, &zero, sizeof(zero)),
				  tconst({ 1, sh, sw, 1 }, &zero, sizeof(zero)) };
		NnOutput out[3] = { desc(y.dims, 1), desc({}, 4), desc({}, 4) };
		uint32_t id = next_++;
		if (check(add_node(id, hop, pad == ANEURALNETWORKS_PADDING_SAME ? PAD_SAME : PAD_VALID, in, 5, out, 3),
			  "pool", err))
			return false;
		return finish(id, act, xmin, xmax, op.outputs[0], err);
	}

	// RESHAPE -> QuantizedReshape (x, 4-D shape const, min, max); NNAPI keeps the quantization.
	bool reshape(const Operation &op, std::string *err)
	{
		const Operand &x = m_.operands[op.inputs[0]], &y = m_.operands[op.outputs[0]];
		NnInput xs;
		if (!source(op.inputs[0], &xs, err)) return false;
		auto d = dims4(y.dims);
		int32_t shape[4] = { (int32_t)d[0], (int32_t)d[1], (int32_t)d[2], (int32_t)d[3] };
		float mn, mx;
		q8_range(x, &mn, &mx);
		NnInput in[4] = { xs, tconst({ 1, 1, 1, 4 }, shape, sizeof(shape)), fconst(mn), fconst(mx) };
		NnOutput out[3] = { desc(y.dims, 1), desc({}, 4), desc({}, 4) };
		uint32_t id = next_++;
		if (check(add_node(id, OP_QUANTIZED_RESHAPE, PAD_NA, in, 4, out, 3), "QuantizedReshape", err)) return false;
		return finish(id, ANEURALNETWORKS_FUSED_NONE, mn, mx, op.outputs[0], err);
	}

	// SOFTMAX -> QuantizedSoftmax_8 (x, min, max, beta) over the last dim; output range [0, 1].
	bool softmax(const Operation &op, std::string *err)
	{
		const Operand &x = m_.operands[op.inputs[0]], &y = m_.operands[op.outputs[0]];
		NnInput xs;
		if (!source(op.inputs[0], &xs, err)) return false;
		float mn, mx, beta;
		q8_range(x, &mn, &mx);
		memcpy(&beta, m_.operands[op.inputs[1]].value.data(), 4);
		NnInput in[4] = { xs, fconst(mn), fconst(mx), fconst(beta) };
		NnOutput out[3] = { desc(y.dims, 1), desc({}, 4), desc({}, 4) };
		uint32_t id = next_++;
		if (check(add_node(id, OP_QUANTIZED_SOFTMAX_8, PAD_NA, in, 4, out, 3), "QuantizedSoftmax_8", err)) return false;
		float ymn, ymx; // like Qualcomm: no requantize, the softmax output goes straight to y
		q8_range(y, &ymn, &ymx);
		return finish(id, ANEURALNETWORKS_FUSED_NONE, ymn, ymx, op.outputs[0], err);
	}

	// ADD -> QuantizedAdd_8p8to8 (a, b, amin, amax, bmin, bmax, ymin, ymax).
	bool add(const Operation &op, std::string *err)
	{
		const Operand &a = m_.operands[op.inputs[0]], &b = m_.operands[op.inputs[1]], &y = m_.operands[op.outputs[0]];
		int32_t act = scalar_i32(m_.operands[op.inputs[2]]);
		NnInput as, bs;
		if (!source(op.inputs[0], &as, err) || !source(op.inputs[1], &bs, err)) return false;
		float amin, amax, bmin, bmax, ymin, ymax;
		q8_range(a, &amin, &amax);
		q8_range(b, &bmin, &bmax);
		q8_range(y, &ymin, &ymax);
		NnInput in[8] = { as, bs, fconst(amin), fconst(amax), fconst(bmin), fconst(bmax), fconst(ymin), fconst(ymax) };
		NnOutput out[3] = { desc(y.dims, 1), desc({}, 4), desc({}, 4) };
		uint32_t id = next_++;
		if (check(add_node(id, OP_QUANTIZED_ADD_8P8TO8, PAD_NA, in, 8, out, 3), "QuantizedAdd_8p8to8", err)) return false;
		return finish(id, act, ymin, ymax, op.outputs[0], err);
	}

	const Model &m_;
	uint32_t g_;
	uint32_t next_ = 1;
	std::map<uint32_t, NnInput> src_; // operand index -> producing (node, output)
	std::map<uint32_t, int> ops_;     // hexagon_nn op -> nodes emitted
};

} // namespace

bool is_supported(const Model &m, size_t index, std::string *why)
{
	const Operation &op = m.operations[index];
	switch (op.type) {
	case ANEURALNETWORKS_CONV_2D:
		return check_conv2d(m, op, why);
	case ANEURALNETWORKS_DEPTHWISE_CONV_2D:
		return check_dwconv(m, op, why);
	case ANEURALNETWORKS_FULLY_CONNECTED:
		return check_fc(m, op, why);
	case ANEURALNETWORKS_AVERAGE_POOL_2D:
		return check_pool(m, op, "AVERAGE_POOL_2D", why);
	case ANEURALNETWORKS_MAX_POOL_2D:
		return check_pool(m, op, "MAX_POOL_2D", why);
	case ANEURALNETWORKS_ADD:
		return check_add(m, op, why);
	case ANEURALNETWORKS_RESHAPE:
		return check_reshape(m, op, why);
	case ANEURALNETWORKS_SOFTMAX:
		return check_softmax(m, op, why);
	default:
		return fail(why, "operation " + std::to_string(op.type) + " not implemented");
	}
}

std::unique_ptr<Network> Network::compile(const Model &m, std::string *err)
{
	const Runtime &r = rt();
	if (!r.ok) {
		fail(err, "libhta_hexagon_runtime.so not available");
		return nullptr;
	}
	std::unique_ptr<Network> n(new Network());
	if (r.init(&n->graph_)) {
		fail(err, "hexagon_hta_nn_init failed");
		return nullptr;
	}
	Builder b(m, n->graph_);
	if (!b.build(err)) return nullptr;
	n->summary_ = b.summary();
	if (int rc = r.prepare(n->graph_)) {
		fail(err, "hexagon_hta_nn_prepare failed (" + std::to_string(rc) + "), see logcat hta-runtime");
		return nullptr;
	}
	for (uint32_t i : m.inputs) n->in_dims_.push_back(dims4(m.operands[i].dims));
	for (uint32_t i : m.outputs) n->out_dims_.push_back(dims4(m.operands[i].dims));
	return n;
}

Network::~Network()
{
	if (graph_) rt().teardown(graph_);
}

int Network::execute(const std::vector<Buffer> &in, const std::vector<Buffer> &out)
{
	if (in.size() != in_dims_.size() || out.size() != out_dims_.size()) return -1;
	auto bytes = [](const std::vector<uint32_t> &d) { return static_cast<size_t>(d[0]) * d[1] * d[2] * d[3]; };
	std::vector<NnTensorDef> ti(in.size()), to(out.size());
	for (size_t i = 0; i < in.size(); i++) {
		const auto &d = in_dims_[i];
		int32_t n = static_cast<int32_t>(bytes(d));
		if (in[i].size < bytes(d)) return -1;
		ti[i] = { d[0], d[1], d[2], d[3], static_cast<uint8_t *>(in[i].data), n, n, 0 };
	}
	for (size_t i = 0; i < out.size(); i++) {
		if (out[i].size < bytes(out_dims_[i])) return -1;
		to[i] = { 0, 0, 0, 0, static_cast<uint8_t *>(out[i].data), static_cast<int32_t>(out[i].size), 0, 0 };
	}
	int rc = rt().execute_new(graph_, ti.data(), ti.size(), to.data(), to.size());
	if (rc) return rc;
	for (size_t i = 0; i < out.size(); i++)
		if (static_cast<size_t>(to[i].data_valid_len) != bytes(out_dims_[i])) return -2;
	return 0;
}

} // namespace hta
