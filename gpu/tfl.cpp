// See tfl.h. NNAPI operand/operation codes come from android/NeuralNetworksTypes.h (NDK).
#include "tfl.h"

#include <android/NeuralNetworksTypes.h>
#include <tensorflow/lite/c/c_api.h>
#include <tensorflow/lite/delegates/gpu/delegate.h>

#include "schema_generated.h"

#include <dlfcn.h>
#include <limits.h>
#include <stdlib.h>

#include <cstdarg>
#include <cstring>
#include <mutex>

namespace tfl {

namespace {

using hta::Model;
using hta::Operand;
using hta::Operation;
namespace fb = flatbuffers;

bool fail(std::string *why, const std::string &msg)
{
	if (why) *why = msg;
	return false;
}

bool scalar_ok(const Model &m, uint32_t i, int32_t type)
{
	return i < m.operands.size() && m.operands[i].type == type && m.operands[i].value.size() == 4;
}

int32_t i32(const Model &m, uint32_t i)
{
	int32_t v;
	memcpy(&v, m.operands[i].value.data(), 4);
	return v;
}

float f32(const Model &m, uint32_t i)
{
	float v;
	memcpy(&v, m.operands[i].value.data(), 4);
	return v;
}

bool is_act_type(int32_t t)
{
	return t == ANEURALNETWORKS_TENSOR_FLOAT32 || t == ANEURALNETWORKS_TENSOR_QUANT8_ASYMM ||
	       t == ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED;
}

// An operation's TFLite form: builtin code, tensor operands, options.
struct Lowered {
	tflite::BuiltinOperator code = tflite::BuiltinOperator_ADD;
	std::vector<uint32_t> in, out; // operand indices that become tensors
	int pad = 0, sw = 1, sh = 1, dw = 1, dh = 1, act = 0, mult = 1, fw = 0, fh = 0, axis = 0;
	float beta = 1.f;
	bool keep = false;
};

// NNAPI explicit padding -> TF SAME/VALID (-1 if neither). Dims are NHWC.
int explicit_pad(const Model &m, uint32_t x, uint32_t y, int kh, int kw, int sh, int sw, int dh, int dw, int l, int r, int t,
		 int b)
{
	if (!l && !r && !t && !b) return tflite::Padding_VALID;
	const auto &xi = m.operands[x].dims, &yo = m.operands[y].dims;
	auto same = [](int in, int out, int k, int s, int d, int before, int after) {
		int total = std::max((out - 1) * s + (k - 1) * d + 1 - in, 0);
		return before == total / 2 && after == total - total / 2;
	};
	if (same(xi[1], yo[1], kh, sh, dh, t, b) && same(xi[2], yo[2], kw, sw, dw, l, r)) return tflite::Padding_SAME;
	return -1;
}

int implicit_pad(int32_t scheme)
{
	return scheme == ANEURALNETWORKS_PADDING_SAME ? tflite::Padding_SAME
	       : scheme == ANEURALNETWORKS_PADDING_VALID ? tflite::Padding_VALID : -1;
}

bool lower(const Model &m, const Operation &op, Lowered *L, std::string *why)
{
	const auto &in = op.inputs;
	size_t n = in.size();
	if (op.outputs.size() != 1) return fail(why, "one output expected");
	uint32_t y = op.outputs[0];
	L->out = { y };
	auto need_int = [&](std::initializer_list<size_t> idx) {
		for (size_t i : idx)
			if (!scalar_ok(m, in[i], ANEURALNETWORKS_INT32)) return false;
		return true;
	};
	auto nhwc_ok = [&](size_t layout_idx) { // optional NCHW flag must be false
		return layout_idx >= n || (m.operands[in[layout_idx]].type == ANEURALNETWORKS_BOOL &&
					   m.operands[in[layout_idx]].value.size() == 1 && !m.operands[in[layout_idx]].value[0]);
	};
	switch (op.type) {
	case ANEURALNETWORKS_CONV_2D:
	case ANEURALNETWORKS_DEPTHWISE_CONV_2D: {
		bool dw = op.type == ANEURALNETWORKS_DEPTHWISE_CONV_2D;
		size_t extra = dw ? 1 : 0; // depth multiplier
		// implicit: 7(+1 layout)(+2 dilation) [+1 for dw]; explicit: 10(+1)(+2) [+1]
		bool expl = n >= 10 + extra && m.operands[in[7 + extra]].type != ANEURALNETWORKS_BOOL;
		size_t base = expl ? 7 : 4; // stride_w index
		if (n < base + 3 + extra) return fail(why, "conv: too few inputs");
		if (!need_int({ base, base + 1, base + 2 + extra })) return fail(why, "conv: non-constant scalars");
		if (!nhwc_ok(base + 3 + extra)) return fail(why, "conv: NCHW layout");
		L->sw = i32(m, in[base]), L->sh = i32(m, in[base + 1]);
		L->act = i32(m, in[base + 2 + extra]);
		if (dw) L->mult = i32(m, in[base + 2]);
		if (n >= base + 6 + extra) {
			if (!need_int({ base + 4 + extra, base + 5 + extra })) return fail(why, "conv: dilation");
			L->dw = i32(m, in[base + 4 + extra]), L->dh = i32(m, in[base + 5 + extra]);
		}
		const auto &w = m.operands[in[1]].dims;
		if (w.size() != 4) return fail(why, "conv: filter rank");
		if (expl) {
			if (!need_int({ 3, 4, 5, 6 })) return fail(why, "conv: pads");
			L->pad = explicit_pad(m, in[0], y, w[1], w[2], L->sh, L->sw, L->dh, L->dw, i32(m, in[3]), i32(m, in[4]),
					      i32(m, in[5]), i32(m, in[6]));
		} else {
			if (!need_int({ 3 })) return fail(why, "conv: padding scheme");
			L->pad = implicit_pad(i32(m, in[3]));
		}
		if (L->pad < 0) return fail(why, "conv: padding is neither SAME nor VALID");
		L->code = dw ? tflite::BuiltinOperator_DEPTHWISE_CONV_2D : tflite::BuiltinOperator_CONV_2D;
		L->in = { in[0], in[1], in[2] };
		return true;
	}
	case ANEURALNETWORKS_AVERAGE_POOL_2D:
	case ANEURALNETWORKS_MAX_POOL_2D: {
		bool expl = n >= 10;
		size_t base = expl ? 5 : 2; // stride_w
		if (n < base + 5) return fail(why, "pool: too few inputs");
		if (!need_int({ base, base + 1, base + 2, base + 3, base + 4 })) return fail(why, "pool: non-constant scalars");
		if (!nhwc_ok(base + 5)) return fail(why, "pool: NCHW layout");
		L->sw = i32(m, in[base]), L->sh = i32(m, in[base + 1]);
		L->fw = i32(m, in[base + 2]), L->fh = i32(m, in[base + 3]), L->act = i32(m, in[base + 4]);
		if (expl) {
			if (!need_int({ 1, 2, 3, 4 })) return fail(why, "pool: pads");
			L->pad = explicit_pad(m, in[0], y, L->fh, L->fw, L->sh, L->sw, 1, 1, i32(m, in[1]), i32(m, in[2]),
					      i32(m, in[3]), i32(m, in[4]));
		} else {
			if (!need_int({ 1 })) return fail(why, "pool: padding scheme");
			L->pad = implicit_pad(i32(m, in[1]));
		}
		if (L->pad < 0) return fail(why, "pool: padding is neither SAME nor VALID");
		L->code = op.type == ANEURALNETWORKS_MAX_POOL_2D ? tflite::BuiltinOperator_MAX_POOL_2D
								 : tflite::BuiltinOperator_AVERAGE_POOL_2D;
		L->in = { in[0] };
		return true;
	}
	case ANEURALNETWORKS_FULLY_CONNECTED:
		if (n != 4 || !need_int({ 3 })) return fail(why, "fc: inputs");
		L->code = tflite::BuiltinOperator_FULLY_CONNECTED;
		L->act = i32(m, in[3]);
		L->in = { in[0], in[1], in[2] };
		return true;
	case ANEURALNETWORKS_ADD:
	case ANEURALNETWORKS_MUL:
	case ANEURALNETWORKS_SUB:
		if (n != 3 || !need_int({ 2 })) return fail(why, "binary: inputs");
		L->code = op.type == ANEURALNETWORKS_ADD   ? tflite::BuiltinOperator_ADD
			  : op.type == ANEURALNETWORKS_MUL ? tflite::BuiltinOperator_MUL
							   : tflite::BuiltinOperator_SUB;
		L->act = i32(m, in[2]);
		L->in = { in[0], in[1] };
		return true;
	case ANEURALNETWORKS_RESHAPE:
		if (n != 2 || m.operands[in[1]].value.empty()) return fail(why, "reshape: shape must be constant");
		L->code = tflite::BuiltinOperator_RESHAPE;
		L->in = { in[0], in[1] };
		return true;
	case ANEURALNETWORKS_SOFTMAX: {
		if (n < 2 || !scalar_ok(m, in[1], ANEURALNETWORKS_FLOAT32)) return fail(why, "softmax: beta");
		int rank = m.operands[in[0]].dims.size();
		if (n == 3 && (!need_int({ 2 }) || (i32(m, in[2]) != -1 && i32(m, in[2]) != rank - 1)))
			return fail(why, "softmax: only the last axis");
		L->code = tflite::BuiltinOperator_SOFTMAX;
		L->beta = f32(m, in[1]);
		L->in = { in[0] };
		return true;
	}
	case ANEURALNETWORKS_CONCATENATION:
		if (n < 2 || !need_int({ n - 1 })) return fail(why, "concat: axis");
		L->code = tflite::BuiltinOperator_CONCATENATION;
		L->axis = i32(m, in[n - 1]);
		L->in.assign(in.begin(), in.end() - 1);
		return true;
	case ANEURALNETWORKS_MEAN:
		if (n != 3 || m.operands[in[1]].value.empty() || !need_int({ 2 })) return fail(why, "mean: constant axes");
		L->code = tflite::BuiltinOperator_MEAN;
		L->keep = i32(m, in[2]) != 0;
		L->in = { in[0], in[1] };
		return true;
	case ANEURALNETWORKS_PAD:
		if (n != 2 || m.operands[in[1]].value.empty()) return fail(why, "pad: constant paddings");
		L->code = tflite::BuiltinOperator_PAD;
		L->in = { in[0], in[1] };
		return true;
	case ANEURALNETWORKS_LOGISTIC:
	case ANEURALNETWORKS_TANH:
	case ANEURALNETWORKS_RELU:
	case ANEURALNETWORKS_RELU6:
	case ANEURALNETWORKS_HARD_SWISH:
		if (n != 1) return fail(why, "unary: inputs");
		L->code = op.type == ANEURALNETWORKS_LOGISTIC ? tflite::BuiltinOperator_LOGISTIC
			  : op.type == ANEURALNETWORKS_TANH   ? tflite::BuiltinOperator_TANH
			  : op.type == ANEURALNETWORKS_RELU   ? tflite::BuiltinOperator_RELU
			  : op.type == ANEURALNETWORKS_RELU6  ? tflite::BuiltinOperator_RELU6
							      : tflite::BuiltinOperator_HARD_SWISH;
		L->in = { in[0] };
		return true;
	default:
		return fail(why, "operation " + std::to_string(op.type) + " not supported");
	}
}

bool check(const Model &m, const Operation &op, Lowered *L, std::string *why)
{
	if (!lower(m, op, L, why)) return false;
	if (L->act < ANEURALNETWORKS_FUSED_NONE || L->act > ANEURALNETWORKS_FUSED_RELU6) return fail(why, "fused activation");
	// The data tensors (input 0 and the output) carry the type; weights/bias/shape tensors may be INT32 or quant.
	int32_t t = m.operands[L->in[0]].type;
	if (!is_act_type(t) || m.operands[L->out[0]].type != t) return fail(why, "input/output type");
	for (uint32_t i : L->in) {
		const Operand &o = m.operands[i];
		if (!is_act_type(o.type) && o.type != ANEURALNETWORKS_TENSOR_INT32) return fail(why, "operand type " + std::to_string(o.type));
	}
	for (uint32_t i : L->in) {
		const auto &d = m.operands[i].dims;
		if (d.size() > 4) return fail(why, "rank > 4");
		for (uint32_t v : d)
			if (!v) return fail(why, "unknown dimensions");
	}
	for (uint32_t v : m.operands[L->out[0]].dims)
		if (!v) return fail(why, "unknown output dimensions");
	return true;
}

tflite::TensorType tensor_type(int32_t t)
{
	switch (t) {
	case ANEURALNETWORKS_TENSOR_QUANT8_ASYMM: return tflite::TensorType_UINT8;
	case ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED: return tflite::TensorType_INT8;
	case ANEURALNETWORKS_TENSOR_INT32: return tflite::TensorType_INT32;
	default: return tflite::TensorType_FLOAT32;
	}
}

class Writer {
public:
	explicit Writer(const Model &m) : m_(m), tensor_(m.operands.size(), -1)
	{
		buffers_.push_back(tflite::CreateBuffer(b_)); // buffer 0: no data
	}

	bool write(std::vector<uint8_t> *out, std::string *err)
	{
		for (size_t i = 0; i < m_.operations.size(); i++) {
			Lowered L;
			std::string why;
			if (!check(m_, m_.operations[i], &L, &why)) return *err = "operation " + std::to_string(i) + ": " + why, false;
			op(L);
		}
		std::vector<int32_t> ins, outs;
		for (uint32_t i : m_.inputs) ins.push_back(tensor(i));
		for (uint32_t i : m_.outputs) outs.push_back(tensor(i));
		auto sg = tflite::CreateSubGraph(b_, b_.CreateVector(tensors_), b_.CreateVector(ins), b_.CreateVector(outs),
						 b_.CreateVector(ops_), b_.CreateString("main"));
		std::vector<fb::Offset<tflite::SubGraph>> sgs{ sg };
		auto model = tflite::CreateModel(b_, 3, b_.CreateVector(codes_), b_.CreateVector(sgs), b_.CreateString("oss-gpu"),
						 b_.CreateVector(buffers_));
		tflite::FinishModelBuffer(b_, model);
		out->assign(b_.GetBufferPointer(), b_.GetBufferPointer() + b_.GetSize());
		return true;
	}

private:
	int32_t tensor(uint32_t i)
	{
		if (tensor_[i] >= 0) return tensor_[i];
		const Operand &o = m_.operands[i];
		uint32_t buf = 0;
		if (!o.value.empty()) {
			b_.ForceVectorAlignment(o.value.size(), 1, 16);
			buffers_.push_back(tflite::CreateBuffer(b_, b_.CreateVector(o.value)));
			buf = buffers_.size() - 1;
		}
		fb::Offset<tflite::QuantizationParameters> q = 0;
		if (o.scale > 0.f)
			q = tflite::CreateQuantizationParameters(b_, 0, 0, b_.CreateVector(std::vector<float>{ o.scale }),
								 b_.CreateVector(std::vector<int64_t>{ o.zero_point }));
		std::vector<int32_t> shape(o.dims.begin(), o.dims.end());
		tensors_.push_back(tflite::CreateTensor(b_, b_.CreateVector(shape), tensor_type(o.type), buf,
							b_.CreateString("t" + std::to_string(i)), q));
		return tensor_[i] = tensors_.size() - 1;
	}

	uint32_t code(tflite::BuiltinOperator c)
	{
		for (size_t i = 0; i < code_ids_.size(); i++)
			if (code_ids_[i] == c) return i;
		code_ids_.push_back(c);
		codes_.push_back(tflite::CreateOperatorCode(b_, static_cast<int8_t>(std::min<int>(c, 127)), 0, 1, c));
		return code_ids_.size() - 1;
	}

	void op(const Lowered &L)
	{
		std::vector<int32_t> ins, outs;
		for (uint32_t i : L.in) ins.push_back(tensor(i));
		for (uint32_t i : L.out) outs.push_back(tensor(i));
		auto act = static_cast<tflite::ActivationFunctionType>(L.act); // NNAPI FUSED_* == TFLite values
		auto pad = static_cast<tflite::Padding>(L.pad);
		tflite::BuiltinOptions type = tflite::BuiltinOptions_NONE;
		fb::Offset<void> opts = 0;
		switch (L.code) {
		case tflite::BuiltinOperator_CONV_2D:
			type = tflite::BuiltinOptions_Conv2DOptions;
			opts = tflite::CreateConv2DOptions(b_, pad, L.sw, L.sh, act, L.dw, L.dh).Union();
			break;
		case tflite::BuiltinOperator_DEPTHWISE_CONV_2D:
			type = tflite::BuiltinOptions_DepthwiseConv2DOptions;
			opts = tflite::CreateDepthwiseConv2DOptions(b_, pad, L.sw, L.sh, L.mult, act, L.dw, L.dh).Union();
			break;
		case tflite::BuiltinOperator_AVERAGE_POOL_2D:
		case tflite::BuiltinOperator_MAX_POOL_2D:
			type = tflite::BuiltinOptions_Pool2DOptions;
			opts = tflite::CreatePool2DOptions(b_, pad, L.sw, L.sh, L.fw, L.fh, act).Union();
			break;
		case tflite::BuiltinOperator_FULLY_CONNECTED:
			type = tflite::BuiltinOptions_FullyConnectedOptions;
			opts = tflite::CreateFullyConnectedOptions(b_, act).Union();
			break;
		case tflite::BuiltinOperator_ADD:
			type = tflite::BuiltinOptions_AddOptions;
			opts = tflite::CreateAddOptions(b_, act).Union();
			break;
		case tflite::BuiltinOperator_MUL:
			type = tflite::BuiltinOptions_MulOptions;
			opts = tflite::CreateMulOptions(b_, act).Union();
			break;
		case tflite::BuiltinOperator_SUB:
			type = tflite::BuiltinOptions_SubOptions;
			opts = tflite::CreateSubOptions(b_, act).Union();
			break;
		case tflite::BuiltinOperator_RESHAPE: {
			std::vector<int32_t> shape(m_.operands[L.in[1]].value.size() / 4);
			memcpy(shape.data(), m_.operands[L.in[1]].value.data(), shape.size() * 4);
			type = tflite::BuiltinOptions_ReshapeOptions;
			opts = tflite::CreateReshapeOptions(b_, b_.CreateVector(shape)).Union();
			break;
		}
		case tflite::BuiltinOperator_SOFTMAX:
			type = tflite::BuiltinOptions_SoftmaxOptions;
			opts = tflite::CreateSoftmaxOptions(b_, L.beta).Union();
			break;
		case tflite::BuiltinOperator_CONCATENATION:
			type = tflite::BuiltinOptions_ConcatenationOptions;
			opts = tflite::CreateConcatenationOptions(b_, L.axis).Union();
			break;
		case tflite::BuiltinOperator_MEAN:
			type = tflite::BuiltinOptions_ReducerOptions;
			opts = tflite::CreateReducerOptions(b_, L.keep).Union();
			break;
		default:
			break;
		}
		ops_.push_back(tflite::CreateOperator(b_, code(L.code), b_.CreateVector(ins), b_.CreateVector(outs), type, opts));
	}

	const Model &m_;
	fb::FlatBufferBuilder b_;
	std::vector<int32_t> tensor_;
	std::vector<fb::Offset<tflite::Buffer>> buffers_;
	std::vector<fb::Offset<tflite::Tensor>> tensors_;
	std::vector<fb::Offset<tflite::Operator>> ops_;
	std::vector<fb::Offset<tflite::OperatorCode>> codes_;
	std::vector<tflite::BuiltinOperator> code_ids_;
};

// The TFLite C API, resolved from the libraries next to our binary.
struct Api {
#define F(n) decltype(&::n) n
	F(TfLiteModelCreate);
	F(TfLiteModelDelete);
	F(TfLiteInterpreterOptionsCreate);
	F(TfLiteInterpreterOptionsDelete);
	F(TfLiteInterpreterOptionsSetNumThreads);
	F(TfLiteInterpreterOptionsAddDelegate);
	F(TfLiteInterpreterOptionsSetErrorReporter);
	F(TfLiteInterpreterCreate);
	F(TfLiteInterpreterDelete);
	F(TfLiteInterpreterAllocateTensors);
	F(TfLiteInterpreterGetInputTensorCount);
	F(TfLiteInterpreterGetInputTensor);
	F(TfLiteInterpreterGetOutputTensorCount);
	F(TfLiteInterpreterGetOutputTensor);
	F(TfLiteInterpreterInvoke);
	F(TfLiteTensorByteSize);
	F(TfLiteTensorCopyFromBuffer);
	F(TfLiteTensorCopyToBuffer);
	F(TfLiteGpuDelegateOptionsV2Default);
	F(TfLiteGpuDelegateV2Create);
	F(TfLiteGpuDelegateV2Delete);
#undef F
};

Api g_api;
std::string g_api_err;

bool load_api()
{
	char exe[PATH_MAX];
	if (!realpath("/proc/self/exe", exe)) return g_api_err = "realpath(/proc/self/exe) failed", false;
	std::string dir(exe);
	dir.resize(dir.rfind('/') + 1);
	// Next to the binary (KSU module), else by name from the library path (ROM: /vendor/lib64).
	auto load = [&](const char *name, int flags) {
		void *h = dlopen((dir + name).c_str(), flags);
		return h ? h : dlopen(name, flags);
	};
	void *core = load("libtensorflowlite_jni.so", RTLD_NOW | RTLD_GLOBAL);
	void *gpu = core ? load("libtensorflowlite_gpu_jni.so", RTLD_NOW) : nullptr;
	if (!gpu) return g_api_err = std::string("dlopen: ") + dlerror(), false;
#define F(n) \
	if (!(g_api.n = reinterpret_cast<decltype(g_api.n)>(dlsym(strncmp(#n, "TfLiteGpu", 9) ? core : gpu, #n)))) \
		return g_api_err = "missing symbol " #n, false;
	F(TfLiteModelCreate) F(TfLiteModelDelete) F(TfLiteInterpreterOptionsCreate) F(TfLiteInterpreterOptionsDelete)
	F(TfLiteInterpreterOptionsSetNumThreads) F(TfLiteInterpreterOptionsAddDelegate) F(TfLiteInterpreterOptionsSetErrorReporter)
	F(TfLiteInterpreterCreate) F(TfLiteInterpreterDelete) F(TfLiteInterpreterAllocateTensors)
	F(TfLiteInterpreterGetInputTensorCount) F(TfLiteInterpreterGetInputTensor) F(TfLiteInterpreterGetOutputTensorCount)
	F(TfLiteInterpreterGetOutputTensor) F(TfLiteInterpreterInvoke) F(TfLiteTensorByteSize) F(TfLiteTensorCopyFromBuffer)
	F(TfLiteTensorCopyToBuffer) F(TfLiteGpuDelegateOptionsV2Default) F(TfLiteGpuDelegateV2Create) F(TfLiteGpuDelegateV2Delete)
#undef F
	return true;
}

void report(void *user, const char *fmt, va_list args)
{
	char line[512];
	vsnprintf(line, sizeof(line), fmt, args);
	std::string *s = static_cast<std::string *>(user);
	if (s->size() < 4096) *s += std::string(line) + "; ";
}

} // namespace

bool is_supported(const Model &m, size_t index, std::string *why)
{
	Lowered L;
	return check(m, m.operations[index], &L, why);
}

bool to_flatbuffer(const Model &m, std::vector<uint8_t> *out, std::string *err)
{
	for (uint32_t i : m.inputs)
		if (!is_act_type(m.operands[i].type)) return *err = "model input type", false;
	for (uint32_t i : m.outputs)
		if (!is_act_type(m.operands[i].type)) return *err = "model output type", false;
	return Writer(m).write(out, err);
}

bool available(std::string *err)
{
	static std::once_flag once;
	static bool ok;
	std::call_once(once, [] { ok = load_api(); });
	if (!ok && err) *err = g_api_err;
	return ok;
}

std::unique_ptr<Network> Network::compile(const Model &m, bool fp16, std::string *err)
{
	if (!available(err)) return nullptr;
	const Api &a = g_api;
	std::unique_ptr<Network> n(new Network());
	if (!to_flatbuffer(m, &n->fb_, err)) return nullptr;
	TfLiteModel *model = a.TfLiteModelCreate(n->fb_.data(), n->fb_.size());
	if (!model) return *err = "TfLiteModelCreate rejected the converted model", nullptr;
	n->model_ = model;
	TfLiteGpuDelegateOptionsV2 o = a.TfLiteGpuDelegateOptionsV2Default();
	bool quant = m.operands[m.inputs[0]].type != ANEURALNETWORKS_TENSOR_FLOAT32;
	o.is_precision_loss_allowed = fp16 || quant;
	o.inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_SUSTAINED_SPEED;
	if (o.is_precision_loss_allowed) {
		o.inference_priority1 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY;
		o.inference_priority2 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_MEMORY_USAGE;
		o.inference_priority3 = TFLITE_GPU_INFERENCE_PRIORITY_MAX_PRECISION;
	}
	// OpenCL only: the GL backend binds an EGL context to the creating thread, and executions come
	// from any binder thread.
	o.experimental_flags = TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT | TFLITE_GPU_EXPERIMENTAL_FLAGS_CL_ONLY;
	TfLiteDelegate *d = a.TfLiteGpuDelegateV2Create(&o);
	if (!d) return *err = "GPU delegate creation failed", nullptr;
	n->delegate_ = d;
	TfLiteInterpreterOptions *opts = a.TfLiteInterpreterOptionsCreate();
	n->opts_ = opts;
	a.TfLiteInterpreterOptionsSetNumThreads(opts, 2); // CPU fallback for nodes the delegate leaves
	a.TfLiteInterpreterOptionsAddDelegate(opts, d);
	a.TfLiteInterpreterOptionsSetErrorReporter(opts, report, &n->log_);
	TfLiteInterpreter *it = a.TfLiteInterpreterCreate(model, opts);
	if (!it) return *err = "interpreter creation failed: " + n->log_, nullptr;
	n->interp_ = it;
	if (a.TfLiteInterpreterAllocateTensors(it) != kTfLiteOk) return *err = "AllocateTensors failed: " + n->log_, nullptr;
	n->n_in_ = a.TfLiteInterpreterGetInputTensorCount(it);
	if (n->n_in_ != m.inputs.size() || (size_t)a.TfLiteInterpreterGetOutputTensorCount(it) != m.outputs.size())
		return *err = "interpreter input/output count mismatch", nullptr;
	return n;
}

Network::~Network()
{
	const Api &a = g_api;
	if (interp_) a.TfLiteInterpreterDelete(static_cast<TfLiteInterpreter *>(interp_));
	if (opts_) a.TfLiteInterpreterOptionsDelete(static_cast<TfLiteInterpreterOptions *>(opts_));
	if (delegate_) a.TfLiteGpuDelegateV2Delete(static_cast<TfLiteDelegate *>(delegate_));
	if (model_) a.TfLiteModelDelete(static_cast<TfLiteModel *>(model_));
}

int Network::execute(const std::vector<hta::Buffer> &in, const std::vector<hta::Buffer> &out)
{
	const Api &a = g_api;
	auto *it = static_cast<TfLiteInterpreter *>(interp_);
	if (in.size() != n_in_) return -1;
	for (size_t i = 0; i < in.size(); i++) {
		TfLiteTensor *t = a.TfLiteInterpreterGetInputTensor(it, i);
		size_t n = a.TfLiteTensorByteSize(t);
		if (in[i].size < n || a.TfLiteTensorCopyFromBuffer(t, in[i].data, n) != kTfLiteOk) return -2;
	}
	if (a.TfLiteInterpreterInvoke(it) != kTfLiteOk) return -3;
	for (size_t i = 0; i < out.size(); i++) {
		const TfLiteTensor *t = a.TfLiteInterpreterGetOutputTensor(it, i);
		size_t n = a.TfLiteTensorByteSize(t);
		if (out[i].size < n || a.TfLiteTensorCopyToBuffer(t, out[i].data, n) != kTfLiteOk) return -4;
	}
	return 0;
}

} // namespace tfl
