// hta core vs a CPU reference of NNAPI quantized CONV_2D (NHWC, implicit padding).
// Pass = every output within 1 LSB (rounding of the requantize step may differ).
#include "../core/hta.h"

#include <android/NeuralNetworksTypes.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace hta;

namespace {

struct Conv {
	uint32_t h, w, ci, co, k, stride;
	int32_t pad, act;
	float xs, ws, ys;
	int32_t xz, wz, yz;
};

Operand scalar(int32_t v)
{
	Operand o;
	o.type = ANEURALNETWORKS_INT32;
	o.value.resize(4);
	memcpy(o.value.data(), &v, 4);
	return o;
}

uint32_t out_size(uint32_t in, uint32_t k, uint32_t s, int32_t pad)
{
	return pad == ANEURALNETWORKS_PADDING_SAME ? (in + s - 1) / s : (in - k + s) / s;
}

// Appends a CONV_2D reading operand `x` to `m`; returns the output operand index.
uint32_t add_conv(Model &m, uint32_t x, const Conv &c, std::mt19937 &rng)
{
	std::uniform_int_distribution<int> u8(0, 255), bias(-2000, 2000);
	Operand w, b, y;
	w.type = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM;
	w.dims = { c.co, c.k, c.k, c.ci };
	w.scale = c.ws;
	w.zero_point = c.wz;
	w.value.resize(c.co * c.k * c.k * c.ci);
	for (auto &v : w.value) v = u8(rng);
	b.type = ANEURALNETWORKS_TENSOR_INT32;
	b.dims = { c.co };
	b.scale = c.xs * c.ws;
	b.value.resize(c.co * 4);
	for (uint32_t i = 0; i < c.co; i++) {
		int32_t v = bias(rng);
		memcpy(&b.value[i * 4], &v, 4);
	}
	y.type = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM;
	y.dims = { 1, out_size(c.h, c.k, c.stride, c.pad), out_size(c.w, c.k, c.stride, c.pad), c.co };
	y.scale = c.ys;
	y.zero_point = c.yz;
	uint32_t base = m.operands.size();
	for (const Operand &o : { w, b, scalar(c.pad), scalar(c.stride), scalar(c.stride), scalar(c.act), y })
		m.operands.push_back(o);
	m.operations.push_back({ ANEURALNETWORKS_CONV_2D, { x, base, base + 1, base + 2, base + 3, base + 4, base + 5 }, { base + 6 } });
	return base + 6;
}

// NNAPI semantics: acc = sum((x-xz)(w-wz)) + bias; y = clamp(round(acc*xs*ws/ys) + yz), activation in real space.
std::vector<uint8_t> ref_conv(const Model &m, const Operation &op, const std::vector<uint8_t> &x)
{
	const Operand &xo = m.operands[op.inputs[0]], &w = m.operands[op.inputs[1]], &b = m.operands[op.inputs[2]];
	const Operand &y = m.operands[op.outputs[0]];
	int32_t pad, s, act;
	memcpy(&pad, m.operands[op.inputs[3]].value.data(), 4);
	memcpy(&s, m.operands[op.inputs[4]].value.data(), 4);
	memcpy(&act, m.operands[op.inputs[6]].value.data(), 4);
	uint32_t H = xo.dims[1], W = xo.dims[2], CI = xo.dims[3], CO = w.dims[0], K = w.dims[1];
	uint32_t OH = y.dims[1], OW = y.dims[2];
	int pt = 0, pl = 0;
	if (pad == ANEURALNETWORKS_PADDING_SAME) {
		pt = std::max<int>(0, ((int)OH - 1) * s + K - H) / 2;
		pl = std::max<int>(0, ((int)OW - 1) * s + K - W) / 2;
	}
	double lo = -1e30, hi = 1e30;
	if (act != ANEURALNETWORKS_FUSED_NONE) lo = act == ANEURALNETWORKS_FUSED_RELU1 ? -1 : 0;
	if (act == ANEURALNETWORKS_FUSED_RELU1) hi = 1;
	if (act == ANEURALNETWORKS_FUSED_RELU6) hi = 6;
	std::vector<uint8_t> out(OH * OW * CO);
	for (uint32_t oy = 0; oy < OH; oy++)
		for (uint32_t ox = 0; ox < OW; ox++)
			for (uint32_t o = 0; o < CO; o++) {
				int64_t acc;
				memcpy(&acc, &b.value[o * 4], 4);
				acc = static_cast<int32_t>(acc);
				for (uint32_t ky = 0; ky < K; ky++)
					for (uint32_t kx = 0; kx < K; kx++) {
						int iy = oy * s + ky - pt, ix = ox * s + kx - pl;
						if (iy < 0 || ix < 0 || iy >= (int)H || ix >= (int)W) continue; // zero padding = xz
						for (uint32_t c = 0; c < CI; c++)
							acc += (int)(x[(iy * W + ix) * CI + c] - xo.zero_point) *
							       (int)(w.value[((o * K + ky) * K + kx) * CI + c] - w.zero_point);
					}
				double real = std::min(hi, std::max(lo, acc * (double)xo.scale * w.scale));
				long q = lround(real / y.scale) + y.zero_point;
				out[(oy * OW + ox) * CO + o] = std::min(255L, std::max(0L, q));
			}
	return out;
}

bool run(const char *name, const std::vector<Conv> &layers, uint32_t seed)
{
	std::mt19937 rng(seed);
	Model m;
	const Conv &c0 = layers[0];
	Operand x;
	x.type = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM;
	x.dims = { 1, c0.h, c0.w, c0.ci };
	x.scale = c0.xs;
	x.zero_point = c0.xz;
	m.operands.push_back(x);
	m.inputs = { 0 };
	uint32_t cur = 0;
	for (const Conv &c : layers) cur = add_conv(m, cur, c, rng);
	m.outputs = { cur };

	std::vector<uint8_t> in(c0.h * c0.w * c0.ci);
	std::uniform_int_distribution<int> u8(0, 255);
	for (auto &v : in) v = u8(rng);
	std::vector<uint8_t> ref = in;
	for (const Operation &op : m.operations) ref = ref_conv(m, op, ref);

	std::string err;
	auto net = Network::compile(m, &err);
	if (!net) {
		printf("%-28s COMPILE FAIL: %s\n", name, err.c_str());
		return false;
	}
	std::vector<uint8_t> out(ref.size());
	int rc = net->execute({ { in.data(), in.size() } }, { { out.data(), out.size() } });
	if (rc) {
		printf("%-28s EXEC FAIL rc=%d\n", name, rc);
		return false;
	}
	int maxd = 0, off = 0;
	for (size_t i = 0; i < out.size(); i++) {
		int d = std::abs((int)out[i] - (int)ref[i]);
		maxd = std::max(maxd, d);
		off += d > 1;
	}
	printf("%-28s %s  max|d|=%d  >1LSB: %d/%zu\n", name, off ? "FAIL" : "PASS", maxd, off, out.size());
	return off == 0;
}

} // namespace

int main()
{
	using P = Conv;
	const int32_t SAME = ANEURALNETWORKS_PADDING_SAME, VALID = ANEURALNETWORKS_PADDING_VALID;
	const int32_t NONE = ANEURALNETWORKS_FUSED_NONE, RELU = ANEURALNETWORKS_FUSED_RELU, RELU6 = ANEURALNETWORKS_FUSED_RELU6;
	int fails = 0;
	fails += !run("1x1 scale1", { P{ 8, 8, 32, 32, 1, 1, VALID, NONE, 1, 1, 1, 0, 0, 0 } }, 1);
	fails += !run("3x3 same zp", { P{ 16, 16, 16, 32, 3, 1, SAME, NONE, 0.02f, 0.01f, 0.5f, 128, 120, 100 } }, 2);
	fails += !run("3x3 valid stride2", { P{ 17, 15, 24, 16, 3, 2, VALID, NONE, 0.05f, 0.004f, 0.3f, 10, 140, 50 } }, 3);
	fails += !run("3x3 same relu", { P{ 12, 12, 32, 48, 3, 1, SAME, RELU, 0.02f, 0.01f, 0.4f, 128, 120, 128 } }, 4);
	fails += !run("1x1 relu6", { P{ 10, 10, 64, 40, 1, 1, VALID, RELU6, 0.03f, 0.008f, 0.05f, 128, 128, 30 } }, 5);
	const int32_t RELU1 = ANEURALNETWORKS_FUSED_RELU1;
	fails += !run("3x3 relu1", { P{ 8, 8, 16, 16, 3, 1, SAME, RELU1, 0.02f, 0.01f, 0.01f, 128, 120, 128 } }, 7);
	fails += !run("1x1 relu6 narrow out", { P{ 8, 8, 32, 32, 1, 1, VALID, RELU6, 0.03f, 0.008f, 0.02f, 128, 128, 0 } }, 8);
	fails += !run("2 layers 3x3+1x1", { P{ 16, 16, 8, 32, 3, 2, SAME, RELU, 0.02f, 0.01f, 0.1f, 128, 128, 0 },
					    P{ 8, 8, 32, 16, 1, 1, VALID, NONE, 0.1f, 0.01f, 0.3f, 0, 128, 128 } }, 6);
	printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
	return fails != 0;
}
