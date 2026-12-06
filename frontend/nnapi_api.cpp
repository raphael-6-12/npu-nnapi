// NNAPI C API (android/NeuralNetworks.h) on top of the hta core, one device "oss-hta".
// Used as an LD_PRELOAD in front of libneuralnetworks.so so that unmodified NNAPI clients
// (notes tools/nnbench) run on our implementation. Covers what those clients call; anything
// else is not implemented here and still resolves to the system library.
#include "../core/hta.h"

#include <android/NeuralNetworks.h>

#include <cstring>
#include <memory>
#include <string>

struct ANeuralNetworksDevice {
	const char *name;
};

struct ANeuralNetworksModel {
	hta::Model m;
	bool finished = false;
};

struct ANeuralNetworksCompilation {
	const hta::Model *model;
	std::unique_ptr<hta::Network> net;
};

struct ANeuralNetworksExecution {
	ANeuralNetworksCompilation *c;
	std::vector<hta::Buffer> in, out;
};

namespace {
ANeuralNetworksDevice g_device{ "oss-hta" };
}

extern "C" {

int ANeuralNetworks_getDeviceCount(uint32_t *n)
{
	if (!n) return ANEURALNETWORKS_UNEXPECTED_NULL;
	*n = 1;
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworks_getDevice(uint32_t i, ANeuralNetworksDevice **d)
{
	if (!d) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (i != 0) return ANEURALNETWORKS_BAD_DATA;
	*d = &g_device;
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksDevice_getName(const ANeuralNetworksDevice *d, const char **name)
{
	if (!d || !name) return ANEURALNETWORKS_UNEXPECTED_NULL;
	*name = d->name;
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksModel_create(ANeuralNetworksModel **m)
{
	if (!m) return ANEURALNETWORKS_UNEXPECTED_NULL;
	*m = new ANeuralNetworksModel();
	return ANEURALNETWORKS_NO_ERROR;
}

void ANeuralNetworksModel_free(ANeuralNetworksModel *m) { delete m; }

int ANeuralNetworksModel_addOperand(ANeuralNetworksModel *m, const ANeuralNetworksOperandType *t)
{
	if (!m || !t) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (m->finished) return ANEURALNETWORKS_BAD_STATE;
	hta::Operand o;
	o.type = t->type;
	o.dims.assign(t->dimensions, t->dimensions + t->dimensionCount);
	o.scale = t->scale;
	o.zero_point = t->zeroPoint;
	m->m.operands.push_back(std::move(o));
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksModel_setOperandValue(ANeuralNetworksModel *m, int32_t idx, const void *buf, size_t len)
{
	if (!m || (!buf && len)) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (m->finished) return ANEURALNETWORKS_BAD_STATE;
	if (idx < 0 || static_cast<size_t>(idx) >= m->m.operands.size()) return ANEURALNETWORKS_BAD_DATA;
	auto *p = static_cast<const uint8_t *>(buf);
	m->m.operands[idx].value.assign(p, p + len);
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksModel_addOperation(ANeuralNetworksModel *m, ANeuralNetworksOperationType type, uint32_t nin,
				      const uint32_t *in, uint32_t nout, const uint32_t *out)
{
	if (!m || (nin && !in) || (nout && !out)) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (m->finished) return ANEURALNETWORKS_BAD_STATE;
	for (uint32_t i = 0; i < nin; i++)
		if (in[i] >= m->m.operands.size()) return ANEURALNETWORKS_BAD_DATA;
	for (uint32_t i = 0; i < nout; i++)
		if (out[i] >= m->m.operands.size()) return ANEURALNETWORKS_BAD_DATA;
	m->m.operations.push_back({ type, { in, in + nin }, { out, out + nout } });
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksModel_identifyInputsAndOutputs(ANeuralNetworksModel *m, uint32_t nin, const uint32_t *in,
						  uint32_t nout, const uint32_t *out)
{
	if (!m || (nin && !in) || (nout && !out)) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (m->finished) return ANEURALNETWORKS_BAD_STATE;
	m->m.inputs.assign(in, in + nin);
	m->m.outputs.assign(out, out + nout);
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksModel_finish(ANeuralNetworksModel *m)
{
	if (!m) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (m->finished) return ANEURALNETWORKS_BAD_STATE;
	m->finished = true;
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksModel_getSupportedOperationsForDevices(const ANeuralNetworksModel *m,
							  const ANeuralNetworksDevice *const *devs, uint32_t ndev,
							  bool *supported)
{
	if (!m || !devs || !supported) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (!m->finished || ndev == 0) return ANEURALNETWORKS_BAD_STATE;
	for (size_t i = 0; i < m->m.operations.size(); i++) supported[i] = hta::is_supported(m->m, i);
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksCompilation_createForDevices(ANeuralNetworksModel *m, const ANeuralNetworksDevice *const *devs,
						uint32_t ndev, ANeuralNetworksCompilation **c)
{
	if (!m || !devs || !c) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (!m->finished || ndev == 0) return ANEURALNETWORKS_BAD_STATE;
	*c = new ANeuralNetworksCompilation{ &m->m, nullptr };
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksCompilation_create(ANeuralNetworksModel *m, ANeuralNetworksCompilation **c)
{
	const ANeuralNetworksDevice *d = &g_device;
	return ANeuralNetworksCompilation_createForDevices(m, &d, 1, c);
}

int ANeuralNetworksCompilation_setPreference(ANeuralNetworksCompilation *c, int32_t)
{
	return c ? ANEURALNETWORKS_NO_ERROR : ANEURALNETWORKS_UNEXPECTED_NULL;
}

int ANeuralNetworksCompilation_finish(ANeuralNetworksCompilation *c)
{
	if (!c) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (c->net) return ANEURALNETWORKS_BAD_STATE;
	std::string err;
	c->net = hta::Network::compile(*c->model, &err);
	if (!c->net) {
		fprintf(stderr, "oss-hta: compile failed: %s\n", err.c_str());
		return ANEURALNETWORKS_OP_FAILED;
	}
	return ANEURALNETWORKS_NO_ERROR;
}

void ANeuralNetworksCompilation_free(ANeuralNetworksCompilation *c) { delete c; }

int ANeuralNetworksExecution_create(ANeuralNetworksCompilation *c, ANeuralNetworksExecution **e)
{
	if (!c || !e) return ANEURALNETWORKS_UNEXPECTED_NULL;
	if (!c->net) return ANEURALNETWORKS_BAD_STATE;
	*e = new ANeuralNetworksExecution{ c, std::vector<hta::Buffer>(c->model->inputs.size(), { nullptr, 0 }),
					   std::vector<hta::Buffer>(c->model->outputs.size(), { nullptr, 0 }) };
	return ANEURALNETWORKS_NO_ERROR;
}

static int set_io(std::vector<hta::Buffer> &v, int32_t i, const ANeuralNetworksOperandType *t, const void *buf, size_t len)
{
	if (t) return ANEURALNETWORKS_BAD_DATA; // shape overrides not supported
	if (i < 0 || static_cast<size_t>(i) >= v.size()) return ANEURALNETWORKS_BAD_DATA;
	v[i] = { const_cast<void *>(buf), len };
	return ANEURALNETWORKS_NO_ERROR;
}

int ANeuralNetworksExecution_setInput(ANeuralNetworksExecution *e, int32_t i, const ANeuralNetworksOperandType *t,
				      const void *buf, size_t len)
{
	return e ? set_io(e->in, i, t, buf, len) : ANEURALNETWORKS_UNEXPECTED_NULL;
}

int ANeuralNetworksExecution_setOutput(ANeuralNetworksExecution *e, int32_t i, const ANeuralNetworksOperandType *t,
				       void *buf, size_t len)
{
	return e ? set_io(e->out, i, t, buf, len) : ANEURALNETWORKS_UNEXPECTED_NULL;
}

int ANeuralNetworksExecution_compute(ANeuralNetworksExecution *e)
{
	if (!e) return ANEURALNETWORKS_UNEXPECTED_NULL;
	for (const auto &b : e->in)
		if (!b.data) return ANEURALNETWORKS_BAD_STATE;
	for (const auto &b : e->out)
		if (!b.data) return ANEURALNETWORKS_BAD_STATE;
	return e->c->net->execute(e->in, e->out) ? ANEURALNETWORKS_OP_FAILED : ANEURALNETWORKS_NO_ERROR;
}

void ANeuralNetworksExecution_free(ANeuralNetworksExecution *e) { delete e; }

} // extern "C"
