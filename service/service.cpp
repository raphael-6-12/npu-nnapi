// android.hardware.neuralnetworks AIDL (V4) IDevices "oss-hta" (the SM8150 NPU, hta core) and "oss-gpu"
// (the Adreno GPU through TFLite's GPU delegate on OpenCL, gpu/tfl): system NNAPI devices, found by every
// NNAPI client (TFLite NNAPI delegate, apps) like Qualcomm's qti-hta / qti-gpu.
#include "../core/hta.h"
#include "../gpu/tfl.h"

#include <aidl/android/hardware/neuralnetworks/BnBurst.h>
#include <aidl/android/hardware/neuralnetworks/BnDevice.h>
#include <aidl/android/hardware/neuralnetworks/BnExecution.h>
#include <aidl/android/hardware/neuralnetworks/BnFencedExecutionCallback.h>
#include <aidl/android/hardware/neuralnetworks/BnPreparedModel.h>
#include <android/binder_service.h>
#include <android/log.h>

#include <poll.h>
#include <sched.h>
#include <unistd.h>
#include <sys/mman.h>

#include <cerrno>
#include <cfloat>
#include <cstring>
#include <chrono>
#include <functional>
#include <mutex>

using namespace aidl::android::hardware::neuralnetworks;
using aidl::android::hardware::common::Ashmem;
using aidl::android::hardware::common::MappableFile;
using ndk::ScopedAStatus;
using ndk::ScopedFileDescriptor;

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "oss-nnapi", __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "oss-nnapi", __VA_ARGS__)

namespace {

constexpr char kInstancePrefix[] = "android.hardware.neuralnetworks.IDevice/";

ScopedAStatus error(ErrorStatus s, const std::string &msg)
{
	LOGE("%s", msg.c_str());
	return ScopedAStatus::fromServiceSpecificErrorWithMessage(static_cast<int32_t>(s), msg.c_str());
}

// One mmap of a shared-memory pool, unmapped when dropped.
class Mapping {
public:
	Mapping() = default;
	Mapping(const Mapping &) = delete;
	Mapping(Mapping &&o) noexcept : ptr_(o.ptr_), size_(o.size_) { o.ptr_ = nullptr; }
	~Mapping() { if (ptr_) munmap(ptr_, size_); }

	// ashmem and mappable files (memfd, dmabuf-backed files); hardware buffers are not supported.
	bool map(const Memory &m, std::string *err)
	{
		int fd, prot = PROT_READ | PROT_WRITE;
		int64_t off = 0;
		switch (m.getTag()) {
		case Memory::ashmem: {
			const Ashmem &a = m.get<Memory::ashmem>();
			fd = a.fd.get(), size_ = a.size;
			break;
		}
		case Memory::mappableFile: {
			const MappableFile &f = m.get<Memory::mappableFile>();
			fd = f.fd.get(), size_ = f.length, prot = f.prot, off = f.offset;
			break;
		}
		default:
			return *err = "hardware-buffer memory pools are not supported", false;
		}
		void *p = mmap(nullptr, size_, prot, MAP_SHARED, fd, off);
		if (p == MAP_FAILED) return *err = "mmap of a memory pool failed", false;
		ptr_ = static_cast<uint8_t *>(p);
		return true;
	}

	uint8_t *ptr_ = nullptr;
	size_t size_ = 0;
};

bool region(const std::vector<Mapping> &pools, const DataLocation &l, uint8_t **p, size_t *len, std::string *err)
{
	if (l.poolIndex < 0 || static_cast<size_t>(l.poolIndex) >= pools.size() || l.offset < 0 || l.length < 0 ||
	    static_cast<size_t>(l.offset + l.length) > pools[l.poolIndex].size_)
		return *err = "data location outside its memory pool", false;
	*p = pools[l.poolIndex].ptr_ + l.offset;
	*len = l.length;
	return true;
}

// AIDL Model -> core model (constants copied out of operandValues and the model pools).
bool convert(const Model &in, hta::Model *out, std::string *err)
{
	std::vector<Mapping> pools(in.pools.size());
	for (size_t i = 0; i < in.pools.size(); i++)
		if (!pools[i].map(in.pools[i], err)) return false;
	const Subgraph &g = in.main;
	for (const Operand &o : g.operands) {
		hta::Operand h;
		h.type = static_cast<int32_t>(o.type);
		h.dims.assign(o.dimensions.begin(), o.dimensions.end());
		h.scale = o.scale;
		h.zero_point = o.zeroPoint;
		if (o.lifetime == OperandLifeTime::CONSTANT_COPY) {
			const auto &l = o.location;
			if (l.offset < 0 || l.length < 0 || static_cast<size_t>(l.offset + l.length) > in.operandValues.size())
				return *err = "constant outside operandValues", false;
			h.value.assign(in.operandValues.begin() + l.offset, in.operandValues.begin() + l.offset + l.length);
		} else if (o.lifetime == OperandLifeTime::CONSTANT_POOL) {
			uint8_t *p;
			size_t len;
			if (!region(pools, o.location, &p, &len, err)) return false;
			h.value.assign(p, p + len);
		}
		out->operands.push_back(std::move(h));
	}
	for (const Operation &op : g.operations)
		out->operations.push_back({ static_cast<int32_t>(op.type), { op.inputs.begin(), op.inputs.end() },
					    { op.outputs.begin(), op.outputs.end() } });
	out->inputs.assign(g.inputIndexes.begin(), g.inputIndexes.end());
	out->outputs.assign(g.outputIndexes.begin(), g.outputIndexes.end());
	return true;
}

// A request with its pools mapped: per-argument buffers for hta::Network::execute.
struct BoundRequest {
	std::vector<Mapping> pools;
	std::vector<hta::Buffer> in, out;

	bool bind(const Request &r, std::string *err)
	{
		pools.resize(r.pools.size());
		for (size_t i = 0; i < r.pools.size(); i++) {
			if (r.pools[i].getTag() != RequestMemoryPool::pool) return *err = "driver-managed buffers are not supported", false;
			if (!pools[i].map(r.pools[i].get<RequestMemoryPool::pool>(), err)) return false;
		}
		auto args = [&](const std::vector<RequestArgument> &v, std::vector<hta::Buffer> *bufs) {
			for (const RequestArgument &a : v) {
				uint8_t *p;
				size_t len;
				if (a.hasNoValue) return *err = "omitted inputs/outputs are not supported", false;
				if (!region(pools, a.location, &p, &len, err)) return false;
				bufs->push_back({ p, len });
			}
			return true;
		};
		return args(r.inputs, &in) && args(r.outputs, &out);
	}
};

int64_t now_ns()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

size_t elem_bytes(int32_t type)
{
	return type == static_cast<int32_t>(OperandType::TENSOR_FLOAT32) || type == static_cast<int32_t>(OperandType::TENSOR_INT32) ? 4 : 1;
}

using ExecFn = std::function<int(const std::vector<hta::Buffer> &, const std::vector<hta::Buffer> &)>;

class PreparedModel : public BnPreparedModel {
public:
	PreparedModel(ExecFn exec, size_t n_in, std::vector<std::vector<int32_t>> out_dims, std::vector<size_t> out_elem)
		: exec_(std::move(exec)), n_in_(n_in), out_dims_(std::move(out_dims)), out_elem_(std::move(out_elem)) {}

	ScopedAStatus run(BoundRequest &b, bool timing, ExecutionResult *res)
	{
		if (b.in.size() != net_inputs() || b.out.size() != out_dims_.size()) return error(ErrorStatus::INVALID_ARGUMENT, "request arity");
		res->outputSufficientSize = true;
		for (size_t i = 0; i < out_dims_.size(); i++) {
			size_t need = out_elem_[i];
			for (int32_t d : out_dims_[i]) need *= d;
			bool ok = b.out[i].size >= need;
			res->outputSufficientSize &= ok;
			res->outputShapes.push_back({ out_dims_[i], ok });
		}
		res->timing = { -1, -1 };
		if (!res->outputSufficientSize) return ScopedAStatus::ok();
		int64_t t0 = now_ns();
		int rc;
		{
			std::lock_guard<std::mutex> l(mu_); // one execution at a time per graph
			rc = exec_(b.in, b.out);
		}
		if (rc) return error(ErrorStatus::GENERAL_FAILURE, "execution failed (" + std::to_string(rc) + ")");
		if (timing) res->timing = { now_ns() - t0, now_ns() - t0 };
		return ScopedAStatus::ok();
	}

	ScopedAStatus run(const Request &r, bool timing, ExecutionResult *res)
	{
		BoundRequest b;
		std::string err;
		if (!b.bind(r, &err)) return error(ErrorStatus::INVALID_ARGUMENT, err);
		return run(b, timing, res);
	}

	ScopedAStatus executeSynchronously(const Request &r, bool timing, int64_t, int64_t, ExecutionResult *res) override
	{
		return run(r, timing, res);
	}

	ScopedAStatus executeSynchronouslyWithConfig(const Request &r, const ExecutionConfig &c, int64_t, ExecutionResult *res) override
	{
		return run(r, c.measureTiming, res);
	}

	ScopedAStatus executeFenced(const Request &r, const std::vector<ScopedFileDescriptor> &wait, bool timing, int64_t, int64_t,
				    int64_t, FencedExecutionResult *res) override;

	ScopedAStatus executeFencedWithConfig(const Request &r, const std::vector<ScopedFileDescriptor> &wait, const ExecutionConfig &c,
					      int64_t d, int64_t dur, FencedExecutionResult *res) override
	{
		return executeFenced(r, wait, c.measureTiming, d, c.loopTimeoutDurationNs, dur, res);
	}

	ScopedAStatus configureExecutionBurst(std::shared_ptr<IBurst> *ret) override;
	ScopedAStatus createReusableExecution(const Request &r, const ExecutionConfig &c, std::shared_ptr<IExecution> *ret) override;

	size_t net_inputs() const { return n_in_; }

private:
	ExecFn exec_;
	size_t n_in_;
	std::vector<std::vector<int32_t>> out_dims_;
	std::vector<size_t> out_elem_;
	std::mutex mu_;
};

class FencedCallback : public BnFencedExecutionCallback {
public:
	FencedCallback(ErrorStatus s, Timing t) : s_(s), t_(t) {}
	ScopedAStatus getExecutionInfo(Timing *launched, Timing *fenced, ErrorStatus *ret) override
	{
		*launched = t_, *fenced = t_, *ret = s_;
		return ScopedAStatus::ok();
	}

private:
	ErrorStatus s_;
	Timing t_;
};

// shortcut: fenced execution waits for the fences and runs synchronously, returning an already-signalled
// (invalid) fence; deadlines are ignored. Upgrade if a client depends on true async fences.
FencedExecutionResult fenced(PreparedModel &pm, BoundRequest *b, const std::vector<ScopedFileDescriptor> &wait, bool timing,
			     ScopedAStatus *st)
{
	for (const auto &fd : wait) {
		pollfd p{ fd.get(), POLLIN, 0 };
		if (poll(&p, 1, -1) != 1) {
			*st = error(ErrorStatus::GENERAL_FAILURE, "waiting for a sync fence failed");
			return {};
		}
	}
	ExecutionResult r;
	*st = pm.run(*b, timing, &r);
	FencedExecutionResult res;
	res.callback = ndk::SharedRefBase::make<FencedCallback>(st->isOk() ? ErrorStatus::NONE : ErrorStatus::GENERAL_FAILURE, r.timing);
	return res;
}

ScopedAStatus PreparedModel::executeFenced(const Request &r, const std::vector<ScopedFileDescriptor> &wait, bool timing, int64_t,
					   int64_t, int64_t, FencedExecutionResult *res)
{
	BoundRequest b;
	std::string err;
	if (!b.bind(r, &err)) return error(ErrorStatus::INVALID_ARGUMENT, err);
	ScopedAStatus st = ScopedAStatus::ok();
	*res = fenced(*this, &b, wait, timing, &st);
	return st;
}

class Burst : public BnBurst {
public:
	explicit Burst(std::shared_ptr<PreparedModel> pm) : pm_(std::move(pm)) {}
	ScopedAStatus executeSynchronously(const Request &r, const std::vector<int64_t> &, bool timing, int64_t, int64_t,
					   ExecutionResult *res) override
	{
		return pm_->run(r, timing, res);
	}
	ScopedAStatus executeSynchronouslyWithConfig(const Request &r, const std::vector<int64_t> &, const ExecutionConfig &c, int64_t,
						     ExecutionResult *res) override
	{
		return pm_->run(r, c.measureTiming, res);
	}
	ScopedAStatus releaseMemoryResource(int64_t) override { return ScopedAStatus::ok(); }

private:
	std::shared_ptr<PreparedModel> pm_;
};

// Reusable execution: the request's pools stay mapped between runs.
class Execution : public BnExecution {
public:
	Execution(std::shared_ptr<PreparedModel> pm, BoundRequest b, bool timing)
		: pm_(std::move(pm)), b_(std::move(b)), timing_(timing) {}
	ScopedAStatus executeSynchronously(int64_t, ExecutionResult *res) override { return pm_->run(b_, timing_, res); }
	ScopedAStatus executeFenced(const std::vector<ScopedFileDescriptor> &wait, int64_t, int64_t, FencedExecutionResult *res) override
	{
		ScopedAStatus st = ScopedAStatus::ok();
		*res = fenced(*pm_, &b_, wait, timing_, &st);
		return st;
	}

private:
	std::shared_ptr<PreparedModel> pm_;
	BoundRequest b_;
	bool timing_;
};

ScopedAStatus PreparedModel::configureExecutionBurst(std::shared_ptr<IBurst> *ret)
{
	*ret = ndk::SharedRefBase::make<Burst>(ref<PreparedModel>());
	return ScopedAStatus::ok();
}

ScopedAStatus PreparedModel::createReusableExecution(const Request &r, const ExecutionConfig &c, std::shared_ptr<IExecution> *ret)
{
	BoundRequest b;
	std::string err;
	if (!b.bind(r, &err)) return error(ErrorStatus::INVALID_ARGUMENT, err);
	*ret = ndk::SharedRefBase::make<Execution>(ref<PreparedModel>(), std::move(b), c.measureTiming);
	return ScopedAStatus::ok();
}

class Device : public BnDevice {
public:
	enum Kind { NPU, GPU };
	explicit Device(Kind k) : kind_(k) {}
	const char *name() const { return kind_ == NPU ? "oss-hta" : "oss-gpu"; }

	ScopedAStatus allocate(const BufferDesc &, const std::vector<IPreparedModelParcel> &, const std::vector<BufferRole> &,
			       const std::vector<BufferRole> &, DeviceBuffer *) override
	{
		return error(ErrorStatus::GENERAL_FAILURE, "driver-managed buffers are not supported");
	}

	ScopedAStatus getCapabilities(Capabilities *c) override
	{
		// The runtime gives each operation to the device with the lowest execTime for its
		// operand type, so these are ordered against Qualcomm's HAL on the same phone
		// (TFLite MobileNet v1 quant, ms -> advertised): qti-dsp 3.3 -> 1.1, oss-hta 4.3 -> 0.6,
		// qti-default 5.0 -> 0.7, qti-hta 5.1 -> 1.1, oss-gpu on rusticl 8.8 -> 1.25.
		// Underselling the GPU keeps quant8 ops off it: claiming 0.6 there split
		// EfficientNet-Lite0 int8 into 21 partitions (37 ms instead of 5 ms on qti-default).
		const PerformanceInfo slow{ FLT_MAX, FLT_MAX }, npu{ 0.6f, 0.6f };
		c->ifPerformance = slow;
		c->whilePerformance = slow;
		if (kind_ == NPU) {
			c->relaxedFloat32toFloat16PerformanceScalar = slow;
			c->relaxedFloat32toFloat16PerformanceTensor = slow;
			// Sorted by type; types not listed count as FLT_MAX.
			c->operandPerformance = { { OperandType::INT32, npu },
						  { OperandType::TENSOR_INT32, npu },
						  { OperandType::TENSOR_QUANT8_ASYMM, npu } };
			return ScopedAStatus::ok();
		}
		// GPU: float models (no other float device works here: qti-gpu needs Qualcomm's OpenCL);
		// quant8 only where nothing faster claims the operation.
		const PerformanceInfo f{ 0.3f, 0.3f }, h{ 0.2f, 0.2f }, q{ 1.25f, 1.25f };
		c->relaxedFloat32toFloat16PerformanceScalar = h;
		c->relaxedFloat32toFloat16PerformanceTensor = h;
		c->operandPerformance = { { OperandType::FLOAT32, f },
					  { OperandType::INT32, f },
					  { OperandType::TENSOR_FLOAT32, f },
					  { OperandType::TENSOR_INT32, f },
					  { OperandType::TENSOR_QUANT8_ASYMM, q },
					  { OperandType::BOOL, f },
					  { OperandType::TENSOR_QUANT8_ASYMM_SIGNED, q } };
		return ScopedAStatus::ok();
	}

	ScopedAStatus getNumberOfCacheFilesNeeded(NumberOfCacheFiles *n) override
	{
		n->numModelCache = 0, n->numDataCache = 0;
		return ScopedAStatus::ok();
	}

	ScopedAStatus getSupportedExtensions(std::vector<Extension> *e) override
	{
		e->clear();
		return ScopedAStatus::ok();
	}

	ScopedAStatus getSupportedOperations(const Model &model, std::vector<bool> *ret) override
	{
		hta::Model m;
		std::string err;
		ret->assign(model.main.operations.size(), false);
		if (!convert(model, &m, &err)) return error(ErrorStatus::INVALID_ARGUMENT, err);
		for (size_t i = 0; i < m.operations.size(); i++)
			(*ret)[i] = kind_ == NPU ? hta::is_supported(m, i) : tfl::available(nullptr) && tfl::is_supported(m, i);
		return ScopedAStatus::ok();
	}

	ScopedAStatus getType(DeviceType *t) override
	{
		*t = kind_ == NPU ? DeviceType::ACCELERATOR : DeviceType::GPU;
		return ScopedAStatus::ok();
	}

	ScopedAStatus getVersionString(std::string *v) override
	{
		*v = std::string(name()) + "-0.1";
		return ScopedAStatus::ok();
	}

	ScopedAStatus prepareModel(const Model &model, ExecutionPreference, Priority, int64_t, const std::vector<ScopedFileDescriptor> &,
				   const std::vector<ScopedFileDescriptor> &, const std::vector<uint8_t> &,
				   const std::shared_ptr<IPreparedModelCallback> &cb) override
	{
		return prepare(model, cb);
	}

	ScopedAStatus prepareModelWithConfig(const Model &model, const PrepareModelConfig &, const std::shared_ptr<IPreparedModelCallback> &cb) override
	{
		return prepare(model, cb);
	}

	ScopedAStatus prepareModelFromCache(int64_t, const std::vector<ScopedFileDescriptor> &, const std::vector<ScopedFileDescriptor> &,
					    const std::vector<uint8_t> &, const std::shared_ptr<IPreparedModelCallback> &cb) override
	{
		if (cb) cb->notify(ErrorStatus::GENERAL_FAILURE, nullptr);
		return error(ErrorStatus::GENERAL_FAILURE, "compilation caching is not supported");
	}

private:
	ScopedAStatus prepare(const Model &model, const std::shared_ptr<IPreparedModelCallback> &cb)
	{
		if (!cb) return error(ErrorStatus::INVALID_ARGUMENT, "no callback");
		hta::Model m;
		std::string err;
		ExecFn exec;
		size_t n_in = 0;
		if (convert(model, &m, &err)) {
			if (kind_ == NPU) {
				std::shared_ptr<hta::Network> net = hta::Network::compile(m, &err);
				if (net) {
					LOGI("oss-hta: prepared %zu operations; NPU nodes:%s", m.operations.size(), net->summary().c_str());
					n_in = net->inputs();
					exec = [net](const auto &in, const auto &out) { return net->execute(in, out); };
				}
			} else {
				std::shared_ptr<tfl::Network> net = tfl::Network::compile(m, model.relaxComputationFloat32toFloat16, &err);
				if (net) {
					LOGI("oss-gpu: prepared %zu operations", m.operations.size());
					n_in = net->inputs();
					exec = [net](const auto &in, const auto &out) { return net->execute(in, out); };
				}
			}
		}
		if (!exec) {
			cb->notify(ErrorStatus::GENERAL_FAILURE, nullptr);
			return error(ErrorStatus::GENERAL_FAILURE, std::string(name()) + " prepareModel: " + err);
		}
		std::vector<std::vector<int32_t>> out_dims;
		std::vector<size_t> out_elem;
		for (uint32_t i : m.outputs) {
			out_dims.emplace_back(m.operands[i].dims.begin(), m.operands[i].dims.end());
			out_elem.push_back(elem_bytes(m.operands[i].type));
		}
		cb->notify(ErrorStatus::NONE, ndk::SharedRefBase::make<PreparedModel>(std::move(exec), n_in, std::move(out_dims), std::move(out_elem)));
		return ScopedAStatus::ok();
	}

	Kind kind_;
};

bool add(std::shared_ptr<Device> dev)
{
	std::string inst = std::string(kInstancePrefix) + dev->name();
	binder_exception_t rc = AServiceManager_addService(dev->asBinder().get(), inst.c_str());
	if (rc != EX_NONE) {
		LOGE("addService(%s) failed: %d", inst.c_str(), rc);
		return false;
	}
	LOGI("registered %s", inst.c_str());
	return true;
}

} // namespace

int main()
{
	// Run as system like Qualcomm's NN HAL (ksu-module/service.sh drops the uid before entering the HAL domain,
	// which may not change uids itself).
	if (getuid() == 0) {
		LOGE("refusing to run as root; start it as the system user (see ksu-module/service.sh)");
		return 1;
	}
	// Big cores (4-7) for every thread: the runtime's per-inference CPU work (copies, cache maintenance) made
	// MobileNet v1 on the NPU 5.6 ms on the little cores vs 4.1-4.5 ms here.
	cpu_set_t big;
	CPU_ZERO(&big);
	for (int c = 4; c < 8; c++) CPU_SET(c, &big);
	if (sched_setaffinity(0, sizeof(big), &big)) LOGE("sched_setaffinity: %s", strerror(errno));
	ABinderProcess_setThreadPoolMaxThreadCount(4);
	ABinderProcess_startThreadPool();
	if (!add(ndk::SharedRefBase::make<Device>(Device::NPU))) return 1;
	std::string err;
	// Always registered (clients wait for every declared instance); without TFLite it supports no operations.
	if (!tfl::available(&err)) LOGE("oss-gpu: TFLite not loaded, no operations supported: %s", err.c_str());
	add(ndk::SharedRefBase::make<Device>(Device::GPU));
	ABinderProcess_joinThreadPool();
	return 1;
}
