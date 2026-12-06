// android.hardware.neuralnetworks AIDL (V4) IDevice "oss-hta" on the hta core: the SM8150 NPU as a
// system NNAPI device, found by every NNAPI client (TFLite NNAPI delegate, apps) like qti-hta.
#include "../core/hta.h"

#include <aidl/android/hardware/neuralnetworks/BnBurst.h>
#include <aidl/android/hardware/neuralnetworks/BnDevice.h>
#include <aidl/android/hardware/neuralnetworks/BnExecution.h>
#include <aidl/android/hardware/neuralnetworks/BnFencedExecutionCallback.h>
#include <aidl/android/hardware/neuralnetworks/BnPreparedModel.h>
#include <android/binder_service.h>
#include <android/log.h>

#include <poll.h>
#include <unistd.h>
#include <sys/mman.h>

#include <cfloat>
#include <chrono>
#include <mutex>

using namespace aidl::android::hardware::neuralnetworks;
using aidl::android::hardware::common::Ashmem;
using aidl::android::hardware::common::MappableFile;
using ndk::ScopedAStatus;
using ndk::ScopedFileDescriptor;

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "oss-hta", __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "oss-hta", __VA_ARGS__)

namespace {

constexpr char kInstance[] = "android.hardware.neuralnetworks.IDevice/oss-hta";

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

class PreparedModel : public BnPreparedModel {
public:
	PreparedModel(std::unique_ptr<hta::Network> net, std::vector<std::vector<int32_t>> out_dims)
		: net_(std::move(net)), out_dims_(std::move(out_dims)) {}

	ScopedAStatus run(BoundRequest &b, bool timing, ExecutionResult *res)
	{
		if (b.in.size() != net_inputs() || b.out.size() != out_dims_.size()) return error(ErrorStatus::INVALID_ARGUMENT, "request arity");
		res->outputSufficientSize = true;
		for (size_t i = 0; i < out_dims_.size(); i++) {
			size_t need = 1;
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
			rc = net_->execute(b.in, b.out);
		}
		if (rc) return error(ErrorStatus::GENERAL_FAILURE, "NPU execution failed (" + std::to_string(rc) + ")");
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

	size_t net_inputs() const { return net_->inputs(); }

private:
	std::unique_ptr<hta::Network> net_;
	std::vector<std::vector<int32_t>> out_dims_;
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
	ScopedAStatus allocate(const BufferDesc &, const std::vector<IPreparedModelParcel> &, const std::vector<BufferRole> &,
			       const std::vector<BufferRole> &, DeviceBuffer *) override
	{
		return error(ErrorStatus::GENERAL_FAILURE, "driver-managed buffers are not supported");
	}

	ScopedAStatus getCapabilities(Capabilities *c) override
	{
		const PerformanceInfo slow{ FLT_MAX, FLT_MAX }, fast{ 0.1f, 0.1f }; // CPU is 1.0; quant8 graphs go to the NPU
		c->relaxedFloat32toFloat16PerformanceScalar = slow;
		c->relaxedFloat32toFloat16PerformanceTensor = slow;
		c->ifPerformance = slow;
		c->whilePerformance = slow;
		// Sorted by type; types not listed count as FLT_MAX.
		c->operandPerformance = { { OperandType::INT32, fast },
					  { OperandType::TENSOR_INT32, fast },
					  { OperandType::TENSOR_QUANT8_ASYMM, fast } };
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
		for (size_t i = 0; i < m.operations.size(); i++) (*ret)[i] = hta::is_supported(m, i);
		return ScopedAStatus::ok();
	}

	ScopedAStatus getType(DeviceType *t) override
	{
		*t = DeviceType::ACCELERATOR;
		return ScopedAStatus::ok();
	}

	ScopedAStatus getVersionString(std::string *v) override
	{
		*v = "oss-hta-0.1";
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
		std::unique_ptr<hta::Network> net;
		if (convert(model, &m, &err)) net = hta::Network::compile(m, &err);
		if (!net) {
			cb->notify(ErrorStatus::GENERAL_FAILURE, nullptr);
			return error(ErrorStatus::GENERAL_FAILURE, "prepareModel: " + err);
		}
		std::vector<std::vector<int32_t>> out_dims;
		for (uint32_t i : m.outputs) out_dims.emplace_back(m.operands[i].dims.begin(), m.operands[i].dims.end());
		LOGI("prepared %zu operations; NPU nodes:%s", m.operations.size(), net->summary().c_str());
		cb->notify(ErrorStatus::NONE, ndk::SharedRefBase::make<PreparedModel>(std::move(net), std::move(out_dims)));
		return ScopedAStatus::ok();
	}
};

} // namespace

int main()
{
	// Run as system like Qualcomm's NN HAL (ksu-module/service.sh drops the uid before entering the HAL domain,
	// which may not change uids itself).
	if (getuid() == 0) {
		LOGE("refusing to run as root; start it as the system user (see ksu-module/service.sh)");
		return 1;
	}
	ABinderProcess_setThreadPoolMaxThreadCount(4);
	ABinderProcess_startThreadPool();
	auto dev = ndk::SharedRefBase::make<Device>();
	binder_exception_t rc = AServiceManager_addService(dev->asBinder().get(), kInstance);
	if (rc != EX_NONE) {
		LOGE("addService(%s) failed: %d", kInstance, rc);
		return 1;
	}
	LOGI("registered %s", kInstance);
	ABinderProcess_joinThreadPool();
	return 1;
}
