#include "memory.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include <cuda.h>

#include "common.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace q27 {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

namespace {

// The driver's VMM entry points, through the runtime (no link to the driver library, as for cuTensorMapEncodeTiled).
struct Vmm {
  decltype(&cuMemAddressReserve) reserve = nullptr;
  decltype(&cuMemAddressFree) addr_free = nullptr;
  decltype(&cuMemCreate) create = nullptr;
  decltype(&cuMemRelease) release = nullptr;
  decltype(&cuMemMap) map = nullptr;
  decltype(&cuMemUnmap) unmap = nullptr;
  decltype(&cuMemSetAccess) access = nullptr;
  decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
  decltype(&cuDeviceGetAttribute) attribute = nullptr;
  bool ok = false;
};

const Vmm& vmm_api() {
  static const Vmm v = [] {
    Vmm a;
    auto get = [](const char* name, auto& fn) {
      void* f = nullptr;
      cudaDriverEntryPointQueryResult q;
      if (cudaGetDriverEntryPointByVersion(name, &f, 12000, cudaEnableDefault, &q) != cudaSuccess ||
          q != cudaDriverEntryPointSuccess)
        f = nullptr;
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(f);
      return f != nullptr;
    };
    a.ok = get("cuMemAddressReserve", a.reserve) && get("cuMemAddressFree", a.addr_free) &&
           get("cuMemCreate", a.create) && get("cuMemRelease", a.release) && get("cuMemMap", a.map) &&
           get("cuMemUnmap", a.unmap) && get("cuMemSetAccess", a.access) &&
           get("cuMemGetAllocationGranularity", a.granularity) && get("cuDeviceGetAttribute", a.attribute);
    return a;
  }();
  return v;
}

CUmemAllocationProp vmm_prop(int device) {
  CUmemAllocationProp p;
  std::memset(&p, 0, sizeof p);
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  p.location.id = device;
  return p;
}

}  // namespace

Pool::~Pool() {
  if (!base_ || !owned_) return;
  if (host_) {
    cudaFreeHost(base_);
  } else if (!chunks_.empty()) {
    const Vmm& v = vmm_api();
    const CUdeviceptr b = CUdeviceptr(base_);
    for (size_t i = 0; i < chunks_.size(); i++)
      if (chunks_[i]) v.unmap(b + i * kVmmChunk, kVmmChunk), v.release(CUmemGenericAllocationHandle(chunks_[i]));
    v.addr_free(b, chunks_.size() * kVmmChunk);
  } else {
    cudaFree(base_);
  }
}

namespace {

// Maps fresh device memory of `bytes` at `at`; returns its handle.
unsigned long long vmm_map(CUdeviceptr at, size_t bytes, const std::string& what, bool host = false) {
  const Vmm& v = vmm_api();
  int dev = 0;
  Q27_CUDA(cudaGetDevice(&dev));
  CUmemAllocationProp prop = vmm_prop(dev);
  if (host) prop.location.type = CU_MEM_LOCATION_TYPE_HOST, prop.location.id = 0;
  CUmemGenericAllocationHandle h;
  if (v.create(&h, bytes, &prop, 0) != CUDA_SUCCESS)
    fail(what + (host ? ": cuMemCreate of host memory failed (out of RAM?)" : ": cuMemCreate failed (out of VRAM?)"));
  CUmemAccessDesc acc;
  std::memset(&acc, 0, sizeof acc);
  acc.location = vmm_prop(dev).location;  // (the device reads and writes it)
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (v.map(at, bytes, 0, h, 0) != CUDA_SUCCESS || v.access(at, bytes, &acc, 1) != CUDA_SUCCESS) {
    v.unmap(at, bytes);
    v.release(h);
    fail(what + ": cuMemMap / cuMemSetAccess failed");
  }
  return h;
}

}  // namespace

bool VmmArea::supported() {
  if (const char* e = qjet_env("QJET_KV_VMM"); e && !atoi(e)) return false;
  const Vmm& v = vmm_api();
  if (!v.ok) return false;
  int dev = 0, ok = 0;
  Q27_CUDA(cudaGetDevice(&dev));
  return v.attribute(&ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS && ok;
}

void VmmArea::reserve(size_t bytes, size_t chunk) {
  Q27_CHECK(!base_ && chunk, "VmmArea: reserved twice");
  const Vmm& v = vmm_api();
  int dev = 0;
  Q27_CUDA(cudaGetDevice(&dev));
  const CUmemAllocationProp prop = vmm_prop(dev);
  size_t g = 0;
  Q27_CHECK(v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && g && chunk % g == 0,
            "VmmArea: the chunk is not a multiple of the allocation granularity");
  const size_t n = std::max<size_t>(1, (bytes + chunk - 1) / chunk);
  CUdeviceptr b = 0;
  Q27_CHECK(v.reserve(&b, n * chunk, chunk, 0, 0) == CUDA_SUCCESS, "VmmArea: cuMemAddressReserve failed");
  base_ = reinterpret_cast<unsigned char*>(b), chunk_ = chunk;
  handles_.assign(n, 0);
  host_.assign(n, 0);
  span_.assign(n, 0);
  alias_.assign(n, 0);
}

void VmmArea::alias(size_t i, const VmmArea& src, size_t si) {
  Q27_CHECK(si < src.span_.size() && src.span_[si] && !src.host_[si], "VmmArea: no allocation to alias");
  const size_t n = src.span_[si];
  Q27_CHECK(chunk_ == src.chunk_ && i + n <= handles_.size(), "VmmArea: alias past its reservation");
  for (size_t j = i; j < i + n; j++) Q27_CHECK(!handles_[j], "VmmArea: chunk mapped twice");
  const Vmm& v = vmm_api();
  int dev = 0;
  Q27_CUDA(cudaGetDevice(&dev));
  CUmemAccessDesc acc;
  std::memset(&acc, 0, sizeof acc);
  acc.location = vmm_prop(dev).location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  const CUdeviceptr at = CUdeviceptr(base_) + i * chunk_;
  const auto h = CUmemGenericAllocationHandle(src.handles_[si]);
  if (v.map(at, n * chunk_, 0, h, 0) != CUDA_SUCCESS || v.access(at, n * chunk_, &acc, 1) != CUDA_SUCCESS)
    fail("VmmArea: cuMemMap / cuMemSetAccess of an alias failed");
  for (size_t j = i; j < i + n; j++) handles_[j] = src.handles_[si], alias_[j] = 1;
  span_[i] = n;
}

void VmmArea::map(size_t i, bool host, size_t n) {
  Q27_CHECK(n >= 1 && i + n <= handles_.size(), "VmmArea: mapped past its reservation");
  for (size_t j = i; j < i + n; j++) Q27_CHECK(!handles_[j], "VmmArea: chunk mapped twice");
  const unsigned long long h = vmm_map(CUdeviceptr(base_) + i * chunk_, n * chunk_, "VmmArea", host);
  for (size_t j = i; j < i + n; j++) handles_[j] = h, host_[j] = host;
  span_[i] = n;
}

void VmmArea::unmap(size_t i) {
  Q27_CHECK(i < handles_.size() && handles_[i] && span_[i], "VmmArea: chunk released twice");
  const Vmm& v = vmm_api();
  const size_t n = span_[i];
  const CUdeviceptr at = CUdeviceptr(base_) + i * chunk_;
  if (v.unmap(at, n * chunk_) != CUDA_SUCCESS ||
      (!alias_[i] && v.release(CUmemGenericAllocationHandle(handles_[i])) != CUDA_SUCCESS))
    fail("VmmArea: cuMemUnmap / cuMemRelease failed");
  for (size_t j = i; j < i + n; j++) handles_[j] = 0, host_[j] = 0, alias_[j] = 0;
  span_[i] = 0;
}

void VmmArea::resize(size_t bytes, size_t upto) {
  const size_t n = (bytes + chunk_ - 1) / chunk_, top = std::min(handles_.size(), upto / chunk_);
  Q27_CHECK(n <= top, "VmmArea: resized past its reservation");
  for (size_t i = 0; i < top; i++)
    if (i < n && !handles_[i]) map(i);
    else if (i >= n && handles_[i] && span_[i]) unmap(i);
}

size_t VmmArea::mapped_bytes() const {
  size_t n = 0;
  for (size_t i = 0; i < handles_.size(); i++) n += handles_[i] && !host_[i] && !alias_[i];
  return n * chunk_;
}

size_t VmmArea::host_bytes() const {
  return size_t(std::count(host_.begin(), host_.end(), char(1))) * chunk_;
}

VmmArea::~VmmArea() {
  if (!base_) return;
  const Vmm& v = vmm_api();
  for (size_t i = 0; i < handles_.size(); i++)
    if (handles_[i] && span_[i]) {
      v.unmap(CUdeviceptr(base_) + i * chunk_, span_[i] * chunk_);
      if (!alias_[i]) v.release(CUmemGenericAllocationHandle(handles_[i]));
    }
  v.addr_free(CUdeviceptr(base_), handles_.size() * chunk_);
}

void Pool::map_chunk(size_t i) {
  const Vmm& v = vmm_api();
  int dev = 0;
  Q27_CUDA(cudaGetDevice(&dev));
  const CUmemAllocationProp prop = vmm_prop(dev);
  CUmemGenericAllocationHandle h;
  if (v.create(&h, kVmmChunk, &prop, 0) != CUDA_SUCCESS) fail("pool " + name_ + ": cuMemCreate failed (out of VRAM?)");
  const CUdeviceptr at = CUdeviceptr(base_) + i * kVmmChunk;
  CUmemAccessDesc acc;
  std::memset(&acc, 0, sizeof acc);
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (v.map(at, kVmmChunk, 0, h, 0) != CUDA_SUCCESS || v.access(at, kVmmChunk, &acc, 1) != CUDA_SUCCESS) {
    v.unmap(at, kVmmChunk);
    v.release(h);
    fail("pool " + name_ + ": cuMemMap / cuMemSetAccess failed");
  }
  chunks_[i] = h;
}

bool Pool::commit_vmm() {
  if (const char* e = qjet_env("QJET_KV_VMM"); e && !atoi(e)) return false;
  const Vmm& v = vmm_api();
  if (!v.ok) return false;
  int dev = 0, supported = 0;
  Q27_CUDA(cudaGetDevice(&dev));
  if (v.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS || !supported)
    return false;
  const CUmemAllocationProp prop = vmm_prop(dev);
  size_t g = 0;
  if (v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g || kVmmChunk % g) return false;
  const size_t n = (size_ + kVmmChunk - 1) / kVmmChunk;
  CUdeviceptr b = 0;
  if (v.reserve(&b, n * kVmmChunk, kVmmChunk, 0, 0) != CUDA_SUCCESS) return false;
  base_ = reinterpret_cast<void*>(b);
  chunks_.assign(n, 0);
  for (size_t i = 0; i < n; i++) map_chunk(i);
  return true;
}

std::pair<size_t, size_t> Pool::release(size_t offset, size_t bytes) {
  if (chunks_.empty()) return {0, 0};
  const size_t lo = (offset + kVmmChunk - 1) / kVmmChunk, hi = std::min(chunks_.size(), (offset + bytes) / kVmmChunk);
  if (hi <= lo) return {0, 0};
  const Vmm& v = vmm_api();
  for (size_t i = lo; i < hi; i++) {
    Q27_CHECK(chunks_[i], "pool " + name_ + ": a chunk released twice");
    const CUdeviceptr at = CUdeviceptr(base_) + i * kVmmChunk;
    if (v.unmap(at, kVmmChunk) != CUDA_SUCCESS || v.release(CUmemGenericAllocationHandle(chunks_[i])) != CUDA_SUCCESS)
      fail("pool " + name_ + ": cuMemUnmap / cuMemRelease failed");
    chunks_[i] = 0;
  }
  return {lo * kVmmChunk, (hi - lo) * kVmmChunk};
}

void Pool::restore(std::pair<size_t, size_t> range) {
  for (size_t i = range.first / kVmmChunk; i < (range.first + range.second) / kVmmChunk; i++)
    if (!chunks_[i]) map_chunk(i);
}

size_t Pool::add(const std::string& what, size_t bytes) {
  Q27_CHECK(!base_, "pool " + name_ + " already committed");
  size_t off = size_t(round_up(int64_t(size_), 256));
  size_ = off + bytes;
  items_.emplace_back(what, bytes);
  return off;
}

void Pool::commit() {
  if (base_ || size_ == 0) return;
  if (host_)
    Q27_CUDA(cudaHostAlloc(&base_, size_, cudaHostAllocMapped | cudaHostAllocPortable));
  else if (!vmm_wanted_ || !commit_vmm())
    Q27_CUDA(cudaMalloc(&base_, size_));
}

void Pool::free_owned() {
  if (!base_ || !owned_ || host_ || !chunks_.empty()) return;
  Q27_CUDA(cudaFree(base_));
  base_ = nullptr;
}

void Pool::commit_at(void* base) {
  Q27_CHECK(!base_ && base, "pool " + name_ + ": commit_at");
  base_ = base, owned_ = false;
}

size_t host_ram_available() {
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  return GlobalMemoryStatusEx(&st) ? size_t(st.ullAvailPhys) : 0;
#else
  FILE* f = fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t kb = 0;
  while (fgets(line, sizeof(line), f))
    if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
  fclose(f);
  return kb * 1024;
#endif
}

void host_ram_check(size_t bytes, const std::string& what) {
  const char* e = qjet_env("QJET_RAM_RESERVE_GIB");
  const double reserve = e && *e ? atof(e) : 2.0;
  const size_t avail = host_ram_available();
  if (avail == 0) return;  // (unknown: nothing to check against)
  const size_t keep = size_t(reserve * kGiB);
  Q27_CHECK(bytes + keep <= avail,
            what + " needs " + std::to_string(bytes >> 20) + " MiB of pinned host memory; " +
                std::to_string(avail >> 20) + " MiB are available and QJET_RAM_RESERVE_GIB keeps " +
                std::to_string(keep >> 20) + " MiB free");
}

size_t kv_ram_budget() {
  const char* e = qjet_env("QJET_KV_RAM_GIB");
  return e && *e ? size_t(std::max(0.0, atof(e)) * kGiB) : 0;
}

Budget make_budget() {
  size_t free = 0, total = 0;
  Q27_CUDA(cudaFree(nullptr));  // create the context first so its own allocation is not counted as ours
  Q27_CUDA(cudaMemGetInfo(&free, &total));
  // cudaMemGetInfo does not count other processes' memory (measured on WSL2 and Windows): the server passes what NVML sees.
  if (const char* e = qjet_env("QJET_DEVICE_FREE_BYTES"); e && *e) {
    const size_t seen = size_t(strtoull(e, nullptr, 10));
    if (seen + (size_t(256) << 20) < free) log("free VRAM: %.2f GiB by cudaMemGetInfo, %.2f GiB with other programs", free / kGiB, seen / kGiB);
    free = std::min(free, seen);
  }
  return budget_for(free, total);
}

Budget budget_for(size_t free, size_t total) {
  Budget b;
  b.free_at_start = free, b.total = total;
  double margin = 0.6, cap = 30.3;
  if (const char* m = getenv("WDDM_MARGIN_GIB")) margin = atof(m);
  // cudaMemGetInfo's free reaches 0 well before WDDM starts to evict (measured on WSL2), so take the
  // smaller of "free minus margin" and the measured safe process total minus what is already used.
  double used = double(b.total - b.free_at_start) / kGiB;
  double by_free = double(b.free_at_start) / kGiB - margin;
  b.budget = size_t(std::max(0.0, std::min(by_free, cap - used)) * kGiB);
  // VRAM_BUDGET_GIB only lowers it: above this, WDDM would move memory to the host without an error.
  if (const char* v = getenv("VRAM_BUDGET_GIB")) {
    const size_t asked = size_t(atof(v) * kGiB);
    if (asked > b.budget) b.asked = asked;
    b.budget = std::min(asked, b.budget);
  }
  return b;
}

void check_and_log(const Budget& b, const std::vector<Pool*>& pools) {
  size_t dev = 0, host = 0;
  log("memory budget: free at start %.2f GiB of %.2f GiB, budget %.2f GiB", b.free_at_start / kGiB, b.total / kGiB,
      b.budget / kGiB);
  if (b.asked) log("VRAM_BUDGET_GIB %.2f GiB is above what is free: using %.2f GiB", b.asked / kGiB, b.budget / kGiB);
  for (auto* p : pools) {
    (p->host() ? host : dev) += p->size();
    log("  %-12s %-6s %8.3f GiB", p->name().c_str(), p->host() ? "host" : "device", p->size() / kGiB);
    auto items = p->items();
    std::sort(items.begin(), items.end(), [](auto& x, auto& y) { return x.second > y.second; });
    for (size_t i = 0; i < items.size() && i < 4; i++)
      if (items[i].second >= (64 << 20)) log("      %-28s %8.3f GiB", items[i].first.c_str(), items[i].second / kGiB);
  }
  log("  total: device %.3f GiB, host pinned %.3f GiB", dev / kGiB, host / kGiB);
  if (dev > b.budget)
    fail("not enough VRAM: device pools (" + std::to_string(dev / kGiB) + " GiB) exceed the VRAM budget (" +
         std::to_string(b.budget / kGiB) + " GiB); lower MAX_TOKENS / PREFILL_CHUNK");
}

}  // namespace q27
