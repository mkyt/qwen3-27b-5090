#include "ple_io.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "check.h"
#include "common.h"
#include "qwen4.h"

namespace q27 {

using M = Qwen4_35B_A3B;

namespace {

void* host_mapped(size_t bytes, void** dev) {
  void* p = nullptr;
  Q27_CUDA(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
  Q27_CUDA(cudaHostGetDevicePointer(dev, p, 0));
  return p;
}

int env_int(const char* name, int dflt) {
  const char* e = getenv(name);
  return e && *e ? atoi(e) : dflt;
}

}  // namespace

PleIo::PleIo(const std::string& path, int64_t offset, int64_t n_rows, int row_bytes, int max_rows,
             const qw4::PleIds& ids)
    : pid_(ids), row_bytes_(row_bytes) {
  reader_ = std::make_unique<RowReader>(path, offset, n_rows, row_bytes, 32);
  void* d = nullptr;
  stage_ = static_cast<uint8_t*>(host_mapped(size_t(max_rows) * row_bytes, &d));
  stage_d_ = static_cast<uint8_t*>(d);
  rows_ = static_cast<int32_t*>(host_mapped(size_t(max_rows) * 4, &d));
  rows_d_ = static_cast<int32_t*>(d);
  ctl_ = static_cast<unsigned*>(host_mapped(256, &d));
  ctl_d_ = static_cast<unsigned*>(d);
  memset(ctl_, 0, 256);
  host_bytes_ = size_t(max_rows) * (size_t(row_bytes) + 4) + 256;
  // QWEN4_PLE_CACHE_ROWS: the row cache's slots (rounded down to a power of 2; 0: none)
  const int64_t want = env_int("QWEN4_PLE_CACHE_ROWS", 1 << 20);
  if (want > 0) {
    while ((int64_t(2) << cache_bits_) <= want && cache_bits_ < 26) cache_bits_++;
    const size_t slots = size_t(1) << cache_bits_;
    tags_.assign(slots, -1);
    cache_.resize(slots * size_t(row_bytes));
    host_bytes_ += slots * (size_t(row_bytes) + 4);
  }
  lookahead_ = int64_t(max_rows) * 2;  // (two chunks of a prompt ahead of the requests)
  thread_ = std::thread([this] { serve(); });
}

PleIo::~PleIo() {
  quit_ = true;
  if (thread_.joinable()) thread_.join();
  if (qjet_env("QJET_ROW_READ_STATS"))
    fprintf(stderr, "[qwen4] n-gram row cache: %llu hits, %llu misses, %llu rows read ahead\n",
            (unsigned long long)hits_, (unsigned long long)misses_, (unsigned long long)prefetched_);
  cudaFreeHost(stage_);
  cudaFreeHost(rows_);
  cudaFreeHost(ctl_);
}

std::string PleIo::describe() const {
  char buf[200];
  const std::string how = reader_->aio()              ? std::string("kernel AIO")
                          : *reader_->async_api()     ? std::string(reader_->async_api()) + " and " +
                                                         std::to_string(reader_->threads()) + " threads"
                                                      : std::to_string(reader_->threads()) + " threads";
  snprintf(buf, sizeof buf, "%s, %s, a row cache of %zu rows", reader_->direct() ? "direct I/O" : "buffered",
           how.c_str(), tags_.size());
  return buf;
}

// ple_rows_kernel's ids on the host (the same arithmetic).
void PleIo::hint(const int32_t* ids, int n, const int32_t prev[2]) {
  const int take = int(std::min<int64_t>(n, 3 * lookahead_ / 2 / M::kPleHeads));  // (three chunks)
  std::vector<int32_t> rows(size_t(take) * M::kPleHeads);
  const int64_t eos = M::kPleEos;
  auto tok = [&](int j) -> int64_t { return j >= 0 ? ids[j] : (prev[2 + j] < 0 ? eos : prev[2 + j]); };
  for (int t = 0; t < take; t++) {
    const int64_t c0 = ids[t];
    int64_t c1 = tok(t - 1);
    bool cut = c1 == eos;
    c1 = cut ? eos : c1;
    int64_t c2 = tok(t - 2);
    cut = cut || c2 == eos;
    c2 = cut ? eos : c2;
    const int64_t v2 = (c0 * pid_.mult[0]) ^ (c1 * pid_.mult[1]);
    const int64_t v3 = v2 ^ (c2 * pid_.mult[2]);
    for (int h = 0; h < M::kPleHeads; h++) {
      const int64_t v = h < M::kPleHeadsPerNgram ? v2 : v3;
      rows[size_t(t) * M::kPleHeads + h] = int32_t(v % pid_.vocab[h] + pid_.offset[h]);
    }
  }
  std::lock_guard<std::mutex> g(hint_mu_);
  hint_rows_ = std::move(rows);
  pf_at_ = 0;
  consumed_ = 0;
}

inline uint32_t slot_of(int32_t id, int bits) { return (uint32_t(id) * 2654435761u) >> (32 - bits); }

bool PleIo::lookup(int32_t id, uint8_t* dst) const {
  if (tags_.empty()) return false;
  const uint32_t s = slot_of(id, cache_bits_);
  if (tags_[s] != id) return false;
  memcpy(dst, cache_.data() + size_t(s) * row_bytes_, size_t(row_bytes_));
  return true;
}

void PleIo::insert(int32_t id, const uint8_t* row) {
  if (tags_.empty()) return;
  const uint32_t s = slot_of(id, cache_bits_);
  tags_[s] = id;
  memcpy(cache_.data() + size_t(s) * row_bytes_, row, size_t(row_bytes_));
}

// A failed read of the table file (after the reader's retries) ends the process: no exception may leave this
// thread, and the server's engine process is restarted with the error logged.
void PleIo::read_or_die(const int32_t* ids, int n, uint8_t* out) {
  std::string err;
  if (!reader_->read(ids, n, out, err)) {
    fprintf(stderr, "[qwen4] fatal: %s\n", err.c_str());
    fflush(stderr);
    std::abort();
  }
}

void PleIo::answer(int n) {
  miss_ids_.clear();
  miss_at_.clear();
  for (int i = 0; i < n; i++) {
    const int32_t id = rows_[i];
    if (id >= 0 && lookup(id, stage_ + size_t(i) * row_bytes_)) {
      hits_++;
    } else {
      miss_ids_.push_back(id);
      miss_at_.push_back(i);
    }
  }
  misses_ += miss_ids_.size();
  if (!miss_ids_.empty()) {
    const int m = int(miss_ids_.size());
    miss_rows_.resize(size_t(m) * row_bytes_);
    read_or_die(miss_ids_.data(), m, miss_rows_.data());
    for (int j = 0; j < m; j++) {
      const uint8_t* r = miss_rows_.data() + size_t(j) * row_bytes_;
      memcpy(stage_ + size_t(miss_at_[j]) * row_bytes_, r, size_t(row_bytes_));
      if (miss_ids_[j] >= 0) insert(miss_ids_[j], r);
    }
  }
  std::lock_guard<std::mutex> g(hint_mu_);
  consumed_ += uint64_t(n);
}

// Reads up to 4,096 of the hinted rows not in the cache (about 12 ms on WSL2: a request waits at most that long;
// fewer would not keep the SSD's queue deep).
void PleIo::prefetch() {
  std::vector<int32_t> ids;
  {
    std::lock_guard<std::mutex> g(hint_mu_);
    while (pf_at_ < hint_rows_.size() && int64_t(pf_at_) < int64_t(consumed_) + lookahead_ && ids.size() < 4096) {
      const int32_t id = hint_rows_[pf_at_++];
      const uint32_t s = slot_of(id, cache_bits_);
      if (tags_[s] != id) ids.push_back(id);
    }
  }
  if (ids.empty()) return;
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  miss_rows_.resize(ids.size() * size_t(row_bytes_));
  read_or_die(ids.data(), int(ids.size()), miss_rows_.data());
  for (size_t j = 0; j < ids.size(); j++) insert(ids[j], miss_rows_.data() + j * row_bytes_);
  prefetched_ += ids.size();
}

// Spins while requests keep coming (a decode step asks every few ms; waking a sleeping thread would add to each) and
// sleeps after 50 ms without one or any rows to read ahead.
void PleIo::serve() {
  volatile unsigned* ctl = ctl_;
  unsigned last = 0;
  auto hot = std::chrono::steady_clock::now();
  while (!quit_.load(std::memory_order_relaxed)) {
    const unsigned q = ctl[0];
    if (q != last) {
      std::atomic_thread_fence(std::memory_order_acquire);
      answer(int(ctl[1]));
      std::atomic_thread_fence(std::memory_order_release);
      ctl[32] = q;
      last = q;
      hot = std::chrono::steady_clock::now();
      continue;
    }
    bool ahead = false;
    if (!tags_.empty()) {
      std::lock_guard<std::mutex> g(hint_mu_);
      ahead = pf_at_ < hint_rows_.size() && int64_t(pf_at_) < int64_t(consumed_) + lookahead_;
    }
    if (ahead) {
      prefetch();
      hot = std::chrono::steady_clock::now();
    } else if (std::chrono::steady_clock::now() - hot < std::chrono::milliseconds(50)) {
#if defined(__x86_64__) || defined(_M_X64)
      _mm_pause();
#endif
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
}

}  // namespace q27
