#include "row_reader.h"

#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <malloc.h>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#if __has_include(<ioringapi.h>)
#include <ioringapi.h>
#if defined(NTDDI_WIN10_CO) && NTDDI_VERSION >= NTDDI_WIN10_CO
#define QJET_HAVE_IORING 1
#endif
#endif
#else
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <cstdio>

#include "check.h"
#include "common.h"
#include "fs.h"

namespace q27 {
namespace {

#ifdef _WIN32
// Unbuffered (FILE_FLAG_NO_BUFFERING) where the file system allows it, so the file cache does not fill with the
// table; a positioned ReadFile on a synchronous handle is serialized per handle, so every thread opens its own.
intptr_t open_table(const std::string& path, bool* direct, bool overlapped = false) {
  const std::wstring w = fs_path(path).wstring();
  const DWORD ov = overlapped ? FILE_FLAG_OVERLAPPED : 0;
  HANDLE h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_NO_BUFFERING | ov, nullptr);
  *direct = h != INVALID_HANDLE_VALUE;
  if (h == INVALID_HANDLE_VALUE)
    h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS | ov,
                    nullptr);
  return h == INVALID_HANDLE_VALUE ? -1 : intptr_t(h);
}
int64_t pread_at(intptr_t fd, void* p, int64_t len, int64_t off) {
  OVERLAPPED ov{};
  ov.Offset = DWORD(uint64_t(off));
  ov.OffsetHigh = DWORD(uint64_t(off) >> 32);
  DWORD n = 0;
  if (!ReadFile(HANDLE(fd), p, DWORD(len), &n, &ov)) return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
  return int64_t(n);
}
void close_table(intptr_t fd) { CloseHandle(HANDLE(fd)); }
int64_t size_of(intptr_t fd) {
  LARGE_INTEGER s{};
  return GetFileSizeEx(HANDLE(fd), &s) ? int64_t(s.QuadPart) : -1;
}
uint8_t* alloc_pages(size_t n) { return static_cast<uint8_t*>(_aligned_malloc(n, RowReader::kPage)); }
void free_pages(uint8_t* p) { _aligned_free(p); }

#ifdef QJET_HAVE_IORING
// IoRing (Windows 11): loaded at run time, so the library still loads where it is missing (IOCP is used there).
struct IoRingApi {
  decltype(&::CreateIoRing) create = nullptr;
  decltype(&::BuildIoRingReadFile) build_read = nullptr;
  decltype(&::SubmitIoRing) submit = nullptr;
  decltype(&::PopIoRingCompletion) pop = nullptr;
  decltype(&::CloseIoRing) close = nullptr;
  bool ok() const { return create && build_read && submit && pop && close; }
};
const IoRingApi& ioring_api() {
  static const IoRingApi api = [] {
    IoRingApi a;
    if (HMODULE m = GetModuleHandleW(L"kernelbase.dll")) {
      a.create = reinterpret_cast<decltype(a.create)>(GetProcAddress(m, "CreateIoRing"));
      a.build_read = reinterpret_cast<decltype(a.build_read)>(GetProcAddress(m, "BuildIoRingReadFile"));
      a.submit = reinterpret_cast<decltype(a.submit)>(GetProcAddress(m, "SubmitIoRing"));
      a.pop = reinterpret_cast<decltype(a.pop)>(GetProcAddress(m, "PopIoRingCompletion"));
      a.close = reinterpret_cast<decltype(a.close)>(GetProcAddress(m, "CloseIoRing"));
    }
    return a;
  }();
  return api;
}
#endif
#else
intptr_t open_table(const std::string& path, bool* direct) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
  *direct = fd >= 0;
  if (fd < 0) {  // (tmpfs, some FUSE / overlay file systems: EINVAL)
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
  }
  return fd;
}
int64_t pread_at(intptr_t fd, void* p, int64_t len, int64_t off) { return ::pread(int(fd), p, size_t(len), off); }
void close_table(intptr_t fd) { ::close(int(fd)); }
int64_t size_of(intptr_t fd) {
  struct stat s{};
  return ::fstat(int(fd), &s) == 0 ? s.st_size : -1;
}
uint8_t* alloc_pages(size_t n) { return static_cast<uint8_t*>(std::aligned_alloc(RowReader::kPage, n)); }
void free_pages(uint8_t* p) { std::free(p); }
#endif

}  // namespace

RowReader::RowReader(const std::string& path, int64_t offset, int64_t n_rows, int row_bytes, int threads)
    : offset_(offset), n_rows_(n_rows), row_bytes_(row_bytes) {
  Q27_CHECK(row_bytes > 0 && row_bytes <= kPage && offset >= 0 && n_rows > 0, "row reader: bad table geometry");
  if (const char* e = qjet_env("QJET_ROW_READ_THREADS")) threads = atoi(e);
  threads = std::clamp(threads, 1, 256);
  fd_ = open_table(path, &direct_);
  Q27_CHECK(fd_ >= 0, "cannot open " + path);
  file_size_ = size_of(fd_);
  Q27_CHECK(file_size_ >= offset + n_rows * row_bytes, path + ": shorter than its table");
#ifdef _WIN32
  fds_.push_back(fd_);
  for (int t = 1; t < threads; t++) {
    bool d = false;
    const intptr_t fd = open_table(path, &d);
    Q27_CHECK(fd >= 0, "cannot open " + path);
    fds_.push_back(fd);
  }
  // Small lookups (a decode step's 16 rows, a verify's 128) go out at once from the calling thread: IoRing, else
  // overlapped reads on a completion port (0.11 ms for 16 rows, the synchronous threads 0.16-0.21 ms). Larger ones
  // (a prompt's rows read ahead) are faster from the threads (430K reads / s against 200-230K from one thread).
  if (direct_ && !qjet_env("QJET_ROW_READ_THREADS")) {
    bool d = false;
    const intptr_t h = open_table(path, &d, true);
    if (h >= 0 && d) {
      async_ = h;
      async_buf_ = alloc_pages(size_t(kAsyncMax) * 2 * kPage);
      Q27_CHECK(async_buf_, "row reader: out of memory");
#ifdef QJET_HAVE_IORING
      const IoRingApi& api = ioring_api();
      HIORING ring = nullptr;
      IORING_CREATE_FLAGS cf{IORING_CREATE_REQUIRED_FLAGS_NONE, IORING_CREATE_ADVISORY_FLAGS_NONE};
      if (api.ok() && SUCCEEDED(api.create(IORING_VERSION_1, cf, kAsyncMax, 2 * kAsyncMax, &ring))) ring_ = ring;
#endif
      if (!ring_) {
        port_ = CreateIoCompletionPort(HANDLE(h), nullptr, 0, 1);
        if (!port_) {
          close_table(h);
          async_ = -1;
        }
      }
    } else if (h >= 0) {
      close_table(h);
    }
  }
#else
  fds_.assign(threads, fd_);  // (pread runs concurrently on one descriptor)
  // Kernel AIO: with O_DIRECT, io_submit queues all of a call's reads at once from this thread, so a lookup does not
  // wait for threads to wake (on WSL2 that took a 16-row lookup from 0.2 to 0.7 ms).
  if (direct_ && !qjet_env("QJET_ROW_READ_THREADS")) {
    aio_context_t ctx = 0;
    if (syscall(SYS_io_setup, kAioDepth, &ctx) == 0) {
      aio_ctx_ = uint64_t(ctx);
      aio_buf_ = alloc_pages(size_t(kAioDepth) * 2 * kPage);
      Q27_CHECK(aio_buf_, "row reader: out of memory");
      bufs_.push_back(alloc_pages(2 * kPage));  // (the synchronous retry of a short read)
      return;
    }
  }
#endif
  for (int t = 0; t < threads; t++) {
    bufs_.push_back(alloc_pages(2 * kPage));
    Q27_CHECK(bufs_.back(), "row reader: out of memory");
  }
  for (int t = 0; t + 1 < threads; t++) pool_.emplace_back([this, t] { worker(t); });
}

RowReader::~RowReader() {
  if (qjet_env("QJET_ROW_READ_STATS")) {
    const Stats st = stats();
    fprintf(stderr, "[row_reader] %llu calls, %.1f rows / call, %.2f reads / call, %.1f us / call\n",
            (unsigned long long)st.calls, double(st.rows) / std::max<uint64_t>(st.calls, 1),
            double(st.reads) / std::max<uint64_t>(st.calls, 1), st.us / std::max<uint64_t>(st.calls, 1));
    for (const auto& [n, h] : hist_) fprintf(stderr, "[row_reader]   n %d: %llu calls, %.1f us / call\n", n,
                                            (unsigned long long)h.first, h.second / std::max<uint64_t>(h.first, 1));
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    quit_ = true;
  }
  cv_.notify_all();
  for (auto& t : pool_) t.join();
  for (uint8_t* b : bufs_) free_pages(b);
#ifndef _WIN32
  if (aio_ctx_) syscall(SYS_io_destroy, aio_context_t(aio_ctx_));
  if (aio_buf_) free_pages(aio_buf_);
#endif
#ifdef _WIN32
#ifdef QJET_HAVE_IORING
  if (ring_) ioring_api().close(HIORING(ring_));
#endif
  if (port_) CloseHandle(HANDLE(port_));
  if (async_ >= 0) close_table(async_);
  if (async_buf_) free_pages(async_buf_);
  for (intptr_t fd : fds_) close_table(fd);
#else
  if (fd_ >= 0) close_table(fd_);
#endif
}

bool RowReader::read_span(intptr_t fd, int64_t page, int pages, uint8_t* buf, std::string& err) {
  const int64_t off = page * kPage, len = int64_t(pages) * kPage;
  int64_t got = 0;
  for (int attempt = 0; got < len && attempt < 3;) {
    const int64_t n = pread_at(fd, buf + got, len - got, off + got);
    if (n > 0) {
      got += n;
      if (direct_ && got % kPage) break;  // (an unaligned short O_DIRECT read: the end of the file)
      continue;
    }
    if (n == 0) break;  // end of file: the rest is past the table's last row
    attempt++;
  }
  // the rows in the span must have been read
  if (off + got < std::min(file_size_, off + len)) {
    err = "n-gram table: read of " + std::to_string(len) + " bytes at " + std::to_string(off) + " failed";
    return false;
  }
  return true;
}

bool RowReader::run_jobs(int t, std::string& err) {
  uint8_t* buf = bufs_[size_t(t)];
  for (int j; (j = next_.fetch_add(1)) < int(jobs_.size());) {
    const Job& job = jobs_[size_t(j)];
    if (!failed_.load(std::memory_order_relaxed)) {
      std::string e;
      if (read_span(fds_[size_t(t)], job.page, job.pages, buf, e)) {
        copy_rows(job, buf);
      } else {
        std::lock_guard<std::mutex> g(fail_mu_);
        if (!failed_.exchange(true)) fail_msg_ = e;
      }
    }
    left_.fetch_sub(1, std::memory_order_acq_rel);
  }
  if (failed_) {
    std::lock_guard<std::mutex> g(fail_mu_);
    err = fail_msg_;
    return false;
  }
  return true;
}

void RowReader::worker(int t) {
  uint64_t seen = 0;
  for (;;) {
    {
      std::unique_lock<std::mutex> g(mu_);
      cv_.wait(g, [&] { return quit_ || (open_ && gen_ != seen); });
      if (quit_) return;
      seen = gen_;
      active_.fetch_add(1);
    }
    std::string e;
    (void)run_jobs(t, e);
    active_.fetch_sub(1);
  }
}

bool RowReader::read(const int32_t* ids, int n, uint8_t* out, std::string& err) {
  const auto t0 = std::chrono::steady_clock::now();
  // jobs: the rows by their first page, one read a page (two when a row crosses into the next)
  order_.clear();
  jobs_.clear();
  for (int i = 0; i < n; i++) {
    if (ids[i] < 0 || ids[i] >= n_rows_)
      memset(out + size_t(i) * row_bytes_, 0, size_t(row_bytes_));
    else
      order_.push_back(i);
  }
  std::sort(order_.begin(), order_.end(), [&](int a, int b) { return ids[a] < ids[b]; });
  for (int i = 0; i < int(order_.size()); i++) {
    const int k = order_[size_t(i)];
    const int64_t b = offset_ + int64_t(ids[k]) * row_bytes_, p = b / kPage;
    const int pages = int((b + row_bytes_ - 1) / kPage - p + 1);
    if (!jobs_.empty() && jobs_.back().page == p) {
      jobs_.back().n++;
      jobs_.back().pages = std::max(jobs_.back().pages, pages);
    } else {
      jobs_.push_back({p, pages, i, 1});
    }
  }
  ids_ = ids, out_ = out;
  failed_ = false;
  next_ = 0;
  left_ = int(jobs_.size());
#ifndef _WIN32
  if (aio_ctx_) {
    const bool ok = read_aio(err);
    account(n, t0);
    return ok;
  }
#else
  if (async_ >= 0 && int(jobs_.size()) <= kAsyncMax) {
    const bool ok = read_async(err);
    account(n, t0);
    return ok;
  }
#endif
  if (jobs_.size() > 1 && !pool_.empty()) {
    {
      std::lock_guard<std::mutex> g(mu_);
      gen_++;
      open_ = true;
    }
    cv_.notify_all();
  }
  bool ok = run_jobs(int(pool_.size()), err);
  while (left_.load(std::memory_order_acquire) > 0) std::this_thread::yield();
  {
    std::lock_guard<std::mutex> g(mu_);
    open_ = false;
  }
  while (active_.load() > 0) std::this_thread::yield();
  if (ok && failed_) {
    std::lock_guard<std::mutex> g(fail_mu_);
    err = fail_msg_, ok = false;
  }
  account(n, t0);
  return ok;
}

void RowReader::account(int n, std::chrono::steady_clock::time_point t0) {
  std::lock_guard<std::mutex> g(stats_mu_);
  stats_.calls++, stats_.rows += uint64_t(n), stats_.reads += jobs_.size();
  for (const Job& j : jobs_) stats_.bytes += uint64_t(j.pages) * kPage;
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  stats_.us += us;
  auto& h = hist_[n];
  h.first++, h.second += us;
}

void RowReader::copy_rows(const Job& job, const uint8_t* buf) {
  for (int i = job.first; i < job.first + job.n; i++) {
    const int k = order_[size_t(i)];
    const int64_t b = offset_ + int64_t(ids_[k]) * row_bytes_ - job.page * kPage;
    memcpy(out_ + size_t(k) * row_bytes_, buf + b, size_t(row_bytes_));
  }
}

#ifndef _WIN32
// Keeps up to kAioDepth reads queued; a short or failed read is done again with pread.
bool RowReader::read_aio(std::string& err) {
  const aio_context_t ctx = aio_context_t(aio_ctx_);
  const int nj = int(jobs_.size());
  aio_cbs_.resize(size_t(kAioDepth) * sizeof(iocb));
  iocb* cbs = reinterpret_cast<iocb*>(aio_cbs_.data());
  std::vector<iocb*> ptrs;
  ptrs.reserve(kAioDepth);
  std::vector<int>& free_slots = aio_free_;
  free_slots.resize(kAioDepth);
  for (int i = 0; i < kAioDepth; i++) free_slots[size_t(i)] = kAioDepth - 1 - i;
  io_event ev[256];
  int next = 0, inflight = 0;
  while (next < nj || inflight > 0) {
    ptrs.clear();
    while (next < nj && !free_slots.empty()) {
      const int slot = free_slots.back();
      free_slots.pop_back();
      const Job& job = jobs_[size_t(next)];
      iocb& cb = cbs[slot];
      memset(&cb, 0, sizeof cb);
      cb.aio_fildes = uint32_t(fd_);
      cb.aio_lio_opcode = IOCB_CMD_PREAD;
      cb.aio_buf = uint64_t(reinterpret_cast<uintptr_t>(aio_buf_ + size_t(slot) * 2 * kPage));
      cb.aio_nbytes = uint64_t(job.pages) * kPage;
      cb.aio_offset = job.page * kPage;
      cb.aio_data = (uint64_t(next) << 16) | uint64_t(slot);
      ptrs.push_back(&cb);
      next++;
    }
    for (size_t at = 0; at < ptrs.size();) {
      const long r = syscall(SYS_io_submit, ctx, long(ptrs.size() - at), ptrs.data() + at);
      if (r <= 0) {
        err = std::string("n-gram table: io_submit failed: ") + strerror(errno);
        // (what was queued still completes into our buffers: wait for it before returning)
        while (inflight > 0) {
          const long g = syscall(SYS_io_getevents, ctx, 1L, 256L, ev, nullptr);
          if (g > 0) inflight -= int(g);
          else if (errno != EINTR) break;
        }
        return false;
      }
      at += size_t(r), inflight += int(r);
    }
    const long got = syscall(SYS_io_getevents, ctx, 1L, 256L, ev, nullptr);
    if (got < 0) {
      if (errno == EINTR) continue;
      err = std::string("n-gram table: io_getevents failed: ") + strerror(errno);
      return false;
    }
    for (long i = 0; i < got; i++) {
      const int j = int(ev[i].data >> 16), slot = int(ev[i].data & 0xffff);
      const Job& job = jobs_[size_t(j)];
      uint8_t* buf = aio_buf_ + size_t(slot) * 2 * kPage;
      const int64_t want = std::min<int64_t>(int64_t(job.pages) * kPage, file_size_ - job.page * kPage);
      if (ev[i].res < want && !read_span(fd_, job.page, job.pages, buf, err)) return false;
      copy_rows(job, buf);
      free_slots.push_back(slot);
      inflight--;
    }
  }
  return true;
}
#endif

#ifdef _WIN32
// The jobs (at most kAsyncMax) all queued at once from this thread, into spans of async_buf_; a short or failed read
// is done again synchronously.
bool RowReader::read_async(std::string& err) {
  const int nj = int(jobs_.size());
  if (nj == 0) return true;
  std::vector<int64_t> got(size_t(nj), -1);
#ifdef QJET_HAVE_IORING
  if (ring_) {
    const IoRingApi& api = ioring_api();
    const HIORING ring = HIORING(ring_);
    for (int j = 0; j < nj; j++) {
      const Job& job = jobs_[size_t(j)];
      const HRESULT hr = api.build_read(ring, IoRingHandleRefFromHandle(HANDLE(async_)),
                                        IoRingBufferRefFromPointer(async_buf_ + size_t(j) * 2 * kPage),
                                        UINT32(job.pages * kPage), UINT64(job.page * kPage), UINT_PTR(j),
                                        IOSQE_FLAGS_NONE);
      Q27_CHECK(SUCCEEDED(hr), "n-gram table: BuildIoRingReadFile failed");  // (the ring holds kAsyncMax)
    }
    UINT32 submitted = 0;
    const HRESULT hr = api.submit(ring, UINT32(nj), INFINITE, &submitted);
    Q27_CHECK(SUCCEEDED(hr) && int(submitted) == nj, "n-gram table: SubmitIoRing failed");
    IORING_CQE cqe;
    for (int done = 0; done < nj;) {
      if (api.pop(ring, &cqe) != S_OK) {
        YieldProcessor();
        continue;
      }
      got[size_t(cqe.UserData)] = SUCCEEDED(cqe.ResultCode) ? int64_t(cqe.Information) : -1;
      done++;
    }
  } else
#endif
  {
    async_ov_.resize(size_t(nj) * sizeof(OVERLAPPED));
    OVERLAPPED* ovs = reinterpret_cast<OVERLAPPED*>(async_ov_.data());
    int queued = 0;
    for (int j = 0; j < nj; j++) {
      const Job& job = jobs_[size_t(j)];
      OVERLAPPED& ov = ovs[j];
      ov = OVERLAPPED{};
      const uint64_t off = uint64_t(job.page * kPage);
      ov.Offset = DWORD(off), ov.OffsetHigh = DWORD(off >> 32);
      if (ReadFile(HANDLE(async_), async_buf_ + size_t(j) * 2 * kPage, DWORD(job.pages * kPage), nullptr, &ov) ||
          GetLastError() == ERROR_IO_PENDING)
        queued++;  // (a completion comes either way)
    }
    OVERLAPPED_ENTRY ent[256];
    for (int done = 0; done < queued;) {
      ULONG n = 0;
      if (!GetQueuedCompletionStatusEx(HANDLE(port_), ent, 256, &n, INFINITE, FALSE)) continue;
      for (ULONG i = 0; i < n; i++) {
        const int j = int(ent[i].lpOverlapped - ovs);
        const LONG st = LONG(ent[i].lpOverlapped->Internal);  // (an NTSTATUS)
        got[size_t(j)] = st >= 0 ? int64_t(ent[i].dwNumberOfBytesTransferred) : -1;
      }
      done += int(n);
    }
  }
  for (int j = 0; j < nj; j++) {
    const Job& job = jobs_[size_t(j)];
    uint8_t* buf = async_buf_ + size_t(j) * 2 * kPage;
    const int64_t want = std::min<int64_t>(int64_t(job.pages) * kPage, file_size_ - job.page * kPage);
    if (got[size_t(j)] < want && !read_span(fds_[0], job.page, job.pages, buf, err)) return false;
    copy_rows(job, buf);
  }
  return true;
}
#endif

RowReader::Stats RowReader::stats() const {
  std::lock_guard<std::mutex> g(stats_mu_);
  return stats_;
}

}  // namespace q27
