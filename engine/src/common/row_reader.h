// Rows of a large table read from its file on demand instead of being held in memory (Qwen4's 11.5 GB n-gram
// embedding table with QWEN4_PLE_IO=ssd). A lookup reads a few scattered rows, so every read is a whole 4 KiB page
// (two when a row crosses a page boundary), around the OS's file cache (Linux O_DIRECT, Windows
// FILE_FLAG_NO_BUFFERING; buffered where the file system refuses it). Many reads are kept in flight, since an SSD
// answers one 4 KiB read in about 0.1 ms but serves hundreds at once: Linux queues them with kernel AIO; Windows
// queues small lookups with IoRing (overlapped reads on a completion port where IoRing is missing) and reads large
// ones from a pool of threads. Rows that share a page are read once.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace q27 {

class RowReader {
 public:
  static constexpr int64_t kPage = 4096;

  struct Stats {
    uint64_t calls = 0, rows = 0, reads = 0, bytes = 0;
    double us = 0;  // time inside read()
  };

  // Rows [0, n_rows) of row_bytes (at most a page) each, row 0 at byte `offset` of the file. threads: the reads in
  // flight (QJET_ROW_READ_THREADS overrides it).
  RowReader(const std::string& path, int64_t offset, int64_t n_rows, int row_bytes, int threads);
  ~RowReader();
  RowReader(const RowReader&) = delete;
  RowReader& operator=(const RowReader&) = delete;

  // Copies rows ids[0..n) to out (packed, row_bytes apart); ids outside the table give zero bytes. Blocks until
  // done; the calling thread reads too. Returns false with the error in err when a read fails. Not reentrant.
  bool read(const int32_t* ids, int n, uint8_t* out, std::string& err);

  bool direct() const { return direct_; }  // reads bypass the page cache
  bool aio() const { return aio_ctx_ != 0; }  // Linux kernel AIO (else a pool of threads)
  // Windows: how small lookups are queued: "IoRing", "IOCP" or "" (the threads)
  const char* async_api() const { return ring_ ? "IoRing" : port_ ? "IOCP" : ""; }
  int threads() const { return int(pool_.size()) + 1; }
  Stats stats() const;

 private:
  struct Job {
    int64_t page;   // first page of the span
    int pages;      // 1 or 2
    int first, n;   // order_[first .. first + n): the rows (indices into the call's ids) in this span
  };
  static constexpr int kAioDepth = 4096;  // reads queued at once (WSL2: 256 deep 180K reads / s, 4096 deep 340K)
  void worker(int t);
  void copy_rows(const Job& job, const uint8_t* buf);
  void account(int n, std::chrono::steady_clock::time_point t0);
  bool read_aio(std::string& err);
  static constexpr int kAsyncMax = 512;  // Windows: lookups of up to this many reads go out at once
  bool read_async(std::string& err);
  bool run_jobs(int t, std::string& err);  // thread t (the caller: the last) takes jobs until none is left
  bool read_span(intptr_t fd, int64_t page, int pages, uint8_t* buf, std::string& err);

  intptr_t fd_ = -1;
  std::vector<intptr_t> fds_;  // a descriptor a thread (Windows: its own handle; Linux: fd_)
  // Windows: an overlapped unbuffered handle, its IoRing or completion port, kAsyncMax spans of two pages
  intptr_t async_ = -1;
  void* ring_ = nullptr;
  void* port_ = nullptr;
  uint8_t* async_buf_ = nullptr;
  std::vector<uint8_t> async_ov_;  // (OVERLAPPED a job)
  bool direct_ = false;
  int64_t offset_ = 0, n_rows_ = 0, file_size_ = 0;
  int row_bytes_ = 0;
  uint64_t aio_ctx_ = 0;
  uint8_t* aio_buf_ = nullptr;  // kAioDepth spans of two pages
  std::vector<uint8_t> aio_cbs_;  // kAioDepth control blocks (struct iocb)
  std::vector<int> aio_free_;     // free spans

  // the current call
  const int32_t* ids_ = nullptr;
  uint8_t* out_ = nullptr;
  std::vector<int> order_;
  std::vector<Job> jobs_;
  std::atomic<int> next_{0}, left_{0};
  std::atomic<bool> failed_{false};
  std::string fail_msg_;
  std::mutex fail_mu_;

  std::vector<std::thread> pool_;
  std::vector<uint8_t*> bufs_;  // one 2-page aligned buffer a thread (the caller's last)
  std::mutex mu_;
  std::condition_variable cv_;
  uint64_t gen_ = 0;    // bumped per call (under mu_)
  bool open_ = false;   // the call's jobs may be taken (under mu_); jobs_ changes only while false
  bool quit_ = false;
  std::atomic<int> active_{0};  // workers inside run_jobs

  mutable std::mutex stats_mu_;
  Stats stats_;
  std::map<int, std::pair<uint64_t, double>> hist_;  // rows a call -> calls, us (QJET_ROW_READ_STATS)
};

}  // namespace q27
