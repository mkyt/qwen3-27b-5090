// QWEN4_PLE_IO=ssd: the n-gram table (11.5 GB) stays in its file and the rows a forward needs are read on demand.
//
// A kernel (qw4::ple_exchange, on the PLE stream of the forward) writes the forward's row ids to mapped pinned memory,
// raises a sequence number and waits; this class's thread sees it, puts the rows into the staging rows (mapped
// pinned, read by the rows' decode kernel in order) and answers with the same number. No host node: on WSL2 one
// costs about 0.9 ms a step. The rows come from a row cache when it has them, else from the file (RowReader).
//
// The cache is direct-mapped (a row's slot from its id; a new row replaces the slot's old one): it keeps rows that
// recur in a conversation (a repeated bigram or trigram needs its rows again) and the rows of a prompt's next
// chunks, which the thread reads ahead while the GPU runs the current one (hint: the rows the host computes from
// the prompt's ids; a wrong guess only costs a read, since requests always look up the rows the GPU asks for).
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ops.h"
#include "row_reader.h"

namespace q27 {

class PleIo {
 public:
  // The table: rows of row_bytes from byte `offset` of `path`. max_rows: the most rows one forward asks for.
  PleIo(const std::string& path, int64_t offset, int64_t n_rows, int row_bytes, int max_rows, const qw4::PleIds& ids);
  ~PleIo();  // (no kernel may be waiting for an answer: synchronize the streams first)

  // Device pointers for ple_exchange and the rows' decode.
  int32_t* rows_dev() const { return rows_d_; }
  unsigned* ctl_dev() const { return ctl_d_; }
  const uint8_t* stage_dev() const { return stage_d_; }
  size_t host_bytes() const { return host_bytes_; }
  std::string describe() const;

  // The prompt ids[0..n) that the next forwards will run (prev: the two tokens before it, oldest first; -1: none):
  // their rows are read ahead into the cache, at most a few chunks ahead of the requests.
  void hint(const int32_t* ids, int n, const int32_t prev[2]);

 private:
  void serve();
  void answer(int n);
  void prefetch();
  bool lookup(int32_t id, uint8_t* dst) const;
  void insert(int32_t id, const uint8_t* row);
  void read_or_die(const int32_t* ids, int n, uint8_t* out);

  qw4::PleIds pid_;
  int row_bytes_;
  std::unique_ptr<RowReader> reader_;
  uint8_t* stage_ = nullptr;   // pinned mapped: [max_rows][row_bytes]
  int32_t* rows_ = nullptr;    // pinned mapped: [max_rows]
  unsigned* ctl_ = nullptr;    // pinned mapped: [0] request sequence, [1] its rows; [32] the answered sequence
  uint8_t* stage_d_ = nullptr;
  int32_t* rows_d_ = nullptr;
  unsigned* ctl_d_ = nullptr;
  size_t host_bytes_ = 0;

  // the row cache (the serving thread's alone)
  int cache_bits_ = 0;
  std::vector<int32_t> tags_;  // -1: empty
  std::vector<uint8_t> cache_;
  uint64_t hits_ = 0, misses_ = 0, prefetched_ = 0;

  // read-ahead: the hinted rows; pf_at_ the next to read, consumed_ the rows requested since the hint
  std::mutex hint_mu_;
  std::vector<int32_t> hint_rows_;
  size_t pf_at_ = 0;
  uint64_t consumed_ = 0;
  int64_t lookahead_ = 0;

  std::vector<int32_t> miss_ids_;
  std::vector<int> miss_at_;
  std::vector<uint8_t> miss_rows_;
  std::thread thread_;
  std::atomic<bool> quit_{false};
};

}  // namespace q27
