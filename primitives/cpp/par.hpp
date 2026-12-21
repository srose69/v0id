// SPMD thread pool: every thread runs the same function; big stages are split with pfor() and
// ended by a spin barrier. Small computations are repeated by each thread on private data,
// which costs less than a barrier.
#pragma once
#include "base.hpp"

namespace v0 {

class Pool {
 public:
  explicit Pool(int n) : n_(n < 1 ? 1 : n) {
    for (int t = 1; t < n_; ++t) threads_.emplace_back([this, t] { worker(t); });
  }
  ~Pool() {
    quit_.store(true);
    gen_.fetch_add(1);
    gen_.notify_all();
    for (auto& t : threads_) t.join();
  }
  int size() const { return n_; }

  // Runs fn(arg, tid) on all threads (the caller is thread 0) and returns when all are done.
  void run(void (*fn)(void*, int), void* arg) {
    fn_ = fn;
    arg_ = arg;
    done_.store(0, std::memory_order_relaxed);
    for (auto& c : counters_) c.v.store(0, std::memory_order_relaxed);   // fresh pfor slots per job
    gen_.fetch_add(1, std::memory_order_release);
    if (sleepers_.load(std::memory_order_relaxed) > 0) gen_.notify_all();
    fn(arg, 0);
    while (done_.load(std::memory_order_acquire) != n_ - 1) relax();
  }

  void barrier() {
    if (n_ == 1) return;
    uint32_t g = bgen_.load(std::memory_order_acquire);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
      arrived_.store(0, std::memory_order_relaxed);
      bgen_.fetch_add(1, std::memory_order_release);
    } else {
      while (bgen_.load(std::memory_order_acquire) == g) relax();
    }
  }
  std::atomic<int>& counter(unsigned call) { return counters_[call & 3].v; }

 private:
  struct alignas(64) Padded { std::atomic<int> v{0}; };

  void worker(int tid) {
    uint32_t seen = 0;
    for (;;) {
      int spins = 0;
      while (gen_.load(std::memory_order_acquire) == seen) {
        if (++spins < kSpin) { relax(); continue; }
        sleepers_.fetch_add(1);
        gen_.wait(seen);
        sleepers_.fetch_sub(1);
      }
      seen = gen_.load(std::memory_order_acquire);
      if (quit_.load()) return;
      fn_(arg_, tid);
      done_.fetch_add(1, std::memory_order_release);
    }
  }

  static constexpr int kSpin = 400000;   // ~10 ms of pause-spinning before a worker sleeps
  int n_;
  void (*fn_)(void*, int) = nullptr;
  void* arg_ = nullptr;
  alignas(64) std::atomic<uint32_t> gen_{0};
  alignas(64) std::atomic<int> done_{0};
  alignas(64) std::atomic<int> arrived_{0};
  alignas(64) std::atomic<uint32_t> bgen_{0};
  alignas(64) std::atomic<int> sleepers_{0};
  alignas(64) std::atomic<bool> quit_{false};
  Padded counters_[4];
  std::vector<std::thread> threads_;
};

// Per-thread handle. Every thread must make the same sequence of pfor() calls.
struct Par {
  Pool* pool;
  int tid;
  unsigned call = 0;

  void barrier() { pool->barrier(); }

  template <class F>
  void pfor(int n, int grain, F&& f) {
    if (n <= 0) return;
    if (pool->size() == 1) {
      for (int i = 0; i < n; ++i) f(i);
      return;
    }
    std::atomic<int>& ctr = pool->counter(call);
    if (tid == 0) pool->counter(call + 2).store(0, std::memory_order_relaxed);  // slot of call-2, idle now
    ++call;
    for (;;) {
      int i = ctr.fetch_add(grain, std::memory_order_relaxed);
      if (i >= n) break;
      int e = i + grain < n ? i + grain : n;
      for (; i < e; ++i) f(i);
    }
    pool->barrier();
  }
};

}  // namespace v0
