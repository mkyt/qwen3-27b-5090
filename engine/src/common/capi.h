// Helpers of the C ABI (common/capi.cc and each model's models/<model>/capi.cc): the error of the last failed call,
// exception -> return code, and the stream and timing of the kernel wrappers for the tests (q27t_*).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

#include "common.h"
#include "video.h"

namespace q27::capi {

extern thread_local std::string g_error;  // q27_last_error
extern float g_last_us;                   // q27t_last_us

// Runs f; the return code of the C ABI: 0, -2 the KV pool is full (KvFull), -3 the video cannot be used
// (VideoError), -1 any other error (g_error has the message).
template <class F>
inline int guard(F&& f) {
  try {
    f();
    return 0;
  } catch (const KvFull& e) {  // (recoverable: the caller frees pages and retries)
    g_error = e.what();
    return -2;
  } catch (const VideoError& e) {  // (the client's video cannot be used: HTTP 400)
    g_error = e.what();
    return -3;
  } catch (const std::exception& e) {
    g_error = e.what();
    return -1;
  }
}

// Whether the process's CUDA context is lost: after a fault, or a reset of a GPU engine by the driver (a job that
// hung), every call returns the sticky error, the creation of a stream too. (No device or driver: nothing to lose.)
bool cuda_lost();

// The kernel wrappers launch on this stream (a real stream: PDL applies and launches can be captured).
inline cudaStream_t ts() {
  static cudaStream_t s = [] {
    cudaStream_t x;
    Q27_CUDA(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
    return x;
  }();
  return s;
}

// QJET_TEST_REPEAT=n (read per call): after the normal launch, also capture n launches into a CUDA graph
// and time its replay (no host launch overhead; consecutive launches overlap through PDL as in the
// engine); the average per launch is kept for q27t_last_us.
template <class F>
inline int kernel(F&& f) {
  return guard([&] {
    // ts() is a non-blocking stream: without this, the kernel may run while the caller's torch
    // kernels (on the legacy default stream) are still writing its inputs.
    Q27_CUDA(cudaDeviceSynchronize());
    f();
    Q27_CUDA(cudaStreamSynchronize(ts()));
    const char* e = qjet_env("QJET_TEST_REPEAT", "Q27T_REPEAT");
    const int rep = e ? atoi(e) : 0;
    if (rep > 0) {
      cudaGraph_t g;
      cudaGraphExec_t ge;
      Q27_CUDA(cudaStreamBeginCapture(ts(), cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < rep; i++) f();
      Q27_CUDA(cudaStreamEndCapture(ts(), &g));
      Q27_CUDA(cudaGraphInstantiate(&ge, g, 0));
      cudaEvent_t e0, e1;
      Q27_CUDA(cudaEventCreate(&e0));
      Q27_CUDA(cudaEventCreate(&e1));
      Q27_CUDA(cudaGraphLaunch(ge, ts()));  // warm-up (clocks)
      Q27_CUDA(cudaEventRecord(e0, ts()));
      Q27_CUDA(cudaGraphLaunch(ge, ts()));
      Q27_CUDA(cudaEventRecord(e1, ts()));
      Q27_CUDA(cudaEventSynchronize(e1));
      float ms = 0.f;
      Q27_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      g_last_us = 1000.f * ms / rep;
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      cudaGraphExecDestroy(ge);
      cudaGraphDestroy(g);
    }
    Q27_CUDA(cudaDeviceSynchronize());
  });
}

// A device copy of a position for the kernels that read it from device memory (one persistent slot,
// so that repeated launches can be captured).
struct DevInt {
  int32_t* p = nullptr;
  explicit DevInt(int v) {
    static int32_t* slot = [] {
      int32_t* x;
      Q27_CUDA(cudaMalloc(&x, 4));
      return x;
    }();
    p = slot;
    // On ts(): a cudaMemcpy from pageable memory may return before its DMA lands and is not ordered
    // with the non-blocking ts(), so the kernel could read the previous call's value. While capturing,
    // the slot already holds v (kernel() runs the same call uncaptured first).
    cudaStreamCaptureStatus cs;
    Q27_CUDA(cudaStreamIsCapturing(ts(), &cs));
    if (cs == cudaStreamCaptureStatusNone) Q27_CUDA(cudaMemcpyAsync(p, &v, 4, cudaMemcpyHostToDevice, ts()));
  }
};

}  // namespace q27::capi
