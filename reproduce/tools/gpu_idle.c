// COORDFLOW_MEASURE runs: how much of the host's time is on the critical path. A sampler thread polls
// the compute stream every COORDFLOW_IDLE_POLL_US (200) us; when the stream has run dry (cuStreamQuery
// returns CUDA_SUCCESS: nothing queued, running or waited on), the interval since the previous poll is
// GPU idle time, charged to the host category the forward thread is in at that moment (`cur`, written
// by coordflow/measure.py's cpu blocks; 0 = none of them, the framework's own host code). A stream that
// waits for a transfer is not idle (that is measure.wait's), so this is the GPU waiting for the host.
// Paused while a CUDA graph is captured (a query from another thread would invalidate the capture).
//   gcc -O2 -shared -fPIC -o libgpu_idle.so gpu_idle.c -ldl -lpthread
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

#define NCAT 64
volatile int cur;                                  // category of the forward thread (0: framework)
volatile uintptr_t stream_h;                       // the compute stream (CUstream; 0 = legacy default)
static volatile uint64_t idle_ns[NCAT];
static volatile int capturing, running;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int (*query)(uintptr_t);
static int (*set_ctx)(void *);
static void *ctx;
static long poll_ns = 200000;

static uint64_t now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec;
}

static void *loop(void *arg) {
  (void)arg;
  set_ctx(ctx);
  uint64_t last = now();
  while (running) {
    struct timespec ts = {0, poll_ns};
    nanosleep(&ts, NULL);
    uint64_t t = now();
    int idle = 0, c = cur;
    pthread_mutex_lock(&mu);
    if (!capturing)
      idle = query(stream_h) == 0;                 // CUDA_SUCCESS: all work on the stream is done
    pthread_mutex_unlock(&mu);
    if (idle && c >= 0 && c < NCAT)
      idle_ns[c] += t - last;
    last = t;
  }
  return NULL;
}

// ctx: the caller's current CUcontext (the sampler makes it current in its own thread)
int gi_start(void *context, uintptr_t stream) {
  if (running) return 0;
  void *cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!cu) return -1;
  query = (int (*)(uintptr_t))dlsym(cu, "cuStreamQuery");
  set_ctx = (int (*)(void *))dlsym(cu, "cuCtxSetCurrent");
  if (!query || !set_ctx) return -2;
  const char *s = getenv("COORDFLOW_IDLE_POLL_US");
  if (s) poll_ns = atol(s) * 1000;
  ctx = context;
  stream_h = stream;
  running = 1;
  pthread_t th;
  if (pthread_create(&th, NULL, loop, NULL)) { running = 0; return -3; }
  pthread_detach(th);
  return 0;
}

void gi_capture(int on) {                          // around CUDA graph captures: no query meanwhile
  pthread_mutex_lock(&mu);
  capturing += on ? 1 : -1;
  pthread_mutex_unlock(&mu);
}

void gi_read(double *out_ms, int n) {
  for (int i = 0; i < n && i < NCAT; i++) out_ms[i] = idle_ns[i] / 1e6;
}
