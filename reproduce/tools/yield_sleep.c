// LD_PRELOAD shim for COORDFLOW_MEASURE runs: when the CUDA driver waits for room in a full launch
// queue it spins on sched_yield(), which time.thread_time() counts as host CPU of whatever call
// hit the full queue (a kernel launch, an event record) -- CU_CTX_SCHED_BLOCKING_SYNC covers only
// synchronizations. Here a sched_yield() called from libcuda sleeps COORDFLOW_YIELD_SLEEP_US (20) us
// instead, so the waiting thread sleeps and its CPU time is its work; calls from anywhere else
// (NCCL's proxy, Python, ...) still yield.
//   gcc -O2 -shared -fPIC -o libyield_sleep.so yield_sleep.c -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int (*real_yield)(void);
static long sleep_ns = 20000;
static void init(void) {
  real_yield = (int (*)(void))dlsym(RTLD_NEXT, "sched_yield");
  const char *s = getenv("COORDFLOW_YIELD_SLEEP_US");
  if (s) sleep_ns = atol(s) * 1000;
}

static int from_libcuda(const void *ret) {   // ~1 us per call, nothing next to a spin-wait
  Dl_info info;
  return dladdr(ret, &info) && info.dli_fname && strstr(info.dli_fname, "libcuda.so") != NULL;
}

int sched_yield(void) {
  if (!real_yield) init();
  if (from_libcuda(__builtin_return_address(0))) {
    static int said;                          // proof in the server log that the shim is active
    if (!said) {
      said = 1;
      fprintf(stderr, "[coordflow-measure] launch-queue waits sleep %ld us (pid %d)\n", sleep_ns / 1000, (int)getpid());
    }
    struct timespec ts = {0, sleep_ns};
    nanosleep(&ts, NULL);
    return 0;
  }
  return real_yield();
}
