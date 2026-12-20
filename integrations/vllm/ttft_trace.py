"""COORDFLOW_TTFT_TRACE=dir: where each request's time to first token goes.

Wall-clock timestamps (time.time(), comparable with the API server's
request.arrival_time) recorded in the engine's scheduler:

  arrive     the API server received the request (request.arrival_time)
  add        it reached the scheduler
  load0      the scheduler started an async KV load for it (WAITING_FOR_REMOTE_KVS)
  load1      the connector reported that load finished
  sched      first scheduled for compute
  first      its first output token was produced

One JSON row per request, written once the first token exists, to
dir/ttft_<pid>.jsonl. Nothing here touches the GPU.
"""
import json
import os
import time

DIR = os.environ.get("COORDFLOW_TTFT_TRACE")


def install(module):
    if not DIR:
        return
    from vllm.v1.request import RequestStatus
    os.makedirs(DIR, exist_ok=True)
    out = open(os.path.join(DIR, f"ttft_{os.getpid()}.jsonl"), "a")
    rec = {}                                  # req_id -> row
    cls = module.Scheduler

    add = cls.add_request

    def add_request(self, request):
        rec[request.request_id] = dict(arrive=request.arrival_time, add=time.time(),
                                       prompt=request.num_prompt_tokens)
        return add(self, request)
    cls.add_request = add_request

    sched = cls.schedule

    def schedule(self):
        so = sched(self)
        now = time.time()
        for r in self.requests.values():
            row = rec.get(r.request_id)
            if row is not None and "load0" not in row and r.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                row["load0"] = now
                row["loaded_from"] = int(r.num_computed_tokens)    # tokens it will hold after the load
        for nr in so.scheduled_new_reqs:
            row = rec.get(nr.req_id)
            if row is not None and "sched" not in row:
                row["sched"] = now
                row["cached"] = int(nr.num_computed_tokens)          # tokens it did not have to compute
                import sys
                sl = sys.modules.get("coordflow_syncload")
                if sl is not None and nr.req_id in sl.ext:
                    row["ext"] = sl.ext.pop(nr.req_id)               # loaded synchronously this step
        return so
    cls.schedule = schedule

    upd = cls.update_from_output

    def update_from_output(self, scheduler_output, model_runner_output):
        res = upd(self, scheduler_output, model_runner_output)
        now = time.time()
        kco = getattr(model_runner_output, "kv_connector_output", None)
        for rid in (getattr(kco, "finished_recving", None) or ()):
            row = rec.get(rid)
            if row is not None and "load1" not in row:
                row["load1"] = now
        for rid in list(rec):
            row = rec[rid]
            if "sched" not in row:
                continue
            r = self.requests.get(rid)
            if r is None or r.num_output_tokens >= 1:
                row["first"] = now
                row["id"] = rid
                out.write(json.dumps(row) + "\n")
                del rec[rid]
        out.flush()
        return res
    cls.update_from_output = update_from_output
    print(f"[coordflow-ttft] tracing time to first token into {DIR}", flush=True)
