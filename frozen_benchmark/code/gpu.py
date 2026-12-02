"""Measure only this benchmark's GPU process and confine torch to its allocation."""
import contextlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import torch

@contextlib.contextmanager
def measured_gpu(part):
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    if not device.isdecimal():
        raise ValueError("Select one physical GPU by numeric index in CUDA_VISIBLE_DEVICES")
    snap = subprocess.check_output(["nvidia-smi","-i",device,"--query-gpu=name,memory.used,memory.free",
                                    "--format=csv,noheader"], text=True).strip()
    free_mib = int(snap.split(",")[-1].split()[0])
    started = datetime.now(timezone.utc).isoformat()
    t = time.monotonic()
    total = torch.cuda.get_device_properties(0).total_memory
    budget=min(12*2**30,max(1,free_mib-1024)*2**20)
    torch.cuda.set_per_process_memory_fraction(budget/total,0)
    record = dict(part=part,started_utc=started,pid=os.getpid(),physical_device=device, gpu_before=snap)
    finished=threading.Event()
    def sample():
        high=0
        while not finished.is_set():
            proc=subprocess.run(["nvidia-smi","-i",device,"--query-compute-apps=pid,used_memory",
                                 "--format=csv,noheader,nounits"],text=True,capture_output=True)
            for line in proc.stdout.splitlines():
                fields=[f.strip() for f in line.split(",")]
                if len(fields)==2 and fields[0]==str(os.getpid()) and fields[1].isdigit():
                    high=max(high,int(fields[1]))
            record["nvml_sampled_peak_MiB"]=high
            if high>14000:
                record["memory_guard"]=True
                record["seconds"]=time.monotonic()-t
                with Path("results/gpu_usage.jsonl").open("a") as f:
                    f.write(json.dumps(record)+"\n")
                os._exit(75)
            finished.wait(2)
    watcher=threading.Thread(target=sample,daemon=True)
    watcher.start()
    try:
        yield
        record["success"] = True
    finally:
        torch.cuda.synchronize()
        finished.set()
        watcher.join()
        record.update(seconds=time.monotonic()-t,reserved_bytes=torch.cuda.max_memory_reserved(),
                      allocated_bytes=torch.cuda.max_memory_allocated())
        with Path("results/gpu_usage.jsonl").open("a") as f:
            f.write(json.dumps(record)+"\n")

