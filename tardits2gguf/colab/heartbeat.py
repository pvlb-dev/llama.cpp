"""Keep the Colab VM alive while training runs detached, and print progress.

Usage (raw CLI, attached, long):
    colab exec -s <session> -f tardits2gguf/colab/heartbeat.py --timeout 600
The kernel cell stays attached; the trainer itself runs setsid-detached and writes checkpoints
to Drive. Prints every 120 s so the CLI idle timeout never fires.
"""
import json
import os
import time

RUN = os.environ.get("RUN_DIR", "/content/drive/MyDrive/tardits/runs/hyper-l2-smollm2-e1")
LOG = os.path.join(RUN, "train.jsonl")
DURATION = int(os.environ.get("HEARTBEAT_S", str(8 * 3600)))
EVERY = int(os.environ.get("HEARTBEAT_EVERY_S", "120"))

t0 = time.time()
while time.time() - t0 < DURATION:
    last = ""
    try:
        with open(LOG, "rb") as f:
            f.seek(max(0, os.path.getsize(LOG) - 400))
            last = f.read().decode("utf-8", "replace").strip().splitlines()[-1][:240]
    except Exception as exc:
        last = f"(log unavailable: {exc})"
    print(f"{time.strftime('%H:%M:%S')} heartbeat {int(time.time()-t0)}s | {last}", flush=True)
    time.sleep(EVERY)
