# board-up.input.py - stand up the board executor's lanes: one llama-server
# per B60, full model copy each (store-twice; the q12 lesson is storage is
# cheap, 4.4 GB on a 24 GB card). Lane 1 :8191 Vulkan1, lane 2 :8192 Vulkan2.
# -np 1 = one slot per lane; the BOARD (board-race.input.py) does the dealing,
# the lanes just pick. Loopback only. Ctrl-C or kill to stop both.
#   run:  python board-up.input.py          (NP=4 env: slots per lane)
import os, pathlib, subprocess, sys, time, urllib.request

BIN   = pathlib.Path(r"C:\Users\claude\llama.cpp-b60\vk-allreduce-fa\llama.cpp\build-rpc\bin\Release\llama-server.exe")
MODEL = r"C:\Users\claude\models-b60\qwen2.5-coder-7b.gguf"
BASE  = int(os.environ.get("BASEPORT", "8191"))
LANES = [("Vulkan1", BASE), ("Vulkan2", BASE + 1)]

procs = []
for dev, port in LANES:
    cmd = [str(BIN), "-m", MODEL, "--device", dev, "-ts", "1", "--host", "127.0.0.1",
           "--port", str(port), "-np", os.environ.get("NP", "1"), "-c", "16384", "--log-file",
           str(pathlib.Path(__file__).parent / f"board-lane-{port}.log")]
    procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    print(f"lane {dev} -> :{port} (pid {procs[-1].pid})")

deadline = time.time() + 120
up = set()
while time.time() < deadline and len(up) < len(LANES):
    for _, port in LANES:
        if port in up: continue
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200: up.add(port); print(f":{port} UP")
        except Exception:
            pass
    time.sleep(2)
print("BOARD LANES READY" if len(up) == len(LANES) else f"ONLY {sorted(up)} CAME UP")
# stay attached so killing this process kills the lanes with it
try:
    for p in procs: p.wait()
except KeyboardInterrupt:
    for p in procs: p.terminate()
