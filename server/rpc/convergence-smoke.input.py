# convergence-smoke.input.py - the convergence milestone: Carson's tree
# (vk-allreduce-fa + rpcauth, proto 7.0.0) driving BOTH B60s on his exchange
# AND the ROG's 3070 through the authed CUDA worker, in one engine.
# Worker: ROG :47000, built from the same tree (sibling's build), keyed.
# Protocol: llama-bench -p 512 -n 128 -r 3, configs interleaved per round
# (the A/B discipline), medians reported. Plus one keyless connect (must
# refuse) and a 3-way llama-completion sanity (tokens must be coherent).
#   run:  python convergence-smoke.input.py
import os, pathlib, re, statistics, subprocess

HERE  = pathlib.Path(__file__).parent
BIN   = pathlib.Path(r"C:\Users\claude\llama.cpp-b60\vk-allreduce-fa\llama.cpp\build-rpc\bin\Release")
MODEL = r"C:\Users\claude\models-b60\qwen2.5-coder-7b.gguf"
KEY   = os.path.expandvars(r"%USERPROFILE%\.rpc-gate\key")
RPC   = "192.168.0.12:47000"
OUT   = HERE / "convergence-smoke.output.txt"
ROUNDS = 3

env_key = dict(os.environ, GGML_RPC_KEY_FILE=KEY)

lines = []
def log(s):
    print(s, flush=True)
    lines.append(s)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

# 0. device census through his tree with the worker registered
r = subprocess.run([str(BIN / "llama-bench.exe"), "--rpc", RPC, "--list-devices"],
                   capture_output=True, text=True, timeout=120, env=env_key)
log("== devices (keyed, --rpc %s) ==" % RPC)
log(r.stdout.strip() or r.stderr.strip())
vk  = re.findall(r"^\s*(Vulkan\d+):.*B60", r.stdout, re.M)   # B60s only - Vulkan0 is the iGPU
rpc = re.findall(r"^\s*(RPC\d+):", r.stdout, re.M)
log("parsed: vk=%s rpc=%s" % (vk, rpc))
assert len(vk) >= 2 and len(rpc) >= 1, "need 2 Vulkan devices and the RPC worker"

# 1. keyless must refuse (auth is load-bearing end to end)
env_nokey = {k: v for k, v in os.environ.items() if k != "GGML_RPC_KEY_FILE"}
r = subprocess.run([str(BIN / "llama-bench.exe"), "--rpc", RPC, "--list-devices"],
                   capture_output=True, text=True, timeout=120, env=env_nokey)
refused = "RPC0" not in r.stdout
log("== keyless connect: %s ==" % ("REFUSED (good)" if refused else "ACCEPTED (BAD!)"))

# llama-bench: "/" joins devices WITHIN one config; "," would build a test
# matrix of single devices (run 2's trap: 74.2 "split" was one card, whole model)
CFG = {
    "two-b60-exchange": ["--device", "/".join(vk[:2]), "-ts", "1/1"],
    "three-way":        ["--device", "/".join(vk[:2] + rpc[:1]), "-ts", "1/1/1"],
}

def bench(tag):
    c = CFG[tag]
    cmd = [str(BIN / "llama-bench.exe"), "-m", MODEL, "-p", "512", "-n", "128",
           "-r", "1", "--rpc", RPC] + c
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env_key)
    pp = tg = None
    for ln in r.stdout.splitlines():
        m = re.search(r"\|\s*(pp512|tg128)\s*\|\s*([\d.]+)", ln)
        if m:
            if m.group(1) == "pp512": pp = float(m.group(2))
            else:                     tg = float(m.group(2))
    if tg is None:
        log("[%s] FAILED:\n%s" % (tag, (r.stdout + r.stderr)[-800:]))
    return pp, tg

res = {t: {"pp": [], "tg": []} for t in CFG}
log("== warm-up (discarded) ==")
for t in CFG: bench(t)
for rd in range(ROUNDS):
    for t in CFG:
        pp, tg = bench(t)
        res[t]["pp"].append(pp); res[t]["tg"].append(tg)
        log("round %d %-18s pp512 %-8s tg128 %s" % (rd, t, pp, tg))

log("== medians over %d interleaved rounds ==" % ROUNDS)
for t in CFG:
    pps = [x for x in res[t]["pp"] if x]; tgs = [x for x in res[t]["tg"] if x]
    log("%-18s pp512 %8.2f   tg128 %8.2f" % (t,
        statistics.median(pps) if pps else -1, statistics.median(tgs) if tgs else -1))

# 3. three-way completion sanity: real tokens through both B60s + the 3070
cmd = [str(BIN / "llama-completion.exe"), "-m", MODEL, "--rpc", RPC,
       "--device", ",".join(vk[:2] + rpc[:1]), "-ts", "1,1,1",  # completion uses commas
       "-n", "48", "--temp", "0", "-p", "The capital of France is", "-no-cnv"]
r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env_key)
log("== three-way completion (greedy, 48 tok) ==")
log(r.stdout.strip()[-400:] or r.stderr.strip()[-400:])
log("CONVERGENCE SMOKE DONE")
