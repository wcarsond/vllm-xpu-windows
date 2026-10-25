# v8-gates.input.py - gates 2+3 for the v8-port branch (upstream master
# 6050b467c + Carson's 5 commits + house auth): the evidence table for the
# upstream PR "vulkan: implement ggml_backend_comm_*".
# Gate 2: greedy tokens from a two-B60 -sm tensor split must equal a single
#         B60's (temp 0, 64 tok) - correctness of the comm path on master.
# Gate 3: llama-bench interleaved, 3 rounds, medians:
#         single B60 / two-B60 comm (default) / two-B60 GGML_VK_DISABLE_COMM=1
#         (generic fallback) - the PR's before/after on the same build.
# llama-bench joins devices within one config with "/" ("," = test matrix!);
# llama-cli uses ",".
#   run:  python v8-gates.input.py
import os, pathlib, re, statistics, subprocess

BIN   = pathlib.Path(r"C:\Users\claude\scripts\llama-rpc\upstream-llama.cpp\build-v8\bin\Release")
MODEL = r"C:\Users\claude\models-b60\qwen2.5-coder-7b.gguf"
OUT   = pathlib.Path(__file__).parent / "v8-gates.output.txt"
ROUNDS = 3

lines = []
def log(s):
    print(s, flush=True)
    lines.append(s)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

def greedy(devices, ts, sm):
    # master renamed -no-cnv; -st = single turn. Same mode both sides, so the
    # chat template cancels out of the A/B.
    cmd = [str(BIN / "llama-cli.exe"), "-m", MODEL, "-p", "Write a function that reverses a linked list in C.",
           "-n", "64", "--temp", "0", "-st", "--device", devices, "-ts", ts, "-sm", sm, "--seed", "1"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=os.environ)
    out = r.stdout.strip()
    assert out, "EMPTY llama-cli output (rc=%d): %s" % (r.returncode, r.stderr.strip()[-300:])
    return out

log("== gate 2: greedy-identical, single vs two-B60 -sm tensor split ==")
a = greedy("Vulkan1", "1", "none")
b = greedy("Vulkan1,Vulkan2", "1,1", "tensor")
log("single len %d / split len %d / IDENTICAL: %s" % (len(a), len(b), a == b))
if a != b:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            log("first divergence at char %d: %r vs %r" % (i, a[i:i+60], b[i:i+60]))
            break

# -sm default is LAYER (no all-reduce at all); Carson's exchange engages on
# -sm tensor. The first gate-3 run measured layer splits by accident - kept
# as v8-gates.output.run1-layer.txt.
CFG = {
    "single-b60":        (["--device", "Vulkan1", "-ts", "1"], {}),
    "two-tensor-comm":   (["--device", "Vulkan1/Vulkan2", "-ts", "1/1", "-sm", "tensor"], {}),
    "two-tensor-nocomm": (["--device", "Vulkan1/Vulkan2", "-ts", "1/1", "-sm", "tensor"], {"GGML_VK_DISABLE_COMM": "1"}),
    "two-layer-ref":     (["--device", "Vulkan1/Vulkan2", "-ts", "1/1"], {}),
}

def bench(tag):
    args, extra = CFG[tag]
    env = dict(os.environ, **extra)
    cmd = [str(BIN / "llama-bench.exe"), "-m", MODEL, "-p", "512", "-n", "128", "-r", "1"] + args
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
    pp = tg = None
    for ln in r.stdout.splitlines():
        m = re.search(r"\|\s*(pp512|tg128)\s*\|\s*([\d.]+)", ln)
        if m:
            if m.group(1) == "pp512": pp = float(m.group(2))
            else:                     tg = float(m.group(2))
    if tg is None:
        log("[%s] FAILED:\n%s" % (tag, (r.stdout + r.stderr)[-600:]))
    return pp, tg

res = {t: {"pp": [], "tg": []} for t in CFG}
log("== gate 3: warm-up (discarded) ==")
for t in CFG: bench(t)
for rd in range(ROUNDS):
    for t in CFG:
        pp, tg = bench(t)
        res[t]["pp"].append(pp); res[t]["tg"].append(tg)
        log("round %d %-16s pp512 %-8s tg128 %s" % (rd, t, pp, tg))
log("== medians over %d interleaved rounds ==" % ROUNDS)
for t in CFG:
    pps = [x for x in res[t]["pp"] if x]; tgs = [x for x in res[t]["tg"] if x]
    log("%-16s pp512 %8.2f   tg128 %8.2f" % (t,
        statistics.median(pps) if pps else -1, statistics.median(tgs) if tgs else -1))
log("V8 GATES DONE")
