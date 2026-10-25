# rpc-ab.input.py - stock-vs-patched ggml-rpc A/B, the ROG sibling's
# protocol verbatim: two bin folders (one process can't load two rpc DLLs),
# llama-bench -p 512 -n 128 -r 3, devices Vulkan2+RPC0 -ts 2,1, one
# discarded warm-up per side, then A,B alternated 5 rounds each.
# A = stock DLL, no key, ROG :9876. B = patched DLL, keyed, ROG :47000.
# Settles whether the 40.9->56.2 jump was the patch path or timing noise /
# cable ghosts. Writes rpc-ab.output.txt with per-round tg128/pp512 + medians.
#   run:  python rpc-ab.input.py
import os, pathlib, re, shutil, statistics, subprocess

HERE = pathlib.Path(__file__).parent
VULKAN = HERE / "b11886-vulkan"            # currently holds PATCHED dll (+ .stock)
STOCK = HERE / "b11886-vulkan-stock"
MODEL = r"C:\Users\claude\models-b60\qwen2.5-coder-7b.gguf"
KEY = os.path.expandvars(r"%USERPROFILE%\.rpc-gate\key")
OUT = HERE / "rpc-ab.output.txt"

if not STOCK.exists():
    shutil.copytree(VULKAN, STOCK)
    shutil.copy2(STOCK / "ggml-rpc.dll.stock", STOCK / "ggml-rpc.dll")

CFG = {
    "A-stock": dict(bin=STOCK, rpc="192.168.0.12:9876", key=False),
    "B-auth": dict(bin=VULKAN, rpc="192.168.0.12:47000", key=True),
}


def run(tag, discard=False):
    c = CFG[tag]
    env = dict(os.environ)
    env.pop("GGML_RPC_KEY_FILE", None)
    if c["key"]:
        env["GGML_RPC_KEY_FILE"] = KEY
    exe = str(c["bin"] / "llama-bench.exe")
    cmd = [exe, "-m", MODEL, "--rpc", c["rpc"], "-ngl", "99",
           "-ts", "2,1", "-p", "512", "-n", "128", "-r", "3"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                       env=env, cwd=str(c["bin"]))
    txt = r.stdout + r.stderr
    pp = tg = None
    for line in txt.splitlines():
        m = re.search(r"pp512\s*\|\s*([\d.]+)\s*.\s*[\d.]+", line)
        if m:
            pp = float(m.group(1))
        m = re.search(r"tg128\s*\|\s*([\d.]+)\s*.\s*[\d.]+", line)
        if m:
            tg = float(m.group(1))
    if pp is None or tg is None:
        return None, None, txt[-600:]
    return pp, tg, None


with open(OUT, "w") as f:
    def log(s):
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()

    for tag in CFG:
        pp, tg, err = run(tag, discard=True)
        log(f"warmup {tag}: {'pp %.1f tg %.1f' % (pp, tg) if err is None else 'FAIL: ' + err}")
        if err:
            raise SystemExit(1)
    res = {t: {"pp": [], "tg": []} for t in CFG}
    for rnd in range(5):
        for tag in CFG:
            pp, tg, err = run(tag)
            if err:
                log(f"round {rnd} {tag}: FAIL {err}")
                continue
            res[tag]["pp"].append(pp)
            res[tag]["tg"].append(tg)
            log(f"round {rnd} {tag}: pp512 {pp:7.1f}  tg128 {tg:6.2f}")
    log("")
    for tag in CFG:
        pp, tg = res[tag]["pp"], res[tag]["tg"]
        log(f"{tag}: tg128 median {statistics.median(tg):.2f} "
            f"(range {min(tg):.2f}-{max(tg):.2f})  pp512 median "
            f"{statistics.median(pp):.1f} (range {min(pp):.1f}-{max(pp):.1f})")
    log("AB DONE")
