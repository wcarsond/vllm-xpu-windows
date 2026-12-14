# vllm-router.input.py - the front door on port 11434: offers every model id in models.input.ini, runs the models behind it,
# loads the model a request names and (2026-12-07) keeps every loaded model whose cards the new one does not need. OpenAI-compatible, streaming passed through.
# Usage:  started by run-router.input.cmd (which sets the MSVC environment vLLM's Triton needs); that is what the
#         vllm-b60 service runs. Direct:  .venv312\Scripts\python.exe server\vllm-router.input.py [port]
# Behaviour:
#   GET  /v1/models            every id from the ini (re-read each time), "loaded": true on the one on the cards
#   POST /v1/*                 body's "model" picks the model; if it is not the loaded one, the loaded one is stopped and the
#                              named one started (2.5 min for a 27B). A streaming request gets the SSE headers at once and a
#                              ": loading <id>" comment every 5 s until the model answers, so editors keep the connection.
#   GET  /router/status        what is loaded, since when, and the last switch time
# Logs: router.console.log (this program) and vllm-<id>.console.log (each model's vLLM output), beside this file.
# Why (2026-10-12, Carson: "make it so I can switch models just like we currently do ... switch models via VS Code"): the
# llama.cpp router it replaces offered several ids and loaded on demand; vLLM is one process per model, so the swap has to
# live in front of it. VS Code's languageModels.json lists the ids below under http://192.168.0.21:11434/v1.
import configparser, datetime, http.client, http.server, json, os, pathlib, re, subprocess, sys, threading, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
INI = HERE / "models.input.ini"
LOG = HERE / "router.console.log"
VLLM = HERE.parent / ".venv312" / "Scripts" / "vllm.exe"
MODELS_DIR = pathlib.Path(r"C:\Users\claude\models-hf")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 11434   # importable (service-bench)
DEFAULTS = {"tp": "2", "max_len": "32768", "util": "0.90", "tool_parser": "hermes", "reasoning_parser": "-",
            "think": "0", "dtype": "bfloat16", "executor": "oneproc", "graphs": "full", "max_seqs": "16"}
# executor oneproc (2026-10-13): both cards in one process (vllm/v1/executor/oneproc_executor.py), 15-22% faster decode
# than the two-process mp executor on every model measured, same tokens; only for tp 2, anything else runs mp.
# graphs full: whole-step decode graphs without torch.compile; eager: no graphs (the setting before 2026-10-13).
# max_seqs 16: graph capture needs one Mamba cache block per sequence on the hybrids (27B: 143 blocks at util 0.85, the
# default 256 refused); one user's editor never has 16 requests in flight.
ONEPROC = "vllm.v1.executor.oneproc_executor.OneProcExecutor"

# response cache (off unless [router] cache=1). Lazy so nothing loads when off. See cache.py.
CACHE = {"db": None}


def cache_db(router):
    if CACHE["db"] is None:
        import cache as _cache
        path = router.get("cache_db") or str(HERE / "cache.db")
        CACHE["db"] = _cache.open_db(path)
    return CACHE["db"]


def log(s):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {s}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_ini():
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(INI, encoding="utf-8")
    router = dict(cp["router"]) if cp.has_section("router") else {}
    models = {}
    for sec in cp.sections():
        if sec == "router":
            continue
        d = dict(DEFAULTS)
        d.update(cp[sec])
        models[sec] = d
    return router, models


LLAMA_SERVER = pathlib.Path(r"D:\agent-wt\q12h-moe\build-vk\bin\Release\llama-server.exe")
GGUF_DIR = pathlib.Path(r"M:\models-b60")   # 2026-11-01: the live model drive


def b60_vulkan_devices():
    """The llama.cpp Vulkan device names of the two discrete Intel Arc Pro Xe2 cards (B65 32GB + B60 24GB, or 2x B60),
    asked of llama-server itself in THIS session and ALWAYS sorted DESCENDING by total VRAM (so Card 0 is ALWAYS the
    32 GB 608 GB/s Arc Pro B65 and Card 1 is ALWAYS the 24 GB 456 GB/s Arc Pro B60, regardless of PCIe slot or Windows
    Session-0 enumeration order!). Never hard-code indices: in an interactive session Vulkan0 is the integrated GPU and
    Vulkan1/2 the Arc Pro cards, while in session 0 Vulkan0/1 are the discrete cards and Vulkan2 is the iGPU."""
    import re
    out = subprocess.run([str(LLAMA_SERVER), "--list-devices"], capture_output=True, text=True, timeout=60)
    # Match e.g.: `  Vulkan2: Intel(R) Arc(TM) Pro B65 Graphics (32558 MiB, 31789 MiB free)`
    found = []
    for m in re.finditer(r"^\s*(Vulkan\d+):.*Arc.*Pro\s+B6\d.*?\((\d+)\s+MiB", out.stdout + out.stderr, re.M | re.I):
        found.append((int(m.group(2)), m.group(1)))
    if len(found) != 2:
        raise RuntimeError(f"expected two discrete Arc Pro B60/B65 cards in llama-server --list-devices, found {found}")
    # Sort DESC by total VRAM (e.g. 32558 MiB B65 first, 24382 MiB B60 second!)
    found.sort(key=lambda x: (-x[0], x[1]))
    return [name for _mib, name in found]


def llamacpp_cmd(model_id, cfg, port):
    """engine = llamacpp (2026-10-13): llama-server on both B60s for a GGUF model, on the same upstream port as vLLM, so
    switching, idle unload and VS Code's view are unchanged. Keys: gguf (under C:\\Users\\claude\\models-b60 or a full
    path), max_len (context), ncmoe (expert layers kept in system RAM, default 0), tp (1 = single B60, default 2 = both),
    lm (load-mode override; defaults to safe mmap when ncmoe > 0 per 2026-11-12 R2 guard, else none)."""
    gguf = pathlib.Path(cfg["gguf"])
    if not gguf.is_absolute():
        gguf = GGUF_DIR / gguf
    b60s = b60_vulkan_devices()
    devs = b60s[:1] if cfg.get("tp", "2") == "1" else b60s
    # card (2026-12-07): which single card a tp = 1 preset sits on: b65 (default), b60, or rog (the ROG's B60 over RPC)
    card = cfg.get("card", "b65").lower() if cfg.get("tp", "2") == "1" else ""
    if card == "b60":
        devs = b60s[1:]
    # local (2026-12-08): with rpc = ..., which LOCAL card joins the ROG's card: b60 or b65 (default: both, the 3-card
    # pool). `local = b60` makes a B60 + ROG pair and leaves the B65 free for a second copy (see cards_for).
    local = rpc_local(cfg)
    if local:
        devs = b60s[1:] if local == "b60" else b60s[:1]
    ncmoe = cfg.get("ncmoe", "0")
    # 2026-11-12 (run-guard R2): -ncmoe > 0 with -lm none/dio triggered both 0x20001 hypervisor crashes on the Q11B
    # build; default to ordinary mmap whenever ncmoe > 0 unless explicitly overridden in the model's section.
    lm = cfg.get("lm")
    if lm is None:
        lm = "mmap" if int(ncmoe) > 0 else "none"
    # parallel / kv_unified (2026-12-05): allow N simultaneous async agents (e.g. Coder + Reviewer) to share ONE
    # high-precision dense/SSM model on the same GPUs! When `parallel > 1`, enable `--kv-unified` (`-kvu`) by default
    # so the `-c` KV pool is dynamically shared across active slots instead of statically sliced into `c / np`!
    np_slots = cfg.get("parallel", "1")
    cmd = [str(LLAMA_SERVER), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "--alias", model_id,
           "-dev", ",".join(devs), "-sm", cfg.get("sm", "layer"), "-ngl", "99", "-ncmoe", ncmoe, "-fa", "on",
           "-c", cfg["max_len"], "-np", np_slots, "--jinja", "-lm", lm]
    if (int(np_slots) > 1 and cfg.get("kv_unified", "1") == "1") or cfg.get("kv_unified") == "1":
        cmd += ["-kvu"]
        # keep seats on the cards (2026-12-10): with -kvu llama-server by default saves EVERY idle seat to an 8 GB RAM
        # cache and wipes it from the cards each time any request starts; the next request for that conversation then
        # finds no seat holding it and re-reads everything (Hermes, 18:47: 64,596 tokens, 177 s before the first word).
        # The pool (-c) is already on the cards, so keeping the seats costs nothing. `cache_idle_slots = 1` in a
        # preset restores the old behaviour.
        if cfg.get("cache_idle_slots", "0") != "1":
            cmd += ["--no-cache-idle-slots"]
        if cfg.get("kv_per_slot"):
            cmd += ["--kv-unified-per-slot", cfg["kv_per_slot"]]
    # mmproj: a vision projector GGUF (gemma4-e4b); chat_template_kwargs: e.g. {"enable_thinking":false} for a "nothink"
    # id of a thinking model, for clients that cannot send it (as in the old llama.cpp presets.ini, 2026-10-02)
    if cfg.get("mmproj"):
        mm = pathlib.Path(cfg["mmproj"])
        cmd += ["--mmproj", str(mm if mm.is_absolute() else GGUF_DIR / mm)]
    if cfg.get("chat_template_kwargs"):
        cmd += ["--chat-template-kwargs", cfg["chat_template_kwargs"]]
    # ubatch (2026-11-03): Gemma 4 reads a picture's tokens with non-causal attention, so the whole picture must fit in
    # one micro-batch; at the default 512 a tall 1004x1280 crop hit GGML_ASSERT "non-causal attention requires n_ubatch
    # >= n_tokens" and every request came back 502 (hawkeye-det race, version C). Default to 1024 (+18% prompt on B60).
    ub = cfg.get("ubatch", "1024")
    cmd += ["-b", ub, "-ub", ub]
    if cfg.get("cache_reuse", "256") != "0":
        cmd += ["--cache-reuse", cfg.get("cache_reuse", "256")]
    if cfg.get("cms"):
        cmd += ["-cms", cfg["cms"]]
    if cfg.get("ts"):
        cmd += ["-ts", cfg["ts"]]
    if card == "rog":
        rog = cfg.get("rpc") or read_ini()[0].get("rpc", "10.10.10.2:50052")
        i = cmd.index("-dev")
        cmd[i:i] = ["--rpc", rog]
        devs = ["RPC0"]
        cmd[cmd.index("-dev") + 1] = "RPC0"
    elif cfg.get("rpc"):
        # 2026-12-07: --rpc must come BEFORE -dev. The build checks -dev as it reads it, and RPC0 only exists once --rpc
        # has been read; with --rpc at the end every start died in 4 s with 'invalid device: RPC0' (never reached the ROG).
        i = cmd.index("-dev")
        cmd[i:i] = ["--rpc", cfg["rpc"]]
        rpc_devs = [f"RPC{i}" for i in range(len(cfg["rpc"].split(",")))]
        # Put RPC devices FIRST when `rpc_order = first` so output.weight + 200K-vocab logits stay LOCAL on the 32 GB B65
        # instead of crossing 10GbE every token! (Measured 12.52 -> 41.64 tok/s on gpt-oss-120b-ql!)
        if cfg.get("rpc_order", "first") == "first":
            devs = [*rpc_devs, *reversed(devs)]
        else:
            devs = [*devs, *rpc_devs]
        cmd[cmd.index("-dev") + 1] = ",".join(devs)
    # draft (2026-12-01), Carson: "I'd love to try something that makes a slow model for me faster ... boost per
    # gear". A small draft head/model guesses the next few tokens and the big model only checks them; accepted
    # guesses cost one pass for several tokens. Measured 10-27 on Flash-Next coder IQ1_M with its MTP head
    # (llama-rpc\strata-method): decode 30 -> 50-56 tok/s, 93% accepted on code, 76% on prose. Keys: draft (GGUF of
    # the head or draft model; draft_dev picks card1/card2/RPC0, default card1), draft_n (most tokens guessed per step, 4),
    # draft_pmin (a guess is offered only above this probability, 0.5), kv (cache type for the context, e.g. q12kv/q8_0), ot (-ot value).
    if cfg.get("draft"):
        raw_ddev = cfg.get("draft_dev", "card1")
        ddev = devs[0] if raw_ddev == "card1" else (devs[-1] if raw_ddev == "card2" else raw_ddev)
        cmd += ["-md", cfg["draft"], "-devd", ddev, "-ngld", "999",
                "--spec-draft-n-max", cfg.get("draft_n", "4"), "--spec-draft-p-min", cfg.get("draft_pmin", "0.5")]
        if cfg.get("draft_kv"):
            cmd += ["-ctkd", cfg["draft_kv"], "-ctvd", cfg["draft_kv"]]
    if cfg.get("draft_type"):                        # --spec-type, e.g. draft-mtp or ngram-mod (needs no draft file)
        cmd += ["--spec-type", cfg["draft_type"]]
        if not cfg.get("draft"):
            # Keep ngram-mod batch <= 8 tokens (1 + 7) so GQA Xe2 FlashAttention (N <= 8) and mul_mat_vec_id stay on the fast path!
            cmd += ["--spec-draft-n-max", cfg.get("draft_n", "7")]
    if cfg.get("kv"):
        cmd += ["-ctk", cfg["kv"], "-ctv", cfg["kv"]]
    if cfg.get("ot"):
        # Allow `ot = per_layer_token_embd=card1` (always the 32 GB B65!) or `card2` so Session-0 vs Interactive
        # Vulkan indices never put PLE on the iGPU!
        ot_val = cfg["ot"].replace("=card1", f"={devs[0]}").replace("=card2", f"={devs[-1]}")
        cmd += ["-ot", ot_val]
    env = dict(os.environ)
    env.pop("ZE_AFFINITY_MASK", None)
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    if cfg.get("rpc") or card == "rog":
        env["GGML_RPC_KEY_FILE"] = cfg.get("rpc_key", r"C:\Users\wcars\.rpc-gate\key")
    if cfg.get("xe_fa_opt") is not None:
        env["GGML_VK_XE_FA_OPT"] = str(cfg["xe_fa_opt"])
    if cfg.get("fa_atomic_max") is not None:
        env["GGML_VK_FA_ATOMIC_MAX"] = str(cfg["fa_atomic_max"])
    if cfg.get("fa_relom") is not None:
        env["GGML_VK_FA_RELOM"] = str(cfg["fa_relom"])
    return cmd, env, gguf, "llama.cpp"


def serve_cmd(model_id, cfg, port):
    """(command line, environment, model folder, executor) for one model's `vllm serve` - the router's, and
    service-bench.input.py's so a benchmark runs exactly what the service runs."""
    if cfg.get("engine", "vllm") == "llamacpp":
        return llamacpp_cmd(model_id, cfg, port)
    folder = pathlib.Path(cfg["folder"])
    if not folder.is_absolute():
        folder = MODELS_DIR / folder
    executor = ONEPROC if cfg["executor"] == "oneproc" and cfg["tp"] == "2" else "mp"
    if cfg["graphs"] == "full":
        cc = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
        if cfg["tp"] == "1":
            cc["max_cudagraph_capture_size"] = int(cfg.get("max_seqs", "16"))
        graph_args = ["--compilation-config", json.dumps(cc)]
    else:
        graph_args = ["--enforce-eager"]
    cmd = [str(VLLM), "serve", str(folder), "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", model_id, "--tensor-parallel-size", cfg["tp"], "--dtype", cfg["dtype"],
           "--distributed-executor-backend", executor, *graph_args, "--max-num-seqs", cfg["max_seqs"],
           "--max-model-len", cfg["max_len"],
           "--gpu-memory-utilization", cfg["util"], "--limit-mm-per-prompt", json.dumps({"image": 4}),
           "--enable-auto-tool-choice", "--tool-call-parser", cfg["tool_parser"]]
    if cfg.get("mtp") and cfg["mtp"] != "0":
        cmd += ["--speculative-config", json.dumps({
            "method": "mtp",
            "num_speculative_tokens": int(cfg["mtp"]),
            "use_local_argmax_reduction": True,
        })]
    if cfg["reasoning_parser"] != "-":
        cmd += ["--reasoning-parser", cfg["reasoning_parser"]]
    if cfg["think"] == "0":
        cmd += ["--default-chat-template-kwargs", json.dumps({"enable_thinking": False})]
    # 2026-12-11: optional per-preset context type and attention backend for vLLM. `kv = q12kv` stores the context as
    # Q12KV (bf16 in 13 bits, bit-exact; vllm/v1/attention/ops/q12kv.py) and needs the Triton attention backend, so it
    # selects that too. `attn = TRITON_ATTN` picks the backend on its own (for a like-for-like bf16 baseline).
    if cfg.get("kv"):
        cmd += ["--kv-cache-dtype", cfg["kv"]]
    if cfg.get("attn") or cfg.get("kv") == "q12kv":
        cmd += ["--attention-backend", cfg.get("attn") or "TRITON_ATTN"]
    env = dict(os.environ)
    env.pop("ZE_AFFINITY_MASK", None)
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    if cfg["tp"] == "1":
        env["ZE_AFFINITY_MASK"] = "1" if cfg.get("card", "b65").lower() == "b60" else "0"
        env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "0"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["PYTHONFAULTHANDLER"] = "1"
    ocloc_bin = r"C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin"
    if os.path.isdir(ocloc_bin) and ocloc_bin.lower() not in env.get("PATH", "").lower():
        env["PATH"] = ocloc_bin + os.pathsep + env.get("PATH", "")
    env.setdefault(
        "TRITON_INTEL_DEVICE_EXTENSIONS",
        "cl_intel_subgroup_matrix_multiply_accumulate cl_intel_subgroup_2d_block_io cl_intel_bfloat16_conversions",
    )
    # 2026-12-12: `build = 035` runs THIS preset on the vLLM 0.35 worktree (src\vllm-035, the Windows XPU port carried
    # to 0.35.0rc1 plus upstream's Intel Qwen4 backend) instead of the installed October build. Same Python; the
    # worktree and the overlay's seven newer packages go first on PYTHONPATH for that one process, and the server is
    # started as a module (vllm.exe is tied to the installed build). Every other preset is untouched.
    if cfg.get("build") == "035":
        root = HERE.parent
        cmd[0:1] = [str(root / ".venv312" / "Scripts" / "python.exe"), "-m", "vllm.entrypoints.cli.main"]
        env["PYTHONPATH"] = str(root / "src" / "vllm-035") + os.pathsep + str(root / ".venv312-035" / "Lib" / "site-packages")
        env["PYTHONIOENCODING"] = "utf-8"
    return cmd, env, folder, executor


ALL_CARDS = ("b65", "b60", "rog")


def rpc_local(cfg):
    """'b60' or 'b65' when an rpc preset names ONE local card to pair with the ROG's card (local = ...), else ''."""
    if cfg.get("engine", "vllm") != "llamacpp" or not cfg.get("rpc") or cfg.get("tp", "2") == "1":
        return ""
    local = cfg.get("local", "").lower()
    return local if local in ("b60", "b65") else ""


def cards_for(cfg):
    """The cards a preset occupies (2026-12-07, Carson: "can we make multi card possible without committing exactly to
    the model set?"). Nothing is promised to a set of models; each preset only says what it sits on, and two presets
    can be loaded together whenever these do not overlap.
      rpc = ...            -> the ROG's card and both local cards (the 3-card pool)
      tp = 1               -> one card: card = b65 (default) | b60 | rog
      anything else        -> b65 and b60 (every two-card llama.cpp preset, and vLLM)"""
    if cfg.get("engine", "vllm") != "llamacpp":
        if cfg.get("tp", "2") == "1":
            card = cfg.get("card", "b65").lower()
            return frozenset((card if card in ("b65", "b60") else "b65",))
        return frozenset(("b65", "b60"))
    if cfg.get("tp", "2") == "1":
        card = cfg.get("card", "b65").lower()
        return frozenset((card if card in ALL_CARDS else "b65",))
    if cfg.get("rpc"):
        local = rpc_local(cfg)                   # rpc + local = b60 -> the B60 + ROG pair only
        return frozenset((local, "rog")) if local else frozenset(ALL_CARDS)
    return frozenset(("b65", "b60"))


def card_dedicated_gib():
    """GiB of card memory (dedicated, i.e. on a card and not in system RAM) held by all programs, from Windows' GPU
    counters through typeperf; None when it cannot be read. The desktop's programs sit on the built-in graphics, whose
    memory is counted as shared, so this is the loaded models to within a few hundred MiB."""
    try:
        r = subprocess.run(["typeperf", r"\GPU Process Memory(*)\Dedicated Usage", "-sc", "1"],
                           capture_output=True, text=True, timeout=20)
        rows = [ln for ln in r.stdout.splitlines() if ln.startswith('"') and "PDH-CSV" not in ln]
        total = 0.0
        for v in rows[0].split(",")[1:]:
            try:
                total += float(v.strip().strip('"'))
            except ValueError:
                pass
        return total / 2**30
    except Exception:
        return None


class Slot:
    """One loaded model: its process, its own upstream port and the cards it sits on."""

    def __init__(self, model_id, port, cards):
        self.model_id, self.port, self.cards = model_id, port, cards
        self.proc = None
        self.ready = False
        self.since = time.time()
        self.last_used = time.time()         # a request arrived, the model became ready, or a token went out
        self.inflight = 0                    # answers being streamed right now; the idle unloader waits for 0
        self.switch_s = None

    def alive(self):
        return self.proc is not None and self.proc.poll() is None


class Engine:
    """Every model behind the router. Was "the one vLLM process"; since 2026-12-07 a table of slots keyed by model id,
    each on its own port (upstream_port, +1, +2, ...). A request for a model that is not loaded stops only the models
    whose cards it needs and leaves the rest running."""

    def __init__(self):
        self.lock = threading.Lock()         # held for the whole of a switch
        self.slots = {}
        self.last_switch_s = None
        self.last_used = time.time()
        self.upstream_port = int(read_ini()[0].get("upstream_port", "11435"))

    # --- what the single-model router exposed; kept so status, health and the cache test read the same ---------------
    @property
    def newest(self):
        live = [s for s in self.slots.values() if s.ready]
        return max(live, key=lambda s: s.last_used) if live else None

    @property
    def model_id(self):
        s = self.newest
        return s.model_id if s else None

    @property
    def ready(self):
        return self.newest is not None

    @property
    def since(self):
        s = self.newest
        return s.since if s else None

    @property
    def inflight(self):
        return sum(s.inflight for s in self.slots.values())

    def alive(self):
        return any(s.alive() for s in self.slots.values())

    # -----------------------------------------------------------------------------------------------------------------
    def get(self, model_id):
        """The slot serving model_id if it is loaded, ready and alive, else None."""
        s = self.slots.get(model_id)
        return s if s and s.ready and s.alive() else None

    def idle_watch(self):
        """Unload a model after [router] idle_unload_s seconds with no request (0 or missing = never)."""
        while True:
            time.sleep(15)
            try:
                limit = float(read_ini()[0].get("idle_unload_s", "0") or 0)
            except ValueError:
                limit = 0
            if limit <= 0:
                continue
            for s in list(self.slots.values()):
                # nothing is unloaded while an answer is in flight; idle counts from the last token (2026-10-21)
                if s.ready and s.inflight == 0 and time.time() - s.last_used > limit:
                    with self.lock:
                        if self.slots.get(s.model_id) is s and s.inflight == 0 and time.time() - s.last_used > limit:
                            log(f"idle {int(time.time() - s.last_used)} s > {int(limit)} s: unloading {s.model_id}")
                            self.stop(s)

    def spill_watch(self):
        """RAM spill limit ([router] spill_limit_gib, 0 or missing = off). 2026-12-12, Carson: "please put a spill limit
        on the ram" - three times that night the whole Qwen4 3-seat copy (~44 GiB) left both cards for system RAM a
        minute or two after its last request and filled the PC's 63 GiB. Every 10 s this reads how much card memory is
        in use (Windows' own counter); once every loaded model is ready it remembers the most it has seen, and when
        more than the limit has since gone missing from the cards for three readings in a row it stops the model.
        The next request loads it again, on the cards. It does not catch a model that never fully reached the cards."""
        peak, key, over = 0.0, None, 0
        while True:
            time.sleep(10)
            try:
                limit = float(read_ini()[0].get("spill_limit_gib", "0") or 0)
            except ValueError:
                limit = 0
            live = list(self.slots.values())
            now_key = tuple(sorted((s.model_id, s.proc.pid if s.proc else 0) for s in live))
            if limit <= 0 or not live or not all(s.ready for s in live) or self.lock.locked():
                peak, key, over = 0.0, None, 0
                continue
            if now_key != key:
                peak, key, over = 0.0, now_key, 0
            used = card_dedicated_gib()
            if used is None:
                continue
            peak = max(peak, used)
            off = peak - used
            if off <= limit:
                over = 0
                continue
            over += 1
            log(f"spill watch: {off:.1f} GiB has left the cards ({used:.1f} of {peak:.1f} GiB still on them), "
                f"limit {limit:g} GiB, reading {over} of 3")
            if over >= 3:
                with self.lock:
                    for s in list(self.slots.values()):
                        log(f"SPILL LIMIT {limit:g} GiB: stopping {s.model_id}; the next request loads it again")
                        self.stop(s)
                peak, key, over = 0.0, None, 0

    def stop(self, slot=None):
        """Stop one slot, or every slot when called with none (shutdown)."""
        for s in ([slot] if slot else list(self.slots.values())):
            if s.proc is not None:
                log(f"stopping {s.model_id} (pid {s.proc.pid})")
                subprocess.run(["taskkill", "/pid", str(s.proc.pid), "/t", "/f"], capture_output=True)
                try:
                    s.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            if self.slots.get(s.model_id) is s:
                del self.slots[s.model_id]

    def free_port(self):
        used = {s.port for s in self.slots.values()}
        port = self.upstream_port
        while port in used:
            port += 1
        return port

    def start(self, model_id, cfg):
        slot = Slot(model_id, self.free_port(), cards_for(cfg))
        cmd, env, folder, executor = serve_cmd(model_id, cfg, slot.port)
        con = (HERE / f"vllm-{model_id}.console.log").open("a", encoding="utf-8")
        con.write(f"\n{datetime.datetime.now():%Y-%m-%d %H:%M:%S} start: {' '.join(cmd)}\n")
        con.flush()
        slot.proc = subprocess.Popen(cmd, env=env, stdout=con, stderr=subprocess.STDOUT, cwd=str(HERE))
        self.slots[model_id] = slot
        log(f"starting {model_id} (pid {slot.proc.pid}) on {'+'.join(sorted(slot.cards))}, port {slot.port}: {folder.name}, "
            f"tp {cfg['tp']}, max_len {cfg['max_len']}, util {cfg['util']}, "
            f"executor {'oneproc' if executor == ONEPROC else executor}, graphs {cfg['graphs'] if executor != 'llama.cpp' else '-'}")
        return slot

    def wait_ready(self, slot, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if not slot.alive():
                log(f"{slot.model_id} exited during load, code {slot.proc.returncode if slot.proc else None}")
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{slot.port}/v1/models", timeout=3) as r:
                    if r.status == 200:
                        slot.ready = True
                        slot.last_used = self.last_used = time.time()
                        slot.switch_s = self.last_switch_s = round(time.time() - t0, 1)
                        log(f"{slot.model_id} ready in {slot.switch_s} s")
                        return True
            except Exception:
                pass
            time.sleep(2)
        log(f"{slot.model_id} not ready after {timeout} s")
        return False

    def ensure(self, model_id, cfg, progress=None):
        """Make model_id a loaded, ready model and return its slot (None if it failed to start). Serialised; progress()
        is called every 5 s while waiting. Only the models on the cards this one needs are stopped."""
        with self.lock:
            s = self.get(model_id)
            if s:
                return s
            if model_id in self.slots:                       # there but dead or never became ready
                self.stop(self.slots[model_id])
            need = cards_for(cfg)
            for other in list(self.slots.values()):
                if other.cards & need:
                    self.stop(other)
            slot = self.start(model_id, cfg)
            done = {"ok": None}
            t = threading.Thread(target=lambda: done.__setitem__("ok", self.wait_ready(slot)), daemon=True)
            t.start()
            while t.is_alive():
                t.join(5)
                if t.is_alive() and progress:
                    progress()
            if not done["ok"]:
                self.stop(slot)
                return None
            return slot


ENGINE = Engine()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):            # quiet; the router log has what matters
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _chunk(self, data: bytes):
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_GET(self):
        router, models = read_ini()
        if self.path.startswith("/v1/models"):
            # context_length / vision / engine (2026-10-13): what scripts\vscode-models needs to write VS Code's list
            data = [{"id": mid, "object": "model", "created": 0, "owned_by": "local",
                     "loaded": ENGINE.get(mid) is not None,
                     "cards": sorted(cards_for(cfg)),
                     "context_length": int(cfg["max_len"]),
                     "vision": cfg.get("vision", "0") == "1" or bool(cfg.get("mmproj")),
                     "engine": cfg.get("engine", "vllm"),
                     # order / about (2026-10-14): where the model sits in VS Code's list and the one line shown with it
                     # the context at the end of `about` is WRITTEN HERE from max_len (2026-12-11), never typed in the
                     # ini: a hand-typed "· 64K" stayed on four presets after their max_len was raised.
                     "order": int(cfg.get("order", "99")),
                     "about": re.sub(r"\s*·\s*\d+K\s*$", "", cfg.get("about", "")) + " · %dK" % (int(cfg["max_len"]) // 1024)}
                    for mid, cfg in models.items()]
            return self._json(200, {"object": "list", "data": data})
        if self.path.startswith("/router/status"):
            return self._json(200, {"loaded": ENGINE.model_id, "ready": ENGINE.ready,
                                    "since": ENGINE.since and datetime.datetime.fromtimestamp(ENGINE.since).isoformat(timespec="seconds"),
                                    "last_switch_s": ENGINE.last_switch_s, "idle_s": int(time.time() - ENGINE.last_used),
                                    "idle_unload_s": router.get("idle_unload_s", "0"),
                                    # every loaded model (2026-12-07); "loaded" above stays the most recently used one
                                    "loaded_all": [{"id": s.model_id, "cards": sorted(s.cards), "port": s.port, "ready": s.ready,
                                                    "idle_s": int(time.time() - s.last_used), "inflight": s.inflight}
                                                   for s in ENGINE.slots.values()],
                                    "models": list(models)})
        if self.path in ("/", "/health", "/v1/health"):
            return self._json(200, {"status": "ok", "loaded": ENGINE.model_id, "ready": ENGINE.ready})
        return self._json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": {"message": "body is not JSON"}})
        router, models = read_ini()
        ENGINE.last_used = time.time()
        model_id = body.get("model") or ENGINE.model_id or router.get("fallback") or router.get("default")
        if model_id not in models:
            return self._json(404, {"error": {"message": f"unknown model '{model_id}'; known: {', '.join(models)}",
                                              "type": "invalid_request_error"}})
        # 2026-12-05: Qwen4's official Jinja template rejects "medium"/"minimal"/"none" reasoning_effort with HTTP 500;
        # normalize to Qwen4's {'xhigh', 'high', 'low', 'off'} for VS Code, Hermes, and OpenCode alike!
        if model_id.startswith("qwen4"):
            remap = {"medium": "high", "minimal": "low", "none": "off", "max": "xhigh", "ultra": "xhigh"}
            changed_r = False
            if body.get("reasoning_effort") in remap:
                body["reasoning_effort"] = remap[body["reasoning_effort"]]
                changed_r = True
            ctk = body.get("chat_template_kwargs")
            if isinstance(ctk, dict) and ctk.get("reasoning_effort") in remap:
                ctk["reasoning_effort"] = remap[ctk["reasoning_effort"]]
                changed_r = True
            if changed_r:
                raw = json.dumps(body).encode("utf-8")
        streaming = bool(body.get("stream"))

        # response cache: a hit serves HERE, before any model switch (so a hit also skips the 2.5-min swap).
        # Wrapped so a cache fault never breaks serving - on any error cctx stays None and we take the normal path.
        cctx = None
        if router.get("cache", "0") == "1":
            try:
                import cache as _cache
                db = cache_db(router)
                kbody = dict(body); kbody["model"] = model_id
                k = _cache.request_key(kbody)
                if k:
                    hit = _cache.get(db, k, model_id)
                    if hit is not None:
                        if streaming:
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream")
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Transfer-Encoding", "chunked")
                            self.end_headers()
                            self._chunk(_cache.as_sse(hit) or b"")
                            self._chunk(b"")
                            self.wfile.write(b"\r\n")
                        else:
                            self._json(200, json.loads(hit))
                        log(f"cache HIT {k[:12]} {model_id} (no compute, no switch)")
                        return
                    cctx = (db, k, _cache)
            except Exception as e:
                log(f"cache check skipped: {e}")

        headers_sent = False
        slot = ENGINE.get(model_id)
        needs_switch = slot is None

        if needs_switch and streaming:
            # commit to the SSE response now and keep the client fed while the model loads
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            headers_sent = True
            self._chunk(f": loading {model_id}\n\n".encode())

        t_wait = time.time()

        def progress():
            if headers_sent:
                try:
                    self._chunk(f": loading {model_id} {int(time.time() - t_wait)}s\n\n".encode())
                except OSError:
                    pass

        if needs_switch:
            log(f"request for {model_id} while {', '.join(ENGINE.slots) or 'nothing'} loaded: loading it on "
                f"{'+'.join(sorted(cards_for(models[model_id])))}")
            slot = ENGINE.ensure(model_id, models[model_id], progress)
            if slot is None:
                msg = {"error": {"message": f"model '{model_id}' failed to start; see vllm-{model_id}.console.log",
                                 "type": "server_error"}}
                if headers_sent:
                    self._chunk(f"data: {json.dumps(msg)}\n\n".encode())
                    self._chunk(b"data: [DONE]\n\n")
                    self._chunk(b"")
                    self.wfile.write(b"\r\n")
                else:
                    self._json(503, msg)
                return

        # forward to vLLM; while the answer is in flight the idle unloader must not touch the model (2026-10-21)
        slot.inflight += 1
        slot.last_used = ENGINE.last_used = time.time()
        try:
            self._forward(raw, headers_sent, cctx, streaming, model_id, slot)
        finally:
            slot.inflight -= 1
            slot.last_used = ENGINE.last_used = time.time()

    def _forward(self, raw, headers_sent, cctx=None, streaming=False, model_id=None, slot=None):
        port = slot.port if slot else ENGINE.upstream_port
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
            fwd = {k: v for k, v in self.headers.items()
                   if k.lower() in ("content-type", "accept", "authorization", "user-agent")}
            fwd["Content-Length"] = str(len(raw))
            conn.request("POST", self.path, body=raw, headers=fwd)
            # 2026-11-30: while the model has sent NOTHING yet (a non-streaming request sends nothing until the whole
            # answer exists; a streaming one sends nothing while it reads the prompt), watch the caller too. If the
            # caller hangs up, drop the upstream connection so llama-server cancels the task and the cards are freed.
            # (First version of this only watched during the body, and a hung-up non-streaming request kept the
            # model busy: getresponse() below was where it sat, for up to 900 s.)
            import select
            usock = conn.sock                    # kept: http.client forgets conn.sock once the reply says "close"
            waited = time.time()
            while True:
                ready = select.select([usock, self.connection], [], [], 5)[0]
                if usock in ready:
                    break
                if self.connection in ready:
                    try:
                        gone = self.connection.recv(1, 0x2) == b""       # 0x2 = MSG_PEEK
                    except OSError:
                        gone = True
                    if gone:
                        conn.close()
                        log(f"caller hung up before {model_id} answered; generation stopped")
                        return
                    time.sleep(1)                # the caller sent extra bytes, not a hang-up: do not spin on it
                if time.time() - waited > 1800:
                    raise TimeoutError("no answer from the model for 1800 s")
            resp = conn.getresponse()
        except Exception as e:
            msg = {"error": {"message": f"upstream vLLM unreachable: {e}", "type": "server_error"}}
            if headers_sent:
                self._chunk(f"data: {json.dumps(msg)}\n\n".encode())
                self._chunk(b"")
                self.wfile.write(b"\r\n")
            else:
                self._json(502, msg)
            return
        if not headers_sent:
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() in ("content-type", "cache-control", "x-request-id"):
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
        capture = cctx is not None and resp.status == 200
        buf = [] if capture else None
        try:
            # 2026-11-30: notice a client that has gone away even while the model is producing NOTHING for it.
            # Before this the loop sat in read1() for up to 900 s; a caller that hung up (the gate's time limit, a
            # closed page, a restarted gate) was only discovered on the next write, and a reply that streams no
            # visible output never writes. Seen that night: gpt-oss-120b-ql ran a hidden 24,000-token reply to the
            # full 900 s three times, and kept going after the gate in front of it was restarted. Now the upstream
            # a WATCHER THREAD looks at the caller's socket every 5 s and, if it has closed, shuts the upstream socket,
            # which ends the read below, makes llama-server cancel the task and frees the cards. No output for 900 s
            # still ends it (the upstream socket's own timeout, as before).
            # (The 01:25 version did this with a 5 s read timeout and a retry. Python will not read again from a socket
            # file after one timeout, so any reply with a 5-second quiet spell in it was cut off. Replaced 01:36.)
            import socket as _socket
            watch = {"done": False, "gone": False}

            def watcher():
                while not watch["done"]:
                    time.sleep(5)
                    if watch["done"]:
                        return
                    try:
                        if select.select([self.connection], [], [], 0)[0] and self.connection.recv(1, _socket.MSG_PEEK) == b"":
                            watch["gone"] = True
                    except OSError:
                        watch["gone"] = True
                    if watch["gone"]:
                        log(f"client went away while {model_id} was still working; stopping the generation")
                        try:
                            usock.shutdown(_socket.SHUT_RDWR)
                        except OSError:
                            pass
                        return

            threading.Thread(target=watcher, daemon=True).start()
            while True:
                piece = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not piece:
                    break
                self._chunk(piece)
                if capture:
                    buf.append(piece)
                ENGINE.last_used = time.time()       # a token went out: idle counts from the LAST token, not the request
                if slot:
                    slot.last_used = ENGINE.last_used
            if watch["gone"]:
                raise ConnectionError("client gone")
            self._chunk(b"")
            self.wfile.write(b"\r\n")
            self.wfile.flush()
        except (OSError, ConnectionError):
            capture = False    # client/stream broke: never cache a partial
            pass           # client went away mid-stream; vLLM finishes or aborts on its own
        finally:
            try:
                watch["done"] = True
            except NameError:
                pass
            conn.close()
        # write-time validation happens in cache.put(); done AFTER the client is served, so caching never delays a token
        if capture:
            try:
                db, k, _cache = cctx
                joined = b"".join(buf).decode("utf-8", "replace")
                if streaming:
                    r = _cache.assemble_stream(joined)
                    if r:
                        cbody, fr, tool, toks = r
                        _cache.put(db, k, model_id, json.dumps(cbody), toks, fr, tool)
                else:
                    obj = json.loads(joined)
                    ch = (obj.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    _cache.put(db, k, model_id, joined, (obj.get("usage") or {}).get("completion_tokens"),
                               ch.get("finish_reason"), bool(msg.get("tool_calls")))
            except Exception as e:
                log(f"cache write skipped: {e}")


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    router, models = read_ini()
    log(f"router starting on 0.0.0.0:{PORT}; models: {', '.join(models)}; upstream {ENGINE.upstream_port}")
    default = router.get("default")
    if default in models:
        threading.Thread(target=lambda: ENGINE.ensure(default, models[default]), daemon=True).start()
    threading.Thread(target=ENGINE.idle_watch, daemon=True).start()
    threading.Thread(target=ENGINE.spill_watch, daemon=True).start()
    srv = Server(("0.0.0.0", PORT), Handler)
    try:
        srv.serve_forever()
    finally:
        ENGINE.stop()
