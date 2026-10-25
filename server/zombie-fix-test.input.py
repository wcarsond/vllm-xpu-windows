# zombie-fix-test.input.py - exit-wedge hunt, round 4: the REMATCH of round 1
# with the pid bug fixed. The venv python.exe is a LAUNCHER SHIM that spawns
# the real interpreter as a child; every earlier verdict watched the shim.
# Known so far: the wedge is a post-Py_Finalize NATIVE spin (py-spy: no
# interpreter left) in the dual-card teardown, kernel-immune to kills.
# hard_exit (TerminateProcess BEFORE teardown starts) should preempt it -
# round 1 said "failed" while looking at the wrong process. This round
# parses the engine's own "pid=NNNN" and judges THAT process.
#   run:  ..\.venv312\Scripts\python.exe zombie-fix-test.input.py
import pathlib, re, subprocess, time

HERE = pathlib.Path(__file__).parent
PY = str((HERE / ".." / ".venv312" / "Scripts" / "python.exe").resolve())

CHILD = r'''
import os
os.environ.pop("ZE_AFFINITY_MASK", None)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    llm = LLM(model=r"C:\Users\claude\models-hf\Qwen2.5-0.5B-Instruct",
              tensor_parallel_size=2, dtype="bfloat16",
              distributed_executor_backend="vllm.v1.executor.oneproc_executor.OneProcExecutor",
              max_model_len=1024, gpu_memory_utilization=0.3,
              enforce_eager=True)
    out = llm.generate(["The capital of France is"],
                       SamplingParams(temperature=0.0, max_tokens=4))
    print("TEXT", ascii(out[0].outputs[0].text.strip()[:30]), flush=True)
    from vllm.distributed.device_communicators import xpu_oneproc
    xpu_oneproc.shutdown_exchange()
    print("DONE pid", os.getpid(), flush=True)
    xpu_oneproc.hard_exit(0)   # TerminateProcess before ANY teardown begins
'''


def alive(pid):
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{'Y'}} else {{'N'}}"],
                       capture_output=True, text=True, timeout=30)
    return "Y" in r.stdout


if __name__ == "__main__":
    (HERE / "zombie-fix-child.py").write_text(CHILD)
    logf = HERE / "zombie-fix-test.output.txt"
    with open(logf, "w") as lf:
        p = subprocess.Popen([PY, str(HERE / "zombie-fix-child.py")],
                             stdout=lf, stderr=subprocess.STDOUT)
    print(f"shim pid {p.pid}", flush=True)
    real = None
    done = False
    for _ in range(600):
        time.sleep(1)
        txt = logf.read_text(errors="replace")
        if real is None:
            m = re.search(r"pid=(\d+)", txt)
            if m:
                real = int(m.group(1))
                print(f"real interpreter pid {real}", flush=True)
        if "TEXT" in txt and real and not globals().get("censused"):
            globals()["censused"] = True
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                f"$p=Get-Process -Id {real}; 'HEALTHY census: '+$p.Threads.Count+' threads'; "
                f"$p.Threads | Group-Object ThreadState | ForEach-Object {{ $_.Name+': '+$_.Count }}; "
                f"$p.Threads | Where-Object {{$_.ThreadState -eq 'Running'}} | ForEach-Object {{ 'running tid '+$_.Id+' cpu '+$_.TotalProcessorTime+' start 0x'+$_.StartAddress.ToString('X') }}; "
                f"'--- modules:'; $p.Modules | ForEach-Object {{ $_.ModuleName+' base 0x'+$_.BaseAddress.ToString('X')+' size 0x'+$_.ModuleMemorySize.ToString('X') }}"],
                capture_output=True, text=True, timeout=30)
            print(r.stdout, flush=True)
        if "DONE pid" in txt:
            done = True
            break
        if p.poll() is not None:
            print("child died before DONE - see log", flush=True)
            raise SystemExit(1)
    if not done or real is None:
        print("TIMEOUT or no real pid found", flush=True)
        raise SystemExit(1)
    t0 = time.time()
    while time.time() - t0 < 30:
        if not alive(real):
            print(f"VERDICT: REAL INTERPRETER {real} EXITED in "
                  f"{time.time()-t0:.1f} s - hard_exit IS the cure; shim "
                  f"{'also gone' if p.poll() is not None else 'released: ' + str(p.poll())}",
                  flush=True)
            raise SystemExit(0)
        time.sleep(1)
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
        f"$p=Get-Process -Id {real}; 'CORPSE census: '+$p.Threads.Count+' threads'; "
        f"$p.Threads | ForEach-Object {{ $_.Id.ToString()+' '+$_.ThreadState+' '+$_.WaitReason+' cpu '+$_.TotalProcessorTime }}"],
        capture_output=True, text=True, timeout=30)
    print(r.stdout, flush=True)
    print(f"VERDICT: real pid {real} STILL ALIVE - hard_exit insufficient "
          "even pre-teardown", flush=True)
    raise SystemExit(2)
