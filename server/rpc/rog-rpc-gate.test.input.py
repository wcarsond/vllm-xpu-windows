# rpc-gate.test.input.py - prove rpc-gate on loopback before it fronts the
# real worker: right key passes, wrong key and garbage are rejected without
# the upstream ever seeing a connection, and what the gates cost against a
# direct link (small ping-pong round trips, like per-token RPC traffic, and
# bulk throughput, like a model upload). An echo server stands in for
# ggml-rpc-server. Loopback only; ports 47900-47903.
import importlib.util
import os
import secrets
import socket
import tempfile
import threading
import time

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rpcgate", os.path.join(here, "rpc-gate.py"))
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

ECHO, SERVER, CLIENT, BADCLIENT = 47900, 47901, 47902, 47903
LO = "127.0.0.1"
upstream_conns = []


def echo_server(ready):
    srv = g._listen(LO, ECHO)
    ready.set()
    while True:
        c, _ = srv.accept()
        upstream_conns.append(time.time())
        g._tune(c)

        def run(c=c):
            try:
                while True:
                    d = c.recv(g.CHUNK)
                    if not d:
                        break
                    c.sendall(d)
            except OSError:
                pass
            c.close()
        threading.Thread(target=run, daemon=True).start()


def start(target, *args):
    ready = threading.Event()
    threading.Thread(target=target, args=(*args, ready), daemon=True).start()
    ready.wait(5)


def pingpong(port, n=2000, size=64):
    s = socket.create_connection((LO, port))
    g._tune(s)
    msg = secrets.token_bytes(size)
    t0 = time.perf_counter()
    for _ in range(n):
        s.sendall(msg)
        got = g._recv_exact(s, size)
        assert got == msg, "echo mismatch"
    us = (time.perf_counter() - t0) / n * 1e6
    s.close()
    return us


def bulk(port, total=256 << 20, block=1 << 20):
    s = socket.create_connection((LO, port))
    g._tune(s)
    data = secrets.token_bytes(block)
    back = [0]

    def drain():
        while back[0] < total:
            d = s.recv(g.CHUNK)
            if not d:
                break
            back[0] += len(d)
    t = threading.Thread(target=drain)
    t0 = time.perf_counter()
    t.start()
    for _ in range(total // block):
        s.sendall(data)
    t.join()
    secs = time.perf_counter() - t0
    s.close()
    assert back[0] == total, f"bulk echo short: {back[0]} of {total}"
    return total / secs / 1e6


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="rpc-gate-test-")
    good, bad = os.path.join(tmp, "good.key"), os.path.join(tmp, "bad.key")
    g.keygen(good)
    g.keygen(bad)
    kg, kb = g.load_key(good), g.load_key(bad)

    start(echo_server)
    start(g.serve, (LO, SERVER), (LO, ECHO), kg)
    start(g.connect, (LO, CLIENT), (LO, SERVER), kg)
    start(g.connect, (LO, BADCLIENT), (LO, SERVER), kb)

    print("\n== checks")
    n0 = len(upstream_conns)
    s = socket.create_connection((LO, CLIENT))
    s.sendall(b"hello through the gate")
    ok = g._recv_exact(s, 22) == b"hello through the gate"
    s.close()
    print(f"right key echoes:                    {'PASS' if ok else 'FAIL'}")

    time.sleep(0.2)
    n1 = len(upstream_conns)
    s = socket.create_connection((LO, BADCLIENT))
    s.settimeout(3)
    try:
        s.sendall(b"should never arrive")
        got = s.recv(64)
    except OSError:
        got = b""
    s.close()
    time.sleep(0.3)
    print(f"wrong key gets nothing back:         {'PASS' if got == b'' else 'FAIL'}")
    print(f"wrong key never reaches upstream:    "
          f"{'PASS' if len(upstream_conns) == n1 else 'FAIL'}")

    s = socket.create_connection((LO, SERVER))
    s.settimeout(3)
    hello = g._recv_exact(s, len(g.MAGIC) + g.NONCE)
    s.sendall(b"GET / HTTP/1.1\r\n" + b"x" * 64)
    try:
        tail = s.recv(64)
    except OSError:
        tail = b""
    s.close()
    time.sleep(0.3)
    print(f"garbage to server gate is dropped:   "
          f"{'PASS' if hello[:6] == g.MAGIC and tail == b'' and len(upstream_conns) == n1 else 'FAIL'}")
    print(f"upstream connections opened: {len(upstream_conns) - n0} (expect 1)")

    print("\n== cost (loopback; best of 3)")
    d_rt = min(pingpong(ECHO) for _ in range(3))
    g_rt = min(pingpong(CLIENT) for _ in range(3))
    print(f"64-byte round trip: direct {d_rt:.0f} us, through both gates {g_rt:.0f} us "
          f"(+{g_rt - d_rt:.0f} us per round trip)")
    d_bw = max(bulk(ECHO) for _ in range(3))
    g_bw = max(bulk(CLIENT) for _ in range(3))
    print(f"256 MB echoed:      direct {d_bw:.0f} MB/s, through both gates {g_bw:.0f} MB/s")
    print("\nRPC-GATE TEST DONE")
