# rpc-gate.py - authenticate a raw TCP link once, then get out of the way.
# ggml-rpc-server has no authentication, so it stays bound to 127.0.0.1 and
# this gate owns the LAN port. A connection proves it holds the shared
# 32-byte key with a mutual HMAC-SHA256 challenge-response (each side sends
# a fresh nonce, each side proves the key over both, with different labels
# so one side's proof can't be reflected back). Nothing reaches the upstream
# before the handshake passes; after it, bytes are copied both ways
# untouched - no encryption, no per-message MAC, so no per-byte cost.
#
#   server (worker box):  LAN listen  -> handshake -> 127.0.0.1 upstream
#   client (host box):    local listen -> dial server, handshake -> splice
#
# Stdlib only. Usage:
#   rpc-gate.py keygen --key PATH
#   rpc-gate.py server --listen 0.0.0.0:47000 --upstream 127.0.0.1:50052 --key PATH
#   rpc-gate.py client --listen 127.0.0.1:47000 --remote 192.168.0.12:47000 --key PATH
import argparse
import hashlib
import hmac
import os
import secrets
import socket
import threading
import time

MAGIC = b"RGATE1"
NONCE = 32
MAC = 32
HANDSHAKE_TIMEOUT = 5.0
MAX_PENDING = 16
CHUNK = 1 << 20


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def keygen(path):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; refusing to overwrite a key in use")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "x") as f:
        f.write(secrets.token_hex(32) + "\n")
    log(f"wrote new key to {path}")


def load_key(path):
    with open(path) as f:
        key = bytes.fromhex(f.read().strip())
    if len(key) != 32:
        raise SystemExit(f"{path}: key must be 32 bytes (64 hex chars)")
    return key


def addr(s):
    host, port = s.rsplit(":", 1)
    return host, int(port)


def _mac(key, label, a, b):
    return hmac.new(key, label + a + b, hashlib.sha256).digest()


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed during handshake")
        buf += chunk
    return bytes(buf)


def server_handshake(sock, key):
    ns = secrets.token_bytes(NONCE)
    sock.sendall(MAGIC + ns)
    nc = _recv_exact(sock, NONCE)
    proof = _recv_exact(sock, MAC)
    if not hmac.compare_digest(proof, _mac(key, b"client", ns, nc)):
        return False
    sock.sendall(_mac(key, b"server", nc, ns))
    return True


def client_handshake(sock, key):
    hello = _recv_exact(sock, len(MAGIC) + NONCE)
    if hello[:len(MAGIC)] != MAGIC:
        raise ConnectionError("remote is not an rpc-gate")
    ns = hello[len(MAGIC):]
    nc = secrets.token_bytes(NONCE)
    sock.sendall(nc + _mac(key, b"client", ns, nc))
    proof = _recv_exact(sock, MAC)
    if not hmac.compare_digest(proof, _mac(key, b"server", nc, ns)):
        raise ConnectionError("remote failed to prove the key")


def _tune(sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def _pump(src, dst, counts, i):
    try:
        while True:
            data = src.recv(CHUNK)
            if not data:
                break
            dst.sendall(data)
            counts[i] += len(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def splice(a, b):
    # copy a<->b until both directions close; returns (a->b, b->a) bytes
    counts = [0, 0]
    t = threading.Thread(target=_pump, args=(b, a, counts, 1), daemon=True)
    t.start()
    _pump(a, b, counts, 0)
    t.join()
    for s in (a, b):
        s.close()
    return counts


def _listen(host, port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind((host, port))
    srv.listen(16)
    return srv


def serve(listen, upstream, key, ready=None):
    srv = _listen(*listen)
    pending = threading.BoundedSemaphore(MAX_PENDING)
    log(f"server gate on {listen[0]}:{listen[1]} -> upstream {upstream[0]}:{upstream[1]}")
    if ready:
        ready.set()

    def handle(conn, peer):
        t0 = time.time()
        try:
            _tune(conn)
            conn.settimeout(HANDSHAKE_TIMEOUT)
            ok = server_handshake(conn, key)
        except (OSError, ConnectionError) as ex:
            ok = False
            log(f"{peer[0]}:{peer[1]} handshake error: {ex}")
        finally:
            pending.release()
        if not ok:
            log(f"{peer[0]}:{peer[1]} REJECTED")
            conn.close()
            return
        conn.settimeout(None)
        try:
            up = socket.create_connection(upstream)
        except OSError as ex:
            log(f"{peer[0]}:{peer[1]} authenticated, upstream unreachable: {ex}")
            conn.close()
            return
        _tune(up)
        log(f"{peer[0]}:{peer[1]} authenticated, spliced to upstream")
        sent, recv = splice(conn, up)
        log(f"{peer[0]}:{peer[1]} closed after {time.time() - t0:.1f} s, "
            f"{sent / 1e6:.1f} MB in, {recv / 1e6:.1f} MB out")

    while True:
        conn, peer = srv.accept()
        if not pending.acquire(blocking=False):
            log(f"{peer[0]}:{peer[1]} dropped: {MAX_PENDING} handshakes already pending")
            conn.close()
            continue
        threading.Thread(target=handle, args=(conn, peer), daemon=True).start()


def connect(listen, remote, key, ready=None):
    srv = _listen(*listen)
    log(f"client gate on {listen[0]}:{listen[1]} -> remote gate {remote[0]}:{remote[1]}")
    if ready:
        ready.set()

    def handle(local, peer):
        t0 = time.time()
        _tune(local)
        try:
            out = socket.create_connection(remote, timeout=HANDSHAKE_TIMEOUT)
            _tune(out)
            client_handshake(out, key)
            out.settimeout(None)
        except (OSError, ConnectionError) as ex:
            log(f"local {peer[1]} -> {remote[0]}:{remote[1]} FAILED: {ex}")
            local.close()
            return
        log(f"local {peer[1]} -> {remote[0]}:{remote[1]} authenticated")
        sent, recv = splice(local, out)
        log(f"local {peer[1]} closed after {time.time() - t0:.1f} s, "
            f"{sent / 1e6:.1f} MB out, {recv / 1e6:.1f} MB back")

    while True:
        conn, peer = srv.accept()
        threading.Thread(target=handle, args=(conn, peer), daemon=True).start()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("keygen", "server", "client"))
    ap.add_argument("--key", required=True)
    ap.add_argument("--listen")
    ap.add_argument("--upstream")
    ap.add_argument("--remote")
    a = ap.parse_args()
    if a.mode == "keygen":
        keygen(a.key)
    elif a.mode == "server":
        serve(addr(a.listen), addr(a.upstream), load_key(a.key))
    else:
        connect(addr(a.listen), addr(a.remote), load_key(a.key))
