"""Low-latency TCP_NODELAY activation-only client for the ROG B60 MoE RPC daemon."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import threading

import numpy as np
import torch

MAGIC = b"RGATE1"
NONCE_LEN = 32
MAC_LEN = 32

CMD_EXEC = 1
CMD_PING = 2
CMD_STATS = 3
CMD_RESET_STATS = 4
CMD_EXEC_MULTI = 5


def _mac(key: bytes, label: bytes, a: bytes, b: bytes) -> bytes:
    return hmac.new(key, label + a + b, hashlib.sha256).digest()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if not r:
            raise ConnectionError("ROG MoE daemon closed connection")
        got += r
    return bytes(buf)


def _recv_into(sock: socket.socket, mv: memoryview, n: int) -> None:
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:n], n - got)
        if not r:
            raise ConnectionError("ROG MoE daemon closed connection")
        got += r


class RogMoEClient:
    """Thread-safe persistent TCP_NODELAY client sending only BF16 activations + IDs."""

    def __init__(
        self,
        endpoint: str,
        *,
        hidden_size: int = 5120,
        key_path: str | Path | None = None,
        timeout: float = 30.0,
    ) -> None:
        host, port_s = endpoint.rsplit(":", 1)
        self.host = host
        self.port = int(port_s)
        self.hidden_size = hidden_size
        self.timeout = timeout
        self._lock = threading.Lock()
        self._closed = False

        key: bytes | None = None
        if key_path:
            key = bytes.fromhex(Path(key_path).read_text(encoding="utf-8").strip())
            if len(key) != 32:
                raise ValueError("ROG RPC key must be 32 bytes (64 hex chars)")
        self._key = key

        self._sock = socket.create_connection((self.host, self.port), timeout=timeout)
        try:
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._handshake()
        except BaseException:
            self._sock.close()
            raise

        self._out_t = torch.empty((1, hidden_size), dtype=torch.uint16, device="cpu")
        self._out_mv = memoryview(self._out_t.numpy()).cast("B")
        self._ack_buf = bytearray(1)
        self._ack_mv = memoryview(self._ack_buf)
        self._send_buf = bytearray(524288 + 8192 * hidden_size * 2)
        self._send_mv = memoryview(self._send_buf)

    def _handshake(self) -> None:
        if self._key is None:
            self._sock.sendall(b"ROGNOK")
            if _recv_exact(self._sock, 6) != b"ROGACK":
                raise ConnectionError("ROG handshake failed")
            return
        hello = _recv_exact(self._sock, len(MAGIC) + NONCE_LEN)
        if hello[: len(MAGIC)] != MAGIC:
            raise ConnectionError("Remote endpoint is not an RGATE1 ROG MoE daemon")
        ns = hello[len(MAGIC) :]
        nc = secrets.token_bytes(NONCE_LEN)
        self._sock.sendall(nc + _mac(self._key, b"client", ns, nc))
        proof = _recv_exact(self._sock, MAC_LEN)
        if not hmac.compare_digest(proof, _mac(self._key, b"server", nc, ns)):
            raise ConnectionError("ROG MoE daemon failed mutual HMAC proof")

    def send_async(
        self,
        layer: int,
        eids: list[int],
        weights: list[float],
        host_inputs_cpu: torch.Tensor,
        *,
        next_layer: int = -1,
        next_eids: list[int] | None = None,
    ) -> int:
        """Write request frame into kernel socket buffer immediately (~10us, zero threads!)."""
        k = len(eids)
        nk = len(next_eids) if next_eids else 0
        if k == 0 and nk == 0:
            return -1

        struct.pack_into("<BHBhB", self._send_buf, 0, CMD_EXEC, layer, k, next_layer, nk)
        off = 7
        if k > 0:
            struct.pack_into(f"<{k}H", self._send_buf, off, *eids)
            off += k * 2
            struct.pack_into(f"<{k}f", self._send_buf, off, *weights)
            off += k * 4
        if nk > 0 and next_eids:
            struct.pack_into(f"<{nk}H", self._send_buf, off, *next_eids)
            off += nk * 2
        if k > 0:
            bf16_cpu = (
                host_inputs_cpu
                if host_inputs_cpu.dtype == torch.bfloat16
                else host_inputs_cpu.to(torch.bfloat16)
            ).contiguous()
            xb = self.hidden_size * 2
            self._send_mv[off : off + xb] = memoryview(bf16_cpu.view(torch.uint16).numpy()).cast("B")
            off += xb
        self._sock.sendall(self._send_mv[:off])
        return k

    def recv_into_mv(self, k: int, dst_mv: memoryview) -> bool:
        """Read pending BF16 response (10 KiB) directly into caller's pinned memoryview!"""
        if k < 0:
            return False
        if k > 0:
            _recv_into(self._sock, dst_mv, self.hidden_size * 2)
            return True
        _recv_into(self._sock, self._ack_mv, 1)
        return False

    def send_multi_async(
        self,
        layer: int,
        per_tok_eids: list[list[int]],
        per_tok_weights: list[list[float]],
        host_inputs_m_cpu: torch.Tensor,
    ) -> int:
        """Send M <= 4 tokens' Shard-2 MoE request in ONE zero-alloc TCP frame."""
        m_rows = len(per_tok_eids)
        tot_k = sum(len(r) for r in per_tok_eids)
        if tot_k == 0 or m_rows == 0:
            return -1
        struct.pack_into("<BHBhB", self._send_buf, 0, CMD_EXEC_MULTI, layer, m_rows if m_rows < 256 else 0, m_rows, 0)
        off = 7
        struct.pack_into(f"<{m_rows}B", self._send_buf, off, *(len(r) for r in per_tok_eids))
        off += m_rows
        flat_e = [e for r in per_tok_eids for e in r]
        flat_w = [w for r in per_tok_weights for w in r]
        struct.pack_into(f"<{tot_k}H", self._send_buf, off, *flat_e)
        off += tot_k * 2
        struct.pack_into(f"<{tot_k}f", self._send_buf, off, *flat_w)
        off += tot_k * 4
        bf16_cpu = (
            host_inputs_m_cpu
            if host_inputs_m_cpu.dtype == torch.bfloat16
            else host_inputs_m_cpu.to(torch.bfloat16)
        ).contiguous()
        xb = m_rows * self.hidden_size * 2
        self._send_mv[off : off + xb] = memoryview(bf16_cpu.view(torch.uint16).numpy()).cast("B")
        off += xb
        self._sock.sendall(self._send_mv[:off])
        return m_rows

    def recv_multi_into_mv(self, m_rows: int, dst_mv: memoryview) -> bool:
        if m_rows <= 0:
            return False
        _recv_into(self._sock, dst_mv, m_rows * self.hidden_size * 2)
        return True

    def recv_async(self, k: int) -> torch.Tensor:
        """Read pending BF16 response (10 KiB) for a prior send_async(k), returning float32."""
        if k < 0:
            return torch.zeros((1, self.hidden_size), dtype=torch.float32, device="cpu")
        if k > 0:
            _recv_into(self._sock, self._out_mv, self.hidden_size * 2)
            return self._out_t.view(torch.bfloat16).float()
        _recv_into(self._sock, self._ack_mv, 1)
        return torch.zeros((1, self.hidden_size), dtype=torch.float32, device="cpu")

    def execute(
        self,
        layer: int,
        eids: list[int],
        weights: list[float],
        host_inputs_cpu: torch.Tensor,
        *,
        next_layer: int = -1,
        next_eids: list[int] | None = None,
    ) -> torch.Tensor:
        with self._lock:
            k = self.send_async(
                layer, eids, weights, host_inputs_cpu, next_layer=next_layer, next_eids=next_eids
            )
            if k <= 0:
                return self.recv_async(k)
            return self.recv_async(k).clone()

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._sock.sendall(struct.pack("<BHBhB", CMD_STATS, 0, 0, -1, 0))
            (n,) = struct.unpack("<I", _recv_exact(self._sock, 4))
            return json.loads(_recv_exact(self._sock, n).decode("utf-8"))

    def reset_stats(self) -> None:
        with self._lock:
            self._sock.sendall(struct.pack("<BHBhB", CMD_RESET_STATS, 0, 0, -1, 0))
            _recv_exact(self._sock, 2)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass
