# rpcauth: shared-key authentication for llama.cpp RPC

`ggml-rpc-server` has no authentication: anything that reaches its port can allocate on the GPU and run
graphs, and the RPC code has had memory-safety bugs in exactly the message parsing an attacker would hit.
rpcauth makes every connection prove a shared key before a single RPC byte is read, then gets out of the
way: no encryption, no per-message cost. Without `GGML_RPC_KEY_FILE` the protocol is unchanged.

Built 2026-10-25 on the ROG (RTX 3070) for the B60 + 3070 split. Carson's call was authentication only, no
encryption: at home the single-address firewall rule plus this is enough; in a data centre the card
network would get its own VLAN and this would be the second layer.

## Handshake

Before HELLO, when `GGML_RPC_KEY_FILE` names a file holding a 32-byte key as 64 hex characters:

```
client -> server : "RPCAUTH1" | nonce_c (32)
server -> client : nonce_s (32) | HMAC-SHA256(key, "server" | nonce_c | nonce_s)
client -> server : HMAC-SHA256(key, "client" | nonce_s | nonce_c)
server -> client : 0x01
```

- Mutual: the client also checks the server, so a fake worker is refused too. The labels differ, so one
  side's proof cannot be reflected back as the other's.
- The client speaks first. A client with a key against a server without one, or the reverse, fails fast
  with a clear message instead of hanging.
- 5 s receive timeout during the handshake (`socket_t::set_recv_timeout`), so a silent peer cannot pin the
  single-client server.
- SHA-256 and HMAC are self-tested at load against FIPS 180-2 "abc" and RFC 4231 case 2; a failure
  refuses to run. Nonces come from `BCryptGenRandom` / `/dev/urandom`.
- A set but unusable key file stops the server from starting rather than letting it run open.

## Two trees, one handshake

| folder | tree | RPC proto | hooks |
|---|---|---|---|
| `b11886/` | upstream release b11886 (2280f0fd16) | 8.0.1 | client connect, server accept, server start, and the server-to-server comm link (`comm_init`) |
| `carson-4fcdeee/` | Carson's vk-allreduce-fa @ 4fcdeee (upstream base 2145525a) | 7.0.0 | client connect, server accept, server start (that tree has no comm link) |

The handshake bytes are identical in both. The two protocol versions still cannot talk to each other, and
even at the same version two trees with different `ggml_op` numbering would mis-dispatch silently (see the
op-enum footnote in BATON-FINDINGS.md), so both ends of a pair come from one tree.

Files touched, all under `ggml/src/ggml-rpc/`: new `auth.cpp` and `auth.h`; `transport.h/.cpp`
(`set_recv_timeout`); `ggml-rpc.cpp` (the hooks); `CMakeLists.txt` (`auth.cpp`, and `bcrypt` on Windows).
The b11886 `auth.cpp` logs through that tree's `log.h`; the 4fcdeee one through `GGML_LOG_ERROR`, since
that tree has no `log.h`.

## Copy the files, do not git-apply

`<tree>/ggml-rpc/` holds **whole working-copy files**: the six files of that tree's `ggml/src/ggml-rpc/`
after the change. Copy them over the tree's `ggml/src/ggml-rpc/`. (The folder is flat rather than
`ggml/src/...` because this repo ignores every `src/`.)

The first handoff was a patch, and it cost an hour: it was produced by piping `git diff` through
PowerShell's `Out-File`, which re-joins every line with CRLF, so it arrived as CRLF whole-file hunks that
would not apply to an LF tree. If a patch is ever needed, write it with `git diff --output=<file>`, never
through a PowerShell pipeline.

## Results

- Auth matrix on b11886, 9 of 9 (`server/rpc/rog-rpcauth-test.*`): same key gets in; no key, a different
  key and the unpatched official client are refused; keyed client vs keyless server fails fast; a keyless
  pair works as before; a broken key file stops the server.
- Cost: none measurable. A/B with llama-bench, 5 interleaved rounds, stock keyless worker against patched
  keyed worker: dead heat at tg128 median 67.0 tok/s (`server/rpc/rpc-ab.*`). An earlier 40.9 tok/s
  baseline was a bad patch cable on the big PC, not the patch.
- Carson's tree: built Vulkan-side on the big PC and CUDA-side on the ROG; the his-tree worker refuses a
  proto-8 client with "RPC server version mismatch: 7.0.0" and a keyless client outright
  (`server/rpc/rog-rpc-server.carson.check.*`).

Before rpcauth there was `rpc-gate.py` (`server/rpc/rog-rpc-gate.*`), a Python proxy doing the same
handshake in front of a localhost-only worker. It worked but added about 0.5 ms per round trip on loopback,
so it was retired for the in-RPC version.

## Use

```
set GGML_RPC_KEY_FILE=C:\path\to\key        (both ends, same 64-hex-character key)
ggml-rpc-server -H 0.0.0.0 -p 47000 -d CUDA0 -c
llama-server ... --rpc 192.168.0.12:47000
```
