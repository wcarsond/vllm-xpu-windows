#pragma once

// Optional shared-key authentication for RPC connections.
//
// When GGML_RPC_KEY_FILE names a file holding a 32-byte key as 64 hex characters,
// every connection (client -> server, and the server-to-server comm link) opens
// with a mutual HMAC-SHA256 challenge-response before HELLO:
//
//   client -> server : "RPCAUTH1" | nonce_c (32)
//   server -> client : nonce_s (32) | HMAC(key, "server" | nonce_c | nonce_s)
//   client -> server : HMAC(key, "client" | nonce_s | nonce_c)
//   server -> client : 0x01
//
// Nothing else is read from an unauthenticated peer. After the handshake the
// connection carries plain RPC traffic: no encryption and no per-message cost.
// Without GGML_RPC_KEY_FILE the protocol is unchanged.

#include "transport.h"

enum rpc_auth_mode {
    RPC_AUTH_OFF,     // GGML_RPC_KEY_FILE not set
    RPC_AUTH_ON,      // key loaded
    RPC_AUTH_BAD_KEY, // GGML_RPC_KEY_FILE set but unusable: refuse to connect or serve
};

// reads GGML_RPC_KEY_FILE once and runs the SHA-256 self-test
rpc_auth_mode rpc_auth_init();

// both return true without touching the socket when auth is off
bool rpc_auth_client(const socket_ptr & sock);
bool rpc_auth_server(const socket_ptr & sock);
