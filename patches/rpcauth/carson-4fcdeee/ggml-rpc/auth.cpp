#include "auth.h"
#include "ggml-impl.h"

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#     define NOMINMAX
#  endif
#  include <windows.h>
#  include <bcrypt.h>
#else
#  include <cstdio>
#endif
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace {

typedef std::array<uint8_t, 32> digest_t;

static constexpr char     AUTH_MAGIC[8]   = { 'R', 'P', 'C', 'A', 'U', 'T', 'H', '1' };
static constexpr size_t   AUTH_NONCE_SIZE = 32;
static constexpr int      AUTH_TIMEOUT_MS = 5000;
static constexpr uint8_t  AUTH_OK         = 1;

struct sha256 {
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    uint8_t  buf[64];
    size_t   fill = 0;
    uint64_t len  = 0;

    static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i + 1] << 16 | (uint32_t)p[4*i + 2] << 8 | p[4*i + 3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = hh + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void * data, size_t n) {
        const uint8_t * p = (const uint8_t *)data;
        len += n;
        while (n > 0) {
            size_t take = std::min(n, sizeof(buf) - fill);
            memcpy(buf + fill, p, take);
            fill += take;
            p    += take;
            n    -= take;
            if (fill == sizeof(buf)) {
                block(buf);
                fill = 0;
            }
        }
    }

    digest_t finish() {
        const uint64_t bits = len * 8;
        const uint8_t pad = 0x80, zero = 0;
        update(&pad, 1);
        while (fill != 56) {
            update(&zero, 1);
        }
        uint8_t lenb[8];
        for (int i = 0; i < 8; i++) {
            lenb[i] = (uint8_t)(bits >> (56 - 8*i));
        }
        update(lenb, 8);
        digest_t out;
        for (int i = 0; i < 8; i++) {
            out[4*i] = (uint8_t)(h[i] >> 24); out[4*i + 1] = (uint8_t)(h[i] >> 16);
            out[4*i + 2] = (uint8_t)(h[i] >> 8); out[4*i + 3] = (uint8_t)h[i];
        }
        return out;
    }
};

struct hmac_sha256 {
    sha256  inner, outer;

    hmac_sha256(const uint8_t * key, size_t key_len) {
        uint8_t k[64] = {};
        if (key_len > sizeof(k)) {
            sha256 kh;
            kh.update(key, key_len);
            digest_t d = kh.finish();
            memcpy(k, d.data(), d.size());
        } else {
            memcpy(k, key, key_len);
        }
        uint8_t ipad[64], opad[64];
        for (int i = 0; i < 64; i++) {
            ipad[i] = k[i] ^ 0x36;
            opad[i] = k[i] ^ 0x5c;
        }
        inner.update(ipad, sizeof(ipad));
        outer.update(opad, sizeof(opad));
    }

    void update(const void * data, size_t n) { inner.update(data, n); }

    digest_t finish() {
        digest_t d = inner.finish();
        outer.update(d.data(), d.size());
        return outer.finish();
    }
};

static bool digest_equal(const uint8_t * a, const digest_t & b) {
    uint8_t diff = 0;
    for (size_t i = 0; i < b.size(); i++) {
        diff |= a[i] ^ b[i];
    }
    return diff == 0;
}

static digest_t proof(const digest_t & key, const char * label, const uint8_t * first, const uint8_t * second) {
    hmac_sha256 m(key.data(), key.size());
    m.update(label, strlen(label));
    m.update(first, AUTH_NONCE_SIZE);
    m.update(second, AUTH_NONCE_SIZE);
    return m.finish();
}

static bool random_bytes(uint8_t * out, size_t n) {
#ifdef _WIN32
    return BCryptGenRandom(nullptr, out, (ULONG)n, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
    FILE * f = fopen("/dev/urandom", "rb");
    if (f == nullptr) {
        return false;
    }
    size_t got = fread(out, 1, n, f);
    fclose(f);
    return got == n;
#endif
}

// SHA-256("abc") from FIPS 180-2 and HMAC-SHA256 test case 2 from RFC 4231
static bool self_test() {
    static const uint8_t abc[32] = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
    };
    static const uint8_t rfc4231_2[32] = {
        0x5b, 0xdc, 0xc1, 0x46, 0xbf, 0x60, 0x75, 0x4e, 0x6a, 0x04, 0x24, 0x26, 0x08, 0x95, 0x75, 0xc7,
        0x5a, 0x00, 0x3f, 0x08, 0x9d, 0x27, 0x39, 0x83, 0x9d, 0xec, 0x58, 0xb9, 0x64, 0xec, 0x38, 0x43,
    };
    sha256 s;
    s.update("abc", 3);
    hmac_sha256 m((const uint8_t *)"Jefe", 4);
    m.update("what do ya want for nothing?", 28);
    return digest_equal(abc, s.finish()) && digest_equal(rfc4231_2, m.finish());
}

static int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

struct auth_state {
    rpc_auth_mode mode = RPC_AUTH_OFF;
    digest_t      key  = {};
};

static const auth_state & get_state() {
    static const auth_state state = [] {
        auth_state s;
        const char * path = std::getenv("GGML_RPC_KEY_FILE");
        if (path == nullptr || path[0] == '\0') {
            return s;
        }
        s.mode = RPC_AUTH_BAD_KEY;
        if (!self_test()) {
            GGML_LOG_ERROR("RPC auth: SHA-256 self-test failed\n");
            return s;
        }
        std::ifstream f(path);
        if (!f) {
            GGML_LOG_ERROR("RPC auth: cannot read key file %s\n", path);
            return s;
        }
        std::string hex, tok;
        while (f >> tok) {
            hex += tok;
        }
        if (hex.size() != 2 * s.key.size()) {
            GGML_LOG_ERROR("RPC auth: %s must hold %zu hex characters\n", path, 2 * s.key.size());
            return s;
        }
        for (size_t i = 0; i < s.key.size(); i++) {
            int hi = hex_value(hex[2*i]);
            int lo = hex_value(hex[2*i + 1]);
            if (hi < 0 || lo < 0) {
                GGML_LOG_ERROR("RPC auth: %s is not hex\n", path);
                return s;
            }
            s.key[i] = (uint8_t)(hi << 4 | lo);
        }
        s.mode = RPC_AUTH_ON;
        return s;
    }();
    return state;
}

} // namespace

rpc_auth_mode rpc_auth_init() {
    return get_state().mode;
}

bool rpc_auth_client(const socket_ptr & sock) {
    const auth_state & s = get_state();
    if (s.mode == RPC_AUTH_OFF) {
        return true;
    }
    if (s.mode != RPC_AUTH_ON) {
        return false;
    }
    uint8_t hello[sizeof(AUTH_MAGIC) + AUTH_NONCE_SIZE];
    memcpy(hello, AUTH_MAGIC, sizeof(AUTH_MAGIC));
    const uint8_t * nonce_c = hello + sizeof(AUTH_MAGIC);
    if (!random_bytes(hello + sizeof(AUTH_MAGIC), AUTH_NONCE_SIZE)) {
        GGML_LOG_ERROR("RPC auth: no random source\n");
        return false;
    }
    sock->set_recv_timeout(AUTH_TIMEOUT_MS);
    bool ok = false;
    uint8_t reply[AUTH_NONCE_SIZE + 32];
    uint8_t verdict = 0;
    if (!sock->send_data(hello, sizeof(hello)) || !sock->flush() || !sock->recv_data(reply, sizeof(reply))) {
        GGML_LOG_ERROR("RPC auth: server did not answer the challenge (is it running with GGML_RPC_KEY_FILE?)\n");
    } else if (!digest_equal(reply + AUTH_NONCE_SIZE, proof(s.key, "server", nonce_c, reply))) {
        GGML_LOG_ERROR("RPC auth: server failed to prove the key\n");
    } else {
        digest_t mine = proof(s.key, "client", reply, nonce_c);
        if (!sock->send_data(mine.data(), mine.size()) || !sock->flush() ||
            !sock->recv_data(&verdict, 1) || verdict != AUTH_OK) {
            GGML_LOG_ERROR("RPC auth: server rejected our key\n");
        } else {
            ok = true;
        }
    }
    sock->set_recv_timeout(0);
    return ok;
}

bool rpc_auth_server(const socket_ptr & sock) {
    const auth_state & s = get_state();
    if (s.mode == RPC_AUTH_OFF) {
        return true;
    }
    if (s.mode != RPC_AUTH_ON) {
        return false;
    }
    sock->set_recv_timeout(AUTH_TIMEOUT_MS);
    bool ok = false;
    char magic[sizeof(AUTH_MAGIC)];
    uint8_t nonce_c[AUTH_NONCE_SIZE];
    uint8_t reply[AUTH_NONCE_SIZE + 32];
    uint8_t theirs[32];
    // the magic is read on its own so a client without a key (whose first bytes are a
    // HELLO command) is turned away at once instead of after the timeout
    if (sock->recv_data(magic, sizeof(magic)) && memcmp(magic, AUTH_MAGIC, sizeof(magic)) == 0 &&
        sock->recv_data(nonce_c, sizeof(nonce_c)) && random_bytes(reply, AUTH_NONCE_SIZE)) {
        digest_t mine = proof(s.key, "server", nonce_c, reply);
        memcpy(reply + AUTH_NONCE_SIZE, mine.data(), mine.size());
        if (sock->send_data(reply, sizeof(reply)) && sock->flush() && sock->recv_data(theirs, sizeof(theirs)) &&
            digest_equal(theirs, proof(s.key, "client", reply, nonce_c))) {
            ok = sock->send_data(&AUTH_OK, 1) && sock->flush();
        }
    }
    sock->set_recv_timeout(0);
    return ok;
}
