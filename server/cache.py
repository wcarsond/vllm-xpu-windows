# cache.py - a persistent, write-validated response cache for the vLLM router (port 11434).
# stdlib only (sqlite3, hashlib, json, time); nothing installed into the serving venv.
# Off unless the router passes enabled=True (the [router] cache flag). When off, this file is never imported-in.
#
# WHAT IT CACHES: a completed response to a DETERMINISTIC request (temperature == 0, single sample). The key is
#   the full request fingerprint (model + messages + every param that changes the output), so a hit is the
#   byte-for-byte same question - exact key, zero false hits, the well-defined straights. Fuzzy/semantic
#   matching (a tiny model judge) is a LATER tier, not this one.
# WHAT IT WON'T CACHE: temperature > 0, n > 1, errors, truncations (finish_reason != stop/eos), tool-call
#   responses (serving a cached tool call could re-fire a side effect - conservative v1), empty bodies.
# REVIEW/EXPIRY (the rot guard): entries carry created / last_hit / hits; sweep() drops old never-re-hit
#   entries, so the store is reviewed, not just grown.
# CONCURRENCY: one connection, single writer assumed (one editor). sqlite's own lock + timeout covers the
#   low-concurrency case; revisit if the router ever serves many clients at once.

import hashlib, json, sqlite3, time

# every param that changes a chat/completions output goes in the key; anything else is ignored
KEYED = ("model", "messages", "prompt", "temperature", "top_p", "top_k", "min_p", "max_tokens",
         "max_completion_tokens", "stop", "seed", "presence_penalty", "frequency_penalty",
         "repetition_penalty", "tools", "tool_choice", "response_format", "logit_bias", "n",
         "chat_template_kwargs", "guided_json", "guided_regex", "guided_choice")


def request_key(body):
    """A stable key for a cacheable request, or None if it must not be cached."""
    if not isinstance(body, dict):
        return None
    temp = body.get("temperature", None)
    # only deterministic requests. vLLM's default temp is 1.0; cache only an explicit 0.
    if temp is None or float(temp) != 0.0:
        return None
    if body.get("n", 1) not in (1, None):
        return None
    if not (body.get("messages") or body.get("prompt")):
        return None
    canon = {k: body[k] for k in KEYED if k in body}
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


SCHEMA = """
CREATE TABLE IF NOT EXISTS resp (
  k        TEXT PRIMARY KEY,
  model    TEXT,
  body     TEXT,              -- the full NON-streaming chat.completion JSON, served verbatim
  tokens   INTEGER,
  created  REAL,
  last_hit REAL,
  hits     INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS stat (name TEXT PRIMARY KEY, n INTEGER DEFAULT 0);
"""


def open_db(path):
    db = sqlite3.connect(path, timeout=5, check_same_thread=False)
    db.executescript(SCHEMA)
    db.commit()
    return db


def _bump(db, name, d=1):
    db.execute("INSERT INTO stat(name,n) VALUES(?,?) "
               "ON CONFLICT(name) DO UPDATE SET n=n+?", (name, d, d))


def get(db, k, model=None):
    """Stored response JSON string for k (records the hit), or None (records a miss).
    If `model` is given it MUST match the stored row's model - defense in depth so a Qwen answer can never be served
    to a Granite request even on a freak key collision (the model id is already part of the key, so this is belt +
    suspenders). A mismatch is treated as a miss and counted separately."""
    if not k:
        return None
    row = db.execute("SELECT body, model FROM resp WHERE k=?", (k,)).fetchone()
    if not row:
        _bump(db, "miss"); db.commit(); return None
    if model is not None and row[1] != model:
        _bump(db, "model_mismatch"); db.commit(); return None
    db.execute("UPDATE resp SET hits=hits+1, last_hit=? WHERE k=?", (time.time(), k))
    _bump(db, "hit"); db.commit()
    return row[0]


def put(db, k, model, resp_json, tokens, finish_reason, has_tool_calls=False):
    """Store ONLY a complete, non-error, non-tool-call text response. resp_json = full chat.completion JSON."""
    if not k or not resp_json:
        return
    if has_tool_calls:
        return  # don't cache a response that carries a tool call (could re-fire a side effect)
    if finish_reason not in ("stop", "eos", None):
        return  # "length" = truncation, anything else = partial/error; never cache a half answer
    now = time.time()
    db.execute(
        "INSERT OR REPLACE INTO resp(k,model,body,tokens,created,last_hit,hits) "
        "VALUES(?,?,?,?,?,?,COALESCE((SELECT hits FROM resp WHERE k=?),0))",
        (k, model, resp_json, tokens or 0, now, now, k))
    _bump(db, "put"); db.commit()


def sweep(db, max_age_days=30, min_hits=0):
    """Review/expiry: drop entries older than max_age_days that were re-hit <= min_hits times."""
    cut = time.time() - max_age_days * 86400
    n = db.execute("DELETE FROM resp WHERE created < ? AND hits <= ?", (cut, min_hits)).rowcount
    db.commit()
    return n


def stats(db):
    s = dict(db.execute("SELECT name,n FROM stat").fetchall())
    s["entries"] = db.execute("SELECT COUNT(*) FROM resp").fetchone()[0]
    h, m = s.get("hit", 0), s.get("miss", 0)
    s["hit_rate"] = round(h / (h + m), 4) if (h + m) else 0.0
    return s


# ---- streaming glue (the router streams SSE; the cache stores the non-streaming shape) ---------------

def assemble_stream(raw_sse_text):
    """Fold a streamed chat.completion (the upstream SSE text) into one non-streaming body + metadata.
    Returns (body_dict, finish_reason, has_tool_calls, tokens) or None if it can't be assembled cleanly."""
    text_parts, fr, tool = [], None, False
    cid = model = None
    usage = None
    for line in raw_sse_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            ch = json.loads(payload)
        except Exception:
            return None
        cid = cid or ch.get("id")
        model = model or ch.get("model")
        if ch.get("usage"):
            usage = ch["usage"]
        for c in ch.get("choices", []):
            d = c.get("delta") or {}
            if d.get("content"):
                text_parts.append(d["content"])
            if d.get("tool_calls"):
                tool = True
            if c.get("finish_reason"):
                fr = c["finish_reason"]
    if not text_parts and not tool:
        return None
    body = {
        "id": cid or "cached", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text_parts)},
                     "finish_reason": fr or "stop"}],
    }
    if usage:
        body["usage"] = usage
    tokens = (usage or {}).get("completion_tokens")
    return body, (fr or "stop"), tool, tokens


def as_sse(resp_json):
    """Re-emit a stored non-streaming response as a minimal valid SSE stream (role, one content chunk,
    finish, [DONE]). Clients accept the whole content in a single delta. Returns a bytes blob."""
    try:
        r = json.loads(resp_json)
    except Exception:
        return None
    cid = r.get("id", "cached")
    model = r.get("model")
    content = r["choices"][0]["message"].get("content", "")
    fr = r["choices"][0].get("finish_reason", "stop")
    base = {"id": cid, "object": "chat.completion.chunk", "model": model}

    def chunk(delta, finish=None):
        c = dict(base)
        c["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
        return "data: " + json.dumps(c, ensure_ascii=False) + "\n\n"

    out = chunk({"role": "assistant"}) + chunk({"content": content}) + chunk({}, fr) + "data: [DONE]\n\n"
    return out.encode("utf-8")
