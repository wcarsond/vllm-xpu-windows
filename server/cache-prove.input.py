# cache-prove.input.py - prove cache.py keys on FULL context, not on the text.
#   run:  ..\.venv312\Scripts\python.exe cache-prove.input.py
# Carson's example: the same line repeated inside a conversation is NOT the same request (the context
# grows), but the same line sent as a standalone request IS. Three parts:
#   A. growing conversation, full-context key  -> 6 distinct keys, 0 hits   (correct: not the same question)
#   B. same six turns, NAIVE last-message-text key -> 1 key, would falsely hit 5x  (the trap we avoid)
#   C. identical standalone requests, full-context key -> 5 hits   (correct: genuinely the same)
import hashlib, json, tempfile
import cache

L = "and the question over and over again isn t the same question"
MODEL = "qwen3.5-27b"


def resp(txt):
    return json.dumps({"id": "x", "object": "chat.completion", "model": MODEL,
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": txt},
                                    "finish_reason": "stop"}]})


# ---- A: growing conversation, FULL-context key (what cache.py does) ----
db = cache.open_db(tempfile.mktemp(suffix=".db"))
keysA, hitsA, msgs = [], 0, []
for k in range(6):
    msgs = msgs + [{"role": "user", "content": L}]
    key = cache.request_key({"model": MODEL, "temperature": 0, "messages": list(msgs)})
    keysA.append(key)
    if cache.get(db, key) is not None:
        hitsA += 1
    else:
        cache.put(db, key, MODEL, resp("reply %d" % k), 3, "stop")
    msgs = msgs + [{"role": "assistant", "content": "reply %d" % k}]
distinctA = len(set(keysA))
print("A  growing conversation, FULL-context key (cache.py):")
print("     distinct keys: %d / 6    hits: %d      want: 6 distinct, 0 hits" % (distinctA, hitsA))

# ---- B: same six turns, NAIVE last-message-text key (the bug we DON'T do) ----
def text_key(messages):
    last = [m for m in messages if m["role"] == "user"][-1]["content"]
    return hashlib.sha256(last.encode()).hexdigest()

keysB, msgs = [], []
for k in range(6):
    msgs = msgs + [{"role": "user", "content": L}]
    keysB.append(text_key(msgs))
    msgs = msgs + [{"role": "assistant", "content": "reply %d" % k}]
distinctB = len(set(keysB))
false_hits = 6 - distinctB
print("B  same six turns, NAIVE text-only key (the trap):")
print("     distinct keys: %d / 6    would falsely HIT: %d times   <- why text-only is wrong" % (distinctB, false_hits))

# ---- C: identical standalone requests, FULL-context key ----
db2 = cache.open_db(tempfile.mktemp(suffix=".db"))
hitsC = 0
for k in range(6):
    key = cache.request_key({"model": MODEL, "temperature": 0, "messages": [{"role": "user", "content": L}]})
    if cache.get(db2, key) is not None:
        hitsC += 1
    else:
        cache.put(db2, key, MODEL, resp("the answer"), 2, "stop")
print("C  identical standalone requests, FULL-context key:")
print("     hits: %d / 6      want: 5 (first miss+store, then 5 hits)" % hitsC)

ok = (distinctA == 6 and hitsA == 0 and distinctB == 1 and hitsC == 5)
print()
print("PROVEN" if ok else "UNEXPECTED")
print("  - conversational repeats: 0 false hits  (context IS part of the key)")
print("  - the naive text-only key would have falsely hit %d times" % false_hits)
print("  - true identical repeats: %d hits  (the cache fires when it should)" % hitsC)
db.close(); db2.close()
raise SystemExit(0 if ok else 1)
