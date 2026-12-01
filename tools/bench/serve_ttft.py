#!/usr/bin/env python3
"""Time to the first token of one streamed chat request at a time on a running server with its
model loaded (oxinfer serve, or llama-server), a new connection per request:

  tools/bench/serve_ttft.py --url http://127.0.0.1:8080 [--model ID] [--reps 5] [--tag T]

  new:    a question never seen (after whatever the template puts before it, which is cached)
  again:  the same request sent again (all of the prompt but its last token is cached)
  next:   the conversation's next turn (the reply and a short user message are new)
  long:   a new question after a document of about 3500 tokens (corpus.txt)

Per kind, the median (and range) in ms from sending the request to the response headers, to the
first server-sent event and to the first token, then the ms per token streamed after it.
"""
import argparse, http.client, json, os, time, urllib.parse

def corpus():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus.txt")) as f:
        return f.read()

def ask(url, model, messages, max_tokens=24):
    u = urllib.parse.urlparse(url)
    body = json.dumps({"model": model, "messages": messages, "stream": True, "temperature": 0,
                       "max_tokens": max_tokens, "stream_options": {"include_usage": True}})
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = conn.getresponse()
    th = time.perf_counter()
    te = tf = tl = None
    text, n, usage = [], 0, {}
    buf = b""
    while True:
        chunk = r.read1(65536)
        if not chunk:
            break
        now = time.perf_counter()
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if not line.startswith(b"data:"):
                continue
            if te is None:
                te = now
            p = line[5:].strip()
            if p == b"[DONE]":
                continue
            j = json.loads(p)
            if j.get("usage"):
                usage = j["usage"]
            for c in j.get("choices", []):
                d = c.get("delta", {})
                s = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if s:
                    if tf is None:
                        tf = now
                    tl = now
                    n += 1
                    text.append(s)
    conn.close()
    per = (tl - tf) / (n - 1) * 1e3 if n > 1 else 0.0
    return dict(headers=(th - t0) * 1e3, event=(te - t0) * 1e3, first=(tf - t0) * 1e3, per=per,
                text="".join(text), usage=usage)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="m")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tag", default="t")
    a = ap.parse_args()
    doc = corpus()[:12000]
    rows = {"new": [], "again": [], "next": [], "long": []}
    toks = {}
    for i in range(a.reps):
        m = [{"role": "user", "content": f"Question {a.tag}{i}: explain in two sentences why the sea is salty."}]
        r = ask(a.url, a.model, m)
        rows["new"].append(r); toks["new"] = r["usage"]
        r2 = ask(a.url, a.model, m)
        rows["again"].append(r2); toks["again"] = r2["usage"]
        m2 = m + [{"role": "assistant", "content": r2["text"]}, {"role": "user", "content": "And why are lakes not?"}]
        r3 = ask(a.url, a.model, m2)
        rows["next"].append(r3); toks["next"] = r3["usage"]
        m3 = [{"role": "user", "content": f"Document {a.tag}{i}:\n\n{doc}\n\nSummarize the document in two sentences."}]
        r4 = ask(a.url, a.model, m3)
        rows["long"].append(r4); toks["long"] = r4["usage"]
    for k, rs in rows.items():
        def rng(f):
            v = sorted(r[f] for r in rs)
            return f"{v[len(v)//2]:.1f} ({v[0]:.1f}-{v[-1]:.1f})"
        u = toks[k]
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", "?")
        print(f"{k:6} prompt={u.get('prompt_tokens','?')} cached={cached}: headers {rng('headers')} ms, first event {rng('event')} ms, "
              f"first token {rng('first')} ms, then {rng('per')} ms/token")

if __name__ == "__main__":
    main()
