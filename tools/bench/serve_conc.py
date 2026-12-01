#!/usr/bin/env python3
"""N streamed /v1/chat/completions requests at once on a running server (oxinfer serve, or
llama-server), greedy: the aggregate rate (generated tokens / wall time from sending the requests,
the prompts' time included), the time to the first token and each stream's rate after it.

  tools/bench/serve_conc.py --url http://127.0.0.1:8080 --model ID --n 1,2,4,8 --max-tokens 128 \\
      [--prompt-set short|mixed] [--reps 2] [--tag T] [--same-tag] [--dump DIR] [--extra JSON]

`short`: a question of about 80 tokens per request (decode-bound). `mixed`: a document of a
different length for each request (from corpus.txt, about 600 to 8500 tokens) before the question.
The prompts carry `--tag` and the repetition, so that no run finds another's in a prompt cache
(`--same-tag`: the same prompts every repetition). One line per (N, repetition), with a hash of
each reply's text; `--dump DIR` writes the replies, to compare two builds' output.
"""
import argparse, hashlib, http.client, json, os, threading, time, urllib.parse

TOPICS = [
    "the history of the lighthouse at Alexandria",
    "how a four-stroke engine works",
    "why the sky is blue and sunsets are red",
    "the rules of the game of Go",
    "how bread rises when it is baked",
    "the life cycle of a star like the Sun",
    "how a compiler turns source code into machine code",
    "the causes of the tides",
]

def corpus():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "corpus.txt")) as f:
        return f.read()

def prompts(kind, tag):
    out = []
    if kind == "short":
        for i, t in enumerate(TOPICS):
            out.append(f"Request {tag}-{i}. Write a detailed essay of at least 400 words about {t}. "
                       "Explain the background first, then the main points one by one, and finish with a summary.")
    else:  # mixed: a context of a different length for each request
        text = corpus() * 3
        sizes = [1800, 14000, 3600, 28000, 7000, 21000, 5400, 10500]
        for i, (t, n) in enumerate(zip(TOPICS, sizes)):
            off = (i * 977) % 2000
            out.append(f"Request {tag}-{i}. Here is a document:\n\n{text[off:off + n]}\n\n"
                       f"Ignore the document's subject and write a detailed essay about {t}.")
    return out

def one(url, model, prompt, max_tokens, res, i, barrier, extra):
    u = urllib.parse.urlparse(url)
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
            "temperature": 0, "max_tokens": max_tokens, "seed": 1,
            "stream_options": {"include_usage": True}}
    body.update(extra)
    data = json.dumps(body)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
    barrier.wait()
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
    r = conn.getresponse()
    first = last = None
    text = []
    usage = None
    nchunks = 0
    buf = b""
    while True:
        chunk = r.read1(65536)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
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
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    nchunks += 1
                    text.append(s)
    t1 = time.perf_counter()
    conn.close()
    res[i] = dict(t0=t0, first=first, last=last, end=t1, text="".join(text), usage=usage or {}, chunks=nchunks,
                  status=r.status)

def run(url, model, ps, max_tokens, extra):
    n = len(ps)
    res = [None] * n
    barrier = threading.Barrier(n + 1)
    th = [threading.Thread(target=one, args=(url, model, p, max_tokens, res, i, barrier, extra)) for i, p in enumerate(ps)]
    for t in th:
        t.start()
    barrier.wait()
    w0 = time.perf_counter()
    for t in th:
        t.join()
    w1 = time.perf_counter()
    return res, w1 - w0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="m")
    ap.add_argument("--n", default="1,2,4,8")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prompt-set", default="short")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="a")
    ap.add_argument("--same-tag", action="store_true", help="the same prompts every rep (prompt caches hit)")
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--dump")
    a = ap.parse_args()
    extra = json.loads(a.extra)
    for n in [int(x) for x in a.n.split(",")]:
        for rep in range(a.reps):
            tag = a.tag if a.same_tag else f"{a.tag}{n}r{rep}"
            ps = prompts(a.prompt_set, tag)[:n]
            res, wall = run(a.url, a.model, ps, a.max_tokens, extra)
            toks = [r["usage"].get("completion_tokens", r["chunks"]) for r in res]
            ptoks = [r["usage"].get("prompt_tokens", 0) for r in res]
            ttft = sorted(r["first"] - r["t0"] for r in res if r["first"])
            rates = [(t - 1) / (r["last"] - r["first"]) for r, t in zip(res, toks) if r["first"] and r["last"] > r["first"]]
            agg = sum(toks) / wall
            h = [hashlib.sha1(r["text"].encode()).hexdigest()[:8] for r in res]
            print(f"N={n} rep={rep} agg={agg:.1f} tok/s wall={wall:.2f}s gen={sum(toks)} prompt={sum(ptoks)} "
                  f"ttft p50={ttft[len(ttft)//2]:.3f} max={ttft[-1]:.3f} stream={sum(rates)/max(1,len(rates)):.1f} tok/s "
                  f"hash={','.join(h)}", flush=True)
            if a.dump:
                os.makedirs(a.dump, exist_ok=True)
                for i, r in enumerate(res):
                    with open(os.path.join(a.dump, f"n{n}_r{rep}_{i}.txt"), "w") as f:
                        f.write(r["text"])

if __name__ == "__main__":
    main()
