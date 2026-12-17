#!/usr/bin/env python3
"""A burst of N streamed /v1/chat/completions requests sent together to a running server
(oxinfer serve), greedy: when each first token came (min / median / max), the rate in all, and
whether every reply is the text its request gets alone.

  tools/bench/serve_burst.py --url http://127.0.0.1:8080 --model m --n 8,16,24 \\
      --kind identical|shared|distinct|essay --tokens 100|2000 --max-tokens 64 --ref DIR [--alone]

`identical`: the same conversation N times. `shared`: one system prompt of about `--tokens`
tokens, a different question each. `distinct`: no system prompt, a different user message of
about `--tokens` tokens each, different from its first word on. `essay`: a different request
for an essay each, about 30 tokens (a run bound by decoding: `--max-tokens 128`).

`--alone` sends the prompts one after the other instead and writes each reply to `--ref DIR`
(named by the prompt's hash); without it the burst's replies are compared with the files there.
Run `--alone` on a server of its own: a reply alone is the reply of a session that held nothing.
"""
import argparse, hashlib, http.client, json, os, threading, time, urllib.parse

TOPICS = [
    "the lighthouse at Alexandria", "a four-stroke engine", "why the sky is blue", "the game of Go",
    "how bread rises", "the life of a star", "how a compiler works", "the tides",
    "the printing press", "how vaccines work", "the Roman aqueducts", "a suspension bridge",
    "the water cycle", "how a transistor works", "the silk road", "plate tectonics",
    "the honey bee's dance", "how sourdough keeps", "a sailing ship tacking", "the phases of the Moon",
    "how paper is made", "the steam locomotive", "why leaves turn red", "the abacus",
]
WORDS = ["Amber", "Birch", "Cedar", "Delta", "Ember", "Fjord", "Grove", "Heron", "Islet", "Jetty", "Knoll", "Larch",
         "Marsh", "North", "Ochre", "Pearl", "Quartz", "Ridge", "Slate", "Thorn", "Umber", "Vale", "Wharf", "Yarrow"]


def words():
    """Plain words of the corpus, the first 400 different ones."""
    here = os.path.dirname(os.path.abspath(__file__))
    seen = []
    with open(os.path.join(here, "corpus.txt")) as f:
        for w in f.read().split():
            if w.isalpha() and w.islower() and 3 <= len(w) <= 9 and w not in seen:
                seen.append(w)
                if len(seen) == 400:
                    break
    return seen


def notes(tokens, seed):
    """About `tokens` tokens of words, the same for a seed (a word is about 1.2 tokens)."""
    ws, x, out = words(), 12345 + 7919 * seed, []
    for i in range(int(tokens / 1.2)):
        x = (x * 1103515245 + 12345) % (1 << 31)
        out.append(ws[(x >> 8) % len(ws)] + ("." if i % 11 == 10 else ""))
    return " ".join(out)


def conversations(kind, tokens, n, tag):
    """N lists of messages."""
    out = []
    for i in range(n):
        q = f"In three sentences, what matters most about {TOPICS[i % len(TOPICS)]}?"
        if kind == "essay":
            out.append([{"role": "user", "content": f"Write a detailed essay of at least 400 words about "
                         f"{TOPICS[i % len(TOPICS)]}. Explain the background first, then the main points one by "
                         "one, and finish with a summary."}])
        elif kind == "identical":
            out.append([{"role": "system", "content": f"Run {tag}. You answer briefly. Notes:\n{notes(tokens, 0)}"},
                        {"role": "user", "content": f"In three sentences, what matters most about {TOPICS[0]}?"}])
        elif kind == "shared":
            out.append([{"role": "system", "content": f"Run {tag}. You answer briefly. Notes:\n{notes(tokens, 0)}"},
                        {"role": "user", "content": q}])
        else:
            out.append([{"role": "user", "content": f"{WORDS[i % len(WORDS)]} {tag}-{i}. Notes:\n{notes(tokens, i + 1)}\n\n{q}"}])
    return out


def key(messages):
    return hashlib.sha1(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:16]


def one(url, model, messages, max_tokens, res, i, barrier, extra):
    u = urllib.parse.urlparse(url)
    body = {"model": model, "messages": messages, "stream": True, "temperature": 0, "max_tokens": max_tokens,
            "seed": 1, "stream_options": {"include_usage": True}}
    body.update(extra)
    data = json.dumps(body)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
    if barrier:
        barrier.wait()
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
    r = conn.getresponse()
    first = last = None
    text, usage, timings, buf = [], {}, None, b""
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
            if j.get("timings"):
                timings = j["timings"]
            for c in j.get("choices", []):
                d = c.get("delta", {})
                s = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if s:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(s)
    conn.close()
    res[i] = dict(t0=t0, first=first, last=last, end=time.perf_counter(), text="".join(text), usage=usage,
                  timings=timings, status=r.status)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="m")
    ap.add_argument("--n", default="8,16,24")
    ap.add_argument("--kind", default="distinct", choices=["identical", "shared", "distinct", "essay"])
    ap.add_argument("--tokens", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--tag", default="a")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--alone", action="store_true")
    ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    extra = json.loads(a.extra)
    os.makedirs(a.ref, exist_ok=True)
    for n in [int(x) for x in a.n.split(",")]:
        # (The same conversations at every count: a tag of the count's own would make the
        # references of one count useless to the next.)
        convs = conversations(a.kind, a.tokens, n, a.tag)
        res = [None] * n
        if a.alone:
            w0 = time.perf_counter()
            done = {}
            for i, m in enumerate(convs):
                if key(m) in done:
                    res[i] = done[key(m)]
                    continue
                one(a.url, a.model, m, a.max_tokens, res, i, None, extra)
                done[key(m)] = res[i]
                with open(os.path.join(a.ref, key(m) + ".txt"), "w") as f:
                    f.write(res[i]["text"])
            wall = time.perf_counter() - w0
            same = "written"
        else:
            barrier = threading.Barrier(n + 1)
            th = [threading.Thread(target=one, args=(a.url, a.model, m, a.max_tokens, res, i, barrier, extra))
                  for i, m in enumerate(convs)]
            for t in th:
                t.start()
            barrier.wait()
            w0 = time.perf_counter()
            for t in th:
                t.join()
            wall = time.perf_counter() - w0
            ok = miss = 0
            for m, r in zip(convs, res):
                p = os.path.join(a.ref, key(m) + ".txt")
                if not os.path.exists(p):
                    miss += 1
                elif open(p).read() == r["text"]:
                    ok += 1
                else:
                    want, got = open(p).read(), r["text"]
                    at = next((j for j, (x, y) in enumerate(zip(want, got)) if x != y), min(len(want), len(got)))
                    print(f"  request {convs.index(m)} differs from its reply alone at character {at} of "
                          f"{len(want)}: alone {want[at:at + 40]!r}, here {got[at:at + 40]!r}", flush=True)
            same = f"{ok}/{n - miss}" + (f" ({miss} without a reference)" if miss else "")
        toks = [r["usage"].get("completion_tokens", 0) for r in res]
        ptoks = [r["usage"].get("prompt_tokens", 0) for r in res]
        ttft = sorted(r["first"] - r["t0"] for r in res if r["first"])
        bad = [r["status"] for r in res if r["status"] != 200]
        each = sorted((t - 1) / (r["last"] - r["first"]) for r, t in zip(res, toks) if r["first"] and r["last"] > r["first"])
        each = f" ({each[0]:.1f} to {each[-1]:.1f} each)" if each else ""
        print(f"{a.kind} ~{a.tokens} N={n}{' alone' if a.alone else ''}: first token min {ttft[0]:.2f} "
              f"median {ttft[len(ttft) // 2]:.2f} max {ttft[-1]:.2f} s; {sum(toks) / wall:.1f} tok/s in all{each} "
              f"({sum(toks)} tokens in {wall:.2f} s); prompt tokens {min(ptoks)} to {max(ptoks)}; "
              f"replies equal to alone: {same}{' ; statuses ' + str(bad) if bad else ''}", flush=True)


if __name__ == "__main__":
    main()
