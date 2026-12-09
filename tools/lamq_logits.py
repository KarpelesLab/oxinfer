"""Logits of the LookAtMyQuant reference runtime (runtime_mlx, MLX) for oxinfer's comparison tools.

  lamq_logits.py REF_REPO MODEL_DIR passes IDS_FILE OUT.bin [STEP [EVERY]]
      teacher-forced in passes of STEP (8) tokens on one cache: the f32 logits after every
      EVERY (8) tokens (decode_kl --against)
  lamq_logits.py REF_REPO MODEL_DIR greedy IDS_FILE N_GEN OUT.bin
      the prompt in one prefill (chunks of 512, as lamq generate), then N_GEN greedy tokens: the
      logits of the prompt's last position and of every generated token (qwen_greedy_dump's
      format), the ids printed
  lamq_logits.py REF_REPO MODEL_DIR speed IDS_FILE N_GEN
      the reference's own greedy loop (stream_qwen4), timed: prefill seconds and decode tok/s
  [--router-mode M] anywhere after the command.

Run with `python -I`: the reference repository is put on sys.path explicitly.
"""
import sys

args = sys.argv[1:]
router = None
if "--router-mode" in args:
    i = args.index("--router-mode")
    router = args[i + 1]
    del args[i : i + 2]
ref, model_dir, cmd = args[0], args[1], args[2]
sys.path.insert(0, ref)

import numpy as np  # noqa: E402
import mlx.core as mx  # noqa: E402
from runtime_mlx.qwen4.model import Qwen4MLXModel  # noqa: E402

ids = [int(t) for t in open(args[3]).read().split()]
m = Qwen4MLXModel(model_dir, router_mode=router)
print(f"[lamq: router mode {m.active_router_mode}, {len(ids)} ids]", file=sys.stderr)
rows = []
if cmd == "passes":
    out = args[4]
    step = int(args[5]) if len(args) > 5 else 8
    every = int(args[6]) if len(args) > 6 else 8
    cache = m.make_cache(max_seq=len(ids) + 64)
    for i in range(0, len(ids) // every * every, step):
        part = np.array([ids[i : i + step]], dtype=np.int64)
        lg = m(mx.array(part, dtype=mx.int32), cache, ids_np=part, logits_mode="last")
        if (i + step) % every == 0:
            rows.append(np.array(lg[0, -1].astype(mx.float32)))
elif cmd == "greedy":
    import time

    n_gen, out = int(args[4]), args[5]
    cache = m.make_cache(max_seq=len(ids) + n_gen + 64)
    t0 = time.perf_counter()
    lg, _ = m.prefill(ids, cache, chunk=512)
    mx.eval(lg)
    t1 = time.perf_counter()
    gen = []
    for _ in range(n_gen + 1):
        row = np.array(lg[0, -1].astype(mx.float32))
        rows.append(row)
        nxt = int(row.argmax())
        gen.append(nxt)
        if len(gen) > n_gen:
            break
        step = np.array([[nxt]], dtype=np.int64)
        lg = m(mx.array(step, dtype=mx.int32), cache, ids_np=step)
    t2 = time.perf_counter()
    print(" ".join(str(t) for t in gen[:n_gen]))
    print(f"[prefill {len(ids)} tok in {t1 - t0:.2f}s | {n_gen} tokens in {t2 - t1:.2f}s = {n_gen / (t2 - t1):.1f} tok/s]", file=sys.stderr)
elif cmd == "speed":
    # The reference's own generation loop (stream_qwen4: greedy, argmax on the GPU), timed.
    from runtime_mlx.qwen4.model import stream_qwen4

    n_gen = int(args[4])
    st = {}
    toks = [t for chunk in stream_qwen4(m, ids, max_tokens=n_gen, temp=0.0, eos_ids={-1}, stats_out=st) for t in chunk]
    print(" ".join(str(t) for t in toks))
    print(
        f"[prefill {len(ids)} tok in {st['prompt_s']:.2f}s | {st['decode_tokens']} tokens in {st['rounds_s']:.2f}s = "
        f"{st['decode_tokens'] / st['rounds_s']:.1f} tok/s]",
        file=sys.stderr,
    )
    raise SystemExit(0)
else:
    raise SystemExit(f"unknown command {cmd}")
np.concatenate(rows).astype("<f4").tofile(out)
print(f"[{len(rows)} rows written to {out}]", file=sys.stderr)
