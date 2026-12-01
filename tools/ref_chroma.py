#!/usr/bin/env python3
"""Reference outputs for Chroma (lodestones/Chroma1-HD), to compare with `OXINFER_FLUX_DUMP`.

Runs diffusers' ChromaPipeline components stage by stage in float32 on the CPU, so each part of
oxinfer can be checked on identical inputs. MODEL is the diffusers folder (the oxinfer hub cache
copy works: ~/.cache/oxinfer/hub/lodestones--Chroma1-HD); OUT a scratch directory.

  # 1. the initial noise (writes latents_in.bin, which oxinfer reads back)
  python tools/ref_chroma.py MODEL OUT --stage inputs --size 256x256
  # 2. oxinfer, dumping its stages into OUT
  OXINFER_FLUX_DUMP=OUT oxinfer --model MODEL --device cpu -p "..." --negative "..." \\
      --size 256x256 --steps 4 --guidance 3 -o out.png
  # 3. the reference stages (each loads only what it needs)
  python tools/ref_chroma.py MODEL OUT --stage text -p "..." --negative "..."
  python tools/ref_chroma.py MODEL OUT --stage transformer --size 256x256 --steps 4
  python tools/ref_chroma.py MODEL OUT --stage pipeline -p "..." --negative "..." --size 256x256 --steps 4 --guidance 3
  python tools/ref_chroma.py --compare OUT

The transformer stage reads oxinfer's own text states and masks (t5.bin, t5_mask.bin, t5_neg.bin,
t5_neg_mask.bin), so it isolates the transformer: the approximator's output, the activations
after the first double block and after the last block, and the velocities of the first step for
the prompt and the negative prompt (`--step N`: of step N, from oxinfer's latents_stepN.bin, which
checks the other timesteps without the drift of the steps before; run oxinfer with
OXINFER_FLUX_DUMP_STEP=N for that step's stages). The pipeline stage runs ChromaPipeline end to end from the
same noise and also decodes oxinfer's final latents with diffusers' VAE.
"""
import argparse, os
import numpy as np


def save(path, t):
    np.asarray(t, dtype=np.float32).tofile(path)


def load(path):
    return np.fromfile(path, dtype=np.float32)


def stats(name, a, b):
    if a.shape != b.shape:
        return f"{name:34s} shape {a.shape} vs {b.shape}"
    d = np.abs(a - b)
    rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)
    return f"{name:34s} max|diff| {d.max():.4g} (max|ref| {np.abs(b).max():.4g})  rel L2 {rel:.3e}"


def psnr(a, b):
    pa = np.round(np.clip((a + 1) / 2, 0, 1) * 255)
    pb = np.round(np.clip((b + 1) / 2, 0, 1) * 255)
    mse = np.mean((pa - pb) ** 2)
    return 10 * np.log10(255 ** 2 / max(mse, 1e-12))


PAIRS = [("t5.bin", "ref_t5.bin"), ("t5_mask.bin", "ref_t5_mask.bin"), ("t5_neg.bin", "ref_t5_neg.bin"),
         ("t5_neg_mask.bin", "ref_t5_neg_mask.bin"), ("approximator0.bin", "ref_approximator0.bin"),
         ("double0_img.bin", "ref_double0_img.bin"), ("double0_txt.bin", "ref_double0_txt.bin"),
         ("last_block_img.bin", "ref_last_block_img.bin")]
for i in range(1, 64):
    PAIRS += [(f"approximator{i}.bin", f"ref_approximator{i}.bin")]
    PAIRS += [(f"{n}_step{i}.bin", f"ref_{n}_step{i}.bin") for n in ("double0_img", "double0_txt", "last_block_img")]
PAIRS += [(f"noise_pred{i}_{w}.bin", f"ref_noise_pred{i}_{w}.bin") for i in range(64) for w in ("cond", "uncond")]
PAIRS += [("latents_out.bin", "ref_latents_out.bin"), ("image.bin", "ref_decode_ours.bin"), ("image.bin", "ref_image.bin")]


def compare(out):
    for ours, ref in PAIRS:
        pa, pb = os.path.join(out, ours), os.path.join(out, ref)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        a, b = load(pa), load(pb)
        line = stats(f"{ours} / {ref[4:]}", a, b)
        if ours == "image.bin" and a.shape == b.shape:
            line += f"  PSNR {psnr(a, b):.1f} dB (8-bit)"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--stage", choices=["inputs", "text", "transformer", "pipeline"])
    ap.add_argument("-p", "--prompt", default="")
    ap.add_argument("--negative", default="")
    ap.add_argument("--size", type=lambda s: tuple(int(x) for x in s.split("x")), default=(1024, 1024))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--seq", type=int, default=512, help="T5 max_sequence_length")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--step", type=int, default=0, help="transformer stage: the step whose input (latents_stepN.bin) "
                    "and timestep are used")
    ap.add_argument("--transformer", help="a GGUF transformer (transformer stage), loaded with diffusers' GGUF support")
    ap.add_argument("--compare", metavar="DIR")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)

    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    P = lambda n: os.path.join(a.out, n)
    w, h = a.size[0] // 16 * 16, a.size[1] // 16 * 16
    lh, lw = 2 * (h // 16), 2 * (w // 16)
    f32 = torch.float32

    if a.stage == "inputs":
        g = torch.Generator().manual_seed(a.seed)
        noise = torch.randn((1, 16, lh, lw), generator=g)
        save(P("latents_in.bin"), noise[0].numpy())
        print(f"output {w}x{h}, noise {tuple(noise.shape)}")
        return

    from diffusers import ChromaPipeline

    def text_states(pipe, prompt):
        # ChromaPipeline._get_t5_prompt_embeds: the states and the transformer's text mask.
        ids = pipe.tokenizer([prompt], padding="max_length", max_length=a.seq, truncation=True, return_tensors="pt")
        n = int(ids.attention_mask.sum())
        print(f"t5 ids ({n} tokens)", ids.input_ids[0, :min(n + 1, 24)].tolist())
        emb, mask = pipe._get_t5_prompt_embeds(prompt=prompt, max_sequence_length=a.seq, device="cpu")
        return emb, mask

    if a.stage == "text":
        from transformers import AutoTokenizer, T5EncoderModel
        tok = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
        te = T5EncoderModel.from_pretrained(a.model, subfolder="text_encoder", torch_dtype=f32).eval()
        pipe = ChromaPipeline(scheduler=None, vae=None, text_encoder=te, tokenizer=tok, transformer=None)
        for name, prompt in (("t5", a.prompt), ("t5_neg", a.negative)):
            emb, mask = text_states(pipe, prompt)
            save(P(f"ref_{name}.bin"), emb[0].float().numpy())
            save(P(f"ref_{name}_mask.bin"), mask[0].float().numpy())
        return

    from diffusers import ChromaTransformer2DModel, FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.chroma.pipeline_chroma import calculate_shift, retrieve_timesteps

    def timesteps(sched, n_img):
        sig = np.linspace(1.0, 1 / a.steps, a.steps)
        mu = calculate_shift(n_img, sched.config.get("base_image_seq_len", 256), sched.config.get("max_image_seq_len", 4096),
                             sched.config.get("base_shift", 0.5), sched.config.get("max_shift", 1.15))
        ts, _ = retrieve_timesteps(sched, a.steps, "cpu", sigmas=sig, mu=mu)
        return ts

    noise = torch.from_numpy(load(P("latents_in.bin")).reshape(1, 16, lh, lw))
    packed = ChromaPipeline._pack_latents(noise, 1, 16, lh, lw)
    n_img = packed.shape[1]

    if a.stage == "transformer":
        if a.transformer:
            # A GGUF transformer through diffusers' GGUF loader (needs the `gguf` package).
            from diffusers import GGUFQuantizationConfig
            tr = ChromaTransformer2DModel.from_single_file(
                a.transformer, quantization_config=GGUFQuantizationConfig(compute_dtype=f32), torch_dtype=f32,
                config=a.model, subfolder="transformer").eval()
        else:
            tr = ChromaTransformer2DModel.from_pretrained(a.model, subfolder="transformer", torch_dtype=f32).eval()
        sched = FlowMatchEulerDiscreteScheduler.from_pretrained(a.model, subfolder="scheduler")
        ts = timesteps(sched, n_img)
        print("sigmas", [round(float(s), 6) for s in sched.sigmas[:6]], f"... timestep {a.step}:", float(ts[a.step]))
        img_ids = ChromaPipeline._prepare_latent_image_ids(1, lh // 2, lw // 2, "cpu", f32)
        txt_ids = torch.zeros(a.seq, 3)
        grabbed = {}
        hooks = [
            tr.distilled_guidance_layer.register_forward_hook(lambda m, i, o: grabbed.__setitem__("approximator0", o[0])),
            tr.transformer_blocks[0].register_forward_hook(
                lambda m, i, o: grabbed.update(double0_txt=o[0][0], double0_img=o[1][0])),
            tr.single_transformer_blocks[-1].register_forward_hook(
                lambda m, i, o: grabbed.__setitem__("last_block_img", o[0, a.seq:])),
        ]
        for which, name in (("cond", "t5"), ("uncond", "t5_neg")):
            if not os.path.exists(P(f"{name}.bin")):
                continue
            emb = torch.from_numpy(load(P(f"{name}.bin")).reshape(1, a.seq, -1))
            # The pipeline's mask: float text mask (the text encoder's dtype), image tokens appended.
            tmask = torch.from_numpy(load(P(f"{name}_mask.bin")).reshape(1, a.seq)).to(f32)
            mask = ChromaPipeline._prepare_attention_mask(None, batch_size=1, sequence_length=n_img, dtype=f32,
                                                          attention_mask=tmask)
            print(which, "mask dtype", mask.dtype, "kept text tokens", int(tmask.sum()))
            t = ts[a.step].expand(1).to(f32)
            x = packed
            if a.step > 0:
                x = torch.from_numpy(load(P(f"latents_step{a.step}.bin")).reshape(1, n_img, 64))
            out = tr(hidden_states=x, timestep=t / 1000, encoder_hidden_states=emb, txt_ids=txt_ids,
                     img_ids=img_ids, attention_mask=mask, return_dict=False)[0]
            save(P(f"ref_noise_pred{a.step}_{which}.bin"), out[0].numpy())
            if which == "cond":
                sfx = f"_step{a.step}" if a.step else ""
                for k, v in grabbed.items():
                    name = f"approximator{a.step}" if k == "approximator0" else k + sfx
                    save(P(f"ref_{name}.bin"), v.float().numpy())
        for hk in hooks:
            hk.remove()
        return

    if a.stage == "pipeline":
        pipe = ChromaPipeline.from_pretrained(a.model, torch_dtype=f32)
        out = pipe(prompt=a.prompt, negative_prompt=a.negative, height=h, width=w, num_inference_steps=a.steps,
                   guidance_scale=a.guidance, latents=packed, max_sequence_length=a.seq, output_type="latent").images
        lat = ChromaPipeline._unpack_latents(out, h, w, pipe.vae_scale_factor)
        save(P("ref_latents_out.bin"), lat[0].numpy())

        def decode(z):
            z = z / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
            return pipe.vae.decode(z, return_dict=False)[0][0]

        img = decode(lat)
        save(P("ref_image.bin"), img.numpy())
        from PIL import Image
        px = np.round(np.clip((img.numpy().transpose(1, 2, 0) + 1) / 2, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(px).save(P("ref.png"))
        if os.path.exists(P("latents_out.bin")):
            ours = torch.from_numpy(load(P("latents_out.bin")).reshape(1, 16, lh, lw))
            save(P("ref_decode_ours.bin"), decode(ours).numpy())
        return


if __name__ == "__main__":
    main()
