#!/usr/bin/env python3
"""Run selected ignored oxinfer tests with local or cached inputs. See docs/extra-tests.md."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ORPHEUS = "isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF:Q4_K_M"
EXPORTERS = [
    "clef::tests::write_tiny_clef",
    "flux2::tests::write_tiny_flux2_out",
    "kandinsky_sr::tests::write_tiny_bundle",
    "minimax_h3::tiny::tests::write_tiny_releases",
    "sd3::tiny::tests::write_tiny_sd3_out",
    "sd::compel::tests::dump_conditionings",
]


def run(target, names, **inputs):
    selector = ["--lib"] if target == "lib" else ["--test", target]
    cmd = ["cargo", "test", "--locked", "--offline", "--profile", "ci", "--all-features",
           *selector, "--", "--ignored", "--exact", "--nocapture", "--test-threads=1", *names]
    print("+", *cmd, flush=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env.update({key: str(value) for key, value in inputs.items()})
    passed = 0
    # Rust's test harness exits successfully even if a name or target matched nothing.
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            match = re.match(r"test result: ok\. (\d+) passed", line)
            if match:
                passed += int(match[1])
        if proc.wait():
            raise SystemExit(f"Cargo failed for {target} (exit {proc.returncode})")
    if passed != len(names):
        raise SystemExit(f"Expected {len(names)} tests for {target}, saw {passed}. Check target support and test names.")


def fixtures(tmp):
    cases = tmp / "compel.json"
    cases.write_text(json.dumps([{"prompt": "a blue bird", "negative": "clouds"}]), encoding="utf-8")
    run("lib", EXPORTERS, OXINFER_CLEF_TINY=tmp / "clef", OXINFER_TINY_FLUX2_OUT=tmp,
        OXINFER_KANDINSKY_SR_TINY=tmp / "kandinsky", OXINFER_TINY_H3_OUT=tmp, OXINFER_TINY_SD3_OUT=tmp,
        OXINFER_COMPEL_MODEL="tiny", OXINFER_COMPEL_CASES=cases, OXINFER_COMPEL_OUT=tmp / "compel")
    # Some exporters return successfully if their output setting is missing.
    for name in ["clef", "flux2-klein-tiny", "kandinsky", "MiniMax-H3-tiny", "MiniMax-H3-Image-tiny", "sd3-tiny"]:
        if not any(p.stat().st_size for p in (tmp / name).rglob("*.safetensors")):
            raise SystemExit(f"No weights exported for {name}")
    for name in ["clef/record.json", "compel/0_pos.f32", "compel/0_neg.f32"]:
        path = tmp / name
        if not path.is_file() or not path.stat().st_size:
            raise SystemExit(f"Missing or empty fixture {name}")


def media(tmp):
    video, image, audio = (tmp / f"media.{ext}" for ext in ["mp4", "png", "wav"])
    ffmpeg = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    subprocess.run([*ffmpeg, "-f", "lavfi", "-i", "testsrc2=size=128x128:rate=6", "-t", "2",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "2", "-bf", "0", video], check=True)
    subprocess.run([*ffmpeg, "-i", video, "-frames:v", "1", "-threads", "1", image], check=True)
    subprocess.run([*ffmpeg, "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=1.5", audio], check=True)
    run("oxideav_e2e", ["qwen_image_frame_matches_file", "qwen_video_frames_match_file",
                        "whisper_frames_match_file", "sd_frame_round_trips_through_png"],
        OXINFER_E2E_IMAGE=image, OXINFER_E2E_VIDEO=video, OXINFER_E2E_AUDIO=audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", action="store_true", help="export tiny checkpoints and Compel conditionings")
    parser.add_argument("--media", action="store_true", help="generate inputs with FFmpeg and run oxideav comparisons")
    parser.add_argument("--server-chat", action="store_true", help="run real chat and embedding HTTP tests")
    parser.add_argument("--server-speech", action="store_true", help="run LFM3-Omni and Haru HTTP tests")
    parser.add_argument("--orpheus", nargs="?", const=os.environ.get("OXINFER_TTS_MODEL", ORPHEUS), metavar="MODEL",
                        help="compare batched and individual CPU speech on a local or cached Orpheus model")
    parser.add_argument("--inkling-cuda", type=Path, metavar="PATH", help="check CUDA rollback with local Inkling-2 weights")
    parser.add_argument("--demucs", action="store_true", help="check the cached HTDemucs checkpoint on CPU")
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("select at least one group with the options in --help")
    if args.inkling_cuda and not args.inkling_cuda.exists():
        parser.error(f"no Inkling checkpoint at {args.inkling_cuda}")
    if args.demucs:
        cache = Path(os.environ.get("OXINFER_CACHE", Path.home() / ".cache/oxinfer/hub"))
        checkpoint = ROOT / cache / "facebookresearch--demucs/955717e8-8726e21a.th"
        if not checkpoint.is_file():
            parser.error(f"the Demucs test would skip without {checkpoint}")

    if args.fixtures:
        with tempfile.TemporaryDirectory(prefix="oxinfer-fixtures-") as tmp:
            fixtures(Path(tmp))
    if args.media:
        with tempfile.TemporaryDirectory(prefix="oxinfer-media-") as tmp:
            media(Path(tmp))
    if args.server_chat:
        run("server", ["anthropic_messages_with_a_model", "anthropic_thinking_signatures",
                       "chat_and_embeddings", "structured_outputs_forced_calls_and_logprobs"])
    if args.server_speech:
        run("server", ["lfm3_omni_speech_and_voice_chat", "haru_speech_to_speech"])
    if args.orpheus:
        model = Path(args.orpheus)
        run("lib", ["tts::batch::tests::real_batch_matches_alone"],
            OXINFER_TTS_MODEL=model.resolve() if model.exists() else args.orpheus)
    if args.inkling_cuda:
        run("inkling_cuda_rollback", ["truncate_matches_an_uninterrupted_run", "speculative_greedy_is_plain_greedy"],
            OXINFER_INKLING_ROLLBACK_MODEL=args.inkling_cuda.resolve())
    if args.demucs:
        run("lib", ["demucs::tests::released_htdemucs_separates_a_bass_line_from_a_hi_hat"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
