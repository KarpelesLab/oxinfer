"""Generate an offline SAM3 fixture and Transformers reference results.

    python tools/sam3_reference.py /tmp/sam3-tiny

Requires Transformers 5.5, PyTorch, Pillow and safetensors.
No downloaded model files are used.
"""

import argparse
import string
import sys
from pathlib import Path

# Avoid loading optional accelerator plugins in the CPU reference.
sys.modules["kernels"] = None

import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTokenizer
from transformers.models.sam3.configuration_sam3 import (
    Sam3Config,
    Sam3DETRDecoderConfig,
    Sam3DETREncoderConfig,
    Sam3GeometryEncoderConfig,
    Sam3MaskDecoderConfig,
    Sam3ViTConfig,
    Sam3VisionConfig,
)
from transformers.models.sam3.modeling_sam3 import Sam3Model


def text_tokenizer():
    letters = string.ascii_lowercase + string.digits + ",."
    tokens = list(letters) + [s + "</w>" for s in letters]
    tokens += ["re", "red</w>", "<|startoftext|>", "<|endoftext|>"]
    vocab = {s: i for i, s in enumerate(tokens)}
    return CLIPTokenizer(vocab=vocab, merges=[("r", "e"), ("re", "d</w>")], model_max_length=32)


def tiny_model(tokens):
    common = dict(hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=1)
    vision = Sam3VisionConfig(
        backbone_config=Sam3ViTConfig(
            **common, image_size=20, patch_size=4, pretrain_image_size=12, window_size=3,
            global_attn_indexes=[1],
        ),
        fpn_hidden_size=8,
        backbone_feature_sizes=[[20, 20], [10, 10], [5, 5]],
    )
    text = CLIPTextConfig(
        **common, vocab_size=tokens, max_position_embeddings=32, hidden_act="gelu",
        projection_dim=16, bos_token_id=tokens - 2, eos_token_id=tokens - 1, pad_token_id=0,
    )
    common["num_layers"] = common.pop("num_hidden_layers")
    model = Sam3Model(Sam3Config(
        vision_config=vision, text_config=text,
        detr_encoder_config=Sam3DETREncoderConfig(**common),
        detr_decoder_config=Sam3DETRDecoderConfig(**common, num_queries=6),
        geometry_encoder_config=Sam3GeometryEncoderConfig(**common),
        mask_decoder_config=Sam3MaskDecoderConfig(hidden_size=8, num_attention_heads=1),
    )).eval()
    # Fresh 0.02-scale projections give almost identical probabilities.
    # Spread the predictions out to exercise ranking and mask thresholds.
    model.mask_decoder.mask_embedder.layers[-1].weight.mul_(131072)
    model.dot_product_scoring.query_proj.weight.mul_(64)
    model.detr_decoder.box_head.layer3.weight.mul_(64)
    model.detr_decoder.presence_head.layer3.weight.mul_(64)
    return model


@torch.no_grad()
def reference(directory, full):
    torch.manual_seed(42)
    torch.set_num_threads(12 if full else 4)
    tokenizer = text_tokenizer()
    model = Sam3Model(Sam3Config()).eval() if full else tiny_model(len(tokenizer))
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    tokenizer.backend_tokenizer.model.save(str(directory))
    text = "Red cat"
    width, height = 47, 25
    rgb = bytes(c % 256 for y in range(height) for x in range(width)
                for c in (x * 5, y * 10, 70 * ((x // 3 + y // 3) % 2) + x + y))
    image = Image.frombytes("RGB", (width, height), rgb)
    image.save(directory / "input.png")
    (directory / "input.rgb").write_bytes(rgb)
    # Same antialiased bilinear byte resize as the torchvision image processor.
    image = torch.tensor(list(rgb), dtype=torch.uint8).view(1, height, width, 3).permute(0, 3, 1, 2)
    side = model.config.vision_config.backbone_config.image_size
    resized = torch.nn.functional.interpolate(image, size=(side, side), mode="bilinear", antialias=True)
    inputs = tokenizer(text, padding="max_length", max_length=32, return_tensors="pt")
    inputs["pixel_values"] = resized.float() / 127.5 - 1
    n = int(inputs.attention_mask.sum())
    intermediate = {}

    def capture(name, select):
        def hook(module, args, output):
            intermediate[name] = select(output)
        return hook

    model.text_projection.register_forward_hook(capture("text", lambda x: x[0, :n]))
    model.vision_encoder.backbone.register_forward_hook(capture("backbone", lambda x: x.last_hidden_state))
    model.vision_encoder.neck.register_forward_hook(capture("coarse", lambda x: x[0][2].permute(0, 2, 3, 1)))
    model.detr_encoder.register_forward_hook(capture("image", lambda x: x.last_hidden_state))
    model.detr_decoder.register_forward_hook(capture("queries", lambda x: x.intermediate_hidden_states[-1]))
    output = model(**inputs)
    probabilities = torch.nn.functional.interpolate(
        output.pred_masks.sigmoid(), size=(height, width), mode="bilinear", align_corners=False,
    )
    print("prompt", text, inputs.input_ids[0, :n].tolist())
    scores = (output.pred_logits.sigmoid() * output.presence_logits.sigmoid())[0]
    for i in scores.argsort(descending=True)[:6]:
        box = output.pred_boxes[0, i] * torch.tensor([width, height, width, height])
        print(f"score {scores[i]:.8f} box {box.tolist()} pixels {int((probabilities[0, i] > 0.5).sum())}")
    tensors = {
        **intermediate,
        "ids": inputs.input_ids[0, :n].float(),
        "pixels": inputs.pixel_values.permute(0, 2, 3, 1),
        "boxes": output.pred_boxes,
        "logits": output.pred_logits,
        "presence": output.presence_logits,
        "masks": output.pred_masks,
        "probabilities": probabilities,
    }
    save_file({key: value.contiguous() for key, value in tensors.items()}, directory / "reference.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--full", action="store_true", help="use the full 840M parameter architecture (3.3 GiB)")
    args = parser.parse_args()
    reference(args.directory, args.full)
