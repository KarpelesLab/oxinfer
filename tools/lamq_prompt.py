"""The reference runtime's rendering of a chat prompt (its `encode_prompt`, the checkpoint's
chat template through transformers), as token ids and text.

  lamq_prompt.py REF_REPO MODEL_DIR PROMPT [--think] [--system TEXT]

Run with `python -I`: the reference repository is put on sys.path explicitly.
"""
import sys

args = sys.argv[1:]
think = "--think" in args
args = [a for a in args if a != "--think"]
system = None
if "--system" in args:
    i = args.index("--system")
    system = args[i + 1]
    del args[i : i + 2]
ref, model_dir, prompt = args
sys.path.insert(0, ref)

from transformers import AutoTokenizer  # noqa: E402
from runtime_mlx.runtime import encode_prompt  # noqa: E402

tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
ids = encode_prompt(tok, prompt, chat=True, system=system, thinking=think)
print(" ".join(str(i) for i in ids))
print(repr(tok.decode(ids)), file=sys.stderr)
