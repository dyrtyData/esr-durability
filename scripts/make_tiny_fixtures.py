"""Build CPU-sized stand-ins for the real assets so the whole pipeline runs end to end without a GPU or API key:
a tiny random Llama with a Llama-3-style chat template, a random "SAE" with the Goodfire key names, a small GSM8K
sample and a small M0 file in the authors' segments format. Used by configs/smoke.yaml and the tests.

    python scripts/make_tiny_fixtures.py runs/_smoke_assets
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SPECIALS = ["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
            "<|finetune_right_pad_id|>"]
CHAT_TEMPLATE = (
    "{{ '<|begin_of_text|>' }}{% for m in messages %}{{ '<|start_header_id|>' + m['role'] + '<|end_header_id|>\n\n'"
    " + m['content'] + '<|eot_id|>' }}{% endfor %}{% if add_generation_prompt %}"
    "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
)
EXTRA_WORDS = ("wait that's not right let me try again actually the answer is first then next finally you should "
               "use a step and it with of to in for on volcano ocean jazz castle chess bird tide magma rock sheet "
               "fold coffee bean water grind brew minutes").split()


def make_tokenizer(out: Path, texts: list[str]):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast

    words = set(EXTRA_WORDS)
    for t in texts:
        words.update(re.findall(r"\w+|[^\w\s]", t))
    vocab = {s: i for i, s in enumerate(SPECIALS + ["[UNK]"])}
    for w in sorted(words):
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    tok.decoder = decoders.WordPiece(prefix="##")  # joins with spaces
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<|begin_of_text|>", eos_token="<|eot_id|>",
                                   pad_token="<|finetune_right_pad_id|>", unk_token="[UNK]",
                                   additional_special_tokens=SPECIALS)
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(out)
    return fast


def main(dest: str) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    dest = Path(dest)
    torch.manual_seed(0)
    random.seed(0)
    prompts = [l.strip() for l in (ROOT / "data/vendored/prompts.txt").read_text().splitlines() if l.strip()]
    gsm = [{"question": f"Tom has {a} apples and buys {b} more. How many apples does he have?",
            "answer": f"He has {a} + {b} = {a + b} apples.\n#### {a + b}"} for a, b in
           [(random.randint(1, 20), random.randint(1, 20)) for _ in range(24)]]
    texts = prompts + [g["question"] + " " + g["answer"] for g in gsm] + ["Solve this step by step. End with a final "
                                                                         "line of the form \"The answer is: <number>\"."]
    model_dir = dest / "tiny-llama"
    tok = make_tokenizer(model_dir, texts)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                      tie_word_embeddings=False)
    model = LlamaForCausalLM(cfg)
    model.generation_config.eos_token_id = [tok.eos_token_id, tok.convert_tokens_to_ids("<|end_of_text|>")]
    model.save_pretrained(model_dir)

    n_lat, d = 256, 64
    sae = {"encoder_linear.weight": torch.randn(n_lat, d) * 0.3, "encoder_linear.bias": torch.randn(n_lat) * 0.5 - 1.0,
           "decoder_linear.weight": torch.randn(d, n_lat), "decoder_linear.bias": torch.zeros(d)}
    torch.save(sae, dest / "tiny-sae.pth")

    dl = dest / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    with (dl / "gsm8k_test.jsonl").open("w") as f:
        for g in gsm[:16]:
            f.write(json.dumps(g) + "\n")
    with (dl / "gsm8k_train.jsonl").open("w") as f:
        for g in gsm[16:]:
            f.write(json.dumps(g) + "\n")
    with (dl / "dataset_masked_ratio_50pct_train.jsonl").open("w") as f:
        for i, p in enumerate(prompts * 2):
            head = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            if i % 2:
                seg = [{"label": False, "text": head + "The ocean tide is high today . "},
                       {"label": True, "text": "Wait , that's not right . First , use a step . <|eot_id|>"}]
            else:
                seg = [{"label": False, "text": head}, {"label": True, "text": "First , use a step . <|eot_id|>"}]
            f.write(json.dumps({"segments": seg}) + "\n")
    print(f"fixtures written to {dest}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/_smoke_assets")
