"""Tokenizer compatibility wrapper.

Uses Hugging Face `transformers.AutoTokenizer` by default (pointing to
`QWEN4_TOKENIZER_DIR` or `Qwen/Qwen4-35B-A3B`), exposing `.encode(text)` and
`.decode(ids)` compatible with the training and pre-bake scripts.
"""
import os


class HFTokenizerAdapter:
    def __init__(self, tok):
        self._tok = tok

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=False)


def tokenizer():
    model_or_dir = os.environ.get("QWEN4_TOKENIZER_DIR", "Qwen/Qwen4-35B-A3B")
    from transformers import AutoTokenizer
    return HFTokenizerAdapter(AutoTokenizer.from_pretrained(model_or_dir, trust_remote_code=True))
