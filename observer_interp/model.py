"""Load Qwen3.5/3.6 (optionally with the observer LoRA) for local forward passes."""

from __future__ import annotations

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, PreTrainedTokenizerBase

BASE_ID = "Qwen/Qwen3.6-27B"
BASE_REVISION = "8f33b98937c6031bb49e713dee3e8e185aafd26f"  # the revision the observer was trained on
OBSERVER_ADAPTER = "Transluce/Observer-Qwen3.6-27B"


def load_model(
    model_id: str = BASE_ID,
    *,
    revision: str | None = None,
    adapter: str | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.nn.Module, PreTrainedTokenizerBase]:
    """Model in eval mode plus tokenizer. With ``adapter``, returns a PeftModel; base-model
    conditions then run inside ``model.disable_adapter()`` so one load serves all conditions."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=revision, dtype=dtype, device_map=device
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer
