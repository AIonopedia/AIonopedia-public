"""Load unreleased property-specific checkpoints for the agent demo.

The multimodal architecture is shared with the public fine-tuning code. The
property-specific adapters and regression heads are intentionally not included
in this repository. Obtain them from the authors and point this loader to their
parent directory with AIONOPEDIA_AGENT_WEIGHTS_DIR.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import peft
import torch
from transformers import AutoModelForCausalLM


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from modeling.finetuning import MultiModalLLM  # noqa: E402


DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"
MODULE_FILES = {
    "GNN_state_dict.pt": "GNN",
    "projector_gnn_state_dict.pt": "projector_gnn",
    "projector_llm_state_dict.pt": "projector_llm",
    "projector_temp_state_dict.pt": "projector_temp",
    "embedding_property_state_dict.pt": "embedding_property",
    "graph_merge_encoder_state_dict.pt": "graph_merge_encoder",
    "decoder1_state_dict.pt": "decoder1",
    "decoder2_state_dict.pt": "decoder2",
    "fc_out_state_dict.pt": "fc_out",
}
SEGMENT_EMBEDDINGS_FILE = "segment_embeddings.pt"
NORMALIZATION_FILE = "normalization.json"
SEGMENT_EMBEDDING_NAMES = (
    "segment_embed_temp",
    "segment_embed_solute",
    "segment_embed_cation",
    "segment_embed_anion",
    "segment_embed_property",
)


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _resolve_checkpoint_dir(
    property_name: str,
    weights_root: str | Path | None,
) -> Path:
    configured_root = weights_root or os.getenv("AIONOPEDIA_AGENT_WEIGHTS_DIR")
    if not configured_root:
        raise RuntimeError(
            "The property-specific agent weights are not distributed with this "
            "repository. Set AIONOPEDIA_AGENT_WEIGHTS_DIR to the directory "
            "provided by the authors."
        )

    root = Path(configured_root).expanduser().resolve()
    property_dir_name = f"{property_name}_all"
    checkpoint_dir = root if root.name == property_dir_name else root / property_dir_name
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(
            f"Checkpoint directory for property {property_name!r} was not found: "
            f"{checkpoint_dir}"
        )

    required_files = [
        *MODULE_FILES,
        SEGMENT_EMBEDDINGS_FILE,
        NORMALIZATION_FILE,
        "adapter_config.json",
    ]
    missing = [name for name in required_files if not (checkpoint_dir / name).is_file()]
    adapter_exists = any(
        (checkpoint_dir / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    )
    if not adapter_exists:
        missing.append("adapter_model.safetensors or adapter_model.bin")
    if missing:
        raise FileNotFoundError(
            f"Incomplete checkpoint directory {checkpoint_dir}; missing: "
            + ", ".join(missing)
        )
    return checkpoint_dir


def init_model(
    tokenizer,
    property: str = "solvation",
    *,
    base_model: str | None = None,
    weights_root: str | Path | None = None,
) -> MultiModalLLM:
    """Load one unreleased property model for inference.

    weights_root may be the parent containing directories such as
    solvation_all or the matching property directory itself.
    """
    property_name = str(property).strip()
    if not property_name:
        raise ValueError("property must be a nonempty checkpoint name")

    checkpoint_dir = _resolve_checkpoint_dir(property_name, weights_root)
    base_model_name = (
        base_model
        or os.getenv("AIONOPEDIA_BASE_MODEL")
        or DEFAULT_BASE_MODEL
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    language_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        torch_dtype=dtype,
        pad_token_id=tokenizer.pad_token_id,
    )
    if language_model.config.hidden_size != 1024:
        raise ValueError(
            "The agent checkpoints require a base-model hidden size of 1024; "
            f"got {language_model.config.hidden_size}."
        )

    language_model = peft.PeftModel.from_pretrained(
        language_model,
        str(checkpoint_dir),
        torch_dtype=dtype,
    )
    model = MultiModalLLM(language_model, llm_dim=1024)

    for filename, attribute_name in MODULE_FILES.items():
        getattr(model, attribute_name).load_state_dict(
            _torch_load(checkpoint_dir / filename),
            strict=True,
        )

    segment_embeddings = _torch_load(checkpoint_dir / SEGMENT_EMBEDDINGS_FILE)
    for name in SEGMENT_EMBEDDING_NAMES:
        if name not in segment_embeddings:
            raise KeyError(f"{SEGMENT_EMBEDDINGS_FILE} is missing {name!r}")
        getattr(model, name).data.copy_(segment_embeddings[name])

    # Preserve the historical mixed-precision search path: the base language
    # model is loaded in BF16 on CUDA, while LoRA and multimodal modules retain
    # their checkpoint dtypes. PropertyCalculator applies its separate full-BF16
    # conversion after loading, matching the original scalar-prediction path.
    model.to(device=device).eval()
    model.device = device
    model.checkpoint_dir = checkpoint_dir
    return model
