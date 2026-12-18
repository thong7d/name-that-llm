"""Multi-Layer Readout LoRA Classifier for Causal LLMs (Shallow + Mid-Deep layers, BOS-masked)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np


def select_layer_indices(num_hidden_layers: int, ratios: Sequence[float] = (0.06, 0.12, 0.20, 0.30, 0.42, 0.56, 0.72, 0.90)) -> list[int]:
    """Select 8 distinct layer indices weighted toward shallow layers (1-indexed into hidden_states)."""
    raw = [max(1, min(num_hidden_layers, int(round(num_hidden_layers * r)))) for r in ratios]
    # Ensure strictly increasing unique indices
    seen: set[int] = set()
    out: list[int] = []
    for idx in raw:
        while idx in seen and idx < num_hidden_layers:
            idx += 1
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def build_content_pool_mask(input_ids, attention_mask, bos_token_id: int | None):
    """Build float mask [B, L] excluding padding tokens and BOS token."""
    import torch

    mask = attention_mask.bool()
    if bos_token_id is not None:
        non_bos = input_ids != bos_token_id
        candidate = mask & non_bos
        # Guard against sequences where every non-pad token was BOS
        has_content = candidate.any(dim=1, keepdim=True)
        mask = torch.where(has_content, candidate, mask)
    return mask.float()


def create_multilayer_lora_model(
    model_id_or_path: str,
    num_labels: int = 18,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    load_in_4bit: bool = False,
    torch_dtype=None,
    device_map: str | dict | None = None,
):
    """Create Causal-LM backbone + LoRA + 8-depth LayerNorm Multi-Layer Readout Head."""
    import torch
    import torch.nn as nn
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token

    cfg = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=True)
    if torch_dtype is None:
        torch_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    load_kwargs = {"config": cfg, "trust_remote_code": True}
    if load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = device_map or "auto"
    else:
        load_kwargs["torch_dtype"] = torch_dtype

    backbone = AutoModel.from_pretrained(model_id_or_path, **load_kwargs)
    if load_in_4bit:
        backbone = prepare_model_for_kbit_training(backbone)

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    peft_backbone = get_peft_model(backbone, lora_cfg)
    if hasattr(peft_backbone, "enable_input_require_grads"):
        peft_backbone.enable_input_require_grads()
    if hasattr(peft_backbone, "gradient_checkpointing_enable"):
        try:
            peft_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            peft_backbone.gradient_checkpointing_enable()
    layer_indices = select_layer_indices(cfg.num_hidden_layers)

    class MultiLayerLoRAClassifier(nn.Module):
        def __init__(self, peft_model, indices: list[int], hidden_size: int, n_classes: int, bos_id: int | None):
            super().__init__()
            self.backbone = peft_model
            self.layer_indices = indices
            self.bos_token_id = bos_id
            self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in indices])
            self.head = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(len(indices) * hidden_size, n_classes),
            )

        def extract_features(self, input_ids, attention_mask):
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            pool_mask = build_content_pool_mask(input_ids, attention_mask, self.bos_token_id)
            denom = pool_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            mask_exp = pool_mask.unsqueeze(-1)

            pooled_layers = []
            for layer_idx, ln in zip(self.layer_indices, self.layer_norms):
                h = outputs.hidden_states[layer_idx].float()
                pooled = (h * mask_exp).sum(dim=1) / denom
                pooled_layers.append(ln(pooled))

            return torch.cat(pooled_layers, dim=-1)

        def forward(self, input_ids, attention_mask):
            feat = self.extract_features(input_ids, attention_mask)
            return self.head(feat)

    clf = MultiLayerLoRAClassifier(
        peft_model=peft_backbone,
        indices=layer_indices,
        hidden_size=cfg.hidden_size,
        n_classes=num_labels,
        bos_id=tok.bos_token_id,
    )
    return tok, clf


def save_multilayer_lora(clf, tokenizer, save_dir: Path) -> None:
    """Save LoRA adapter + Multi-Layer Readout head (~85 MB total)."""
    import torch

    save_dir.mkdir(parents=True, exist_ok=True)
    clf.backbone.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    torch.save(
        {
            "layer_indices": clf.layer_indices,
            "bos_token_id": clf.bos_token_id,
            "layer_norms": clf.layer_norms.state_dict(),
            "head": clf.head.state_dict(),
        },
        save_dir / "readout_head.pt",
    )


def load_multilayer_lora_for_inference(
    base_model_path: str,
    adapter_dir: Path,
    num_labels: int = 18,
    load_in_4bit: bool = True,
    device_map: str | dict | None = "auto",
):
    """Load base Causal LM (4-bit NF4 on T4) + saved LoRA adapter + Multi-Layer Readout head."""
    import torch
    import torch.nn as nn
    from peft import PeftModel
    from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig

    try:
        tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token

    cfg = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
    dtype = torch.float16

    load_kwargs = {"config": cfg, "trust_remote_code": True}
    if load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = device_map
    else:
        load_kwargs["torch_dtype"] = dtype
        if device_map is not None:
            load_kwargs["device_map"] = device_map

    # Kaggle Python 3.13 ships torchao==0.10.0 which makes peft's dispatch_torchao raise ImportError
    try:
        import peft.import_utils as _peft_iu
        if hasattr(_peft_iu, "is_torchao_available"):
            try:
                _peft_iu.is_torchao_available()
            except ImportError:
                _peft_iu.is_torchao_available = lambda *a, **kw: False
                import peft.tuners.lora.torchao as _peft_tao
                _peft_tao.is_torchao_available = lambda *a, **kw: False
    except Exception:
        pass

    base = AutoModel.from_pretrained(base_model_path, **load_kwargs)
    peft_backbone = PeftModel.from_pretrained(base, str(adapter_dir))
    head_ckpt = torch.load(adapter_dir / "readout_head.pt", map_location="cpu", weights_only=True)
    layer_indices = head_ckpt["layer_indices"]

    class InferenceMultiLayerLoRA(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = peft_backbone
            self.layer_indices = layer_indices
            self.bos_token_id = head_ckpt["bos_token_id"]
            self.layer_norms = nn.ModuleList([nn.LayerNorm(cfg.hidden_size) for _ in layer_indices])
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(len(layer_indices) * cfg.hidden_size, num_labels))
            self.layer_norms.load_state_dict(head_ckpt["layer_norms"])
            self.head.load_state_dict(head_ckpt["head"])

        def extract_features(self, input_ids, attention_mask):
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            pool_mask = build_content_pool_mask(input_ids, attention_mask, self.bos_token_id)
            denom = pool_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            mask_exp = pool_mask.unsqueeze(-1)
            pooled_layers = []
            target_dev = self.head[-1].weight.device
            hs = outputs.hidden_states
            for layer_idx, ln in zip(self.layer_indices, self.layer_norms):
                h = hs[layer_idx]
                pooled = ((h.float() * mask_exp.to(h.device)).sum(dim=1) / denom.to(h.device)).to(target_dev)
                pooled_layers.append(ln(pooled))
            del outputs, hs
            return torch.cat(pooled_layers, dim=-1)

        def reload_readout_head(self, new_adapter_dir: Path) -> None:
            ckpt = torch.load(new_adapter_dir / "readout_head.pt", map_location="cpu", weights_only=True)
            self.layer_indices = ckpt["layer_indices"]
            self.bos_token_id = ckpt["bos_token_id"]
            target_dev = self.head[-1].weight.device
            self.layer_norms.load_state_dict(ckpt["layer_norms"])
            self.head.load_state_dict(ckpt["head"])
            self.layer_norms.to(target_dev)
            self.head.to(target_dev)

        def forward(self, input_ids, attention_mask):
            return self.head(self.extract_features(input_ids, attention_mask))

    model = InferenceMultiLayerLoRA()
    target_dev = next(peft_backbone.parameters()).device
    model.layer_norms.to(target_dev)
    model.head.to(target_dev)
    model.eval()
    return tok, model
