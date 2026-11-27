"""Shared configuration loader for Name That LLM."""

from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "competition.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load competition YAML configuration."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_label_to_lab(cfg: dict[str, Any]) -> dict[str, str]:
    """Return mapping from each of the 18 model labels to its AI lab."""
    mapping: dict[str, str] = {}
    for lab, models in cfg["lab_map"].items():
        for model in models:
            mapping[model] = lab
    return mapping
