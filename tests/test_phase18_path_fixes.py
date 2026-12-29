"""Regression tests for Phase 18 strict path resolvers (27B vs Mistral NF4 shards, Qwen3-4B vs 14B) and metadata."""

import ast
import json
from pathlib import Path

from src.inference.path_resolvers import locate_base_model_dir, locate_qwen27b_assets


def _touch(p: Path, content: str = "{}") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def test_path_resolvers_never_collide_on_mistral_nf4_or_qwen14b(tmp_path: Path):
    # Populate the exact coexisting Kaggle /kaggle/input layout that broke Phase 17
    for i in range(1, 5):
        _touch(tmp_path / f"datasets/chesteryuan/mistral-small-24b-base-2501-nf4/model-{i:05d}-of-00004.safetensors", "m")
        _touch(tmp_path / f"datasets/nischaydnk/ntl-27b-nf4-shard{i}/model-{i:05d}-of-00004.safetensors", "q")
    _touch(tmp_path / "datasets/chesteryuan/mistral-small-24b-base-2501-nf4/config.json")
    _touch(tmp_path / "datasets/nischaydnk/ntl-27b-adapters-pub/e162_adapter/adapter_config.json")
    _touch(tmp_path / "datasets/nischaydnk/ntl-27b-adapters-pub/e162_adapter/adapter_model.safetensors", "a")
    _touch(tmp_path / "datasets/takasuh168/qwen38-27b-nf4-name-that-llm/base/config.json")
    (tmp_path / "datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/name-that-llm-artifacts/qwen38-offline-linux").mkdir(
        parents=True, exist_ok=True
    )

    _touch(tmp_path / "models/qwen-lm/qwen-3/transformers/14b-base/1/config.json")
    _touch(tmp_path / "models/qwen-lm/qwen-3/transformers/8b-base/1/config.json")
    _touch(tmp_path / "models/qwen-lm/qwen-3/transformers/4b-base/1/config.json")
    _touch(tmp_path / "models/qwen-lm/qwen-3-embedding/transformers/8b/1/config.json")
    _touch(tmp_path / "models/jagatkiran/microsoft-phi-4/transformers/nyxkrage-uploaded/1/config.json")
    _touch(tmp_path / "models/naotaka1128/ntl-gemma4-31b-text-nf4/transformers/default/1/config.json")

    q4 = locate_base_model_dir(tmp_path, "qwen-3", "/4b-base/", exclude_keywords=("embedding", "14b"))
    q8 = locate_base_model_dir(tmp_path, "qwen-3", "/8b-base/", exclude_keywords=("embedding",))
    q14 = locate_base_model_dir(tmp_path, "qwen-3", "/14b-base/", exclude_keywords=("embedding",))
    emb8 = locate_base_model_dir(tmp_path, "qwen-3-embedding", "/8b/")
    mistral = locate_base_model_dir(tmp_path, "mistral-small-24b", "nf4", exclude_keywords=("cluster_", "v24", "v20"))
    gemma4 = locate_base_model_dir(tmp_path, "gemma4-31b", exclude_keywords=("cluster_", "v24", "v20"))

    assert str(q4).replace("\\", "/").endswith("/qwen-3/transformers/4b-base/1")
    assert str(q8).replace("\\", "/").endswith("/qwen-3/transformers/8b-base/1")
    assert str(q14).replace("\\", "/").endswith("/qwen-3/transformers/14b-base/1")
    assert str(emb8).replace("\\", "/").endswith("/qwen-3-embedding/transformers/8b/1")
    assert "mistral-small-24b-base-2501-nf4" in str(mistral).replace("\\", "/")
    assert "ntl-gemma4-31b-text-nf4" in str(gemma4).replace("\\", "/")

    r27 = locate_qwen27b_assets(tmp_path)
    assert r27 is not None
    adapter_dir, ref_dir, shards, wheels_root = r27
    assert "e162_adapter" in str(adapter_dir).replace("\\", "/")
    assert "qwen38-27b-nf4-name-that-llm" in str(ref_dir).replace("\\", "/")
    assert len(shards) == 4
    for idx, sp in enumerate(shards, start=1):
        norm = str(sp).replace("\\", "/")
        assert f"ntl-27b-nf4-shard{idx}" in norm
        assert "mistral" not in norm
    assert "ntl-olmo2-native24-final-inference-assets" in str(wheels_root).replace("\\", "/")


def test_phase18_submission_script_and_metadata():
    root = Path("kaggle_notebooks/phase18_submit")
    script_path = root / "submit_phase18.py"
    meta_path = root / "kernel-metadata.json"

    src = script_path.read_text(encoding="utf-8")
    ast.parse(src)
    assert "from src.inference.path_resolvers import locate_base_model_dir, locate_qwen27b_assets" in src
    assert '"/4b-base/"' in src
    assert "share_multi=0.70" in src or "s_multi, s_single = 0.70, 0.50" in src
    assert "prompt_dp_mix=0.35" in src

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "phamtohng/ntl-phase-18-fixed-qwen27b-4bicluster-clmgpt4"
    assert meta["title"] == "NTL Phase 18 Fixed Qwen27B 4BiCluster CLMGPT4"
    assert meta["enable_internet"] == "false"
    assert meta["enable_gpu"] == "true"
    assert len(meta["dataset_sources"]) == 19
    assert len(meta["model_sources"]) == 6
