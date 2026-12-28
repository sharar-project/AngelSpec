"""Tests for NemoChonk-95B-Nano (Mistral5) DFly2 support in AngelSpec."""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from angelspec.config.train_config import config_to_flat_args, load_config
from angelspec.data.parse import Mistral5Parser, create_parser
from angelspec.data.template import TEMPLATE_REGISTRY
from angelspec.models.draft.attention_registry import (
    build_draft_attention,
    draft_attention_types,
)
from angelspec.models.draft.auto import AutoDraftModel, AutoDraftModelConfig
from angelspec.models.draft.dfly2 import DFly2Config, DFly2DraftModel
from angelspec.models.draft.mistral5_mqa import Mistral5DraftMQAAttention
from angelspec.models.dspark import DSparkModel
from angelspec.models.target.dsv41_target import rms_norm
from angelspec.models.target.mistral5_target import (
    Mistral5TargetReuse,
    check_mistral5_reuse_layer,
    fp8_kv_cache_round_trip,
    init_attention_from_mistral5_target,
    is_mistral5_target,
    mxfp8_quant_dequant,
    parse_mistral5_params,
    ue8m0_fp8_quant,
)
from angelspec.models.target.target_indexer import load_target_config
from angelspec.models.target.target_utils import TargetLMHead, load_hf_target_config
from angelspec.training.optimizer import BF16Optimizer, muon_head_rows
from angelspec.utils.misc import get_default_aux_hidden_state_layer_ids


def _import_train_entry_validators():
    try:
        from angelspec.train_entry import (
            _validate_and_configure_dflash,
            _validate_and_configure_dspark,
            _validate_packing_model_compatibility,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "mooncake":
            raise
        mooncake_mod = ModuleType("mooncake")
        mooncake_store_mod = ModuleType("mooncake.store")
        mooncake_store_mod.MooncakeDistributedStore = type("MooncakeDistributedStore", (), {})
        mooncake_mod.store = mooncake_store_mod
        sys.modules.setdefault("mooncake", mooncake_mod)
        sys.modules.setdefault("mooncake.store", mooncake_store_mod)
        from angelspec.train_entry import (
            _validate_and_configure_dflash,
            _validate_and_configure_dspark,
            _validate_packing_model_compatibility,
        )
    return (
        _validate_and_configure_dflash,
        _validate_and_configure_dspark,
        _validate_packing_model_compatibility,
    )

ROOT = Path(__file__).resolve().parents[1]
_REAL_NEMOCHONK_ENV = os.environ.get("NEMOCHONK_TARGET_MODEL")
REAL_NEMOCHONK_DIR = Path(_REAL_NEMOCHONK_ENV) if _REAL_NEMOCHONK_ENV else None
NEMOCHONK_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def _synthetic_mistral5_params(
    *,
    dim: int = 128,
    n_heads: int = 4,
    n_kv_heads: int = 1,
    head_dim: int = 64,
    vocab_size: int = 97,
    pattern: str = "M-*E*E*E*E",
    index_topk: int = 8,
    index_n_heads: int = 4,
    index_head_dim: int = 128,
    with_mxfp8: bool = True,
) -> dict:
    n_layers = len(pattern)
    sharing = ",".join("full" if ch == "*" else "off" for ch in pattern)
    return {
        "dim": dim,
        "n_layers": n_layers,
        "head_dim": head_dim,
        "hidden_dim": dim * 4,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "dsa": {
            "topk": index_topk,
            "n_heads": index_n_heads,
            "head_dim": index_head_dim,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 32,
            "num_shared_experts": 1,
            "routed_scale": 2.0,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 2,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        **(
            {
                "quantization": {
                    "qscheme_act": "BLOCK",
                    "qformat_weight": "fp8_e4m3",
                    "qscheme_weight": "BLOCK",
                    "use_ue8m0_for_qscales": True,
                    "block_size_out": 1,
                    "block_size_in": 32,
                },
                "converted": {"PackMxfp4RoutedExperts": True},
            }
            if with_mxfp8
            else {}
        ),
    }


def _write_synthetic_mistral5_ckpt(
    ckpt_dir: Path, params: dict, seed: int = 7, with_qscale: bool = True
) -> dict:
    g = torch.Generator().manual_seed(seed)
    parsed = parse_mistral5_params(params)
    dim = parsed["hidden_size"]
    vocab = parsed["vocab_size"]
    n_heads = parsed["num_attention_heads"]
    n_kv = parsed["num_key_value_heads"]
    head_dim = parsed["head_dim"]
    idx_heads = parsed["index_n_heads"]
    idx_dim = parsed["index_head_dim"]

    tensors = {
        "tok_embeddings.weight": (torch.randn(vocab, dim, generator=g) * 0.02).to(torch.bfloat16),
        "norm.weight": (torch.ones(dim) + torch.randn(dim, generator=g) * 0.05).to(torch.bfloat16),
        "output.weight": (torch.randn(vocab, dim, generator=g) * 0.02).to(torch.bfloat16),
    }

    def add_linear(name: str, out_dim: int, in_dim: int):
        w = (torch.randn(out_dim, in_dim, generator=g) * 0.05).to(torch.bfloat16)
        tensors[name + ".weight"] = w
        if with_qscale and in_dim % 32 == 0:
            exps = torch.randint(-6, -2, (out_dim, in_dim // 32), generator=g)
            tensors[name + ".qscale_weight"] = torch.exp2(exps.float())

    for b_idx, kind in enumerate(parsed["layer_types"]):
        if kind != "full_attention":
            continue
        s = parsed["block_to_mixer_sublayer"][b_idx]
        p = f"layers.{s}."
        tensors[p + "attention_norm.weight"] = (
            torch.ones(dim) + torch.randn(dim, generator=g) * 0.05
        ).to(torch.bfloat16)
        add_linear(p + "attention.wq", n_heads * head_dim, dim)
        add_linear(p + "attention.wk", n_kv * head_dim, dim)
        add_linear(p + "attention.wv", n_kv * head_dim, dim)
        add_linear(p + "attention.wo", dim, n_heads * head_dim)
        idx = p + "attention.indexer."
        tensors[idx + "q_input_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
        tensors[idx + "q_input_norm.bias"] = (torch.randn(dim, generator=g) * 0.01).to(
            torch.bfloat16
        )
        add_linear(idx + "wq_b", idx_heads * idx_dim, dim)
        tensors[idx + "wk.weight"] = (torch.randn(idx_dim, dim, generator=g) * 0.05).to(
            torch.bfloat16
        )
        tensors[idx + "k_norm.weight"] = torch.ones(idx_dim, dtype=torch.bfloat16)
        tensors[idx + "k_norm.bias"] = (torch.randn(idx_dim, generator=g) * 0.01).to(
            torch.bfloat16
        )
        tensors[idx + "weights_proj.weight"] = (
            torch.randn(idx_heads, dim, generator=g) * 0.05
        ).to(torch.bfloat16)

    (ckpt_dir / "params.json").write_text(json.dumps(params, indent=2))
    save_file(tensors, str(ckpt_dir / "consolidated.safetensors"))
    (ckpt_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "consolidated.safetensors" for k in tensors}})
    )
    return tensors


def test_shipped_draft_config_and_training_yaml(tmp_path, monkeypatch):
    draft_cfg = AutoDraftModelConfig.from_file(
        str(ROOT / "angelspec/config/dfly2_nemochonk_95b_nano_draft_config.json")
    )
    assert isinstance(draft_cfg, DFly2Config)
    assert draft_cfg.attention_type == "mistral5_mqa"
    assert draft_cfg.hidden_size == 3072
    assert draft_cfg.intermediate_size == 9216
    assert draft_cfg.num_hidden_layers == 4
    assert draft_cfg.num_attention_heads == 16
    assert draft_cfg.num_key_value_heads == 1
    assert draft_cfg.head_dim == 256
    assert draft_cfg.tie_word_embeddings is False
    assert draft_cfg.target_kv_layers == [22, 27, 32, 36]
    assert draft_cfg.target_index_layer == [22, 27, 32, 36]
    assert draft_cfg.target_attn_init_layers == [22, 27, 32, 36]
    assert draft_cfg.target_layer_ids == [21, 26, 31, 35]
    assert draft_cfg.target_num_hidden_layers == 40
    assert draft_cfg.mask_token_id == 999
    assert draft_cfg.dsa_backend == "grouped"
    assert draft_cfg.mtp_fusion == "slot0"
    assert draft_cfg.enable_hidden_correction is True
    assert draft_cfg.enable_confidence_head is True
    assert draft_cfg.markov_rank == 0 and draft_cfg.confidence_head_with_markov is False

    # Validate the YAML recipe against a params.json-only target directory.
    params = _synthetic_mistral5_params(
        dim=3072, n_heads=16, n_kv_heads=1, head_dim=256, vocab_size=262144, pattern=NEMOCHONK_PATTERN
    )
    (tmp_path / "params.json").write_text(json.dumps(params))

    monkeypatch.setenv("NEMOCHONK_TARGET_MODEL", str(tmp_path))
    monkeypatch.setenv("NEMOCHONK_TRAIN_DATA", str(tmp_path / "train.jsonl"))
    monkeypatch.setenv("ANGELSPEC_RUN_DIR", str(tmp_path / "run"))

    cfg = load_config(
        str(ROOT / "configs/vllm_nemochonk_95b_nano_dfly2.yaml"),
    )
    args = config_to_flat_args(cfg)
    assert args.embedding_key == "tok_embeddings.weight"
    assert args.lm_head_key == "output.weight"
    assert args.norm_key == "norm.weight"
    assert args.chat_template == "nemochonk"
    assert args.optimizer_type == "muon"
    assert args.muon_per_head is True
    assert args.dflash_loss_objective == "dpace"
    assert args.dflash_dpace_alpha == 0.5
    assert args.dflash_kl_loss_weight == 1.0
    assert args.dflash_e2e_tv_loss_weight == 1.0
    assert args.dspark_confidence_head_alpha == 1.0
    assert args.dflash_causal_attn is True
    assert args.dflash_fp32_lm_head is True
    assert args.inference_engine_type == "vllm"
    assert args.store_last_hidden_states is True
    assert args.vllm_extra_args["tokenizer_mode"] == "mistral"
    assert args.vllm_extra_args["config_format"] == "mistral"
    assert args.vllm_extra_args["load_format"] == "mistral"

    _validate_and_configure_dflash, _validate_and_configure_dspark, _validate_packing_model_compatibility = (
        _import_train_entry_validators()
    )
    args.aux_hidden_states_layers = None
    _validate_and_configure_dflash(args, draft_cfg)
    _validate_and_configure_dspark(args, draft_cfg)
    _validate_packing_model_compatibility(args, draft_cfg)
    assert args.aux_hidden_states_layers == [21, 26, 31, 35]


def test_nemochonk_params_folding_and_sublayer_mapping():
    params = _synthetic_mistral5_params(
        dim=3072, n_heads=16, n_kv_heads=1, head_dim=256, vocab_size=262144, pattern=NEMOCHONK_PATTERN
    )
    parsed = parse_mistral5_params(params)
    assert is_mistral5_target(parsed)
    assert parsed["num_hidden_layers"] == 40
    sparse_blocks = [i for i, lt in enumerate(parsed["layer_types"]) if lt == "full_attention"]
    assert sparse_blocks == [3, 7, 12, 17, 22, 27, 32, 36]
    assert [parsed["block_to_mixer_sublayer"][b] for b in [22, 27, 32, 36]] == [39, 48, 57, 64]
    with pytest.raises(ValueError, match="full_attention"):
        check_mistral5_reuse_layer(parsed, 0, "target_kv_layers")

    if REAL_NEMOCHONK_DIR is not None and REAL_NEMOCHONK_DIR.is_dir():
        real_cfg = load_target_config(str(REAL_NEMOCHONK_DIR))
        assert is_mistral5_target(real_cfg)
        assert real_cfg["num_hidden_layers"] == 40
        assert [real_cfg["block_to_mixer_sublayer"][b] for b in [22, 27, 32, 36]] == [39, 48, 57, 64]
        assert get_default_aux_hidden_state_layer_ids(str(REAL_NEMOCHONK_DIR)) == [1, 19, 36]


def test_target_lm_head_and_default_aux_layers_from_params_only(tmp_path):
    params = _synthetic_mistral5_params(dim=64, n_heads=4, n_kv_heads=1, head_dim=32, vocab_size=83)
    tensors = _write_synthetic_mistral5_ckpt(tmp_path, params, with_qscale=False)

    assert get_default_aux_hidden_state_layer_ids(str(tmp_path)) == [1, 1, 1]  # 5 blocks
    lm = TargetLMHead.from_pretrained(
        str(tmp_path),
        lm_head_key="output.weight",
        norm_key="norm.weight",
        load_norm=True,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert lm.norm is not None
    assert torch.equal(lm.lm_head.weight, tensors["output.weight"])
    assert torch.equal(lm.norm.weight, tensors["norm.weight"])
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    torch.testing.assert_close(
        lm.norm(x), rms_norm(x, tensors["norm.weight"], params["norm_eps"])
    )


def test_mistral5_target_reuse_indexer_kv_and_attn_init_parity(tmp_path):
    params = _synthetic_mistral5_params(
        dim=128, n_heads=4, n_kv_heads=1, head_dim=64, vocab_size=97, pattern="M-*E*E*E*E",
        index_topk=6, index_n_heads=4, index_head_dim=128, with_mxfp8=True,
    )
    tensors = _write_synthetic_mistral5_ckpt(tmp_path, params, with_qscale=True)
    # Sparse blocks in "M-*E*E*E*E" are indices 1 (sub 2), 2 (sub 4), 3 (sub 6), 4 (sub 8)
    reuse = Mistral5TargetReuse.from_pretrained(
        str(tmp_path), kv_layers=[2, 4], index_layers=[2, 4], topk=6, device="cpu"
    )
    assert reuse.block_to_sublayer == {2: 4, 4: 8}

    torch.manual_seed(11)
    hidden = torch.randn(2, 16, 128, dtype=torch.bfloat16)
    input_ids = torch.randint(0, 97, (2, 16))
    anchors = torch.tensor([[4, 12], [2, 14]])
    ctx_doc_ids = torch.tensor([[0] * 10 + [1] * 6, [0] * 16])

    # KV parity against manual attention_norm -> wk/wv -> fp8_kv_cache_round_trip
    kv_mods = reuse.kv_modules()
    kv_out = kv_mods[0].latents(hidden, input_ids)
    sub = 4
    normed = rms_norm(hidden, tensors[f"layers.{sub}.attention_norm.weight"], 1e-5)
    wk = mxfp8_quant_dequant(
        tensors[f"layers.{sub}.attention.wk.weight"],
        tensors[f"layers.{sub}.attention.wk.qscale_weight"],
    )
    wv = mxfp8_quant_dequant(
        tensors[f"layers.{sub}.attention.wv.weight"],
        tensors[f"layers.{sub}.attention.wv.qscale_weight"],
    )
    ref_k, ref_v = fp8_kv_cache_round_trip(F.linear(normed, wk), F.linear(normed, wv))
    assert kv_out.shape == (2, 16, 128)
    torch.testing.assert_close(kv_out, torch.cat([ref_k, ref_v], dim=-1))

    # Test with real head_dim=256 & dim=256 so per-128 FP8 KV cache rounding matches 1:1.
    ckpt2 = tmp_path / "full_hd256"
    ckpt2.mkdir()
    params2 = _synthetic_mistral5_params(
        dim=256, n_heads=16, n_kv_heads=1, head_dim=256, vocab_size=97, pattern="M-*E*E*E*E",
        index_topk=6, index_n_heads=4, index_head_dim=128, with_mxfp8=True,
    )
    t2 = _write_synthetic_mistral5_ckpt(ckpt2, params2, with_qscale=True)
    reuse2 = Mistral5TargetReuse.from_pretrained(
        str(ckpt2), kv_layers=[2, 4], index_layers=[2, 4], topk=6, device="cpu"
    )
    h2 = torch.randn(2, 16, 256, dtype=torch.bfloat16)
    kv2 = reuse2.kv_modules()[0].latents(h2, input_ids)
    n2 = rms_norm(h2, t2["layers.4.attention_norm.weight"], 1e-5)
    wk2 = mxfp8_quant_dequant(
        t2["layers.4.attention.wk.weight"], t2["layers.4.attention.wk.qscale_weight"]
    )
    wv2 = mxfp8_quant_dequant(
        t2["layers.4.attention.wv.weight"], t2["layers.4.attention.wv.qscale_weight"]
    )
    rk2, rv2 = fp8_kv_cache_round_trip(F.linear(n2, wk2), F.linear(n2, wv2))
    torch.testing.assert_close(kv2, torch.cat([rk2, rv2], dim=-1))

    # Indexer parity for batch 0, anchor 12 (doc_start = 10 -> 2 visible keys: 10, 11)
    # and batch 1, anchor 14 (doc_start = 0 -> 14 visible keys > topk=6)
    idx_out = reuse2.indexers()[0].candidate_indices(h2, input_ids, anchors, ctx_doc_ids=ctx_doc_ids)
    assert idx_out[0, 1].tolist() == [10, 11, -1, -1, -1, -1]
    # Manual indexer scoring for batch 1, row 13 (anchor 14 - 1)
    p = "layers.4.attention.indexer."
    n2_b1 = n2[1]
    wq_b = mxfp8_quant_dequant(t2[p + "wq_b.weight"], t2[p + "wq_b.qscale_weight"])
    q_in = F.layer_norm(
        n2_b1[13:14].float(), (256,), t2[p + "q_input_norm.weight"].float(),
        t2[p + "q_input_norm.bias"].float(), 1e-6,
    ).to(torch.bfloat16)
    q = F.linear(q_in, wq_b).view(1, 4, 128)
    q_fp8, q_scale = ue8m0_fp8_quant(q, 0.0)
    w_proj = F.linear(n2_b1[13:14], t2[p + "weights_proj.weight"]).float()
    w_scaled = w_proj * q_scale * (128**-0.5 * 4**-0.5)
    k = F.linear(n2_b1, t2[p + "wk.weight"])
    k = F.layer_norm(
        k.float(), (128,), t2[p + "k_norm.weight"].float(), t2[p + "k_norm.bias"].float(), 1e-6
    ).to(torch.bfloat16)
    k_fp8, k_scale = ue8m0_fp8_quant(k, 0.0)
    scores = (
        (q_fp8.to(torch.bfloat16).reshape(4, 128) @ k_fp8.to(torch.bfloat16).t())
        * k_scale.float()
    ).relu()
    logits = (scores * w_scaled.squeeze(0).unsqueeze(-1)).sum(0)[:14]
    expected_top = logits.topk(6).indices.tolist()
    assert idx_out[1, 1].tolist() == expected_top

    # Attention init parity
    draft_cfg = DFly2Config(
        model_arch="dflash",
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
        vocab_size=97,
        rms_norm_eps=1e-5,
        num_target_layers=2,
        target_hidden_size=256,
        target_num_hidden_layers=5,
        target_layer_ids=[1, 3],
        mask_token_id=96,
        target_kv_layers=[2, 4],
        target_index_layer=[2, 4],
        target_index_topk=6,
        target_attn_init_layers=[2, 4],
        attention_type="mistral5_mqa",
        dsa_backend="grouped",
    )
    draft = DFly2DraftModel(draft_cfg)
    init_attention_from_mistral5_target(draft, str(ckpt2), [2, 4])
    torch.testing.assert_close(
        draft.layers[0].input_layernorm.weight, t2["layers.4.attention_norm.weight"].float()
    )
    torch.testing.assert_close(draft.layers[0].self_attn.k_proj.weight, wk2.float())
    torch.testing.assert_close(draft.layers[1].self_attn.v_proj.weight, mxfp8_quant_dequant(
        t2["layers.8.attention.wv.weight"], t2["layers.8.attention.wv.qscale_weight"]
    ).float())


def test_mistral5_mqa_backends_and_muon_head_rows():
    assert "mistral5_mqa" in draft_attention_types()
    cfg_grouped = DFly2Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
        vocab_size=64,
        num_target_layers=1,
        target_hidden_size=128,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
        mask_token_id=63,
        attention_type="mistral5_mqa",
        dsa_backend="grouped",
    )
    attn_g = build_draft_attention(cfg_grouped, 0)
    assert isinstance(attn_g, Mistral5DraftMQAAttention)
    assert attn_g.muon_head_rows() == {"q_proj.weight": 256}

    attn_t = Mistral5DraftMQAAttention(
        SimpleNamespace(**{**cfg_grouped.to_dict(), "dsa_backend": "torch"})
    )
    attn_f = Mistral5DraftMQAAttention(
        SimpleNamespace(**{**cfg_grouped.to_dict(), "dsa_backend": "flex_attention"})
    )
    attn_t.load_state_dict(attn_g.state_dict())
    attn_f.load_state_dict(attn_g.state_dict())

    torch.manual_seed(0)
    draft_h = torch.randn(2, 8, 128, requires_grad=True)
    ctx_latent = torch.randn(2, 12, 512)
    pos_d = torch.arange(8).unsqueeze(0).expand(2, -1)
    pos_c = torch.arange(12).unsqueeze(0).expand(2, -1)
    # Mix valid indices (0..11 context, 12..19 draft) and -1 padding, including one all-masked row.
    indices = torch.tensor(
        [
            [[0, 2, 5, 12, -1, -1]] * 4 + [[1, 3, 7, 16, 17, -1]] * 4,
            [[0, 4, 9, 12, 13, 14]] * 4 + [[-1, -1, -1, -1, -1, -1]] * 4,
        ],
        dtype=torch.int32,
    )
    out_g = attn_g(draft_h, None, pos_d, pos_c, sparse_kv_indices=indices, context_latent=ctx_latent)
    out_t = attn_t(draft_h, None, pos_d, pos_c, sparse_kv_indices=indices, context_latent=ctx_latent)
    out_f = attn_f(draft_h, None, pos_d, pos_c, sparse_kv_indices=indices, context_latent=ctx_latent)
    torch.testing.assert_close(out_g, out_t, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out_g, out_f, rtol=1e-4, atol=1e-5)
    out_g.sum().backward()
    assert draft_h.grad is not None and torch.isfinite(draft_h.grad).all()


def test_dfly2_dspark_dpace_and_muon_step_end_to_end(tmp_path):
    tmpdir = None
    if not dist.is_initialized():
        tmpdir = tempfile.TemporaryDirectory()
        dist.init_process_group(
            backend="gloo", init_method=f"file://{tmpdir.name}/pg", world_size=1, rank=0
        )
    try:
        dim, head_dim, vocab = 256, 256, 97
        params = _synthetic_mistral5_params(
            dim=dim,
            n_heads=16,
            n_kv_heads=1,
            head_dim=head_dim,
            vocab_size=vocab,
            pattern="M-*E*E*E*E",
            index_topk=6,
            index_n_heads=4,
            index_head_dim=128,
            with_mxfp8=True,
        )
        tensors = _write_synthetic_mistral5_ckpt(tmp_path, params, with_qscale=True)

        draft_cfg = DFly2Config(
            model_arch="dflash",
            hidden_size=dim,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=1,
            head_dim=head_dim,
            vocab_size=vocab,
            rms_norm_eps=1e-5,
            num_target_layers=2,
            target_hidden_size=dim,
            target_num_hidden_layers=5,
            target_layer_ids=[1, 3],
            mask_token_id=vocab - 1,
            target_kv_layers=[2, 4],
            target_index_layer=[2, 4],
            target_index_topk=6,
            target_attn_init_layers=[2, 4],
            attention_type="mistral5_mqa",
            draft_mlp_type="dense",
            dsa_backend="grouped",
            mtp_fusion="slot0",
            mtp_fusion_init="random",
            enable_hidden_correction=True,
            hidden_correction_intermediate_size=dim,
            enable_confidence_head=True,
            markov_rank=0,
            confidence_head_with_markov=False,
            tie_word_embeddings=False,
        )
        draft = DFly2DraftModel(draft_cfg).to(torch.bfloat16)
        draft.load_embedding(str(tmp_path), "tok_embeddings.weight")
        init_attention_from_mistral5_target(draft, str(tmp_path), [2, 4])
        draft.freeze_embedding()

        head_rows = muon_head_rows(draft)
        assert head_rows == {
            "layers.0.self_attn.q_proj.weight": 256,
            "layers.1.self_attn.q_proj.weight": 256,
        }
        opt = BF16Optimizer(
            draft,
            lr=5e-4,
            min_lr=5e-5,
            weight_decay=0.01,
            muon_weight_decay=0.1,
            betas=(0.9, 0.95),
            max_grad_norm=1.0,
            total_steps=10,
            warmup_ratio=0.1,
            decay_style="cosine",
            optimizer_type="muon",
            muon_head_rows=head_rows,
        )

        wrapper = DSparkModel(
            draft_model=draft,
            block_size=4,
            num_anchors=2,
            loss_objective="dpace",
            dpace_alpha=0.5,
            ce_loss_alpha=0.0,
            l1_loss_alpha=0.0,
            kl_loss_weight=1.0,
            e2e_tv_loss_weight=1.0,
            e2e_tv_vocab_chunk=32,
            confidence_head_alpha=1.0,
            causal_attn=True,
            fp32_lm_head=True,
        )
        reuse = Mistral5TargetReuse.from_pretrained(
            str(tmp_path), kv_layers=[2, 4], index_layers=[2, 4], topk=6, device="cpu"
        )
        wrapper.attach_target_indexers(reuse.indexers())
        wrapper.attach_target_kv_latents(reuse.kv_modules())

        lm_head_weight = tensors["output.weight"]
        target_norm = TargetLMHead.from_pretrained(
            str(tmp_path),
            lm_head_key="output.weight",
            norm_key="norm.weight",
            load_norm=True,
            device="cpu",
            dtype=torch.bfloat16,
        ).norm

        torch.manual_seed(13)
        seq_len = 24
        input_ids = torch.randint(0, vocab - 1, (1, seq_len))
        loss_mask = torch.ones(1, seq_len)
        hidden_list = [
            torch.randn(1, seq_len, dim, dtype=torch.bfloat16),
            torch.randn(1, seq_len, dim, dtype=torch.bfloat16),
        ]
        last_hidden = torch.randn(1, seq_len, dim, dtype=torch.bfloat16)

        emb_before = draft.embed_tokens.weight.detach().clone()
        q0_before = draft.layers[0].self_attn.q_proj.weight.detach().clone()

        for _ in range(2):
            loss, acc, loss_pp, acc_pp, count_pp, components = wrapper(
                input_ids=input_ids,
                hidden_states_list=hidden_list,
                loss_mask=loss_mask,
                lm_head_weight=lm_head_weight,
                last_hidden_states=last_hidden,
                target_norm=target_norm,
                injected_anchors=torch.tensor([[5, 16]]),
            )
            assert torch.isfinite(loss)
            for key in ("kl_loss", "e2e_tv_loss", "confidence_loss", "confidence_mae"):
                assert key in components and torch.isfinite(components[key])
            loss.backward()
            assert draft.layers[0].self_attn.q_proj.weight.grad is not None
            grad_norm = opt.step()
            assert torch.isfinite(grad_norm) and grad_norm > 0
        assert torch.equal(draft.embed_tokens.weight, emb_before)
        assert not torch.equal(draft.layers[0].self_attn.q_proj.weight, q0_before)
    finally:
        if tmpdir is not None:
            dist.destroy_process_group()
            tmpdir.cleanup()


def test_hf_export_key_contract_matches_spec_4_4(tmp_path):
    from tools.convert_to_hf import _save_without_vocab_pruning

    cfg = AutoDraftModelConfig.from_file(
        str(ROOT / "angelspec/config/dfly2_nemochonk_95b_nano_draft_config.json")
    )
    with torch.device("meta"):
        model = AutoDraftModel.from_config(cfg)
    keys = set(model.state_dict().keys())

    expected = {
        "embed_tokens.weight",
        "final_norm.weight",
        "mtp_fusion.enorm.weight",
        "mtp_fusion.hnorm.weight",
        "mtp_fusion.eh_proj.weight",
        "mtp_fusion.gate",
        "hidden_correction.hidden_norm.weight",
        "hidden_correction.embed_norm.weight",
        "hidden_correction.gate_proj.weight",
        "hidden_correction.up_proj.weight",
        "hidden_correction.down_proj.weight",
        "confidence_head.proj.weight",
        "confidence_head.proj.bias",
    }
    for i in range(4):
        expected.update(
            {
                f"layers.{i}.input_layernorm.weight",
                f"layers.{i}.post_attention_layernorm.weight",
                f"layers.{i}.self_attn.q_proj.weight",
                f"layers.{i}.self_attn.k_proj.weight",
                f"layers.{i}.self_attn.v_proj.weight",
                f"layers.{i}.self_attn.o_proj.weight",
                f"layers.{i}.mlp.gate_proj.weight",
                f"layers.{i}.mlp.up_proj.weight",
                f"layers.{i}.mlp.down_proj.weight",
            }
        )
    assert keys == expected
    assert not any(k.startswith(("model.", "context_proj", "context_norm")) for k in keys)

    # Materialize a tiny DFly2 + mistral5_mqa model and verify convert_to_hf export.
    tiny_raw = {
        "architectures": ["DFly2DraftModel"],
        "model_type": "dfly2",
        "model_arch": "dflash",
        "layer_arch": "dflash",
        "hidden_size": 64,
        "intermediate_size": 192,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 128,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "num_target_layers": 2,
        "target_hidden_size": 64,
        "target_num_hidden_layers": 5,
        "target_layer_ids": [1, 3],
        "mask_token_id": 99,
        "target_kv_layers": [2, 4],
        "target_index_layer": [2, 4],
        "target_index_topk": 8,
        "attention_type": "mistral5_mqa",
        "dsa_backend": "grouped",
        "mtp_fusion": "slot0",
        "mtp_fusion_init": "random",
        "enable_hidden_correction": True,
        "hidden_correction_intermediate_size": 64,
        "enable_confidence_head": True,
        "markov_rank": 0,
        "confidence_head_with_markov": False,
    }
    tiny_cfg = AutoDraftModelConfig.from_dict(tiny_raw)
    tiny_model = AutoDraftModel.from_config(tiny_cfg, torch_dtype=torch.bfloat16)
    export_dir = tmp_path / "hf_out"
    export_dir.mkdir()
    _save_without_vocab_pruning(
        tiny_model, str(export_dir), tiny_raw, tiny_raw["vocab_size"], export_for_vllm=True
    )
    saved_tensors = load_file(str(export_dir / "model.safetensors"))
    assert "layers.0.self_attn.q_proj.weight" in saved_tensors
    assert saved_tensors["layers.0.self_attn.q_proj.weight"].shape == (4096, 64)
    assert saved_tensors["layers.0.self_attn.k_proj.weight"].shape == (256, 64)
    assert saved_tensors["layers.0.self_attn.v_proj.weight"].shape == (256, 64)
    assert saved_tensors["layers.0.self_attn.o_proj.weight"].shape == (64, 4096)
    saved_cfg = json.loads((export_dir / "config.json").read_text())
    assert saved_cfg["model_type"] == "dfly2"
    assert saved_cfg["attention_type"] == "mistral5_mqa"


def test_nemochonk_chat_template_and_parser():
    for name in ("nemochonk", "mistral5"):
        tmpl = TEMPLATE_REGISTRY.get(name)
        assert tmpl.parser_type == "mistral5"
        assert tmpl.end_of_turn_token == "</s>"

    if REAL_NEMOCHONK_DIR is not None and REAL_NEMOCHONK_DIR.is_dir():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(REAL_NEMOCHONK_DIR))
        parser = create_parser(tok, TEMPLATE_REGISTRY.get("nemochonk"))
        assert isinstance(parser, Mistral5Parser)
        conv = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "reasoning_content": "plan", "content": "Hello!"},
        ]
        formatted = parser.format(conv)
        assert formatted == (
            "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]"
            "[INST]Hi[/INST][THINK]plan[/THINK]Hello!</s>"
        )
        input_ids, loss_mask = parser.parse(conv, max_length=128)
        supervised_text = tok.decode(input_ids[loss_mask == 1].tolist())
        assert "[THINK]" in supervised_text and "Hello!" in supervised_text and "</s>" in supervised_text
        assert "[INST]" not in supervised_text


def test_deep_gemm_mqa_logits_falls_back_when_unsupported(monkeypatch):
    """Regression test: _deep_gemm_mqa_logits must check is_deep_gemm_supported(), not just has_deep_gemm()."""
    from angelspec.models.target import dsv41_target

    fake_dg = ModuleType("vllm.utils.deep_gemm")
    fake_dg.has_deep_gemm = lambda: True
    fake_dg.is_deep_gemm_supported = lambda: False

    def _fake_fp8_fp4_mqa_logits(q, k, weights, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k):
        raise AssertionError("Should not select DeepGEMM when is_deep_gemm_supported() is False")

    fake_dg.fp8_fp4_mqa_logits = _fake_fp8_fp4_mqa_logits
    fake_utils = ModuleType("vllm.utils")
    fake_utils.deep_gemm = fake_dg
    fake_vllm = ModuleType("vllm")
    fake_vllm.utils = fake_utils

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.deep_gemm", fake_dg)
    dsv41_target._deep_gemm_mqa_logits.cache_clear()
    try:
        assert dsv41_target._deep_gemm_mqa_logits() is None
    finally:
        dsv41_target._deep_gemm_mqa_logits.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_flex_sparse_mqa_attention_cuda_short_query():
    """Regression test: flex_sparse_mqa_attention must work on CUDA for short queries (< 128) at NemoChonk MQA dims."""
    from angelspec.models.draft.mistral5_mqa import (
        flex_sparse_mqa_attention,
        torch_sparse_mqa_attention,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    q = torch.randn(1, 16, 16, 256, dtype=torch.bfloat16, device=device, requires_grad=True)
    k = torch.randn(1, 52, 1, 256, dtype=torch.bfloat16, device=device, requires_grad=True)
    v = torch.randn(1, 52, 1, 256, dtype=torch.bfloat16, device=device, requires_grad=True)
    indices = torch.randint(0, 52, (1, 16, 16), device=device)

    ref = torch_sparse_mqa_attention(q.detach(), k.detach(), v.detach(), indices, scaling=256**-0.5)
    out = flex_sparse_mqa_attention(q, k, v, indices, scaling=256**-0.5)
    out.sum().backward()
    assert q.grad is not None and torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_qad_plan_and_shards_loaders(tmp_path):
    """Verify QAD plan.jsonl and safetensors shards loaders produce exact input_ids & packed_loss_mask."""
    import numpy as np
    from safetensors.numpy import save_file

    from angelspec.data.dataset import load_training_dataset
    from angelspec.data.qad_plan import is_qad_plan_path, is_qad_shards_path
    from angelspec.data.utils import unpack_loss_mask

    corpus_path = tmp_path / "corpus.jsonl"
    rec0 = {
        "id": "conv-0",
        "turns": [
            {"prompt_token_ids": [1, 36, 37, 3, 10, 4], "completion_token_ids": [34, 20, 35, 2]},
            {
                "prompt_token_ids": [1, 36, 37, 3, 10, 4, 34, 20, 35, 2, 3, 11, 4],
                "completion_token_ids": [21, 22, 2],
            },
        ],
    }
    line0 = (json.dumps(rec0) + "\n").encode()
    corpus_path.write_bytes(line0)

    plan_dir = tmp_path / "plan_v1"
    plan_dir.mkdir()
    (plan_dir / "plan_meta.json").write_text(
        json.dumps(
            {
                "corpus": [{"path": str(corpus_path), "size": len(line0), "mtime": 0.0}],
                "max_len": 64,
                "min_completion": 2,
            }
        )
    )
    (plan_dir / "plan.jsonl").write_text(
        json.dumps(
            {
                "f": 0,
                "o": 0,
                "id": "conv-0",
                "src": "unit",
                "eff": "low",
                "seg": 0,
                "turns": [0, 1],
                "len": 16,
                "ntgt": 7,
                "cut": False,
                "shard": 0,
            }
        )
        + "\n"
    )
    assert is_qad_plan_path(str(plan_dir))
    assert not is_qad_shards_path(str(plan_dir))

    args = SimpleNamespace(
        train_data_path=str(plan_dir),
        data_format=None,
        max_seq_length=32,
        min_seq_length=0,
        min_loss_tokens=2,
        drop_overlength=False,
        cache_dir=str(tmp_path / "cache"),
        num_proc=1,
        qad_max_samples=-1,
    )
    samples = load_training_dataset(args)
    assert len(samples) == 1
    s = samples[0]
    assert s["data_id"] == "conv-0#seg0"
    assert s["input_ids"].tolist() == [1, 36, 37, 3, 10, 4, 34, 20, 35, 2, 3, 11, 4, 21, 22, 2]
    mask = unpack_loss_mask(s["packed_loss_mask"]).tolist()
    assert mask == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1]

    # Shard loader test (e.g., heldout_kl)
    shard_dir = tmp_path / "heldout"
    (shard_dir / "shards").mkdir(parents=True)
    save_file(
        {
            "tokens": np.array(s["input_ids"].tolist(), dtype=np.int32),
            "seq_cu": np.array([0, 16], dtype=np.int64),
            "tgt_cu": np.array([0, 7], dtype=np.int64),
            "tgt_pos": np.array([6, 7, 8, 9, 13, 14, 15], dtype=np.int32),
        },
        str(shard_dir / "shards" / "shard_00000.safetensors"),
        metadata={"meta": json.dumps([{"id": "conv-0", "src": "unit", "eff": "low", "seg": 0}])},
    )
    assert is_qad_shards_path(str(shard_dir))
    shard_args = SimpleNamespace(**{**args.__dict__, "train_data_path": str(shard_dir)})
    shard_samples = load_training_dataset(shard_args)
    assert len(shard_samples) == 1
    assert shard_samples[0]["input_ids"].tolist() == s["input_ids"].tolist()
    assert shard_samples[0]["packed_loss_mask"] == s["packed_loss_mask"]


def test_mistral5_mqa_compact_rope_parity_permutation_and_grad():
    draft_cfg = AutoDraftModelConfig.from_file(
        str(ROOT / "angelspec/config/dfly2_nemochonk_95b_nano_compact_rope_draft_config.json")
    )
    assert isinstance(draft_cfg, DFly2Config)
    assert float(draft_cfg.compact_rope_theta) == 10000.0
    assert int(draft_cfg.compact_rope_dim) == 256

    for rope_dim in (256, 64):
        cfg_g = DFly2Config(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=16,
            num_key_value_heads=1,
            head_dim=256,
            vocab_size=64,
            num_target_layers=1,
            target_hidden_size=128,
            target_num_hidden_layers=4,
            target_layer_ids=[1],
            mask_token_id=63,
            attention_type="mistral5_mqa",
            dsa_backend="grouped",
            compact_rope_theta=10000.0,
            compact_rope_dim=rope_dim,
        )
        attn_g = build_draft_attention(cfg_g, 0)
        attn_t = Mistral5DraftMQAAttention(
            SimpleNamespace(**{**cfg_g.to_dict(), "dsa_backend": "torch"})
        )
        attn_t.load_state_dict(attn_g.state_dict())
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda:0"))
        for dev in devices:
            attn_g.to(dev)
            attn_t.to(dev)
            torch.manual_seed(7)
            draft_h = torch.randn(2, 8, 128, device=dev, requires_grad=True)
            ctx_latent = torch.randn(2, 12, 512, device=dev)
            pos_d = torch.arange(8, device=dev).unsqueeze(0).expand(2, -1)
            pos_c = torch.arange(12, device=dev).unsqueeze(0).expand(2, -1)
            # Unordered context keys (< 12) + causal draft block keys (12..19) + -1 padding.
            indices = torch.tensor(
                [
                    [
                        [9, 2, 5, 12, -1, -1, -1, -1],
                        [9, 2, 5, 12, 13, -1, -1, -1],
                        [9, 2, 5, 12, 13, 14, -1, -1],
                        [9, 2, 5, 12, 13, 14, 15, -1],
                        [11, 1, 7, 16, -1, -1, -1, -1],
                        [11, 1, 7, 16, 17, -1, -1, -1],
                        [11, 1, 7, 16, 17, 18, -1, -1],
                        [11, 1, 7, 16, 17, 18, 19, -1],
                    ],
                    [
                        [10, 0, 4, 12, -1, -1, -1, -1],
                        [10, 0, 4, 12, 13, -1, -1, -1],
                        [10, 0, 4, 12, 13, 14, -1, -1],
                        [10, 0, 4, 12, 13, 14, 15, -1],
                        [-1, -1, -1, -1, -1, -1, -1, -1],
                        [-1, -1, -1, -1, -1, -1, -1, -1],
                        [-1, -1, -1, -1, -1, -1, -1, -1],
                        [-1, -1, -1, -1, -1, -1, -1, -1],
                    ],
                ],
                dtype=torch.int32,
                device=dev,
            )
            # Permuting key order + padding slots must yield identical output after sorting.
            perm_indices = indices[..., [3, 6, 0, 4, 7, 1, 5, 2]].contiguous()
            out_g = attn_g(
                draft_h, None, pos_d, pos_c, sparse_kv_indices=indices, context_latent=ctx_latent
            )
            out_t = attn_t(
                draft_h, None, pos_d, pos_c, sparse_kv_indices=indices, context_latent=ctx_latent
            )
            out_perm = attn_g(
                draft_h,
                None,
                pos_d,
                pos_c,
                sparse_kv_indices=perm_indices,
                context_latent=ctx_latent,
            )
            torch.testing.assert_close(out_g, out_t, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(out_g, out_perm, rtol=0.0, atol=0.0)
            # Verify Compact RoPE actually differs from NoPE.
            attn_nope = Mistral5DraftMQAAttention(
                SimpleNamespace(**{**cfg_g.to_dict(), "compact_rope_theta": 0.0})
            ).to(dev)
            attn_nope.load_state_dict(attn_g.state_dict())
            out_nope = attn_nope(
                draft_h, None, pos_d, pos_c, sparse_kv_indices=indices, context_latent=ctx_latent
            )
            assert (out_g - out_nope).abs().max().item() > 1e-2

            # Verify gradient flow on grouped backend.
            attn_g.zero_grad()
            out_g.sum().backward()
            assert draft_h.grad is not None and torch.isfinite(draft_h.grad).all()
            assert draft_h.grad.abs().max().item() > 0.0
            for name, p in attn_g.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for {name}"


def test_mistral5_parser_assistant_span_multiturn_and_tools():
    """Standalone test (no real checkpoint): Mistral5Parser.ASSISTANT_SPAN with tools, preformatted, and last_turn_only."""

    class _CharTokenizer:
        bos_token = "<s>"
        eos_token = "</s>"
        eos_token_id = 2
        pad_token_id = 0
        chat_template = None

        def __call__(
            self,
            text,
            max_length=4096,
            truncation=True,
            return_offsets_mapping=True,
            return_tensors="pt",
            add_special_tokens=False,
        ):
            chars = list(text)[:max_length] if truncation else list(text)
            ids = torch.tensor([[ord(c) for c in chars]], dtype=torch.long)
            offsets = torch.tensor([[(i, i + 1) for i in range(len(chars))]], dtype=torch.long)
            return SimpleNamespace(input_ids=ids, offset_mapping=offsets)

        @staticmethod
        def decode(ids):
            return "".join(chr(i) for i in ids)

    tok = _CharTokenizer()
    parser = create_parser(tok, TEMPLATE_REGISTRY.get("nemochonk"))
    assert isinstance(parser, Mistral5Parser)

    preformatted_text = (
        "<s>[SYSTEM_PROMPT]Be helpful.[/SYSTEM_PROMPT]"
        "[INST]What is 2+2?[/INST]"
        "[THINK]use calc[/THINK][TOOL_CALLS]calc(2+2)"
        "[TOOL_RESULTS]4[/TOOL_RESULTS]"
        "[THINK]got 4[/THINK]The answer is 4.</s>"
        "[INST]And 3+3?[/INST]"
        "The answer is 6.</s>"
    )
    input_ids, loss_mask = parser.parse(preformatted_text, max_length=2048, preformatted=True)
    supervised = tok.decode(input_ids[loss_mask == 1].tolist())
    assert "[THINK]use calc[/THINK][TOOL_CALLS]calc(2+2)" in supervised
    assert "[THINK]got 4[/THINK]The answer is 4.</s>" in supervised
    assert "The answer is 6.</s>" in supervised
    assert "[TOOL_RESULTS]" not in supervised
    assert "4[/TOOL_RESULTS]" not in supervised
    assert "[INST]" not in supervised
    assert "What is 2+2?" not in supervised
    assert "And 3+3?" not in supervised

    # last_turn_only=True should supervise only the final assistant span.
    input_ids_last, loss_mask_last = parser.parse(
        preformatted_text, max_length=2048, preformatted=True, last_turn_only=True
    )
    supervised_last = tok.decode(input_ids_last[loss_mask_last == 1].tolist())
    assert supervised_last == "The answer is 6.</s>"

    # Greedy [/INST] regression: two [INST]...[/INST] turns without </s> between them
    # must not swallow the first assistant response into the [INST] header match.
    no_eos_text = "<s>[INST]u1[/INST]a1</s>[INST]u2[/INST]a2</s>"
    spans = [m.group(1) for m in Mistral5Parser.ASSISTANT_SPAN.finditer(no_eos_text)]
    assert spans == ["a1</s>", "a2</s>"]


def test_non_mistral5_params_json_rejected_by_loaders(tmp_path):
    """Non-Mistral5 params.json-only dirs must not be misidentified as Mistral5."""
    from tools.convert_to_hf import _generate_config_from_target

    (tmp_path / "params.json").write_text(
        json.dumps({"dim": 4096, "n_layers": 32, "n_heads": 32, "vocab_size": 32000})
    )
    assert not is_mistral5_target(load_target_config(str(tmp_path)))

    with pytest.raises((OSError, ValueError)):
        load_hf_target_config(str(tmp_path))

    with pytest.raises((OSError, ValueError)):
        _generate_config_from_target(str(tmp_path), str(tmp_path / "out_config.json"))


def test_parse_mistral5_params_max_pos_and_amax_floor_defaults():
    """Verify max_position_embeddings without max_seq_len, default 1e-10 amax floors, and zero qscale."""
    params = _synthetic_mistral5_params()
    params["max_position_embeddings"] = 32768
    params.pop("max_seq_len", None)
    parsed = parse_mistral5_params(params)
    assert parsed["max_position_embeddings"] == 32768
    assert parsed["dsa_fp8_indexer_k_amax_floor"] == pytest.approx(1e-10)
    assert parsed["dsa_fp8_indexer_q_amax_floor"] == pytest.approx(1e-10)

    # Zero qscale must not produce NaN/Inf in mxfp8_quant_dequant.
    weight = torch.randn(4, 32, dtype=torch.bfloat16)
    qscale = torch.zeros(4, 1, dtype=torch.float32)
    out = mxfp8_quant_dequant(weight, qscale)
    assert torch.isfinite(out).all()
    assert (out == 0).all()


def test_qad_plan_and_shards_duplicate_data_id_deduplication(tmp_path):
    """Verify duplicate data_ids are deduplicated across repeated and skipped rows."""
    import numpy as np
    from safetensors.numpy import save_file

    from angelspec.data.qad_plan import load_qad_plan_dataset, load_qad_shards_dataset

    corpus_path = tmp_path / "corpus.jsonl"
    rec = {
        "id": "dup-conv",
        "turns": [
            {"prompt_token_ids": [1, 2, 3, 4], "completion_token_ids": [5, 6, 7, 8]},
        ],
    }
    line = (json.dumps(rec) + "\n").encode()
    corpus_path.write_bytes(line)

    plan_dir = tmp_path / "dup_plan"
    plan_dir.mkdir()
    (plan_dir / "plan_meta.json").write_text(
        json.dumps(
            {
                "corpus": [{"path": str(corpus_path), "size": len(line), "mtime": 0.0}],
                "max_len": 64,
                "min_completion": 2,
            }
        )
    )
    item = {
        "f": 0,
        "o": 0,
        "id": "dup-conv",
        "src": "unit",
        "eff": "low",
        "seg": 0,
        "turns": [0],
        "len": 8,
        "ntgt": 4,
        "cut": False,
        "shard": 0,
    }
    (plan_dir / "plan.jsonl").write_text("\n".join(json.dumps(item) for _ in range(3)) + "\n")
    plan_args = SimpleNamespace(
        train_data_path=str(plan_dir),
        max_seq_length=32,
        min_seq_length=0,
        min_loss_tokens=2,
        drop_overlength=False,
        cache_dir=str(tmp_path / "cache"),
        num_proc=1,
        qad_max_samples=-1,
    )
    plan_samples = load_qad_plan_dataset(plan_args)
    plan_ids = [s["data_id"] for s in plan_samples]
    assert len(plan_ids) == 3
    assert len(set(plan_ids)) == 3

    # Shards with repeated IDs where the middle duplicate is skipped (low_loss).
    shard_dir = tmp_path / "dup_shards"
    (shard_dir / "shards").mkdir(parents=True)
    save_file(
        {
            "tokens": np.array(
                [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6], dtype=np.int32
            ),
            "seq_cu": np.array([0, 6, 12, 18], dtype=np.int64),
            "tgt_cu": np.array([0, 3, 4, 7], dtype=np.int64),
            "tgt_pos": np.array([3, 4, 5, 5, 3, 4, 5], dtype=np.int32),
        },
        str(shard_dir / "shards" / "shard_00000.safetensors"),
        metadata={
            "meta": json.dumps(
                [
                    {"id": "dup-conv", "src": "unit", "eff": "low", "seg": 0},
                    {"id": "dup-conv", "src": "unit", "eff": "low", "seg": 0},
                    {"id": "dup-conv", "src": "unit", "eff": "low", "seg": 0},
                ]
            )
        },
    )
    shard_args = SimpleNamespace(
        train_data_path=str(shard_dir),
        max_seq_length=32,
        min_seq_length=0,
        min_loss_tokens=2,
        drop_overlength=False,
        qad_max_samples=-1,
    )
    shard_samples = load_qad_shards_dataset(shard_args)
    shard_ids = [s["data_id"] for s in shard_samples]
    assert len(shard_ids) == 2
    assert len(set(shard_ids)) == 2


def test_compact_rope_validation_errors():
    """Verify compact_rope_theta validation (<0 / NaN) and flex_attention rejection."""
    base_cfg = dict(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
        vocab_size=64,
        num_target_layers=1,
        target_hidden_size=128,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
        mask_token_id=63,
        attention_type="mistral5_mqa",
        dsa_backend="grouped",
    )
    for bad_theta in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="compact_rope_theta"):
            Mistral5DraftMQAAttention(DFly2Config(**base_cfg, compact_rope_theta=bad_theta))

    with pytest.raises(ValueError, match="grouped"):
        Mistral5DraftMQAAttention(
            DFly2Config(**{**base_cfg, "dsa_backend": "flex_attention"}, compact_rope_theta=10000.0)
        )

