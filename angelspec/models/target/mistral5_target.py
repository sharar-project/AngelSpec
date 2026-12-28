"""Mistral5 / NemoChonk-95B-Nano target adapter, sparse reuse (KV + indexer), and
attention initialization for DFly2 drafters.

Mistral5 checkpoints (e.g. ``NemoChonk-Nano-95B-A7B-Preview``) ship ``params.json``
instead of ``config.json`` and store Megatron sublayers (``n_layers = 72``) that fold
into ``40`` decoder blocks via ``hybrid_layer_pattern``. Sparse MQA blocks (``*``)
use NoPE multi-query attention (16 Q heads, 1 KV head, ``head_dim = 256``) and a NoPE
lightning indexer (4 heads, ``head_dim = 128``, ``topk = 2048``), fed by the
``attention_norm`` RMSNorm over the 3-stream wide-residual readout.
"""

import glob
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from angelspec.models.target.dsv41_target import _deep_gemm_mqa_logits, index_logits, rms_norm
from angelspec.models.target.target_indexer import (
    _text_config,
    document_starts,
    load_target_config,
)
from angelspec.utils.logging import logger

MISTRAL5_MODEL_TYPE = "mistral5"
_FP8_MAX = 448.0
_FP8_GROUP = 128
_SCORE_BUDGET = 1 << 30
_DEEPGEMM_MIN_HEADS = 32

_HYBRID_MIXER_SYMBOLS = {"M": "linear_attention", "*": "full_attention"}
_HYBRID_FFN_SYMBOLS = {"-": "dense", "E": "moe"}


def parse_hybrid_layer_pattern(pattern: str) -> Tuple[List[str], List[str]]:
    """Fold ``hybrid_layer_pattern`` into per-block ``(layer_types, ffn_layer_types)``."""
    mixers: List[str] = []
    ffns: List[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern {pattern!r}"
            )
    return mixers, ffns


def sublayer_mapping(pattern: str) -> Tuple[List[int], List[int]]:
    """Return ``(sublayer_to_block, block_to_mixer_sublayer)`` for Megatron sublayers."""
    sublayer_to_block: List[int] = []
    block_to_mixer_sublayer: List[int] = []
    block = -1
    for sublayer_idx, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
            block_to_mixer_sublayer.append(sublayer_idx)
        sublayer_to_block.append(block)
    return sublayer_to_block, block_to_mixer_sublayer


def _expand_sharing_pattern(values: List[str], target_len: int) -> List[str]:
    if len(values) == target_len:
        return list(values)
    if len(values) == 1:
        return values * target_len
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"Cannot expand sharing pattern of length {len(values)} to {target_len}")


def is_raw_mistral5_params(config: dict) -> bool:
    residual = config.get("residual")
    return bool(
        config.get("hybrid_layer_pattern")
        and config.get("gdp")
        and isinstance(residual, dict)
        and isinstance(residual.get("wide_residual"), dict)
    )


def parse_mistral5_params(params: dict) -> dict:
    """Convert a Mistral5 ``params.json`` dict into a normalized config dict.

    If ``params`` is already normalized (``model_type == "mistral5"``), fills any
    derived sublayer mapping fields if missing and returns a copy.
    """
    if params.get("model_type") == MISTRAL5_MODEL_TYPE and "layer_types" in params:
        out = dict(params)
        if "block_to_mixer_sublayer" not in out and out.get("hybrid_layer_pattern"):
            s2b, b2s = sublayer_mapping(out["hybrid_layer_pattern"])
            out["sublayer_to_block"] = s2b
            out["block_to_mixer_sublayer"] = b2s
        return out

    pattern = params["hybrid_layer_pattern"]
    n_sublayers = int(params["n_layers"])
    if len(pattern) != n_sublayers:
        raise ValueError(
            f"hybrid_layer_pattern={pattern!r} has {len(pattern)} sublayers, "
            f"but n_layers={n_sublayers}"
        )
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    sublayer_to_block, block_to_mixer_sublayer = sublayer_mapping(pattern)

    max_pos = (
        max(
            int(params.get("max_position_embeddings") or 0),
            int(params.get("max_seq_len") or 0),
        )
        or 128_000
    )
    out: dict = {
        "model_type": MISTRAL5_MODEL_TYPE,
        "architectures": ["Mistral5ForCausalLM"],
        "hidden_size": int(params["dim"]),
        "vocab_size": int(params["vocab_size"]),
        "num_hidden_layers": len(layer_types),
        "n_sublayers": n_sublayers,
        "num_attention_heads": int(params["n_heads"]),
        "num_key_value_heads": int(params["n_kv_heads"]),
        "head_dim": int(params["head_dim"]),
        "intermediate_size": int(params.get("hidden_dim", int(params["dim"]) * 4)),
        "rms_norm_eps": float(params.get("norm_eps", 1e-5)),
        "tie_word_embeddings": bool(params.get("tied_embeddings", False)),
        "max_position_embeddings": max_pos,
        "rope_theta": float(params.get("rope_theta", 10000.0)),
        "nope": params.get("nope"),
        "hybrid_layer_pattern": pattern,
        "layer_types": layer_types,
        "ffn_layer_types": ffn_layer_types,
        "sublayer_to_block": sublayer_to_block,
        "block_to_mixer_sublayer": block_to_mixer_sublayer,
        "torch_dtype": "bfloat16",
    }

    wide_residual = params["residual"]["wide_residual"]
    out["num_residual_streams"] = int(wide_residual["num_residuals"])
    out["wide_residual_max_forget"] = float(wide_residual["retention"]["max_forget"])

    quant = params.get("quantization")
    if quant:
        out["quantization_config"] = {
            "quant_method": "mistral5",
            "mxfp8_linears": bool(quant),
            "block_size_out": int(quant.get("block_size_out", 1)),
            "block_size_in": int(quant.get("block_size_in", 32)),
            "use_ue8m0_for_qscales": bool(quant.get("use_ue8m0_for_qscales", True)),
        }

    dsa = params.get("dsa") or {}
    if dsa and dsa.get("topk"):
        out["index_topk"] = int(dsa["topk"])
        out["index_n_heads"] = int(dsa["n_heads"])
        out["index_head_dim"] = int(dsa["head_dim"])
        out["index_rope_head_dim"] = int(dsa.get("rope_head_dim", 0))
        out["indexer_norm_eps"] = float(dsa.get("norm_eps", 1e-6))
        out["dsa_fp8_indexer"] = bool(dsa.get("fp8_indexer", True))
        out["dsa_fp8_kv_cache"] = bool(dsa.get("fp8_kv_cache", False))
        out["dsa_fp8_kv_cache_scale_floor"] = float(dsa.get("fp8_kv_cache_scale_floor") or 0.0)
        k_amax_floor = dsa.get("fp8_indexer_k_amax_floor")
        q_amax_floor = dsa.get("fp8_indexer_q_amax_floor")
        out["dsa_fp8_indexer_k_amax_floor"] = 1e-10 if k_amax_floor is None else float(k_amax_floor)
        out["dsa_fp8_indexer_q_amax_floor"] = 1e-10 if q_amax_floor is None else float(q_amax_floor)
        sharing_str = dsa.get("sharing")
        if sharing_str is not None:
            sublayer_sharing = _expand_sharing_pattern(sharing_str.split(","), len(pattern))
            block_sharing = [
                mode for mode, ch in zip(sublayer_sharing, pattern) if ch in _HYBRID_MIXER_SYMBOLS
            ]
            out["index_topk_pattern"] = [
                {"full": "F", "shared": "S", "off": "D"}[mode] for mode in block_sharing
            ]
        else:
            out["index_topk_pattern"] = [
                "F" if lt == "full_attention" else "D" for lt in layer_types
            ]

    mtp = params.get("mtp")
    if isinstance(mtp, dict) and mtp:
        out["mtp_config"] = dict(mtp)

    return out


def is_mistral5_target(config: dict) -> bool:
    text = _text_config(config)
    return text.get("model_type") == MISTRAL5_MODEL_TYPE or is_raw_mistral5_params(text)


def _normalized_mistral5(config: dict) -> dict:
    text = _text_config(config)
    return parse_mistral5_params(text)


def mistral5_sparse_layers(config: dict) -> List[int]:
    """Return 0-indexed decoder block IDs that run sparse MQA."""
    text = _normalized_mistral5(config)
    pattern = text.get("index_topk_pattern")
    return [
        i
        for i, kind in enumerate(text["layer_types"])
        if kind == "full_attention" and (pattern is None or pattern[i] in ("F", "S"))
    ]


def check_mistral5_reuse_layer(config: dict, layer: int, field: str) -> None:
    text = _normalized_mistral5(config)
    num_layers = int(text["num_hidden_layers"])
    if not 0 <= layer < num_layers:
        raise ValueError(f"{field} entry {layer} is outside the target's {num_layers} layers")
    kind = text["layer_types"][layer]
    if kind != "full_attention":
        raise ValueError(
            f"{field}: target layer {layer} is {kind!r}; Mistral5 holds sparse MQA KV and "
            f"indexer weights on its full_attention layers {mistral5_sparse_layers(text)} only"
        )
    if text.get("index_topk") is None:
        raise ValueError(f"{field}: this Mistral5 config has no DSA indexer (index_topk)")
    pattern = text.get("index_topk_pattern")
    if field in ("target_index_layer", "target_index_union_layers") and pattern is not None:
        if pattern[layer] != "F":
            raise ValueError(
                f"{field}: target layer {layer} has index_topk_pattern={pattern[layer]!r}; "
                "expected 'F' (full indexer)"
            )


def check_mistral5_reuse_compatible(config: dict, draft_config, field: str) -> None:
    text = _normalized_mistral5(config)
    pairs = {
        "attention_type": ("mistral5_mqa", getattr(draft_config, "attention_type", None)),
        "num_key_value_heads": (
            int(text["num_key_value_heads"]),
            getattr(draft_config, "num_key_value_heads", None),
        ),
        "head_dim": (int(text["head_dim"]), getattr(draft_config, "head_dim", None)),
        "hidden_size": (int(text["hidden_size"]), getattr(draft_config, "hidden_size", None)),
    }
    mismatched = [
        f"{name}: target {target!r} vs drafter {draft!r}"
        for name, (target, draft) in pairs.items()
        if target != draft
    ]
    if mismatched:
        raise ValueError(
            f"{field} reads Mistral5's MQA KV and indexer picks as they are, so these must "
            "match: " + "; ".join(mismatched)
        )


def check_mistral5_attn_init_compatible(config: dict, draft_config) -> None:
    text = _normalized_mistral5(config)
    pairs = {
        "attention_type": ("mistral5_mqa", getattr(draft_config, "attention_type", None)),
        "hidden_size": (int(text["hidden_size"]), getattr(draft_config, "hidden_size", None)),
        "num_attention_heads": (
            int(text["num_attention_heads"]),
            getattr(draft_config, "num_attention_heads", None),
        ),
        "num_key_value_heads": (
            int(text["num_key_value_heads"]),
            getattr(draft_config, "num_key_value_heads", None),
        ),
        "head_dim": (int(text["head_dim"]), getattr(draft_config, "head_dim", None)),
        "rms_norm_eps": (
            float(text["rms_norm_eps"]),
            float(getattr(draft_config, "rms_norm_eps", 0.0)),
        ),
    }
    mismatched = [
        f"{name}: target {target!r} vs drafter {draft!r}"
        for name, (target, draft) in pairs.items()
        if target != draft
    ]
    if mismatched:
        raise ValueError(
            "target_attn_init_layers copies the Mistral5 target's attention into the drafter, "
            "so these must match: " + "; ".join(mismatched)
        )


def mxfp8_quant_dequant(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """Simulate vLLM's ``quantize_weight_to_mxfp8`` round-trip to BF16.

    Consolidated Mistral5 checkpoints store BF16 weights alongside FP32 block
    scales (``1 x 32``). vLLM quantizes each block to E4M3 with the given power-of-two
    scale at load time.
    """
    m, n = qscale.shape
    if weight.shape[0] % m != 0 or weight.shape[1] % n != 0:
        raise ValueError(
            f"Weight shape {tuple(weight.shape)} is not divisible by qscale shape {tuple(qscale.shape)}"
        )
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scale_f32 = qscale.float().view(m, 1, n, 1)
    inv_scale = torch.where(scale_f32 == 0.0, 0.0, 1.0 / scale_f32)
    scaled = weight.float().view(m, bm, n, bn) * inv_scale
    q = scaled.clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return (q.float() * scale_f32).reshape_as(weight).to(torch.bfloat16)


def ue8m0_fp8_quant(
    x: torch.Tensor, amax_floor: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row E4M3 quantization with upward power-of-two UE8M0 scale.

    Matches ``_ue8m0_scale_from_amax`` in vLLM's ``Mistral5Indexer`` and
    ``write_fp8_rows`` in ``sparse_mqa_fp8_cache.py`` bit-for-bit.
    """
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    if amax_floor > 0.0:
        amax = amax.clamp(min=float(amax_floor))
    scale = amax / _FP8_MAX
    bits = scale.view(torch.int32)
    pow2_bits = (bits + 0x007FFFFF) & 0x7F800000
    pow2_scale = pow2_bits.view(torch.float32)
    inv_scale = torch.where(pow2_scale == 0.0, 0.0, 1.0 / pow2_scale)
    q = (xf * inv_scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q, pow2_scale.squeeze(-1)


def fp8_kv_cache_round_trip(
    k: torch.Tensor, v: torch.Tensor, scale_floor: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate vLLM's ``fp8_ds_mla`` sparse-MQA KV cache rounding (per-128 UE8M0)."""
    amax_floor = _FP8_MAX * float(scale_floor)

    def _round_tensor(t: torch.Tensor) -> torch.Tensor:
        group = min(_FP8_GROUP, t.shape[-1])
        grouped = t.unflatten(-1, (-1, group))
        q, scale = ue8m0_fp8_quant(grouped, amax_floor=amax_floor)
        return (q.float() * scale.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)

    return _round_tensor(k), _round_tensor(v)


def _mistral5_index_logits(
    q_fp8: torch.Tensor,
    weights_scaled: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
) -> torch.Tensor:
    """Compute indexer scores matching ``Mistral5Indexer`` (pads heads to 32 for DeepGEMM)."""
    heads = q_fp8.shape[1]
    if (
        q_fp8.is_cuda
        and q_fp8.dtype == torch.float8_e4m3fn
        and heads < _DEEPGEMM_MIN_HEADS
        and _deep_gemm_mqa_logits() is not None
    ):
        pad = _DEEPGEMM_MIN_HEADS - heads
        q_in = F.pad(q_fp8, (0, 0, 0, pad))
        w_in = F.pad(weights_scaled, (0, pad))
    else:
        q_in = q_fp8
        w_in = weights_scaled
    return index_logits(q_in, w_in, k_fp8, k_scale, starts, ends)


class Mistral5TargetReader:
    """Read tensors from a consolidated Mistral5 safetensors checkpoint."""

    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        index_files = sorted(glob.glob(os.path.join(model_path, "*.index.json")))
        self._handles: Dict[str, object] = {}
        if index_files:
            with open(index_files[0]) as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
            if len(files) != 1:
                raise FileNotFoundError(
                    f"Expected an index.json or single .safetensors file in {model_path}"
                )
            fname = os.path.basename(files[0])
            with safe_open(files[0], framework="pt", device=self.device) as f:
                self.weight_map = {key: fname for key in f.keys()}

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def tensor(self, key: str) -> torch.Tensor:
        filename = self.weight_map[key]
        if filename not in self._handles:
            self._handles[filename] = safe_open(
                os.path.join(self.model_path, filename), framework="pt", device=self.device
            )
        return self._handles[filename].get_tensor(key)

    def linear_weight(self, prefix: str, simulate_mxfp8: bool = True) -> torch.Tensor:
        """Load ``prefix.weight``, applying ``prefix.qscale_weight`` MXFP8 simulation if present."""
        weight = self.tensor(prefix + ".weight")
        qscale_key = prefix + ".qscale_weight"
        if simulate_mxfp8 and qscale_key in self.weight_map:
            return mxfp8_quant_dequant(weight, self.tensor(qscale_key))
        return weight


class _Mistral5LayerParts(nn.Module):
    """Frozen target tensors for one Mistral5 sparse-MQA block."""

    def __init__(
        self,
        text: dict,
        block_idx: int,
        sublayer_idx: int,
        kv: bool,
        index: bool,
    ):
        super().__init__()
        self.block_idx = int(block_idx)
        self.sublayer_idx = int(sublayer_idx)
        self.has_kv = kv
        self.has_index = index

        hidden = int(text["hidden_size"])
        kv_dim = int(text["num_key_value_heads"]) * int(text["head_dim"])

        def param(*shape, dtype=torch.bfloat16):
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        self.attention_norm = param(hidden)
        if kv:
            self.wk = param(kv_dim, hidden)
            self.wv = param(kv_dim, hidden)
        if index:
            n_heads = int(text["index_n_heads"])
            head_dim = int(text["index_head_dim"])
            self.q_input_norm_w = param(hidden)
            self.q_input_norm_b = param(hidden)
            self.wq_b = param(n_heads * head_dim, hidden)
            self.wk_index = param(head_dim, hidden)
            self.k_norm_w = param(head_dim)
            self.k_norm_b = param(head_dim)
            self.weights_proj = param(n_heads, hidden)

    def load(self, reader: Mistral5TargetReader) -> None:
        p = f"layers.{self.sublayer_idx}."

        def copy_param(dst: nn.Parameter, tensor: torch.Tensor, key: str) -> None:
            if tuple(tensor.shape) != tuple(dst.shape):
                raise ValueError(
                    f"'{key}' has shape {tuple(tensor.shape)}, expected {tuple(dst.shape)}"
                )
            dst.data.copy_(tensor.to(dst.dtype))

        copy_param(
            self.attention_norm,
            reader.tensor(p + "attention_norm.weight"),
            p + "attention_norm.weight",
        )
        if self.has_kv:
            copy_param(self.wk, reader.linear_weight(p + "attention.wk"), p + "attention.wk")
            copy_param(self.wv, reader.linear_weight(p + "attention.wv"), p + "attention.wv")
        if self.has_index:
            idx = p + "attention.indexer."
            copy_param(
                self.q_input_norm_w,
                reader.tensor(idx + "q_input_norm.weight"),
                idx + "q_input_norm.weight",
            )
            copy_param(
                self.q_input_norm_b,
                reader.tensor(idx + "q_input_norm.bias"),
                idx + "q_input_norm.bias",
            )
            copy_param(self.wq_b, reader.linear_weight(idx + "wq_b"), idx + "wq_b")
            copy_param(
                self.wk_index,
                reader.linear_weight(idx + "wk"),
                idx + "wk",
            )
            copy_param(
                self.k_norm_w,
                reader.tensor(idx + "k_norm.weight"),
                idx + "k_norm.weight",
            )
            copy_param(
                self.k_norm_b,
                reader.tensor(idx + "k_norm.bias"),
                idx + "k_norm.bias",
            )
            copy_param(
                self.weights_proj,
                reader.linear_weight(idx + "weights_proj"),
                idx + "weights_proj",
            )


class Mistral5TargetReuse(nn.Module):
    """Frozen Mistral5 target layers providing sparse MQA KV and indexer top-k picks.

    Input ``hidden`` tensors are the **pre-``attention_norm``** wide-residual readouts
    captured at ``target_layer_ids = [L - 1 for L in layers]``. Each layer applies its
    own ``attention_norm`` (RMSNorm, ``eps=1e-5``) before projecting ``wk``/``wv`` and
    running ``Mistral5Indexer``.
    """

    def __init__(
        self,
        config: dict,
        kv_layers: Sequence[int],
        index_layers: Sequence[int],
        topk: Optional[int] = None,
        quantize: Optional[bool] = None,
    ):
        super().__init__()
        if not is_mistral5_target(config):
            raise ValueError("Mistral5TargetReuse requires a Mistral5 target config")
        text = _normalized_mistral5(config)
        self.text_config = text
        self.kv_layers = list(dict.fromkeys(int(layer) for layer in kv_layers))
        self.index_layers = list(dict.fromkeys(int(layer) for layer in index_layers))
        for layer in self.kv_layers:
            check_mistral5_reuse_layer(text, layer, "target_kv_layers")
        for layer in self.index_layers:
            check_mistral5_reuse_layer(text, layer, "target_index_layer")
        if self.index_layers and (isinstance(topk, bool) or not isinstance(topk, int) or topk < 1):
            raise ValueError(f"topk must be a positive int, got {topk!r}")

        self.topk = None if topk is None else int(topk)
        self.hidden_size = int(text["hidden_size"])
        self.num_kv_heads = int(text["num_key_value_heads"])
        self.head_dim = int(text["head_dim"])
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.eps = float(text["rms_norm_eps"])
        self.indexer_norm_eps = float(text.get("indexer_norm_eps", 1e-6))
        self.index_heads = int(text.get("index_n_heads") or 0)
        self.index_dim = int(text.get("index_head_dim") or 0)

        self.fp8_indexer = (
            bool(text.get("dsa_fp8_indexer", True)) if quantize is None else bool(quantize)
        )
        self.fp8_kv_cache = (
            bool(text.get("dsa_fp8_kv_cache", False)) if quantize is None else bool(quantize)
        )
        self.fp8_kv_cache_scale_floor = float(text.get("dsa_fp8_kv_cache_scale_floor", 0.0))
        q_floor = text.get("dsa_fp8_indexer_q_amax_floor")
        k_floor = text.get("dsa_fp8_indexer_k_amax_floor")
        self.q_amax_floor = 1e-10 if q_floor is None else float(q_floor)
        self.k_amax_floor = 1e-10 if k_floor is None else float(k_floor)

        block_to_sublayer = text["block_to_mixer_sublayer"]
        self.block_to_sublayer = {
            layer: int(block_to_sublayer[layer])
            for layer in dict.fromkeys(self.kv_layers + self.index_layers)
        }
        self.parts = nn.ModuleDict(
            {
                str(layer): _Mistral5LayerParts(
                    text,
                    block_idx=layer,
                    sublayer_idx=self.block_to_sublayer[layer],
                    kv=layer in self.kv_layers,
                    index=layer in self.index_layers,
                )
                for layer in dict.fromkeys(self.kv_layers + self.index_layers)
            }
        )
        self.requires_grad_(False)
        self.eval()

    @classmethod
    def from_config(
        cls,
        model_path: str,
        kv_layers: Sequence[int],
        index_layers: Sequence[int],
        topk: Optional[int] = None,
        device: str = "cuda",
    ) -> "Mistral5TargetReuse":
        return cls(load_target_config(model_path), kv_layers, index_layers, topk).to(device)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        kv_layers: Sequence[int],
        index_layers: Sequence[int],
        topk: Optional[int] = None,
        device: str = "cuda",
    ) -> "Mistral5TargetReuse":
        module = cls(load_target_config(model_path), kv_layers, index_layers, topk)
        module.load_weights(model_path)
        return module.to(device)

    @torch.no_grad()
    def load_weights(self, model_path: str) -> None:
        reader = Mistral5TargetReader(model_path)
        for part in self.parts.values():
            part.load(reader)

    def kv_modules(self) -> List["Mistral5TargetKVLatent"]:
        return [Mistral5TargetKVLatent(self, layer) for layer in self.kv_layers]

    def indexers(self) -> List["Mistral5TargetIndexer"]:
        return [Mistral5TargetIndexer(self, layer) for layer in self.index_layers]

    def _norm_input(self, part: _Mistral5LayerParts, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected hidden dim {self.hidden_size} for Mistral5 block {part.block_idx}, "
                f"got {hidden.shape[-1]}"
            )
        return rms_norm(hidden, part.attention_norm, self.eps)

    @torch.no_grad()
    def kv(self, layer: int, hidden: torch.Tensor) -> torch.Tensor:
        """Return ``[B, L, 2 * kv_dim]`` BF16 ``[K | V]`` for target block ``layer``."""
        part = self.parts[str(layer)]
        normed = self._norm_input(part, hidden)
        k = F.linear(normed, part.wk)
        v = F.linear(normed, part.wv)
        if self.fp8_kv_cache:
            k, v = fp8_kv_cache_round_trip(k, v, scale_floor=self.fp8_kv_cache_scale_floor)
        return torch.cat([k, v], dim=-1)

    def _index_queries(
        self, part: _Mistral5LayerParts, normed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_in = F.layer_norm(
            normed.float(),
            (self.hidden_size,),
            part.q_input_norm_w.float(),
            part.q_input_norm_b.float(),
            self.indexer_norm_eps,
        ).to(part.wq_b.dtype)
        q = F.linear(q_in, part.wq_b).view(-1, self.index_heads, self.index_dim)
        weights = F.linear(normed, part.weights_proj).float()
        if self.fp8_indexer:
            q, q_scale = ue8m0_fp8_quant(q, amax_floor=self.q_amax_floor)
        else:
            q_scale = torch.ones(q.shape[:-1], dtype=torch.float32, device=q.device)
        weights = weights * q_scale * (self.index_dim**-0.5 * self.index_heads**-0.5)
        return q, weights

    def _index_keys(
        self, part: _Mistral5LayerParts, normed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k = F.linear(normed, part.wk_index)
        k = F.layer_norm(
            k.float(),
            (self.index_dim,),
            part.k_norm_w.float(),
            part.k_norm_b.float(),
            self.indexer_norm_eps,
        ).to(part.wk_index.dtype)
        if self.fp8_indexer:
            return ue8m0_fp8_quant(k, amax_floor=self.k_amax_floor)
        return k, torch.ones(k.shape[:-1], dtype=torch.float32, device=k.device)

    @torch.no_grad()
    def candidates(
        self,
        layer: int,
        hidden: torch.Tensor,
        anchor_positions: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return ``[B, n_blocks, topk]`` long context picks for ``anchor - 1``."""
        part = self.parts[str(layer)]
        bsz, seq_len, _ = hidden.shape
        device = hidden.device
        anchors = anchor_positions.to(device=device, dtype=torch.long)
        doc_start = document_starts(ctx_doc_ids, bsz, seq_len, device)
        width = min(self.topk, seq_len)
        out = torch.full((bsz, anchors.shape[1], self.topk), -1, dtype=torch.long, device=device)
        row_chunk = max(1, _SCORE_BUDGET // (max(self.index_heads, 1) * max(seq_len, 1) * 4 * 2))

        for b in range(bsz):
            normed = self._norm_input(part, hidden[b])
            rows = (anchors[b] - 1).clamp(min=0, max=seq_len - 1)
            start = doc_start[b].gather(0, anchors[b].clamp(0, seq_len - 1))
            alive = anchors[b] > start
            if ctx_doc_ids is not None:
                docs = ctx_doc_ids[b].to(device)
                alive = alive & (docs.gather(0, anchors[b].clamp(0, seq_len - 1)) >= 0)
            visible = (anchors[b] - start).clamp(min=0)
            short = alive & (visible <= self.topk)
            if bool(short.any()):
                cols = torch.arange(width, device=device)
                every = start[short].unsqueeze(-1) + cols
                count = visible[short].unsqueeze(-1)
                out[b, short, :width] = torch.where(cols < count, every, -1)

            scored = alive & ~short
            if not bool(scored.any()):
                continue
            k_all, k_scale = self._index_keys(part, normed)
            scored_idx = scored.nonzero().squeeze(-1)
            for lo in range(0, scored_idx.numel(), row_chunk):
                sl = scored_idx[lo : lo + row_chunk]
                q, weights = self._index_queries(part, normed[rows[sl]])
                logits = _mistral5_index_logits(
                    q, weights, k_all, k_scale, start[sl], anchors[b, sl]
                )
                top = logits.topk(width, dim=-1)
                out[b, sl, :width] = torch.where(top.values > float("-inf"), top.indices, -1)
        return out


class Mistral5TargetKVLatent:
    """Target block ``layer``'s MQA ``[K | V]`` context for ``mistral5_mqa`` drafters."""

    context_layout = "shared"
    context_kind = "MQA"
    qk_rope_head_dim = 0

    def __init__(self, reuse: Mistral5TargetReuse, layer: int):
        self.reuse = reuse
        self.layer = int(layer)
        self.kv_lora_rank = reuse.kv_dim
        self.head_dim = reuse.head_dim
        self.num_kv_heads = reuse.num_kv_heads

    def mismatch(self, attn: nn.Module) -> Optional[str]:
        got = (getattr(attn, "head_dim", None), getattr(attn, "num_kv_heads", None))
        expected = (self.head_dim, self.num_kv_heads)
        if got != expected:
            return f"(head_dim, num_kv_heads) {expected} vs the drafter's {got}"
        return None

    def latents(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        sp_group=None,
    ) -> torch.Tensor:
        del input_ids, ctx_doc_ids, position_ids
        if sp_group is not None:
            raise NotImplementedError("Mistral5 target KV reuse does not support USP")
        return self.reuse.kv(self.layer, hidden)


class Mistral5TargetIndexer:
    """Target block ``layer``'s DSA indexer picks for ``target_index_layer``."""

    def __init__(self, reuse: Mistral5TargetReuse, layer: int):
        self.reuse = reuse
        self.layer = int(layer)
        self.topk = reuse.topk

    def candidate_indices(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        sp_group=None,
    ) -> torch.Tensor:
        del input_ids, position_ids
        if sp_group is not None:
            raise NotImplementedError("Mistral5 target indexer does not support USP")
        return self.reuse.candidates(self.layer, hidden, anchor_positions, ctx_doc_ids)


@torch.no_grad()
def init_attention_from_mistral5_target(
    draft_model: nn.Module, model_path: str, layers: Sequence[int]
) -> None:
    """Copy Mistral5 target blocks ``layers[i]``'s ``attention_norm`` and ``wq/wk/wv/wo``
    into draft layer ``i``."""
    if len(layers) != len(draft_model.layers):
        raise ValueError(f"{len(layers)} target layers for {len(draft_model.layers)} draft layers")
    config = _normalized_mistral5(load_target_config(model_path))
    check_mistral5_attn_init_compatible(config, draft_model.config)
    for layer in dict.fromkeys(layers):
        check_mistral5_reuse_layer(config, int(layer), "target_attn_init_layers")

    block_to_sublayer = config["block_to_mixer_sublayer"]
    reader = Mistral5TargetReader(model_path)

    for draft_layer, block_idx in zip(draft_model.layers, layers):
        sub = int(block_to_sublayer[int(block_idx)])
        p = f"layers.{sub}."
        norm_w = reader.tensor(p + "attention_norm.weight")
        if tuple(norm_w.shape) != tuple(draft_layer.input_layernorm.weight.shape):
            raise ValueError(
                f"'{p}attention_norm.weight' shape {tuple(norm_w.shape)} != "
                f"{tuple(draft_layer.input_layernorm.weight.shape)}"
            )
        draft_layer.input_layernorm.weight.data.copy_(
            norm_w.to(draft_layer.input_layernorm.weight.dtype)
        )

        attn = draft_layer.self_attn
        for src_name, dst_proj in (
            ("attention.wq", attn.q_proj),
            ("attention.wk", attn.k_proj),
            ("attention.wv", attn.v_proj),
            ("attention.wo", attn.o_proj),
        ):
            w = reader.linear_weight(p + src_name)
            if tuple(w.shape) != tuple(dst_proj.weight.shape):
                raise ValueError(
                    f"'{p}{src_name}.weight' shape {tuple(w.shape)} != {tuple(dst_proj.weight.shape)}"
                )
            dst_proj.weight.data.copy_(w.to(dst_proj.weight.dtype))
        logger.debug(
            "Initialized draft layer %d attention from Mistral5 block %d (sublayer %d)",
            draft_layer.layer_idx,
            block_idx,
            sub,
        )
