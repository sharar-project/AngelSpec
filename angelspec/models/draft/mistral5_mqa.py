"""Mistral5 / NemoChonk NoPE Multi-Query Attention for DFly2 drafters
(``attention_type="mistral5_mqa"``): 16 Q heads, 1 KV head, ``head_dim=256``, NoPE,
and separate-K/V sparse attention over ``[context_K; draft_K]`` and
``[context_V; draft_V]``.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from angelspec.models.ops.attention_mask import materialize_attention_mask
from angelspec.models.ops.dsa_kernels import is_dsa_kernel
from angelspec.models.ops.flex_attention import (
    compile_friendly_create_block_mask,
    compile_friendly_flex_attention,
)
from angelspec.models.ops.latent_attention import (
    GROUPED_CHUNK_BYTES,
    _GatherRows,
    gather_context_latent,
)


def resolve_dsa_backend(config) -> str:
    """Resolve ``config.dsa_backend`` for ``mistral5_mqa``.

    ``"auto"`` selects ``"grouped"`` when ``target_index_layer`` supplies sparse
    key lists, else ``"torch"``.
    """
    requested = str(getattr(config, "dsa_backend", "torch"))
    if is_dsa_kernel(requested):
        raise ValueError(
            f"attention_type='mistral5_mqa' uses head_dim=256 separate-K/V MQA and does not "
            f"support the 512-d MLA kernel {requested!r}; use dsa_backend='grouped' or "
            "'flex_attention'"
        )
    if requested != "auto":
        return requested
    if getattr(config, "target_index_layer", None) is not None:
        return "grouped"
    return "torch"


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    bsz, n_kv, slen, dim = x.shape
    return x[:, :, None, :, :].expand(bsz, n_kv, n_rep, slen, dim).reshape(
        bsz, n_kv * n_rep, slen, dim
    )


def _compact_rope_cos_sin(
    max_pos: int,
    rope_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 NeoX half-rotation cos/sin table of shape ``[max_pos, rope_dim // 2]``."""
    inv_freq = 1.0 / (
        float(theta)
        ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim)
    )
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    return freqs.cos(), freqs.sin()


def _apply_rope_fp32(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    """Apply NeoX half-rotation RoPE in fp32 to the leading ``rope_dim`` dims of ``x``."""
    half = rope_dim // 2
    x1 = x[..., :half]
    x2 = x[..., half:rope_dim]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    if rope_dim == x.shape[-1]:
        return torch.cat([y1, y2], dim=-1)
    return torch.cat([y1, y2, x[..., rope_dim:]], dim=-1)


def _sort_sparse_indices(indices: torch.Tensor) -> torch.Tensor:
    """Sort valid (>= 0) sparse KV indices ascending per row, packing -1 padding at the end."""
    inf = torch.iinfo(indices.dtype).max
    sort_keys = torch.where(indices >= 0, indices, inf)
    sorted_keys, _ = torch.sort(sort_keys, dim=-1)
    return torch.where(sorted_keys == inf, -1, sorted_keys)


def _read_groups_kv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    table: torch.Tensor,
    lists: torch.Tensor,
    num_kv_heads: int,
    num_kv_groups: int,
    scaling: float,
    q_pos: Optional[torch.Tensor] = None,
    cos_table: Optional[torch.Tensor] = None,
    sin_table: Optional[torch.Tensor] = None,
    rope_dim: int = 0,
) -> torch.Tensor:
    queries = _GatherRows.apply(q, table, True)  # [G, W, H, D]
    k_keys = _GatherRows.apply(k, lists.long(), False)  # [G, N, H_kv, D]
    v_keys = _GatherRows.apply(v, lists.long(), False)  # [G, N, H_kv, D]
    g_dim, w_dim, n_heads, head_dim = queries.shape
    q_grouped = queries.view(g_dim, w_dim, num_kv_heads, num_kv_groups, head_dim).float()
    k_fp32 = k_keys.float()
    if cos_table is not None:
        assert sin_table is not None and q_pos is not None
        cos_q = cos_table[q_pos][:, :, None, None, :]
        sin_q = sin_table[q_pos][:, :, None, None, :]
        n_keys = k_fp32.shape[1]
        cos_k = cos_table[:n_keys][None, :, None, :]
        sin_k = sin_table[:n_keys][None, :, None, :]
        q_grouped = _apply_rope_fp32(q_grouped, cos_q, sin_q, rope_dim)
        k_fp32 = _apply_rope_fp32(k_fp32, cos_k, sin_k, rope_dim)
    logits = torch.einsum("gwhrd,gnhd->gwhrn", q_grouped, k_fp32) * scaling
    logits = logits.masked_fill((lists < 0)[:, None, None, None, :], float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    read = torch.einsum("gwhrn,gnhd->gwhrd", probs.to(v_keys.dtype), v_keys)
    read = read.reshape(g_dim, w_dim, n_heads, head_dim)
    return read[table >= 0].to(q.dtype)


def grouped_sparse_mqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    scaling: float,
    ctx_len: int = 0,
    compact_rope_theta: float = 0.0,
    compact_rope_dim: Optional[int] = None,
) -> torch.Tensor:
    """Kernel-free, checkpointed grouped sparse attention over separate K and V.

    When ``compact_rope_theta > 0``, valid keys in each row are sorted ascending
    (chronologically across ``[context_K; draft_K]``) and assigned compact RoPE
    positions ``0 .. n_valid - 1``; each query gets the compact rank of its own
    key ``ctx_len + q_idx`` in the sorted row (``n_valid - 1`` when causal).

    Args:
        q: ``[B, q_len, H, D]``
        k: ``[B, kv_len, H_kv, D]``
        v: ``[B, kv_len, H_kv, D]``
        indices: ``[B, q_len, K]`` int32/long, ``-1`` padded.
    """
    num_heads = q.shape[2]
    num_kv_heads = k.shape[2]
    head_dim = q.shape[3]
    num_kv_groups = num_heads // num_kv_heads
    use_compact_rope = compact_rope_theta > 0.0
    cos_table = sin_table = None
    rope_dim = 0
    if use_compact_rope:
        rope_dim = head_dim if compact_rope_dim is None else int(compact_rope_dim)
        cos_table, sin_table = _compact_rope_cos_sin(
            indices.shape[-1] + 1, rope_dim, compact_rope_theta, q.device
        )
    rows = []
    for q_row, k_row, v_row, keys in zip(q, k, v, indices):
        live = (keys >= 0).any(-1).nonzero().squeeze(-1)
        if not live.numel():
            rows.append(torch.zeros_like(q_row))
            continue
        live_keys = _sort_sparse_indices(keys[live]) if use_compact_rope else keys[live]
        lists, group = torch.unique(live_keys, dim=0, return_inverse=True)
        counts = torch.bincount(group, minlength=lists.shape[0])
        order = torch.argsort(group, stable=True)
        slot = (
            torch.arange(order.numel(), device=q.device)
            - (counts.cumsum(0) - counts)[group[order]]
        )
        table = torch.full(
            (lists.shape[0], int(counts.max())), -1, dtype=torch.long, device=q.device
        )
        table[group[order], slot] = live[order]
        q_pos_all = None
        if use_compact_rope:
            inf = torch.iinfo(lists.dtype).max
            sort_lists = torch.where(lists >= 0, lists, inf)
            self_key = torch.where(
                table >= 0,
                (ctx_len + table).to(lists.dtype),
                torch.zeros_like(table, dtype=lists.dtype),
            )
            q_pos_all = torch.searchsorted(sort_lists, self_key, right=False)
            q_pos_all = torch.where(table >= 0, q_pos_all, torch.zeros_like(q_pos_all))
        width, n_keys = table.shape[1], lists.shape[1]
        kv_buf_mult = 3 if use_compact_rope else 2
        per_list = 4 * (
            2 * width * num_heads * n_keys
            + kv_buf_mult * n_keys * num_kv_heads * head_dim
            + width * num_heads * head_dim
        )
        chunk = max(1, GROUPED_CHUNK_BYTES // max(per_list, 1))
        # Gather K/V in fp32 so overlapping key lists do not contend on bf16 atomics.
        k_fp32 = k_row.float()
        v_fp32 = v_row.float()
        reads = [
            checkpoint(
                _read_groups_kv,
                q_row,
                k_fp32,
                v_fp32,
                table[start : start + chunk],
                lists[start : start + chunk],
                num_kv_heads,
                num_kv_groups,
                scaling,
                None if q_pos_all is None else q_pos_all[start : start + chunk],
                cos_table,
                sin_table,
                rope_dim,
                use_reentrant=False,
            )
            for start in range(0, lists.shape[0], chunk)
        ]
        used = table >= 0
        rows.append(torch.zeros_like(q_row).index_put((table[used],), torch.cat(reads)))
    return torch.stack(rows)


def _dense_masked_attention(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    keep: Optional[torch.Tensor],
    scaling: float,
) -> torch.Tensor:
    """``q_t [B, H, Q, D]``, ``k_t/v_t [B, H_kv, KV, D]``, ``keep [B, 1, Q, KV]`` bool."""
    num_kv_groups = q_t.shape[1] // k_t.shape[1]
    k_exp = _repeat_kv(k_t, num_kv_groups)
    v_exp = _repeat_kv(v_t, num_kv_groups)
    logits = torch.matmul(q_t.float(), k_exp.float().transpose(-1, -2)) * scaling
    if keep is not None:
        logits = logits.masked_fill(~keep, float("-inf"))
    probs = torch.nan_to_num(logits.softmax(dim=-1))
    if keep is not None:
        probs = probs * keep.any(-1, keepdim=True)
    return torch.matmul(probs, v_exp.float()).to(q_t.dtype)


def flex_sparse_mqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    scaling: float,
) -> torch.Tensor:
    """Listed keys as a FlexAttention block mask with ``enable_gqa=True``."""
    bsz, rows, _ = indices.shape
    # FlexAttention enters its decode kernel for Q_LEN < SPARSE_Q_BLOCK_SIZE (128),
    # which rejects BLOCK_M=256 at head_dim=256 with GQA enabled on CUDA.
    if q.is_cuda and rows < 128:
        return grouped_sparse_mqa_attention(q, k, v, indices, scaling=scaling)
    length = k.shape[1]
    groups, tables = [], []
    for keys in indices:
        unique, inverse = torch.unique(keys, dim=0, return_inverse=True)
        table = torch.zeros(unique.shape[0], length + 1, dtype=torch.bool, device=keys.device)
        table.scatter_(1, torch.where(unique >= 0, unique.long(), length), True)
        tables.append(table[:, :length])
        groups.append(inverse)
    table = torch.zeros(
        bsz, max(t.shape[0] for t in tables), length, dtype=torch.bool, device=indices.device
    )
    for b, rows_table in enumerate(tables):
        table[b, : rows_table.shape[0]] = rows_table
    groups = torch.stack(groups)

    def listed_keys_mask_mod(b, h, q_idx, kv_idx):
        return table[b, groups[b, q_idx], kv_idx]

    block_mask = compile_friendly_create_block_mask(
        listed_keys_mask_mod, bsz, None, rows, length, q.device, _compile=q.is_cuda
    )
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    if q.is_cuda:
        out = compile_friendly_flex_attention(
            q_t, k_t, v_t, block_mask=block_mask, scale=scaling, enable_gqa=True
        )
    else:
        keep = materialize_attention_mask(block_mask, bsz, rows, length, q.device)
        out = _dense_masked_attention(q_t, k_t, v_t, keep, scaling)
    return out.transpose(1, 2)


def torch_sparse_mqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    scaling: float,
    ctx_len: int = 0,
    compact_rope_theta: float = 0.0,
    compact_rope_dim: Optional[int] = None,
) -> torch.Tensor:
    """Direct sparse gather attention over separate K and V (for short sequences/tests)."""
    bsz, q_len, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    num_kv_groups = num_heads // num_kv_heads
    width = indices.shape[-1]
    use_compact_rope = compact_rope_theta > 0.0
    if use_compact_rope:
        indices = _sort_sparse_indices(indices)
    valid = indices >= 0
    flat_idx = indices.clamp(min=0).long().reshape(bsz, q_len * width)
    b_idx = torch.arange(bsz, device=q.device).unsqueeze(-1)
    k_g = k[b_idx, flat_idx].view(bsz, q_len, width, num_kv_heads, head_dim).float()
    v_g = v[b_idx, flat_idx].view(bsz, q_len, width, num_kv_heads, head_dim)
    q_grouped = q.view(bsz, q_len, num_kv_heads, num_kv_groups, head_dim).float()
    if use_compact_rope:
        rope_dim = head_dim if compact_rope_dim is None else int(compact_rope_dim)
        cos_table, sin_table = _compact_rope_cos_sin(
            width + 1, rope_dim, compact_rope_theta, q.device
        )
        inf = torch.iinfo(indices.dtype).max
        sort_idx = torch.where(valid, indices, inf)
        self_key = (
            (ctx_len + torch.arange(q_len, device=q.device, dtype=indices.dtype))[None, :, None]
            .expand(bsz, q_len, 1)
            .contiguous()
        )
        q_pos = torch.searchsorted(sort_idx, self_key, right=False).squeeze(-1)
        cos_q = cos_table[q_pos][:, :, None, None, :]
        sin_q = sin_table[q_pos][:, :, None, None, :]
        cos_k = cos_table[:width][None, None, :, None, :]
        sin_k = sin_table[:width][None, None, :, None, :]
        q_grouped = _apply_rope_fp32(q_grouped, cos_q, sin_q, rope_dim)
        k_g = _apply_rope_fp32(k_g, cos_k, sin_k, rope_dim)
    logits = torch.einsum("bqhrd,bqnhd->bqhrn", q_grouped, k_g) * scaling
    logits = logits.masked_fill(~valid[:, :, None, None, :], float("-inf"))
    probs = torch.nan_to_num(logits.softmax(dim=-1))
    out = torch.einsum("bqhrn,bqnhd->bqhrd", probs, v_g.float())
    return out.reshape(bsz, q_len, num_heads, head_dim).to(q.dtype)


class Mistral5DraftMQAAttention(nn.Module):
    """Dual-source NoPE MQA for Mistral5 / NemoChonk DFly2 drafters."""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(getattr(config, "head_dim", self.hidden_size // self.num_heads))
        if self.num_heads % self.num_kv_heads:
            raise ValueError(
                f"num_attention_heads ({self.num_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_kv_heads})"
            )
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.scaling = self.head_dim**-0.5
        self.dsa_backend = resolve_dsa_backend(config)
        raw_theta = getattr(config, "compact_rope_theta", 0.0)
        self.compact_rope_theta = 0.0 if raw_theta is None else float(raw_theta)
        if not math.isfinite(self.compact_rope_theta) or self.compact_rope_theta < 0.0:
            raise ValueError(
                f"compact_rope_theta must be finite and >= 0, got {self.compact_rope_theta!r}"
            )
        compact_rope_dim = getattr(config, "compact_rope_dim", None)
        self.compact_rope_dim = (
            self.head_dim if compact_rope_dim is None else int(compact_rope_dim)
        )
        if self.compact_rope_theta > 0.0:
            if (
                self.compact_rope_dim <= 0
                or self.compact_rope_dim > self.head_dim
                or self.compact_rope_dim % 2
            ):
                raise ValueError(
                    f"compact_rope_dim ({self.compact_rope_dim}) must be a positive even "
                    f"integer <= head_dim ({self.head_dim})"
                )
            if self.dsa_backend == "flex_attention":
                raise ValueError(
                    "compact_rope_theta > 0 is not supported with dsa_backend='flex_attention'; "
                    "under DFlashModel, use dsa_backend='grouped' (or 'auto', which resolves to "
                    "'grouped' for sparse targets)"
                )

    def muon_head_rows(self) -> dict:
        """Split ``q_proj`` per attention head for head-wise Muon."""
        return {"q_proj.weight": self.head_dim}

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: Optional[torch.Tensor],
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        full_ctx_len: Optional[int] = None,
        sparse_kv_indices: Optional[torch.Tensor] = None,
        context_latent: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del draft_position_ids, context_position_ids  # NoPE
        bsz, q_len, _ = draft_hidden.shape
        kv_dim = self.num_kv_heads * self.head_dim

        if context_latent is None:
            if context_hidden is None:
                raise ValueError("context_hidden is required when context_latent is None")
            k_ctx = gather_context_latent(self.k_proj(context_hidden), full_ctx_len)
            v_ctx = gather_context_latent(self.v_proj(context_hidden), full_ctx_len)
        else:
            if full_ctx_len is not None and int(full_ctx_len) != context_latent.shape[1]:
                raise NotImplementedError("context_latent (target_kv_layers) does not support USP")
            k_ctx, v_ctx = context_latent.split([kv_dim, kv_dim], dim=-1)

        k_draft = self.k_proj(draft_hidden)
        v_draft = self.v_proj(draft_hidden)

        k = torch.cat([k_ctx.to(k_draft.dtype), k_draft], dim=1).view(
            bsz, -1, self.num_kv_heads, self.head_dim
        )
        v = torch.cat([v_ctx.to(v_draft.dtype), v_draft], dim=1).view(
            bsz, -1, self.num_kv_heads, self.head_dim
        )
        q = self.q_proj(draft_hidden).view(bsz, q_len, self.num_heads, self.head_dim)

        ctx_len = k_ctx.shape[1]
        if sparse_kv_indices is not None:
            if self.dsa_backend == "grouped":
                out = grouped_sparse_mqa_attention(
                    q,
                    k,
                    v,
                    sparse_kv_indices,
                    scaling=self.scaling,
                    ctx_len=ctx_len,
                    compact_rope_theta=self.compact_rope_theta,
                    compact_rope_dim=self.compact_rope_dim,
                )
            elif self.dsa_backend == "flex_attention":
                out = flex_sparse_mqa_attention(
                    q, k, v, sparse_kv_indices, scaling=self.scaling
                )
            else:
                out = torch_sparse_mqa_attention(
                    q,
                    k,
                    v,
                    sparse_kv_indices,
                    scaling=self.scaling,
                    ctx_len=ctx_len,
                    compact_rope_theta=self.compact_rope_theta,
                    compact_rope_dim=self.compact_rope_dim,
                )
        else:
            if self.compact_rope_theta > 0.0:
                raise NotImplementedError(
                    "compact_rope_theta > 0 requires sparse_kv_indices "
                    "(under DFlashModel, use dsa_backend='grouped' or 'auto' with a sparse target)"
                )
            q_t = q.transpose(1, 2)
            k_t = k.transpose(1, 2)
            v_t = v.transpose(1, 2)
            if block_mask is not None and q.is_cuda and q_len >= 128:
                out_t = compile_friendly_flex_attention(
                    q_t, k_t, v_t, block_mask=block_mask, scale=self.scaling, enable_gqa=True
                )
            else:
                keep = materialize_attention_mask(
                    block_mask, bsz, q_len, k.shape[1], q.device
                )
                out_t = _dense_masked_attention(q_t, k_t, v_t, keep, self.scaling)
            out = out_t.transpose(1, 2)

        return self.o_proj(out.contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim))


def build_mistral5_draft_attention(config, layer_idx: int) -> Mistral5DraftMQAAttention:
    del layer_idx
    return Mistral5DraftMQAAttention(config)
