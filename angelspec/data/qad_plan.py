# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Pre-tokenized QAD plan / shard loader for AngelSpec.

Loads pre-tokenized on-policy sequences from either:
  1. A QAD plan directory (``plan.jsonl`` + ``plan_meta.json`` referencing source
     JSONL corpora with ``turns[*].prompt_token_ids`` / ``completion_token_ids``), or
  2. A QAD safetensors shard directory (``shards/shard_*.safetensors`` containing
     ``tokens``, ``seq_cu``, ``tgt_pos``, ``tgt_cu``).

Returns the exact ``list[dict]`` schema produced by
:func:`angelspec.data.dataset.load_conversation_dataset` (``defer_tokenization=False``),
preserving exact on-policy token IDs (including model settings / reasoning tags)
without re-tokenization drift.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from angelspec.data.megatron_bin import _pack_loss_mask_np
from angelspec.data.utils import serialize_packed_loss_mask
from angelspec.utils.logging import logger


def _resolve_plan_dir(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if p.is_file() and p.name == "plan.jsonl" and (p.parent / "plan_meta.json").is_file():
        return p.parent
    if p.is_dir() and (p / "plan.jsonl").is_file() and (p / "plan_meta.json").is_file():
        return p
    return None


def _resolve_shard_files(path: str | None) -> list[Path]:
    if not path:
        return []
    p = Path(path)
    if not p.is_dir():
        return []
    shards_subdir = p / "shards"
    search_dir = shards_subdir if shards_subdir.is_dir() else p
    return sorted(search_dir.glob("shard_*.safetensors"))


def is_qad_plan_path(path: str | None) -> bool:
    """True if *path* is a QAD plan directory (``plan.jsonl`` + ``plan_meta.json``)."""
    return _resolve_plan_dir(path) is not None


def is_qad_shards_path(path: str | None) -> bool:
    """True if *path* is a QAD safetensors shard directory without a plan file."""
    if not path or is_qad_plan_path(path):
        return False
    return bool(_resolve_shard_files(path))


def _build_segments(rec: dict[str, Any], max_len: int, min_completion: int) -> list[dict[str, Any]]:
    """Deterministically reconstruct merged multi-turn segments from a QAD corpus record."""
    segs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for ti, turn in enumerate(rec["turns"]):
        p_ids = turn["prompt_token_ids"]
        c_ids = turn["completion_token_ids"]
        if not c_ids:
            continue
        if (
            cur is not None
            and len(p_ids) >= len(cur["tokens"])
            and len(p_ids) + len(c_ids) <= max_len
            and p_ids[: len(cur["tokens"])] == cur["tokens"]
        ):
            cur["tokens"] = p_ids + c_ids
            cur["spans"].append((len(p_ids), len(p_ids) + len(c_ids)))
            cur["turns"].append(ti)
            continue
        if cur is not None:
            segs.append(cur)
            cur = None
        if len(p_ids) + min_completion > max_len:
            continue
        n = min(len(p_ids) + len(c_ids), max_len)
        cur = {
            "turns": [ti],
            "tokens": (p_ids + c_ids)[:n],
            "spans": [(len(p_ids), n)],
            "cut": n < len(p_ids) + len(c_ids),
        }
    if cur is not None:
        segs.append(cur)
    return segs


def _build_sample_entry(
    data_id: str,
    tokens: list[int] | np.ndarray,
    loss_bool: np.ndarray,
    *,
    max_length: int,
    min_length: int,
    min_loss_tokens: int,
    drop_overlength: bool,
    metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    seq_len = len(tokens)
    if seq_len == 0:
        return None, "empty"
    if seq_len > max_length:
        if drop_overlength:
            return None, "overlength"
        tokens = tokens[:max_length]
        loss_bool = loss_bool[:max_length]
        seq_len = max_length
    if min_length and seq_len < min_length:
        return None, "short"
    n_loss = int(loss_bool.sum())
    if n_loss < max(1, min_loss_tokens):
        return None, "low_loss"

    ids_arr = np.asarray(tokens, dtype=np.int64)
    entry = {
        "data_id": data_id,
        "metadata": metadata or {},
        "multimodal_inputs": None,
        "formatted_prompt": None,
        "input_ids": torch.from_numpy(ids_arr.copy()),
        "packed_loss_mask": serialize_packed_loss_mask(_pack_loss_mask_np(loss_bool)),
    }
    return entry, None


def _process_plan_chunk(
    job: tuple[
        str,
        list[tuple[int, dict[str, Any]]],
        int,
        int,
        int,
        int,
        int,
        bool,
    ],
) -> tuple[list[tuple[int, str, str, dict[str, Any], int, int]], np.ndarray, dict[str, int]]:
    (
        corpus_path,
        indexed_items,
        plan_max_len,
        plan_min_completion,
        max_length,
        min_length,
        min_loss_tokens,
        drop_overlength,
    ) = job
    torch.set_num_threads(1)

    meta_rows: list[tuple[int, str, str, dict[str, Any], int, int]] = []
    token_chunks: list[np.ndarray] = []
    token_cursor = 0
    skip_counts: dict[str, int] = defaultdict(int)
    last_offset: int | None = None
    last_rec: dict[str, Any] | None = None
    last_segs: list[dict[str, Any]] | None = None

    with open(corpus_path, "rb") as fh:
        for plan_idx, item in indexed_items:
            offset = int(item["o"])
            if offset != last_offset:
                fh.seek(offset)
                last_rec = json.loads(fh.readline())
                last_segs = _build_segments(last_rec, plan_max_len, plan_min_completion)
                last_offset = offset
            assert last_rec is not None and last_segs is not None
            if last_rec["id"] != item["id"]:
                raise ValueError(
                    f"QAD plan item {plan_idx}: corpus record {last_rec['id']!r} != {item['id']!r}"
                )
            seg_idx = int(item["seg"])
            seg = last_segs[seg_idx]
            if seg["turns"] != item["turns"] or len(seg["tokens"]) != int(item["len"]):
                raise ValueError(
                    f"QAD plan item {plan_idx} ({item['id']}): rebuilt segment differs from plan"
                )
            tokens = seg["tokens"]
            loss_bool = np.zeros(len(tokens), dtype=np.bool_)
            for a, b in seg["spans"]:
                loss_bool[a:b] = True
            if int(loss_bool.sum()) != int(item["ntgt"]):
                raise ValueError(
                    f"QAD plan item {plan_idx} ({item['id']}): loss token count "
                    f"{int(loss_bool.sum())} != plan ntgt {item['ntgt']}"
                )
            seq_len = len(tokens)
            if seq_len == 0:
                skip_counts["empty"] += 1
                continue
            if seq_len > max_length:
                if drop_overlength:
                    skip_counts["overlength"] += 1
                    continue
                tokens = tokens[:max_length]
                loss_bool = loss_bool[:max_length]
                seq_len = max_length
            if min_length and seq_len < min_length:
                skip_counts["short"] += 1
                continue
            if int(loss_bool.sum()) < max(1, min_loss_tokens):
                skip_counts["low_loss"] += 1
                continue

            arr = np.asarray(tokens, dtype=np.int32)
            packed = serialize_packed_loss_mask(_pack_loss_mask_np(loss_bool))
            meta_rows.append(
                (
                    plan_idx,
                    f"{item['id']}#seg{seg_idx}",
                    packed,
                    {"source": item.get("src"), "reasoning_effort": item.get("eff")},
                    token_cursor,
                    token_cursor + seq_len,
                )
            )
            token_chunks.append(arr)
            token_cursor += seq_len

    flat_tokens = np.concatenate(token_chunks) if token_chunks else np.empty(0, dtype=np.int32)
    return meta_rows, flat_tokens, dict(skip_counts)


def load_qad_plan_dataset(args) -> list[dict[str, Any]]:
    """Load all pre-tokenized sequences from a QAD ``plan.jsonl`` + ``plan_meta.json``."""
    plan_dir = _resolve_plan_dir(args.train_data_path)
    if plan_dir is None:
        raise FileNotFoundError(
            f"{args.train_data_path!r} does not contain plan.jsonl and plan_meta.json"
        )

    plan_path = plan_dir / "plan.jsonl"
    meta_path = plan_dir / "plan_meta.json"
    meta = json.loads(meta_path.read_text())
    plan_max_len = int(meta["max_len"])
    plan_min_completion = int(meta["min_completion"])
    corpus_entries = meta["corpus"]

    corpus_sig_parts = []
    for entry in corpus_entries:
        cpath = Path(entry["path"])
        if not cpath.is_file():
            raise FileNotFoundError(f"QAD plan references missing corpus file: {cpath}")
        st = cpath.stat()
        if st.st_size != int(entry["size"]):
            raise ValueError(
                f"QAD corpus {cpath} changed size ({st.st_size} != {entry['size']} bytes)"
            )
        corpus_sig_parts.append(f"{cpath}:{st.st_size}:{st.st_mtime}")

    max_length = int(args.max_seq_length) - 1
    min_length = int(getattr(args, "min_seq_length", 0) or 0)
    min_loss_tokens = int(getattr(args, "min_loss_tokens", 0) or 0)
    drop_overlength = bool(getattr(args, "drop_overlength", False))
    max_samples = int(getattr(args, "qad_max_samples", -1) or -1)

    plan_st = plan_path.stat()
    meta_st = meta_path.stat()
    cache_params = (
        f"qad_plan-v1-{plan_dir}-{plan_st.st_size}-{plan_st.st_mtime}"
        f"-meta={meta_st.st_size}-{meta_st.st_mtime}"
        f"-corpus={'|'.join(corpus_sig_parts)}"
        f"-maxlen={max_length}-minlen={min_length}-mlt={min_loss_tokens}"
        f"-drop={drop_overlength}-maxsamples={max_samples}"
    )
    cache_key = hashlib.md5(cache_params.encode()).hexdigest()
    cache_dir = os.path.join(getattr(args, "cache_dir", "./cache"), "tokenized_dataset")
    cache_path = os.path.join(cache_dir, f"{cache_key}.pt")

    if os.path.exists(cache_path):
        logger.info(f"Loading QAD plan dataset from cache: {cache_path}")
        try:
            cached = torch.load(cache_path, weights_only=False)
            if isinstance(cached, dict) and "flat_tokens" in cached and "rows" in cached:
                flat_t = cached["flat_tokens"]
                prompts = [
                    {
                        "data_id": data_id,
                        "metadata": row_meta,
                        "multimodal_inputs": None,
                        "formatted_prompt": None,
                        "input_ids": flat_t[a:b].clone(),
                        "packed_loss_mask": packed,
                    }
                    for data_id, packed, row_meta, a, b in cached["rows"]
                ]
            else:
                prompts = cached
            logger.info(f"Loaded {len(prompts)} cached QAD plan samples")
            return prompts
        except Exception as exc:
            corrupt_path = f"{cache_path}.corrupt.{int(time.time())}"
            try:
                os.replace(cache_path, corrupt_path)
            except OSError:
                pass
            logger.warning(f"Corrupt QAD plan cache moved to {corrupt_path}; rebuilding: {exc}")

    t0 = time.time()
    with open(plan_path) as f:
        items = [json.loads(line) for line in f]
    if max_samples > 0:
        items = items[:max_samples]

    by_file: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for plan_idx, item in enumerate(items):
        by_file[int(item["f"])].append((plan_idx, item))

    num_proc = max(1, min(int(getattr(args, "num_proc", 16) or 16), 32))
    jobs = []
    for fi, f_items in by_file.items():
        # Sort by byte offset for sequential disk reads and record reuse across segments.
        f_items.sort(key=lambda pair: (int(pair[1]["o"]), pair[0]))
        cpath = str(corpus_entries[fi]["path"])
        n_chunks = min(num_proc, max(1, (len(f_items) + 1999) // 2000))
        chunk_size = (len(f_items) + n_chunks - 1) // n_chunks
        for start in range(0, len(f_items), chunk_size):
            jobs.append(
                (
                    cpath,
                    f_items[start : start + chunk_size],
                    plan_max_len,
                    plan_min_completion,
                    max_length,
                    min_length,
                    min_loss_tokens,
                    drop_overlength,
                )
            )

    logger.info(
        f"Loading {len(items)} pre-tokenized sequences from QAD plan {plan_dir} "
        f"({len(jobs)} chunks, num_proc={min(num_proc, len(jobs))})"
    )

    if len(jobs) <= 1 or num_proc <= 1:
        chunk_outputs = [_process_plan_chunk(j) for j in jobs]
    else:
        with mp.Pool(min(num_proc, len(jobs))) as pool:
            chunk_outputs = pool.map(_process_plan_chunk, jobs)

    indexed_meta: list[tuple[int, str, str, dict[str, Any], int, int]] = []
    all_token_chunks: list[np.ndarray] = []
    global_cursor = 0
    total_skips: dict[str, int] = defaultdict(int)
    for meta_rows, flat_tokens, skips in chunk_outputs:
        for plan_idx, data_id, packed, row_meta, a, b in meta_rows:
            indexed_meta.append(
                (plan_idx, data_id, packed, row_meta, global_cursor + a, global_cursor + b)
            )
        if flat_tokens.size:
            all_token_chunks.append(flat_tokens)
            global_cursor += int(flat_tokens.size)
        for k, v in skips.items():
            total_skips[k] += v

    indexed_meta.sort(key=lambda row: row[0])
    flat_tensor = torch.from_numpy(
        np.concatenate(all_token_chunks).astype(np.int64, copy=False)
        if all_token_chunks
        else np.empty(0, dtype=np.int64)
    )
    seen_ids: set[str] = set()
    rows_for_cache = []
    for plan_idx, data_id, packed, row_meta, a, b in indexed_meta:
        if data_id in seen_ids:
            candidate = f"{data_id}#{plan_idx}"
            suffix = 1
            while candidate in seen_ids:
                candidate = f"{data_id}#{plan_idx}_{suffix}"
                suffix += 1
            data_id = candidate
        seen_ids.add(data_id)
        rows_for_cache.append((data_id, packed, row_meta, a, b))
    prompts = [
        {
            "data_id": data_id,
            "metadata": row_meta,
            "multimodal_inputs": None,
            "formatted_prompt": None,
            "input_ids": flat_tensor[a:b].clone(),
            "packed_loss_mask": packed,
        }
        for data_id, packed, row_meta, a, b in rows_for_cache
    ]

    elapsed = time.time() - t0
    logger.info(
        f"Loaded {len(prompts)} QAD plan samples in {elapsed:.1f}s "
        f"(skipped={dict(total_skips) if total_skips else 0})"
    )

    os.makedirs(cache_dir, exist_ok=True)
    tmp_path = f"{cache_path}.tmp.{os.getpid()}"
    torch.save({"flat_tokens": flat_tensor, "rows": rows_for_cache}, tmp_path)
    os.replace(tmp_path, cache_path)
    logger.info(f"Saved {len(prompts)} QAD plan samples to cache: {cache_path}")
    return prompts


def load_qad_shards_dataset(args) -> list[dict[str, Any]]:
    """Load pre-tokenized sequences from QAD ``shard_*.safetensors`` files."""
    from safetensors import safe_open

    shard_files = _resolve_shard_files(args.train_data_path)
    if not shard_files:
        raise FileNotFoundError(f"No shard_*.safetensors found under {args.train_data_path!r}")

    max_length = int(args.max_seq_length) - 1
    min_length = int(getattr(args, "min_seq_length", 0) or 0)
    min_loss_tokens = int(getattr(args, "min_loss_tokens", 0) or 0)
    drop_overlength = bool(getattr(args, "drop_overlength", False))
    max_samples = int(getattr(args, "qad_max_samples", -1) or -1)

    prompts: list[dict[str, Any]] = []
    skip_counts: dict[str, int] = defaultdict(int)
    seen_ids: set[str] = set()
    row_idx = 0

    for sf in shard_files:
        with safe_open(str(sf), framework="np") as h:
            meta_raw = (h.metadata() or {}).get("meta")
            seq_meta = json.loads(meta_raw) if meta_raw else None
            tokens_all = h.get_tensor("tokens")
            seq_cu = h.get_tensor("seq_cu")
            tgt_cu = h.get_tensor("tgt_cu")
            tgt_pos_all = h.get_tensor("tgt_pos")

        num_seqs = len(seq_cu) - 1
        for s in range(num_seqs):
            if max_samples > 0 and len(prompts) >= max_samples:
                break
            a, b = int(seq_cu[s]), int(seq_cu[s + 1])
            c, d = int(tgt_cu[s]), int(tgt_cu[s + 1])
            toks = tokens_all[a:b]
            tpos = tgt_pos_all[c:d]
            loss_bool = np.zeros(len(toks), dtype=np.bool_)
            valid = tpos[(tpos >= 0) & (tpos < len(toks))]
            loss_bool[valid] = True

            sm = seq_meta[s] if seq_meta and s < len(seq_meta) else {}
            base_id = (
                f"{sm['id']}#seg{sm.get('seg', 0)}"
                if isinstance(sm, dict) and "id" in sm
                else f"{sf.stem}_{s}"
            )
            data_id = base_id
            if data_id in seen_ids:
                suffix = row_idx
                data_id = f"{base_id}#{suffix}"
                while data_id in seen_ids:
                    suffix += 1
                    data_id = f"{base_id}#{suffix}"
            seen_ids.add(data_id)
            row_idx += 1

            entry, reason = _build_sample_entry(
                data_id,
                toks,
                loss_bool,
                max_length=max_length,
                min_length=min_length,
                min_loss_tokens=min_loss_tokens,
                drop_overlength=drop_overlength,
                metadata={
                    "source": sm.get("src") if isinstance(sm, dict) else None,
                    "reasoning_effort": sm.get("eff") if isinstance(sm, dict) else None,
                },
            )
            if entry is None:
                skip_counts[reason or "other"] += 1
            else:
                prompts.append(entry)
        if max_samples > 0 and len(prompts) >= max_samples:
            break

    logger.info(
        f"Loaded {len(prompts)} QAD shard samples from {len(shard_files)} shards "
        f"(skipped={dict(skip_counts) if skip_counts else 0})"
    )
    return prompts
