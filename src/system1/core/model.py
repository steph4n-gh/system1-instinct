"""System 1 Core Non-Autoregressive Decision Model.

Executes single-pass schema evaluation directly mapping input prompts to
typed decision fields without token-by-token autoregressive decoding.
Supports Apple Silicon Metal (MLX), NumPy BLAS, and deterministic offline projection.

Zero external dependencies beyond NumPy (and optional Apple Silicon MLX).
Zero cryptography, SQLite, or disk I/O dependencies.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import re
import struct
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Type, Union
import numpy as np

from system1.core.embeddings import (
    _ANCHOR_STOPWORDS,
    _stem_word,
    match_semantic_concepts,
)
from system1.core.schema import (
    BooleanField,
    ChoiceField,
    DecisionField,
    DecisionSchema,
    MultiChoiceField,
    ScoreField,
    _score_from_unit_prob,
    _score_half_span,
    _score_normalized_margin,
    _score_to_unit_ratio,
)
from system1.core.telemetry import TelemetryProjector

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    mx = None
    HAS_MLX = False


_WORD_RE = re.compile(r"\b\w+\b")
_UNPACK_6I = struct.Struct(">6I").unpack_from
_SHA256 = hashlib.sha256


class DeterministicSemanticProjector:
    """Deterministic normalized lexical features for local decisions.

    SHA-256-derived word and character features use 384 dimensions by default.
    Shared features can support generalization, but similarity does not guarantee
    semantic equivalence or distinguish all unrelated concepts."""

    def __init__(
        self,
        dimension: int = 384,
        recency_weighted: bool = False,
        *,
        token_cache: bool = True,
        max_token_cache: int = 65536,
    ):
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")
        self.dimension = dimension
        self.recency_weighted = bool(recency_weighted)
        self.token_cache_enabled = bool(token_cache)
        self.max_token_cache = max(1, int(max_token_cache))
        self._tok_hash_cache: Dict[str, Tuple[int, int, int, int, int, int, float, float, float, float, float, float]] = {}
        self._digest = hashlib.sha256(
            f'{{"dimension": {self.dimension}, "recency_weighted": {"true" if self.recency_weighted else "false"}, "type": "deterministic_hash"}}'.encode("utf-8")
        ).hexdigest()

    def projector_digest(self) -> str:
        return self._digest

    def clear_token_cache(self) -> None:
        self._tok_hash_cache.clear()

    def _hash_token(
        self, token: str
    ) -> Tuple[int, int, int, int, int, int, float, float, float, float, float, float]:
        if self.token_cache_enabled:
            cached = self._tok_hash_cache.get(token)
            if cached is not None:
                return cached
        digest = _SHA256(token.encode("utf-8")).digest()
        v0, v1, v2, v3, v4, v5 = _UNPACK_6I(digest)
        dim = self.dimension
        res = (
            v0 % dim,
            v1 % dim,
            v2 % dim,
            v3 % dim,
            v4 % dim,
            v5 % dim,
            1.0 if ((v0 >> 16) & 1) == 0 else -1.0,
            1.0 if ((v1 >> 16) & 1) == 0 else -1.0,
            1.0 if ((v2 >> 16) & 1) == 0 else -1.0,
            1.0 if ((v3 >> 16) & 1) == 0 else -1.0,
            1.0 if ((v4 >> 16) & 1) == 0 else -1.0,
            1.0 if ((v5 >> 16) & 1) == 0 else -1.0,
        )
        if self.token_cache_enabled:
            if len(self._tok_hash_cache) >= self.max_token_cache:
                self._tok_hash_cache.clear()
            self._tok_hash_cache[token] = res
        return res

    def _hash_to_sparse_vec(self, token: str, weight: float = 1.0) -> np.ndarray:
        """Map a token or n-gram deterministically to a sparse pseudo-random vector."""
        vec = np.zeros(self.dimension, dtype=np.float32)
        i0, i1, i2, i3, i4, i5, s0, s1, s2, s3, s4, s5 = self._hash_token(token)
        vec[i0] += s0 * weight
        vec[i1] += s1 * weight
        vec[i2] += s2 * weight
        vec[i3] += s3 * weight
        vec[i4] += s4 * weight
        vec[i5] += s5 * weight
        return vec

    def _accumulate_and_normalize(
        self,
        weights_map: Dict[str, float],
        local_memo: Optional[Dict[str, Tuple[int, int, int, int, int, int, float, float, float, float, float, float]]] = None,
    ) -> np.ndarray:
        dim = self.dimension
        if not weights_map:
            out = np.zeros(dim, dtype=np.float32)
            out[0] = 1.0
            return out

        vec_list = [0.0] * dim
        tok_cache_on = self.token_cache_enabled
        cache = self._tok_hash_cache if tok_cache_on else local_memo
        max_cache = self.max_token_cache
        cache_get = cache.get if cache is not None else None
        sha256 = _SHA256
        unpack_6i = _UNPACK_6I

        for tok, w in weights_map.items():
            if w == 0.0:
                continue
            res = cache_get(tok) if cache_get is not None else None
            if res is None:
                digest = sha256(tok.encode("utf-8")).digest()
                v0, v1, v2, v3, v4, v5 = unpack_6i(digest)
                res = (
                    v0 % dim,
                    v1 % dim,
                    v2 % dim,
                    v3 % dim,
                    v4 % dim,
                    v5 % dim,
                    1.0 if ((v0 >> 16) & 1) == 0 else -1.0,
                    1.0 if ((v1 >> 16) & 1) == 0 else -1.0,
                    1.0 if ((v2 >> 16) & 1) == 0 else -1.0,
                    1.0 if ((v3 >> 16) & 1) == 0 else -1.0,
                    1.0 if ((v4 >> 16) & 1) == 0 else -1.0,
                    1.0 if ((v5 >> 16) & 1) == 0 else -1.0,
                )
                if cache is not None:
                    if tok_cache_on and len(cache) >= max_cache:
                        cache.clear()
                    cache[tok] = res
            i0, i1, i2, i3, i4, i5, s0, s1, s2, s3, s4, s5 = res
            vec_list[i0] += s0 * w
            vec_list[i1] += s1 * w
            vec_list[i2] += s2 * w
            vec_list[i3] += s3 * w
            vec_list[i4] += s4 * w
            vec_list[i5] += s5 * w

        vec = np.array(vec_list, dtype=np.float32)
        max_abs = float(np.max(np.abs(vec))) if len(vec) > 0 else 0.0
        if max_abs < 1e-12 or not math.isfinite(max_abs):
            vec.fill(0.0)
            vec[0] = 1.0
            return vec
        vec /= max_abs
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        else:
            vec.fill(0.0)
            vec[0] = 1.0
        return vec

    def _extract_token_weights(self, text: str, use_recency: bool) -> Dict[str, float]:
        """Extracts weighted word, n-gram, bigram, and character features for base projection."""
        if not text or not text.strip():
            return {}

        clean_text = text.lower().strip()
        if len(clean_text) > 8192:
            clean_text = clean_text[:4096] + " " + clean_text[-4096:]
        words = _WORD_RE.findall(clean_text)
        n_words = len(words)

        wmap: Dict[str, float] = {}
        wmap_get = wmap.get
        log1p = math.log1p
        sqrt = math.sqrt

        for pos, word in enumerate(words):
            dist = (n_words - 1 - pos) if use_recency else pos
            word_weight = log1p(len(word)) / sqrt(1.0 + dist * 0.05)
            wk = f"word:{word}"
            wmap[wk] = wmap_get(wk, 0.0) + word_weight * 2.0

            wlen = len(word)
            if wlen >= 3:
                for n in (3, 4):
                    for j in range(wlen - n + 1):
                        nk = f"ng:{word[j : j + n]}"
                        wmap[nk] = wmap_get(nk, 0.0) + 0.5

        for i in range(n_words - 1):
            bk = f"bi:{words[i]}_{words[i + 1]}"
            wmap[bk] = wmap_get(bk, 0.0) + 1.5

        boundary_text = f" {clean_text} "
        limit = len(boundary_text) - 4
        for j in range(max(0, limit)):
            ck = f"char4:{boundary_text[j : j + 4]}"
            wmap[ck] = wmap_get(ck, 0.0) + 0.3

        return wmap

    def project(self, text: str, recency_weighted: Optional[bool] = None) -> np.ndarray:
        """Project input text into a deterministic dense vector.

        Supports recency weighting for multi-turn agent traces / command histories.
        When recency_weighted=True, trailing tokens receive full weight 1.0 and historical
        context decays backwards from the end:
            weight(i) = log(1 + len(w_i)) / sqrt(1.0 + 0.05 * (N - 1 - i))
        When recency_weighted=False (default), standard forward position decay applies:
            weight(i) = log(1 + len(w_i)) / sqrt(1.0 + 0.05 * i)
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected text to be a string, got {type(text).__name__}")
        use_recency = self.recency_weighted if recency_weighted is None else bool(recency_weighted)
        wmap = self._extract_token_weights(text, use_recency)
        return self._accumulate_and_normalize(wmap)

    def _project_concept_aware(self, text: str) -> np.ndarray:
        """Project input text with morphological stems, stopword downweighting, and concept anchors for zero-shot exemplar banks."""
        _, c_vec = self.project_both(text, need_base=False, need_concept=True)
        assert c_vec is not None
        return c_vec

    def project_both(
        self,
        text: str,
        *,
        recency_weighted: Optional[bool] = None,
        need_base: bool = True,
        need_concept: bool = True,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Single-pass extraction sharing regex, ngrams, bigrams, and char4 slices."""
        if not text or not text.strip():
            v_b = None
            v_c = None
            if need_base:
                v_b = np.zeros(self.dimension, dtype=np.float32)
                v_b[0] = 1.0
            if need_concept:
                v_c = np.zeros(self.dimension, dtype=np.float32)
                v_c[0] = 1.0
            return v_b, v_c

        use_recency = self.recency_weighted if recency_weighted is None else bool(recency_weighted)
        clean_text = text.lower().strip()
        if len(clean_text) > 8192:
            clean_text = clean_text[:4096] + " " + clean_text[-4096:]

        words = _WORD_RE.findall(clean_text)
        n_words = len(words)
        base_map: Optional[Dict[str, float]] = {} if need_base else None
        conc_map: Optional[Dict[str, float]] = {} if need_concept else None

        log1p = math.log1p
        sqrt = math.sqrt
        stems: List[str] = [""] * n_words if need_concept else []

        for pos, word in enumerate(words):
            lw = log1p(len(word))
            is_stop = word in _ANCHOR_STOPWORDS
            if need_base:
                assert base_map is not None
                dist = (n_words - 1 - pos) if use_recency else pos
                w_base = lw / sqrt(1.0 + dist * 0.05)
                wk = f"word:{word}"
                base_map[wk] = base_map.get(wk, 0.0) + w_base * 2.0

            if need_concept:
                assert conc_map is not None
                w_conc = lw / sqrt(1.0 + pos * 0.05)
                wk = f"word:{word}"
                if is_stop:
                    conc_map[wk] = conc_map.get(wk, 0.0) + w_conc * 0.35
                    stems[pos] = word
                else:
                    conc_map[wk] = conc_map.get(wk, 0.0) + w_conc * 2.0
                    stem = _stem_word(word)
                    stems[pos] = stem
                    if len(stem) >= 3:
                        sk = f"stem:{stem}"
                        conc_map[sk] = conc_map.get(sk, 0.0) + w_conc * 1.8
                        if stem != word:
                            wsk = f"word:{stem}"
                            conc_map[wsk] = conc_map.get(wsk, 0.0) + w_conc * 1.2

            wlen = len(word)
            if wlen >= 3:
                emit_conc_ng = need_concept
                for n in (3, 4):
                    for j in range(wlen - n + 1):
                        nk = f"ng:{word[j : j + n]}"
                        if need_base:
                            assert base_map is not None
                            base_map[nk] = base_map.get(nk, 0.0) + 0.5
                        if emit_conc_ng:
                            assert conc_map is not None
                            conc_map[nk] = conc_map.get(nk, 0.0) + 0.4

        for i in range(n_words - 1):
            bk = f"bi:{words[i]}_{words[i + 1]}"
            if need_base:
                assert base_map is not None
                base_map[bk] = base_map.get(bk, 0.0) + 1.5
            if need_concept:
                assert conc_map is not None
                conc_map[bk] = conc_map.get(bk, 0.0) + 1.5
                s0, s1 = stems[i], stems[i + 1]
                if s0 not in _ANCHOR_STOPWORDS or s1 not in _ANCHOR_STOPWORDS:
                    sbk = f"sbi:{s0}_{s1}"
                    conc_map[sbk] = conc_map.get(sbk, 0.0) + 1.2

        if need_concept and clean_text:
            assert conc_map is not None
            len_scale = sqrt(max(1.0, n_words / 4.0))
            for c_name, c_score in match_semantic_concepts(clean_text).items():
                ck = f"concept:{c_name}"
                conc_map[ck] = conc_map.get(ck, 0.0) + min(7.5, c_score * 2.1) * len_scale

        if clean_text:
            boundary_text = f" {clean_text} "
            limit = len(boundary_text) - 4
            for j in range(max(0, limit)):
                ck = f"char4:{boundary_text[j : j + 4]}"
                if need_base:
                    assert base_map is not None
                    base_map[ck] = base_map.get(ck, 0.0) + 0.3
                if need_concept:
                    assert conc_map is not None
                    conc_map[ck] = conc_map.get(ck, 0.0) + 0.18

        local_memo = {} if (need_base and need_concept and not self.token_cache_enabled) else None
        v_base = (
            self._accumulate_and_normalize(base_map, local_memo=local_memo)
            if need_base and base_map is not None
            else None
        )
        v_conc = (
            self._accumulate_and_normalize(conc_map, local_memo=local_memo)
            if need_concept and conc_map is not None
            else None
        )
        return v_base, v_conc

    encode = project

    def project_batch(self, texts: Sequence[str], recency_weighted: Optional[bool] = None) -> np.ndarray:
        """Batched projection of multiple text inputs using shared token hashing and BLAS."""
        if texts is None:
            raise TypeError("texts must be a sequence of strings, got None")
        if not hasattr(texts, "__iter__"):
            raise TypeError(f"texts must be a sequence of strings, got {type(texts).__name__}")
        n_docs = len(texts)
        if n_docs == 0:
            return np.empty((0, self.dimension), dtype=np.float32)
        for idx, t in enumerate(texts):
            if not isinstance(t, str):
                raise TypeError(f"All elements in texts must be strings, got {type(t).__name__} at index {idx}")

        use_recency = self.recency_weighted if recency_weighted is None else bool(recency_weighted)
        if n_docs <= 4:
            return np.stack([self._accumulate_and_normalize(self._extract_token_weights(t, use_recency)) for t in texts], axis=0).astype(np.float32)

        dim = self.dimension
        tok_cache_on = self.token_cache_enabled
        cache = self._tok_hash_cache if tok_cache_on else {}
        max_cache = self.max_token_cache
        cache_get = cache.get
        sha256 = _SHA256
        unpack_6i = _UNPACK_6I

        avg_len = sum(len(t) for t in texts) / n_docs
        chunk_size = 256 if avg_len <= 512 else (64 if avg_len <= 2048 else 32)
        out = np.empty((n_docs, dim), dtype=np.float32)

        for start in range(0, n_docs, chunk_size):
            end = min(start + chunk_size, n_docs)
            c_len = end - start
            unique_tokens: Dict[str, int] = {}
            doc_maps: List[Dict[str, float]] = []
            empty_rows: List[int] = []

            for local_i, global_i in enumerate(range(start, end)):
                wmap = self._extract_token_weights(texts[global_i], use_recency)
                if not wmap:
                    doc_maps.append({})
                    empty_rows.append(local_i)
                    continue
                for tok, w in wmap.items():
                    if w != 0.0 and tok not in unique_tokens:
                        unique_tokens[tok] = len(unique_tokens)
                doc_maps.append(wmap)

            n_uniq = len(unique_tokens)
            if n_uniq == 0:
                chunk = np.zeros((c_len, dim), dtype=np.float32)
                chunk[:, 0] = 1.0
                out[start:end] = chunk
                continue

            i_mat = np.empty((n_uniq, 6), dtype=np.int32)
            s_mat = np.empty((n_uniq, 6), dtype=np.float64)
            for tok, u_idx in unique_tokens.items():
                res = cache_get(tok)
                if res is None:
                    digest = sha256(tok.encode("utf-8")).digest()
                    v0, v1, v2, v3, v4, v5 = unpack_6i(digest)
                    res = (
                        v0 % dim,
                        v1 % dim,
                        v2 % dim,
                        v3 % dim,
                        v4 % dim,
                        v5 % dim,
                        1.0 if ((v0 >> 16) & 1) == 0 else -1.0,
                        1.0 if ((v1 >> 16) & 1) == 0 else -1.0,
                        1.0 if ((v2 >> 16) & 1) == 0 else -1.0,
                        1.0 if ((v3 >> 16) & 1) == 0 else -1.0,
                        1.0 if ((v4 >> 16) & 1) == 0 else -1.0,
                        1.0 if ((v5 >> 16) & 1) == 0 else -1.0,
                    )
                    if tok_cache_on and len(cache) >= max_cache:
                        cache.clear()
                    cache[tok] = res
                i_mat[u_idx, 0] = res[0]
                i_mat[u_idx, 1] = res[1]
                i_mat[u_idx, 2] = res[2]
                i_mat[u_idx, 3] = res[3]
                i_mat[u_idx, 4] = res[4]
                i_mat[u_idx, 5] = res[5]
                s_mat[u_idx, 0] = res[6]
                s_mat[u_idx, 1] = res[7]
                s_mat[u_idx, 2] = res[8]
                s_mat[u_idx, 3] = res[9]
                s_mat[u_idx, 4] = res[10]
                s_mat[u_idx, 5] = res[11]

            proj_mat = np.zeros((n_uniq, dim), dtype=np.float64)
            u_arange = np.arange(n_uniq, dtype=np.int32)
            for col in range(6):
                np.add.at(proj_mat, (u_arange, i_mat[:, col]), s_mat[:, col])

            w_mat = np.zeros((c_len, n_uniq), dtype=np.float64)
            for local_i, wmap in enumerate(doc_maps):
                if wmap:
                    cols = [unique_tokens[tok] for tok, w in wmap.items() if w != 0.0]
                    vals = [w for w in wmap.values() if w != 0.0]
                    if cols:
                        w_mat[local_i, cols] = np.asarray(vals, dtype=np.float64)

            vecs = (w_mat @ proj_mat).astype(np.float32)
            max_abs = np.max(np.abs(vecs), axis=1, keepdims=True)
            valid = (max_abs[:, 0] >= 1e-12) & np.isfinite(max_abs[:, 0])
            if empty_rows:
                valid[empty_rows] = False

            if np.any(valid):
                vecs[valid] /= max_abs[valid]
                norms = np.linalg.norm(vecs[valid], axis=1, keepdims=True)
                good_norm = (norms[:, 0] > 1e-12) & np.isfinite(norms[:, 0])
                valid_indices = np.flatnonzero(valid)
                if np.any(good_norm):
                    good_rows = valid_indices[good_norm]
                    vecs[good_rows] /= norms[good_norm]
                if np.any(~good_norm):
                    bad_rows = valid_indices[~good_norm]
                    vecs[bad_rows] = 0.0
                    vecs[bad_rows, 0] = 1.0
            if np.any(~valid):
                vecs[~valid] = 0.0
                vecs[~valid, 0] = 1.0
            out[start:end] = vecs

        return out

    def similarity(self, text_a: str, text_b: str, recency_weighted: Optional[bool] = None) -> float:
        """Computes cosine similarity between two text strings."""
        v_a = self.project(text_a, recency_weighted=recency_weighted)
        v_b = self.project(text_b, recency_weighted=recency_weighted)
        return float(np.dot(v_a, v_b))


def _stable_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature."""
    temp = max(1e-4, float(temperature))
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.asarray(logits, dtype=np.float64) / temp
        max_val = np.max(scaled, axis=-1, keepdims=True)
        exp = np.exp(scaled - max_val)
        return exp / np.sum(exp, axis=-1, keepdims=True)


def _compute_hierarchical_logits_np(
    emb: np.ndarray,
    base_logits: np.ndarray,
    coarse_weights: np.ndarray,
    coarse_biases: np.ndarray,
    cluster_assignments: Any,
    fine_weights: Optional[np.ndarray] = None,
    fine_biases: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute hierarchical coarse-to-fine logits with float64 softmax scaling and finiteness propagation."""
    cw_arr = _coerce_inference_array_f32_or_f64(coarse_weights, "Hierarchical coarse_weights")
    cb_arr = _coerce_inference_array_f32_or_f64(coarse_biases, "Hierarchical coarse_biases")
    if cw_arr.ndim != 2 or cw_arr.shape[1] != emb.shape[1] or cb_arr.ndim != 1 or cb_arr.shape != (cw_arr.shape[0],):
        raise ValueError(
            f"Hierarchical coarse shape mismatch: expected (*, {emb.shape[1]}) and (C,), got {cw_arr.shape} and {cb_arr.shape}"
        )
    if cw_arr.shape[0] < 1:
        raise ValueError("Hierarchical coarse_weights must have at least 1 cluster row")
    _validate_2d_layout_cloneable(cw_arr, np.dtype(cw_arr.dtype))
    if (fine_weights is None) != (fine_biases is None):
        raise ValueError("Hierarchical fine_weights and fine_biases must both be provided or both be None")
    fw_arr: Optional[np.ndarray] = None
    fb_arr: Optional[np.ndarray] = None
    if fine_weights is not None and fine_biases is not None:
        fw_arr = _coerce_inference_array_f32_or_f64(fine_weights, "Hierarchical fine_weights")
        fb_arr = _coerce_inference_array_f32_or_f64(fine_biases, "Hierarchical fine_biases")
        if (
            fw_arr.ndim != 2
            or fw_arr.shape != (base_logits.shape[1], emb.shape[1])
            or fb_arr.ndim != 1
            or fb_arr.shape != (base_logits.shape[1],)
        ):
            raise ValueError(
                f"Hierarchical fine shape mismatch: expected ({base_logits.shape[1]}, {emb.shape[1]}) and ({base_logits.shape[1]},), got {fw_arr.shape} and {fb_arr.shape}"
            )
        _validate_2d_layout_cloneable(fw_arr, np.dtype(fw_arr.dtype))
    with np.errstate(over="ignore", invalid="ignore"):
        assign = np.asarray(cluster_assignments, dtype=np.int64)
        coarse_logits = emb @ cw_arr.T + cb_arr
        if assign.ndim != 1 or assign.size != base_logits.shape[1] or (
            assign.size > 0 and np.any((assign < 0) | (assign >= coarse_logits.shape[1]))
        ):
            raise ValueError("Invalid hierarchical cluster_assignments")
        c_scaled = np.asarray(coarse_logits, dtype=np.float64) / 0.25
        hier_ok = (
            np.all(np.isfinite(base_logits), axis=1)
            & np.all(np.isfinite(coarse_logits), axis=1)
            & np.all(np.isfinite(c_scaled), axis=1)
        )
        coarse_probs = _stable_softmax(c_scaled, temperature=1.0)
        hier_ok &= np.all(np.isfinite(coarse_probs), axis=1)
        mapped_coarse = np.asarray(coarse_logits, dtype=np.float64)[:, assign]
        if fw_arr is not None and fb_arr is not None:
            spec_logits = emb @ fw_arr.T + fb_arr
            hier_ok &= np.all(np.isfinite(spec_logits), axis=1)
            mapped_probs = coarse_probs[:, assign]
            blended64 = (
                0.65 * np.asarray(base_logits, dtype=np.float64)
                + (0.20 + 0.30 * mapped_probs) * np.asarray(spec_logits, dtype=np.float64)
                + 0.20 * mapped_coarse
            )
        else:
            blended64 = (
                0.80 * np.asarray(base_logits, dtype=np.float64)
                + 0.20 * mapped_coarse
            )
        has_f64 = any(
            arr is not None and getattr(arr, "dtype", None) == np.float64
            for arr in (base_logits, cw_arr, cb_arr, fw_arr, fb_arr)
        )
        out_dtype = np.float64 if has_f64 else np.float32
        blended = blended64.astype(out_dtype)
        hier_ok &= np.all(np.isfinite(blended), axis=1)
        if not bool(np.all(hier_ok)):
            blended = np.array(blended, dtype=out_dtype, copy=True)
            blended[~hier_ok] = np.nan
        return blended


def _stable_sigmoid(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable sigmoid with temperature."""
    temp = max(1e-4, float(temperature))
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.asarray(logits, dtype=np.float64) / temp
        pos_mask = scaled >= 0
        out = np.empty_like(scaled)
        out[pos_mask] = 1.0 / (1.0 + np.exp(-scaled[pos_mask]))
        exp_neg = np.exp(scaled[~pos_mask])
        out[~pos_mask] = exp_neg / (1.0 + exp_neg)
        return out


# Public aliases for stable softmax and sigmoid
stable_softmax = _stable_softmax
stable_sigmoid = _stable_sigmoid


_FLOAT32_EPS = float(np.finfo(np.float32).eps)


def _has_custom_validate_decision(schema: Any) -> bool:
    """Return True if a schema instance or subclass overrides DecisionSchema.validate_decision."""
    if schema is None:
        return False
    schema_cls = schema if isinstance(schema, type) else type(schema)
    if not isinstance(schema, type) and "validate_decision" in getattr(schema, "__dict__", {}):
        return True
    cls_method = getattr(schema_cls, "validate_decision", None)
    if cls_method is not DecisionSchema.validate_decision:
        return True
    if not isinstance(schema, type):
        bound_method = getattr(schema, "validate_decision", None)
        if getattr(bound_method, "__func__", None) is not DecisionSchema.validate_decision:
            return True
    return False


def _pack_f64_scalar(val: Any) -> Optional[bytes]:
    """Serialize a float scalar into exact IEEE-754 bytes for collision-free cache/signature checks."""
    if val is None:
        return None
    f = float(val)
    if f == 0.0:
        f = 0.0
    return struct.pack("<d", f)


_MAX_STRIDED_CLONE_SPAN_BYTES = 64 * 1024 * 1024
# Online shots kept per class on heads with more than 8 options. The oldest is dropped first,
# matching the 64-row limit of the per-class exemplar bank.
MAX_ONLINE_SHOTS_PER_CLASS = 64


def _2d_matmul_layout_sig(a: np.ndarray) -> Optional[Tuple[int, int, int]]:
    """Return canonical 2D base-alignment and byte-stride signature affecting matmul order."""
    if a.ndim != 2 or a.size == 0:
        return None
    K, D = int(a.shape[0]), int(a.shape[1])
    s0 = 0 if K == 1 else int(a.strides[0])
    s1 = 0 if D == 1 else int(a.strides[1])
    return (int(a.ctypes.data % 64), s0, s1)


def _needs_2d_layout_preservation(arr: Any) -> bool:
    """Return True when a non-empty 2D numeric array uses non-C/F strides or sub-16B alignment."""
    return bool(
        isinstance(arr, np.ndarray)
        and arr.ndim == 2
        and arr.size > 0
        and arr.dtype.kind in ("b", "i", "u", "f", "c")
        and (
            (not arr.flags["C_CONTIGUOUS"] and not arr.flags["F_CONTIGUOUS"])
            or int(arr.ctypes.data % 16) != 0
        )
    )


def _validate_2d_layout_cloneable(
    arr: np.ndarray,
    target: np.dtype,
    *,
    max_extra_bytes: Optional[int] = None,
) -> Optional[Tuple[int, int, int, int, int]]:
    """Validate 2D strided/unaligned clone bounds and disjointness; return layout tuple or None."""
    if not (
        arr.ndim == 2
        and arr.size > 0
        and target.kind in ("b", "i", "u", "f", "c")
        and (
            (not arr.flags["C_CONTIGUOUS"] and not arr.flags["F_CONTIGUOUS"])
            or int(arr.ctypes.data % 16) != 0
        )
    ):
        return None
    K, D = int(arr.shape[0]), int(arr.shape[1])
    src_item = int(arr.dtype.itemsize)
    dst_item = int(target.itemsize)
    if src_item <= 0 or dst_item <= 0 or (int(arr.strides[0]) % src_item) != 0 or (int(arr.strides[1]) % src_item) != 0:
        raise ValueError(
            f"Unsupported 2D strided array layout: incompatible strides {arr.strides} for itemsize {src_item}"
        )
    s0 = 0 if K == 1 else (int(arr.strides[0]) // src_item) * dst_item
    s1 = 0 if D == 1 else (int(arr.strides[1]) // src_item) * dst_item
    min_off = min(0, (K - 1) * s0) + min(0, (D - 1) * s1)
    max_off = max(0, (K - 1) * s0) + max(0, (D - 1) * s1)
    span_bytes = (max_off - min_off) + dst_item
    nbytes_dst = K * D * dst_item
    max_allowed_span = min(_MAX_STRIDED_CLONE_SPAN_BYTES, max(1 << 20, 64 * nbytes_dst))
    if span_bytes <= 0 or span_bytes < nbytes_dst or span_bytes > max_allowed_span:
        raise ValueError(
            f"Unsupported 2D strided array layout: span {span_bytes} exceeds limit {max_allowed_span}"
        )
    extra_bytes = span_bytes - nbytes_dst
    if max_extra_bytes is not None and extra_bytes > int(max_extra_bytes):
        raise ValueError(
            f"Unsupported 2D strided array layout: extra span {extra_bytes} exceeds budget {int(max_extra_bytes)}"
        )
    a0, a1 = abs(s0), abs(s1)
    aliased = (K > 1 and a0 == 0) or (D > 1 and a1 == 0)
    if not aliased and K > 1 and D > 1:
        g = math.gcd(a0, a1)
        aliased = (a1 // g) < K and (a0 // g) < D
    if aliased:
        raise ValueError("Unsupported 2D strided array layout: weight elements alias")
    return (int(arr.ctypes.data % 64), s0, s1, min_off, span_bytes)


def _alloc_strided_2d_array(
    shape: Tuple[int, int],
    target: np.dtype,
    mod64: int,
    s0: int,
    s1: int,
    min_off: int,
    span_bytes: int,
) -> np.ndarray:
    """Allocate a writable 2D array with exact byte strides and mod-64 base alignment."""
    dst_item = int(target.itemsize)
    raw_buf = np.zeros(span_bytes + 128, dtype=np.uint8)
    base_start = -min_off
    cur_mod = (int(raw_buf.ctypes.data) + base_start) % 64
    origin = base_start + ((mod64 - cur_mod) % 64)
    anchor = raw_buf[origin : origin + dst_item].view(target)
    return np.lib.stride_tricks.as_strided(
        anchor,
        shape=shape,
        strides=(s0, s1),
        writeable=True,
    )


def _reconstruct_2d_layout_array(
    arr: np.ndarray,
    layout_vec: Any,
    *,
    max_extra_bytes: Optional[int] = None,
) -> np.ndarray:
    """Restore exact 2D byte strides and mod-64 alignment for a validated serialized matrix."""
    src = np.asarray(arr)
    lv = np.asarray(layout_vec)
    if lv.dtype != np.dtype(np.int64) or lv.shape != (3,):
        raise ValueError(f"Invalid snapshot raw_W_layout spec: dtype={lv.dtype}, shape={lv.shape}")
    mod64 = int(lv[0])
    s0 = int(lv[1])
    s1 = int(lv[2])
    if not (0 <= mod64 < 64) or src.ndim != 2 or src.size == 0:
        raise ValueError(f"Invalid snapshot raw_W_layout parameters: mod64={mod64}, shape={src.shape}")
    K, D = int(src.shape[0]), int(src.shape[1])
    itemsize = int(src.dtype.itemsize)
    if itemsize <= 0 or (s0 % itemsize) != 0 or (s1 % itemsize) != 0:
        raise ValueError(f"Incompatible raw_W_layout strides ({s0}, {s1}) for itemsize {itemsize}")
    if (K == 1 and s0 != 0) or (D == 1 and s1 != 0):
        raise ValueError(f"Invalid singleton stride in raw_W_layout: shape={src.shape}, strides=({s0}, {s1})")
    min_off = min(0, (K - 1) * s0) + min(0, (D - 1) * s1)
    max_off = max(0, (K - 1) * s0) + max(0, (D - 1) * s1)
    span_bytes = (max_off - min_off) + itemsize
    max_allowed_span = min(_MAX_STRIDED_CLONE_SPAN_BYTES, max(1 << 20, 64 * int(src.nbytes)))
    if span_bytes <= 0 or span_bytes < int(src.nbytes) or span_bytes > max_allowed_span:
        raise ValueError(f"Snapshot raw_W_layout span {span_bytes} exceeds limit {max_allowed_span}")
    extra_bytes = span_bytes - int(src.nbytes)
    if max_extra_bytes is not None and extra_bytes > int(max_extra_bytes):
        raise ValueError(
            f"Snapshot raw_W_layout extra span {extra_bytes} exceeds runtime budget margin {int(max_extra_bytes)}"
        )
    a0, a1 = abs(s0), abs(s1)
    aliased = (K > 1 and a0 == 0) or (D > 1 and a1 == 0)
    if not aliased and K > 1 and D > 1:
        g = math.gcd(a0, a1)
        aliased = (a1 // g) < K and (a0 // g) < D
    if aliased:
        raise ValueError("Snapshot raw_W_layout aliases weight elements")
    out = _alloc_strided_2d_array((K, D), src.dtype, mod64, s0, s1, min_off, span_bytes)
    np.copyto(out, src)
    if not np.array_equal(out, src):
        raise ValueError("Snapshot raw_W_layout aliases distinct weight elements")
    out.setflags(write=False)
    return out


def _is_active_zero_head(field_def: Any, weights: Any, biases: Any) -> bool:
    """Return True when the active row(s) of a head are all zeros."""
    w_arr = np.asarray(weights)
    b_arr = np.asarray(biases).reshape(-1)
    if isinstance(field_def, (BooleanField, ScoreField)):
        return bool(not np.any(w_arr[:1]) and not np.any(b_arr[:1]))
    return bool(not np.any(w_arr) and not np.any(b_arr))


def _validate_head_weight_bias_shapes(
    field_def: Any,
    weights: np.ndarray,
    biases: np.ndarray,
    dimension: int,
    field_name: str = "",
) -> None:
    """Enforce consistent (weights, biases) shape contract across all runtimes and artifacts."""
    label = f"Field head {field_name!r}" if field_name else f"Field head {getattr(field_def, 'name', '')!r}"
    if weights.ndim != 2 or weights.shape[1] != int(dimension):
        raise ValueError(
            f"{label} shape mismatch: expected (*, {int(dimension)}), got weights={weights.shape}, biases={biases.shape}"
        )
    if isinstance(field_def, (BooleanField, ScoreField)):
        if weights.shape[0] not in (1, 2) or biases.ndim != 1 or biases.shape not in ((1,), (weights.shape[0],)):
            raise ValueError(
                f"{label} shape mismatch: expected ((1|2), {int(dimension)}) and (1|K,), got weights={weights.shape}, biases={biases.shape}"
            )
    elif hasattr(field_def, "options"):
        k_opts = len(field_def.options)
        if weights.shape[0] != k_opts or biases.ndim != 1 or biases.shape != (k_opts,):
            raise ValueError(
                f"{label} shape mismatch: expected ({k_opts}, {int(dimension)}) and ({k_opts},), got weights={weights.shape}, biases={biases.shape}"
            )
    elif biases.ndim != 1 or biases.shape != (weights.shape[0],):
        raise ValueError(
            f"{label} shape mismatch: got weights={weights.shape}, biases={biases.shape}"
        )


def _clone_preserving_2d_layout(
    arr: Any, dtype: Any = None, *, writeable: bool = False
) -> np.ndarray:
    """Return an owned copy preserving 2D strides, base alignment, and Fortran contiguity."""
    raw_in = np.asarray(arr)
    target = np.dtype(raw_in.dtype if dtype is None else dtype)
    if (
        raw_in.ndim == 2
        and raw_in.size > 0
        and target.kind in ("b", "i", "u", "f", "c")
        and (
            (not raw_in.flags["C_CONTIGUOUS"] and not raw_in.flags["F_CONTIGUOUS"])
            or int(raw_in.ctypes.data % 16) != 0
        )
    ):
        clone_spec = _validate_2d_layout_cloneable(raw_in, target)
        if clone_spec is not None:
            target_mod, s0, s1, min_off, span_bytes = clone_spec
            src = raw_in if raw_in.dtype == target else raw_in.astype(target, order="K", copy=False)
            out = _alloc_strided_2d_array(
                (int(raw_in.shape[0]), int(raw_in.shape[1])),
                target,
                target_mod,
                s0,
                s1,
                min_off,
                span_bytes,
            )
            np.copyto(out, src)
            if not writeable:
                out.setflags(write=False)
            return out

    is_f_2d = (
        raw_in.ndim == 2
        and raw_in.size > 0
        and raw_in.flags["F_CONTIGUOUS"]
        and not raw_in.flags["C_CONTIGUOUS"]
    )
    order = "F" if is_f_2d else "C"
    raw = raw_in if dtype is None else arr
    out = np.array(raw, dtype=target, order=order, copy=True)
    if not writeable:
        out.setflags(write=False)
    return out


def _owned_readonly_array(arr: Any, dtype: Any = None) -> np.ndarray:
    """Return an owned read-only copy preserving 2D strides, base alignment, and Fortran contiguity."""
    return _clone_preserving_2d_layout(arr, dtype=dtype, writeable=False)


def _is_real_scalar_elem(v: Any) -> bool:
    """Return True iff v is a real integer or floating scalar (excluding booleans, complex, strings)."""
    return not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.integer, np.floating))


def _check_nested_real_seq(val: Any, label: str) -> None:
    """Validate nested sequences contain only real integer or float elements before NumPy promotion."""
    if isinstance(val, np.ndarray):
        _assert_real_numeric_array_like(val, label)
        return
    if isinstance(val, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must contain only real numbers")
    if isinstance(val, memoryview):
        _check_nested_real_seq(val.tolist(), label)
        return
    if isinstance(val, Sequence):
        for item in val:
            _check_nested_real_seq(item, label)
        return
    if _is_real_scalar_elem(val):
        return
    raise ValueError(f"{label} must contain only real numbers, got {type(val).__name__}")


def _assert_real_numeric_array_like(val: Any, label: str) -> np.ndarray:
    """Reject booleans, complex values, strings, and non-real objects before numeric array conversion."""
    if not isinstance(val, np.ndarray):
        _check_nested_real_seq(val, label)
    arr = np.asarray(val)
    if (
        arr.dtype == np.bool_
        or np.issubdtype(arr.dtype, np.complexfloating)
        or arr.dtype.kind not in ("i", "u", "f", "O")
    ):
        raise ValueError(f"{label} must be a real numeric array")
    if arr.dtype == np.object_ and not all(_is_real_scalar_elem(v) for v in arr.flat):
        raise ValueError(f"{label} must be a real numeric array")
    return arr


def _validate_real_scalar(value: Any, name: str) -> float:
    """Validate that value is a finite real scalar before numeric conversion."""
    if not _is_real_scalar_elem(value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    try:
        val_f = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}") from exc
    if not math.isfinite(val_f):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    return val_f


def _validate_forgetting_factor(value: Any) -> float:
    """Validate forgetting_factor type, range (0, 1.0], and float32 reciprocal finiteness."""
    lam_f = _validate_real_scalar(value, "Forgetting factor lambda_f")
    if not (0.0 < lam_f <= 1.0):
        raise ValueError(f"Forgetting factor lambda_f must be in (0, 1.0], got {lam_f}")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        lam_f32 = np.float32(lam_f)
        inv_lam_f32 = np.float32(1.0 / lam_f)
    if lam_f != 1.0 and (
        not bool(np.isfinite(inv_lam_f32))
        or not bool(np.isfinite(lam_f32))
        or float(lam_f32) <= 0.0
    ):
        raise ValueError(f"Forgetting factor lambda_f={lam_f} overflows float32 covariance update")
    return lam_f


def _coerce_real_1d_f32(vec: Any, label: str) -> np.ndarray:
    """Validate real numeric array-like input (including object elements) and coerce to finite 1D float32."""
    if not isinstance(vec, np.ndarray):
        _check_nested_real_seq(vec, label)
    raw = np.asarray(vec)
    if (
        raw.dtype == np.bool_
        or np.issubdtype(raw.dtype, np.complexfloating)
        or raw.dtype.kind not in ("i", "u", "f", "O")
    ):
        raise ValueError(f"{label} must be a finite real numeric vector")
    if raw.dtype == np.object_ and not all(_is_real_scalar_elem(v) for v in raw.flat):
        raise ValueError(f"{label} must be a finite real numeric vector")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            out = np.asarray(raw, dtype=np.float32).ravel()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} contains invalid or non-numeric values") from exc
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{label} contains NaN or Inf non-finite values")
    return out


def _center_and_normalize_f32_safe(
    vec: Any, mean: Optional[np.ndarray] = None
) -> Optional[np.ndarray]:
    """Mean-center and L2-normalize a 1D vector in scaled float64 without float32 overflow/underflow."""
    v_in = np.asarray(vec)
    if v_in.ndim != 1:
        raise ValueError(f"Expected 1D vector for exemplar normalization, got shape {v_in.shape}")
    v64 = np.asarray(v_in, dtype=np.float64)
    if not bool(np.all(np.isfinite(v64))):
        raise ValueError("Vector contains non-finite values during exemplar normalization")
    if mean is not None:
        m64 = np.asarray(mean, dtype=np.float64).ravel()
        if len(m64) == len(v64):
            if not bool(np.all(np.isfinite(m64))):
                raise ValueError("Exemplar mean contains non-finite values")
            v64 = v64 - m64
            if not bool(np.all(np.isfinite(v64))):
                raise ValueError("Centered vector overflows float64")
    if v64.size == 0:
        return None
    max_abs = float(np.max(np.abs(v64)))
    if not math.isfinite(max_abs):
        raise ValueError("Vector magnitude overflows float64")
    if max_abs == 0.0:
        return None
    scaled = v64 / max_abs
    norm_scaled = float(np.linalg.norm(scaled))
    if not math.isfinite(norm_scaled) or norm_scaled == 0.0:
        return None
    if max_abs <= 1e-12 and (max_abs * norm_scaled) <= 1e-12:
        return None
    out = (scaled / norm_scaled).astype(np.float32)
    if not bool(np.all(np.isfinite(out))) or float(np.linalg.norm(out.astype(np.float64))) <= 0.5:
        raise ValueError("Normalized vector failed float32 finiteness check")
    return out


def _normalize_rows_2d_f32_safe_keep_small(mat: np.ndarray) -> np.ndarray:
    """Row-normalize a 2D array in scaled float64, keeping rows with norm < 1e-12 unscaled."""
    m64 = np.asarray(mat, dtype=np.float64)
    if not bool(np.all(np.isfinite(m64))):
        raise ValueError("Sub-bank rows contain non-finite values")
    if m64.ndim != 2 or m64.shape[0] == 0 or m64.shape[1] == 0:
        return m64.astype(np.float32)
    scales = np.max(np.abs(m64), axis=1, keepdims=True)
    pos = scales[:, 0] > 0.0
    denom_s = np.where(pos[:, None], scales, 1.0)
    scaled = m64 / denom_s
    s_norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    small = (~pos) | ((scales[:, 0] <= 1e-12) & ((scales[:, 0] * s_norms[:, 0]) < 1e-12))
    denom_n = np.where(small[:, None] | (s_norms == 0.0), 1.0, s_norms)
    normed64 = np.where(small[:, None], m64, scaled / denom_n)
    out = normed64.astype(np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Row-normalized sub-bank overflowed float32")
    return out


def _coerce_inference_array_f32_or_f64(
    arr: Any,
    label: str,
    *,
    expected_ndim: Optional[int] = None,
    active_first_only: bool = False,
) -> np.ndarray:
    """Validate and coerce an inference array while preserving finite float32/float64 tensors."""
    if not isinstance(arr, np.ndarray):
        _check_nested_real_seq(arr, label)
    arr_in = np.asarray(arr)
    if (
        arr_in.dtype == np.bool_
        or np.issubdtype(arr_in.dtype, np.complexfloating)
        or arr_in.dtype.kind not in ("i", "u", "f", "O")
    ):
        raise ValueError(f"{label} must be a real numeric array")
    if arr_in.dtype == np.object_ and not all(_is_real_scalar_elem(v) for v in arr_in.flat):
        raise ValueError(f"{label} must be a real numeric array")
    if expected_ndim is not None and arr_in.ndim != expected_ndim:
        raise ValueError(f"{label} must be {expected_ndim}D, got shape {arr_in.shape}")
    if arr_in.dtype in (np.float32, np.float64):
        if arr_in.ndim == 2:
            _validate_2d_layout_cloneable(arr_in, np.dtype(arr_in.dtype))
        chk_in = arr_in[:1] if (active_first_only and arr_in.size > 0) else arr_in
        if not bool(np.all(np.isfinite(chk_in))):
            raise ValueError(f"{label} contains non-finite values")
        return arr_in
    f32_dt = np.dtype(np.float32)
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            if arr_in.ndim == 2:
                out = _owned_readonly_array(arr_in, dtype=f32_dt)
            else:
                out = np.asarray(arr_in, dtype=f32_dt)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} contains invalid or non-numeric values") from exc
    chk_out = out[:1] if (active_first_only and out.size > 0) else out
    if not bool(np.all(np.isfinite(chk_out))):
        raise ValueError(f"{label} contains non-finite values")
    return out


def _preserve_2d_layout_update(prev: np.ndarray, updated: np.ndarray) -> np.ndarray:
    """Copy updated float32 values into prev's 2D strided, aligned, or Fortran layout."""
    up_f32 = np.asarray(updated, dtype=np.float32)
    if _needs_2d_layout_preservation(prev):
        dst = _clone_preserving_2d_layout(prev, dtype=np.float32, writeable=True)
        np.copyto(dst, up_f32)
        return dst
    if (
        isinstance(prev, np.ndarray)
        and prev.ndim == 2
        and prev.size > 0
        and prev.flags["F_CONTIGUOUS"]
        and not prev.flags["C_CONTIGUOUS"]
    ):
        return np.asfortranarray(up_f32, dtype=np.float32)
    return up_f32


def _extract_2d_layout_hint(arr: Any) -> Optional[Tuple[int, int, int, bool]]:
    """Return (mod64, s0, s1, is_f_2d) layout hint for non-C/F strided, unaligned, or Fortran 2D arrays."""
    if (
        not isinstance(arr, np.ndarray)
        or arr.ndim != 2
        or arr.size == 0
        or arr.dtype.kind not in ("b", "i", "u", "f", "c")
    ):
        return None
    if _needs_2d_layout_preservation(arr):
        return (int(arr.ctypes.data % 64), int(arr.strides[0]), int(arr.strides[1]), False)
    if arr.flags["F_CONTIGUOUS"] and not arr.flags["C_CONTIGUOUS"]:
        return (0, 4, int(arr.strides[1]), True)
    return None


def _concat_exemplar_groups_preserving_layout(
    groups: Sequence[Any],
    dimension: int,
    cached_raw: Optional[np.ndarray] = None,
    cached_ids: Tuple[Any, ...] = (),
    *,
    is_2d_groups: bool = True,
    layout_hint: Optional[Tuple[int, int, int, bool]] = None,
) -> np.ndarray:
    """Concatenate exemplar/shot groups along axis 0 while preserving 2D strided/aligned layouts."""
    cur_ids = (
        tuple(id(g) for g in groups)
        if is_2d_groups
        else tuple(tuple(id(v) for v in g) for g in groups)
    )
    if cached_raw is not None and cached_ids == cur_ids:
        return cached_raw

    if layout_hint is not None:
        chunks = [
            np.asarray(g, dtype=np.float32).reshape(-1, dimension)
            for g in groups
            if len(g) > 0
        ]
        stacked = (
            np.concatenate(chunks, axis=0)
            if chunks
            else np.empty((0, dimension), dtype=np.float32)
        )
        total_rows = int(stacked.shape[0])
        if total_rows == 0:
            return _owned_readonly_array(stacked, dtype=np.float32)
        mod64, s0_h, s1_h, is_f = layout_hint
        if is_f:
            return _owned_readonly_array(np.asfortranarray(stacked, dtype=np.float32), dtype=np.float32)
        eff_s1 = 0 if dimension == 1 else int(s1_h)
        eff_s0 = (dimension * max(4, abs(eff_s1))) if (total_rows > 1 and s0_h == 0) else (0 if total_rows == 1 else int(s0_h))
        if (eff_s0 % 4) == 0 and (eff_s1 % 4) == 0 and (dimension != 1 or eff_s1 == 0):
            a0, a1 = abs(eff_s0), abs(eff_s1)
            aliased = (total_rows > 1 and a0 == 0) or (dimension > 1 and a1 == 0)
            if not aliased and total_rows > 1 and dimension > 1:
                g_gcd = math.gcd(a0, a1)
                aliased = (a1 // g_gcd) < total_rows and (a0 // g_gcd) < dimension
            if aliased and total_rows > 1 and dimension > 1:
                if 0 < a0 <= a1:
                    eff_s1 = (1 if eff_s1 >= 0 else -1) * total_rows * a0
                elif 0 < a1 < a0:
                    eff_s0 = (1 if eff_s0 >= 0 else -1) * dimension * a1
                a0, a1 = abs(eff_s0), abs(eff_s1)
                g_gcd = math.gcd(a0, a1)
                aliased = (a0 == 0) or (a1 == 0) or ((a1 // g_gcd) < total_rows and (a0 // g_gcd) < dimension)
            min_off = min(0, (total_rows - 1) * eff_s0) + min(0, (dimension - 1) * eff_s1)
            max_off = max(0, (total_rows - 1) * eff_s0) + max(0, (dimension - 1) * eff_s1)
            span_bytes = (max_off - min_off) + 4
            nbytes_dst = total_rows * dimension * 4
            max_allowed_span = min(_MAX_STRIDED_CLONE_SPAN_BYTES, max(1 << 20, 64 * nbytes_dst))
            if not aliased and nbytes_dst <= span_bytes <= max_allowed_span:
                out = _alloc_strided_2d_array(
                    (total_rows, dimension),
                    np.dtype(np.float32),
                    mod64,
                    eff_s0,
                    eff_s1,
                    min_off,
                    span_bytes,
                )
                np.copyto(out, stacked)
                out.setflags(write=False)
                return out

    if is_2d_groups:
        non_empty = [np.asarray(g) for g in groups if np.asarray(g).size > 0]
        if (
            non_empty
            and any(_needs_2d_layout_preservation(g) for g in non_empty)
            and all(
                g.ndim == 2
                and g.shape[1] == dimension
                and g.dtype.kind in ("b", "i", "u", "f", "c")
                for g in non_empty
            )
        ):
            total_rows = sum(int(g.shape[0]) for g in non_empty)
            f32_dt = np.dtype(np.float32)
            s1_vals = [
                0 if dimension == 1 else (int(g.strides[1]) // int(g.dtype.itemsize)) * 4
                for g in non_empty
                if (int(g.strides[1]) % int(g.dtype.itemsize)) == 0
            ]
            if len(s1_vals) == len(non_empty) and len(set(s1_vals)) == 1:
                s1_f32 = s1_vals[0]
                multi_s0 = [
                    (int(g.strides[0]) // int(g.dtype.itemsize)) * 4
                    for g in non_empty
                    if g.shape[0] > 1 and (int(g.strides[0]) % int(g.dtype.itemsize)) == 0
                ]
                eff_s0: Optional[int] = None
                if total_rows == 1:
                    eff_s0 = 0
                elif multi_s0 and len(set(multi_s0)) == 1 and len(multi_s0) == sum(
                    1 for g in non_empty if g.shape[0] > 1
                ):
                    eff_s0 = multi_s0[0]
                elif not multi_s0:
                    g0 = non_empty[0]
                    if (int(g0.strides[0]) % int(g0.dtype.itemsize)) == 0:
                        cand_s0 = (int(g0.strides[0]) // int(g0.dtype.itemsize)) * 4
                        if cand_s0 != 0:
                            eff_s0 = cand_s0
                if eff_s0 is not None and (dimension != 1 or s1_f32 == 0):
                    min_off = min(0, (total_rows - 1) * eff_s0) + min(0, (dimension - 1) * s1_f32)
                    max_off = max(0, (total_rows - 1) * eff_s0) + max(0, (dimension - 1) * s1_f32)
                    span_bytes = (max_off - min_off) + 4
                    nbytes_dst = total_rows * dimension * 4
                    max_allowed_span = min(_MAX_STRIDED_CLONE_SPAN_BYTES, max(1 << 20, 64 * nbytes_dst))
                    a0, a1 = abs(eff_s0), abs(s1_f32)
                    aliased = (total_rows > 1 and a0 == 0) or (dimension > 1 and a1 == 0)
                    if not aliased and total_rows > 1 and dimension > 1:
                        g_gcd = math.gcd(a0, a1)
                        aliased = (a1 // g_gcd) < total_rows and (a0 // g_gcd) < dimension
                    if not aliased and nbytes_dst <= span_bytes <= max_allowed_span:
                        out = _alloc_strided_2d_array(
                            (total_rows, dimension),
                            f32_dt,
                            int(non_empty[0].ctypes.data % 64),
                            eff_s0,
                            s1_f32,
                            min_off,
                            span_bytes,
                        )
                        row_off = 0
                        for g in non_empty:
                            n_g = int(g.shape[0])
                            np.copyto(
                                out[row_off : row_off + n_g],
                                g if g.dtype == f32_dt else g.astype(f32_dt, order="K", copy=False),
                            )
                            row_off += n_g
                        out.setflags(write=False)
                        return out

    return np.concatenate(
        [np.asarray(g, dtype=np.float32).reshape(-1, dimension) for g in groups],
        axis=0,
    )


def _pack_array_sig(
    arr: Any,
) -> Optional[Tuple[Tuple[int, ...], str, bool, Any, Optional[Tuple[int, int, int]]]]:
    """Serialize an array's shape, dtype, 2D Fortran flag, raw bytes, and 2D stride/alignment layout."""
    if arr is None:
        return None
    a = np.asarray(arr)
    is_f_2d = (
        a.ndim == 2
        and a.size > 0
        and a.flags["F_CONTIGUOUS"]
        and not a.flags["C_CONTIGUOUS"]
    )
    if a.dtype == np.object_:
        seq = a.ravel(order="F") if is_f_2d else a.flat
        obj_sig_items: List[Tuple[str, Any]] = []
        for v in seq:
            if _is_real_scalar_elem(v):
                try:
                    encoded_v: Any = _pack_f64_scalar(v)
                except OverflowError:
                    encoded_v = repr(v)
            else:
                encoded_v = repr(v)
            obj_sig_items.append((type(v).__qualname__, encoded_v))
        return (a.shape, str(a.dtype), is_f_2d, tuple(obj_sig_items), _2d_matmul_layout_sig(a))
    raw_bytes = a.tobytes(order="F") if is_f_2d else np.ascontiguousarray(a).tobytes()
    layout_2d = _2d_matmul_layout_sig(a)
    return (a.shape, str(a.dtype), is_f_2d, raw_bytes, layout_2d)


def _exact_choice_probs_row(
    emb_row: np.ndarray,
    w_raw: np.ndarray,
    b_raw: np.ndarray,
    adj: Any,
    temp: float,
) -> Tuple[np.ndarray, bool]:
    """Recompute single-row Choice probabilities matching DecisionFieldHead dot order."""
    with np.errstate(over="ignore", invalid="ignore"):
        lin_ex = emb_row @ w_raw.T
        z_exact = (lin_ex + b_raw).astype(np.float64).ravel()
        z_cal_ex = ((z_exact / 0.25) + adj) / temp
        if (
            bool(np.all(np.isfinite(lin_ex)))
            and bool(np.all(np.isfinite(z_exact)))
            and bool(np.all(np.isfinite(z_cal_ex)))
        ):
            m_ex = float(np.max(z_cal_ex))
            ez_ex = np.exp(z_cal_ex - m_ex)
            sum_ex = float(np.sum(ez_ex))
            if math.isfinite(sum_ex) and sum_ex > 0.0:
                p_ex = ez_ex / sum_ex
                if bool(np.all(np.isfinite(p_ex))):
                    return p_ex, True
    return np.full(w_raw.shape[0], np.nan, dtype=np.float64), False


def _exact_bool_probs_row(
    emb_row: np.ndarray,
    w_raw: np.ndarray,
    b_raw: np.ndarray,
    adj0: float,
    adj1: float,
    temp: float,
) -> Tuple[float, float, float, float, float, bool]:
    """Recompute single-row Boolean probabilities matching DecisionFieldHead dot order."""
    with np.errstate(over="ignore", invalid="ignore"):
        lin_ex = emb_row @ w_raw.T
        zv_ex = float((lin_ex + b_raw).ravel()[0])
        sz_ex = zv_ex / 0.25
        s0_ex = (-0.5 * sz_ex + adj0) / temp
        s1_ex = (0.5 * sz_ex + adj1) / temp
        if (
            math.isfinite(float(lin_ex.ravel()[0]))
            and math.isfinite(zv_ex)
            and math.isfinite(s0_ex)
            and math.isfinite(s1_ex)
        ):
            mb_ex = s0_ex if s0_ex >= s1_ex else s1_ex
            e0_ex = math.exp(s0_ex - mb_ex)
            e1_ex = math.exp(s1_ex - mb_ex)
            den_ex = e0_ex + e1_ex
            if math.isfinite(den_ex) and den_ex > 0.0:
                pf_ex = e0_ex / den_ex
                pt_ex = e1_ex / den_ex
                if math.isfinite(pt_ex) and math.isfinite(pf_ex):
                    return zv_ex, s0_ex, s1_ex, pt_ex, pf_ex, True
    return float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), False


def _normalize_raw_projection(
    raw: Any,
    dimension: int,
    *,
    zero_unit0: bool = False,
) -> np.ndarray:
    """Validate finiteness before L2-normalizing a raw embedding, preserving NaN rows fail-closed."""
    with np.errstate(over="ignore", invalid="ignore"):
        raw_arr = np.asarray(raw).ravel()
        if raw_arr.shape[0] != dimension:
            raise ValueError(
                f"Projector output dimension mismatch: expected {dimension}, got {raw_arr.shape[0]}"
            )
        if not bool(np.all(np.isfinite(raw_arr))):
            return np.full(dimension, np.nan, dtype=np.float32)
        vec = raw_arr.astype(np.float32, copy=False)
        norm = float(np.linalg.norm(vec)) if bool(np.all(np.isfinite(vec))) else float("inf")
        if not math.isfinite(norm):
            vec64 = raw_arr.astype(np.float64, copy=False)
            norm64 = float(np.linalg.norm(vec64))
            if not math.isfinite(norm64):
                return np.full(dimension, np.nan, dtype=np.float32)
            if norm64 > 1e-12:
                out = (vec64 / norm64).astype(np.float32)
                return out if bool(np.all(np.isfinite(out))) else np.full(dimension, np.nan, dtype=np.float32)
            out = np.zeros(dimension, dtype=np.float32)
            if zero_unit0 and dimension > 0:
                out[0] = 1.0
            return out
        if norm > 1e-12:
            out = (vec / norm).astype(np.float32, copy=False)
            return out if bool(np.all(np.isfinite(out))) else np.full(dimension, np.nan, dtype=np.float32)
        out = np.zeros(dimension, dtype=np.float32)
        if zero_unit0 and dimension > 0:
            out[0] = 1.0
        return out


def _normalize_raw_projection_batch(
    raw_mat: Any,
    n_rows: int,
    dimension: int,
    *,
    zero_unit0: bool = False,
) -> np.ndarray:
    """Validate finiteness row-wise before L2-normalizing a projection batch, leaving bad rows NaN."""
    with np.errstate(over="ignore", invalid="ignore"):
        raw_arr = np.asarray(raw_mat)
        if raw_arr.ndim != 2 or raw_arr.shape != (n_rows, dimension):
            raise ValueError(
                f"Projector batch output shape mismatch: expected ({n_rows}, {dimension}), got {raw_arr.shape}"
            )
        out = np.empty((n_rows, dimension), dtype=np.float32)
        for row_i in range(n_rows):
            out[row_i] = _normalize_raw_projection(
                raw_arr[row_i],
                dimension,
                zero_unit0=zero_unit0,
            )
        return out


def _accepts_recency_weighted(fn: Any) -> bool:
    """Return True when a projector callable accepts a `recency_weighted` keyword argument."""
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if "recency_weighted" in params:
        p = params["recency_weighted"]
        return p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _model_zero_unit0(model: Any, projector: Any = None) -> bool:
    """Return True iff `model` resolves to CompiledSystemOneModel with non-TFIDF/Pragmatic projector."""
    from system1.core.text import PragmaticCompositeProjector, TfidfProjector

    resolved = getattr(model, "model", model)
    proj_obj = getattr(resolved, "projector", projector) if projector is None else projector
    is_compiled = any(
        cls_mro.__name__ == "CompiledSystemOneModel"
        for cls_mro in type(resolved).__mro__
    )
    return bool(
        is_compiled and not isinstance(proj_obj, (TfidfProjector, PragmaticCompositeProjector))
    )


def _is_native_scalar_projector(projector: Any) -> bool:
    """Return True for built-in CPU projectors whose scalar `project()` is authoritative at boundaries."""
    from system1.core.embeddings import HybridProjector, SubwordSemanticEmbeddings
    from system1.core.text import PragmaticCompositeProjector, TfidfProjector

    native_classes = (
        DeterministicSemanticProjector,
        HybridProjector,
        SubwordSemanticEmbeddings,
        TfidfProjector,
        PragmaticCompositeProjector,
    )
    proj_type = type(projector)
    if proj_type in native_classes:
        return True
    return any(
        isinstance(projector, cls)
        and getattr(proj_type, "project_batch", None) is getattr(cls, "project_batch", None)
        for cls in native_classes
    )


def _encode_projector_one(
    projector: Any,
    text: str,
    dimension: int,
    *,
    recency_weighted: bool = False,
    zero_unit0: bool = False,
    accepts_recency: Optional[bool] = None,
    pwn_accepts_recency: Optional[bool] = None,
) -> np.ndarray:
    """Project one string using model encoding normalization and recency semantics."""
    proj_fn = getattr(projector, "project", None)
    pwn_fn = getattr(projector, "project_with_norm", None)
    use_rw = (
        _accepts_recency_weighted(proj_fn)
        if accepts_recency is None
        else bool(accepts_recency)
    )
    pwn_rw = (
        _accepts_recency_weighted(pwn_fn)
        if pwn_accepts_recency is None
        else bool(pwn_accepts_recency)
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if callable(pwn_fn) and (pwn_rw or not use_rw):
            raw = (
                pwn_fn(text, recency_weighted=bool(recency_weighted))
                if pwn_rw
                else pwn_fn(text)
            )
        elif callable(proj_fn):
            raw = proj_fn(text, recency_weighted=bool(recency_weighted)) if use_rw else proj_fn(text)
        else:
            raw = projector(text)
        if isinstance(raw, tuple):
            raw = raw[0]
        return _normalize_raw_projection(raw, dimension, zero_unit0=zero_unit0)


def _encode_projector_batch(
    projector: Any,
    texts: Sequence[str],
    dimension: int,
    *,
    recency_weighted: bool = False,
    zero_unit0: bool = False,
    accepts_recency: Optional[bool] = None,
    batch_accepts_recency: Optional[bool] = None,
    pwn_accepts_recency: Optional[bool] = None,
) -> np.ndarray:
    """Batch-project strings using model encoding normalization and recency semantics."""
    text_list = list(texts)
    if not text_list:
        return np.empty((0, dimension), dtype=np.float32)
    proj_fn = getattr(projector, "project", None)
    pwn_fn = getattr(projector, "project_with_norm", None)
    batch_fn = getattr(projector, "project_batch", None)
    proj_rw = (
        _accepts_recency_weighted(proj_fn)
        if accepts_recency is None
        else bool(accepts_recency)
    )
    pwn_rw = (
        _accepts_recency_weighted(pwn_fn)
        if pwn_accepts_recency is None
        else bool(pwn_accepts_recency)
    )
    one_rw = proj_rw or pwn_rw
    batch_rw = (
        _accepts_recency_weighted(batch_fn)
        if batch_accepts_recency is None
        else bool(batch_accepts_recency)
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if (not _is_native_scalar_projector(projector)) and callable(batch_fn) and (batch_rw or not one_rw):
            out = (
                batch_fn(text_list, recency_weighted=bool(recency_weighted))
                if batch_rw
                else batch_fn(text_list)
            )
            if isinstance(out, tuple):
                out = out[0]
            return _normalize_raw_projection_batch(
                out,
                len(text_list),
                dimension,
                zero_unit0=zero_unit0,
            )
        return np.vstack(
            [
                _encode_projector_one(
                    projector,
                    t,
                    dimension,
                    recency_weighted=recency_weighted,
                    zero_unit0=zero_unit0,
                    accepts_recency=proj_rw,
                    pwn_accepts_recency=pwn_rw,
                )
                for t in text_list
            ]
        )


def _resolve_authoritative_head(model: Any, fname: str) -> Tuple[Any, Optional[Any]]:
    """Return (exec_head, meta_head) matching scalar inference precedence (_field_heads before heads)."""
    field_heads = getattr(model, "_field_heads", None)
    compiled_heads = getattr(model, "heads", None)
    live_head = field_heads.get(fname) if isinstance(field_heads, Mapping) else None
    meta_head = compiled_heads.get(fname) if isinstance(compiled_heads, Mapping) else None
    exec_head = live_head if live_head is not None else meta_head
    if exec_head is None:
        raise ValueError(f"PackedMultiQuestionKernel missing model head for {fname!r}")
    return exec_head, meta_head


def _validate_packed_engine_support(eng: Any) -> None:
    """Validate that an engine and all heads/predictors are supported by PackedMultiQuestionKernel."""
    schema = getattr(eng, "schema", None)
    fields = getattr(schema, "fields", None)
    if not fields:
        raise ValueError("PackedMultiQuestionKernel requires a non-empty schema")
    model = getattr(eng, "model", None)
    if model is None:
        raise ValueError("PackedMultiQuestionKernel requires an attached model")
    if _has_custom_validate_decision(schema) or _has_custom_validate_decision(
        getattr(model, "schema", None)
    ):
        raise ValueError(
            "PackedMultiQuestionKernel does not support custom DecisionSchema.validate_decision"
        )
    if getattr(eng, "selective_calibrators", None):
        raise ValueError(
            "PackedMultiQuestionKernel does not support engines with active selective_calibrators"
        )
    if getattr(eng, "joint_calibrator", None) is not None:
        raise ValueError(
            "PackedMultiQuestionKernel does not support engines with active joint_calibrator"
        )
    aci_tracker = getattr(eng, "aci_tracker", None)
    if aci_tracker is not None and getattr(aci_tracker, "margin_floor", None) is not None:
        raise ValueError(
            "PackedMultiQuestionKernel does not support engines with active aci_tracker margin_floor"
        )

    calibrators = getattr(eng, "calibrators", {}) or {}
    conformal_predictors = getattr(eng, "conformal_predictors", {}) or {}
    reg_conformal_predictors = getattr(eng, "regression_conformal_predictors", {}) or {}

    for fname, f_def in fields.items():
        if not isinstance(f_def, (ChoiceField, BooleanField, ScoreField)):
            raise ValueError(
                f"PackedMultiQuestionKernel does not support field {fname!r} of type {type(f_def).__name__}"
            )
        exec_h, meta_h = _resolve_authoritative_head(model, fname)
        candidates = (exec_h,) if (meta_h is None or meta_h is exec_h) else (exec_h, meta_h)
        for cand in candidates:
            if not isinstance(f_def, BooleanField) and getattr(cand, "hierarchical", False):
                raise ValueError(f"PackedMultiQuestionKernel does not support hierarchical head {fname!r}")
            if getattr(cand, "_exemplar_bank", None) is not None:
                raise ValueError(f"PackedMultiQuestionKernel does not support exemplar bank on {fname!r}")
            fam_h = float(getattr(cand, "familiarity_threshold", 0.0))
            if not math.isfinite(fam_h) or fam_h > 0.0:
                raise ValueError(f"PackedMultiQuestionKernel does not support familiarity_threshold on {fname!r}")
            proto_h = float(getattr(cand, "prototype_threshold", 0.0))
            if not math.isfinite(proto_h) or proto_h > 0.0:
                raise ValueError(f"PackedMultiQuestionKernel does not support prototype_threshold on {fname!r}")

        if fname not in calibrators:
            raise ValueError(f"PackedMultiQuestionKernel missing calibrator for {fname!r}")

        if isinstance(f_def, (ChoiceField, BooleanField)):
            if fname not in conformal_predictors:
                raise ValueError(
                    f"PackedMultiQuestionKernel missing conformal predictor for {fname!r}"
                )
            cp = conformal_predictors[fname]
            if bool(getattr(cp, "mondrian", False)) and bool(
                getattr(cp, "class_calibration_scores", None)
            ):
                raise ValueError(
                    f"PackedMultiQuestionKernel does not support Mondrian predictor on {fname!r}"
                )
            fam_cp = float(getattr(cp, "familiarity_threshold", 0.0))
            if not math.isfinite(fam_cp) or fam_cp > 0.0:
                raise ValueError(
                    f"PackedMultiQuestionKernel does not support familiarity_threshold on {fname!r}"
                )
            proto_cp = float(getattr(cp, "prototype_threshold", 0.0))
            if not math.isfinite(proto_cp) or proto_cp > 0.0:
                raise ValueError(
                    f"PackedMultiQuestionKernel does not support prototype_threshold on {fname!r}"
                )
        else:
            if fname not in reg_conformal_predictors:
                raise ValueError(
                    f"PackedMultiQuestionKernel missing regression conformal predictor for {fname!r}"
                )


def _compute_engine_inference_signature(
    eng: Any,
    storage_mode: str,
    *,
    effective_alpha: Optional[float] = None,
) -> Tuple[Any, ...]:
    """Build a collision-free byte-exact signature of all engine state affecting inference."""
    model = getattr(eng, "model", None)
    eng_schema = getattr(eng, "schema", None)
    model_schema = None if model is None else getattr(model, "schema", None)
    fields = getattr(eng_schema, "fields", None) or {}
    heads = getattr(model, "heads", {}) if model is not None else {}
    field_heads = getattr(model, "_field_heads", {}) if model is not None else {}

    calibrators = getattr(eng, "calibrators", {}) or {}
    cal_sig = tuple(
        (
            name,
            _pack_f64_scalar(getattr(cal, "temperature", 1.0)),
            _pack_array_sig(getattr(cal, "logit_adjustments", None)),
        )
        for name, cal in sorted(calibrators.items())
    )

    conformal_predictors = getattr(eng, "conformal_predictors", {}) or {}
    cp_sig = tuple(
        (
            name,
            bool(getattr(cp, "is_calibrated", False)),
            str(getattr(cp, "score_method", "")),
            _pack_array_sig(np.asarray(getattr(cp, "calibration_scores", ()), dtype=np.float64)),
            _pack_f64_scalar(getattr(cp, "margin_threshold", None)),
            _pack_f64_scalar(getattr(cp, "calibrated_margin_threshold", 0.0)),
            _pack_f64_scalar(getattr(cp, "relative_odds_ratio", None)),
            _pack_f64_scalar(getattr(cp, "confidence_floor_tau0", None)),
            bool(getattr(cp, "mondrian", False)),
            bool(getattr(cp, "class_calibration_scores", None)),
            _pack_f64_scalar(getattr(cp, "familiarity_threshold", 0.0)),
            _pack_f64_scalar(getattr(cp, "prototype_threshold", 0.0)),
        )
        for name, cp in sorted(conformal_predictors.items())
    )

    reg_conformal_predictors = getattr(eng, "regression_conformal_predictors", {}) or {}
    rcp_sig = tuple(
        (
            name,
            bool(getattr(rcp, "is_calibrated", False)),
            _pack_array_sig(np.asarray(getattr(rcp, "residuals", ()), dtype=np.float64)),
            _pack_f64_scalar(getattr(rcp, "min_value", None)),
            _pack_f64_scalar(getattr(rcp, "max_value", None)),
        )
        for name, rcp in sorted(reg_conformal_predictors.items())
    )

    schema_fields_sig = tuple(
        (
            str(fname),
            type(f_def).__name__,
            tuple(getattr(f_def, "options", ())),
            _pack_f64_scalar(getattr(f_def, "threshold", 0.5))
            if hasattr(f_def, "threshold")
            else None,
            _pack_f64_scalar(getattr(f_def, "min_value", 0.0))
            if hasattr(f_def, "min_value")
            else None,
            _pack_f64_scalar(getattr(f_def, "max_value", 1.0))
            if hasattr(f_def, "max_value")
            else None,
            _pack_f64_scalar(getattr(f_def, "default", None))
            if isinstance(f_def, ScoreField) and getattr(f_def, "default", None) is not None
            else None,
            bool(getattr(f_def, "escalate_on_ambiguity", True)),
        )
        for fname, f_def in fields.items()
    )

    def _head_snapshot(h_obj: Any) -> Optional[Tuple[Any, ...]]:
        if h_obj is None:
            return None
        return (
            _pack_array_sig(getattr(h_obj, "weights", None)),
            _pack_array_sig(getattr(h_obj, "biases", None)),
            _pack_f64_scalar(getattr(h_obj, "temperature_scale", 0.25)),
            bool(getattr(h_obj, "hierarchical", False)),
            getattr(h_obj, "coarse_weights", None) is not None,
            getattr(h_obj, "_exemplar_bank", None) is not None,
            _pack_f64_scalar(getattr(h_obj, "familiarity_threshold", 0.0)),
            _pack_f64_scalar(getattr(h_obj, "prototype_threshold", 0.0)),
        )

    heads_sig = tuple(
        (str(fname), _head_snapshot(heads.get(fname)), _head_snapshot(field_heads.get(fname)))
        for fname in fields
    )

    aci_obj = getattr(eng, "aci_tracker", None)
    aci_sig = (
        None
        if aci_obj is None
        else (
            _pack_f64_scalar(getattr(aci_obj, "alpha_t", 0.0)),
            _pack_f64_scalar(getattr(aci_obj, "margin_floor", None)),
        )
    )

    default_rec = bool(getattr(eng, "recency_weighted", False))

    def _ov_snapshot(src_obj: Any) -> Tuple[Any, ...]:
        ov_map = getattr(src_obj, "_learned_prompt_overrides", None)
        if not isinstance(ov_map, Mapping) or not ov_map:
            return ()
        rec_map = getattr(src_obj, "_learned_prompt_override_recency", {})
        return tuple(
            (
                str(pk),
                bool(rec_map.get(pk, default_rec)) if isinstance(rec_map, Mapping) else default_rec,
                tuple(sorted((str(fk), type(fv).__name__, repr(fv)) for fk, fv in f_map.items()))
                if isinstance(f_map, Mapping)
                else (),
            )
            for pk, f_map in sorted(ov_map.items())
        )

    validate_sig = (
        getattr(type(eng_schema), "validate_decision", None) if eng_schema is not None else None,
        getattr(eng_schema, "__dict__", {}).get("validate_decision")
        if eng_schema is not None
        else None,
        None if model_schema is None else getattr(type(model_schema), "validate_decision", None),
        None
        if model_schema is None
        else getattr(model_schema, "__dict__", {}).get("validate_decision"),
    )
    schema_sig = (
        id(eng_schema) if eng_schema is not None else 0,
        eng_schema.schema_digest()
        if eng_schema is not None and hasattr(eng_schema, "schema_digest")
        else None,
        0 if model_schema is None else id(model_schema),
        None
        if model_schema is None or not hasattr(model_schema, "schema_digest")
        else model_schema.schema_digest(),
        schema_fields_sig,
    )
    proj_obj = getattr(model, "projector", getattr(eng, "projector", None))
    return (
        str(storage_mode),
        int(getattr(eng, "model_version", 1)),
        int(getattr(model, "model_version", getattr(eng, "model_version", 1)))
        if model is not None
        else 1,
        int(getattr(eng, "policy_epoch", 0)),
        int(getattr(eng, "dimension", 0)),
        (
            id(proj_obj),
            "" if proj_obj is None else type(proj_obj).__name__,
            int(getattr(proj_obj, "dimension", 0)),
            bool(getattr(proj_obj, "recency_weighted", False)),
        ),
        "" if model is None else type(model).__name__,
        _pack_f64_scalar(getattr(eng, "default_alpha", 0.05)),
        _pack_f64_scalar(effective_alpha),
        bool(getattr(eng, "strict_mode", True)),
        bool(getattr(eng, "enable_margin_gating", False)),
        _pack_f64_scalar(getattr(eng, "margin_threshold", None)),
        _pack_f64_scalar(getattr(eng, "relative_odds_ratio", None)),
        _pack_f64_scalar(getattr(eng, "confidence_floor_tau0", None)),
        default_rec,
        bool(getattr(eng, "selective_calibrators", None)),
        getattr(eng, "joint_calibrator", None) is not None,
        validate_sig,
        aci_sig,
        (_ov_snapshot(eng), _ov_snapshot(model)),
        schema_sig,
        heads_sig,
        cal_sig,
        cp_sig,
        rcp_sig,
    )


@dataclass(frozen=True)
class RawFieldEvaluation:
    """Intermediate raw evaluation for a single decision field before calibration."""

    field_name: str
    field_type: str
    logits: np.ndarray
    raw_probabilities: np.ndarray
    options: Tuple[str, ...] = ()
    selected_value: Any = None
    confidence: float = 0.0


@dataclass(frozen=True)
class ModelInferenceResult:
    """Raw model output across all fields for an evaluated prompt."""

    prompt: str
    embedding: np.ndarray
    fields: Dict[str, RawFieldEvaluation]
    inference_latency_ms: float
    raw_norm: Optional[float] = None


class DecisionFieldHead:
    """Head projecting dense embeddings to logits for a specific schema field."""

    def __init__(
        self,
        field_def: DecisionField,
        dimension: int = 384,
        backend: str = "numpy",
        projector: Optional[Any] = None,
        contrastive_whitening: bool = True,
        forgetting_factor: float = 0.995,
        initialize_weights: bool = True,
    ) -> None:
        self.field_def = field_def
        self.dimension = dimension
        self.backend = backend
        self.projector = projector
        self.contrastive_whitening = contrastive_whitening
        self.forgetting_factor = _validate_forgetting_factor(forgetting_factor)
        self.weights: np.ndarray
        self.biases: np.ndarray
        self.mx_weights: Any = None
        self.mx_biases: Any = None
        self.covariance_inv: Optional[np.ndarray] = None
        self.cross_covariance: Optional[np.ndarray] = None
        self.regularization: float = 1.0
        self.hierarchical: bool = False
        self.cluster_assignments: Tuple[int, ...] = ()
        self.coarse_weights: Optional[np.ndarray] = None
        self.coarse_biases: Optional[np.ndarray] = None
        self.fine_weights: Optional[np.ndarray] = None
        self.fine_biases: Optional[np.ndarray] = None
        self._exemplar_bank: Optional[Tuple[np.ndarray, List[np.ndarray]]] = None
        self._exemplar_mean: Optional[np.ndarray] = None
        self._exemplar_projector: Optional[DeterministicSemanticProjector] = None
        self._initial_weights: Optional[np.ndarray] = None
        self._online_shots_p: Optional[List[List[np.ndarray]]] = None
        self._online_shots_c: Optional[List[List[np.ndarray]]] = None
        self._shot_centroid_cache: Optional[Tuple[Any, ...]] = None
        self._exemplar_vectors_raw: Optional[np.ndarray] = None
        self._exemplar_vectors_bank_ids: Tuple[int, ...] = ()
        self._exemplar_vectors_layout: Optional[Tuple[int, int, int, bool]] = None
        self._shots_p_raw: Optional[np.ndarray] = None
        self._shots_p_row_ids: Tuple[Tuple[int, ...], ...] = ()
        self._shots_p_layout: Optional[Tuple[int, int, int, bool]] = None
        self._shots_c_raw: Optional[np.ndarray] = None
        self._shots_c_row_ids: Tuple[Tuple[int, ...], ...] = ()
        self._shots_c_layout: Optional[Tuple[int, int, int, bool]] = None
        self._p_tmp_buf: Optional[np.ndarray] = None
        self._b_tmp_buf: Optional[np.ndarray] = None
        self._known_stems_per_option: List[Set[str]] = []
        if initialize_weights:
            self._init_head()
        else:
            width = len(field_def.options) if isinstance(field_def, (ChoiceField, MultiChoiceField)) else 1
            self.weights = np.zeros((width, dimension), dtype=np.float32)
            self.biases = np.zeros(width, dtype=np.float32)
        self._precompute_known_stems()

    def _precompute_known_stems(self) -> None:
        """Cache stemmed option descriptions once per head for fast online exemplar updates."""
        stems_list: List[Set[str]] = []
        if isinstance(self.field_def, ChoiceField):
            for opt_name in self.field_def.options:
                desc_k = self.field_def.descriptions.get(opt_name, "")
                txts_k = desc_k if isinstance(desc_k, (list, tuple)) else [str(desc_k), opt_name.replace("_", " ")]
                stems_list.append(
                    {
                        _stem_word(w)
                        for t in txts_k
                        for w in _WORD_RE.findall(str(t).lower())
                    }
                )
        self._known_stems_per_option = stems_list

    def _build_concept_aware_exemplar_bank(self) -> None:
        """Constructs the concept-aware prototype and sub-prototype bank for a ChoiceField."""
        if not isinstance(self.field_def, ChoiceField):
            return
        num_options = len(self.field_def.options)
        if num_options <= 1:
            return
        ex_proj = DeterministicSemanticProjector(dimension=self.dimension)
        self._exemplar_projector = ex_proj
        stem_opt_df: Dict[str, set[int]] = {}
        for idx, opt in enumerate(self.field_def.options):
            desc = self.field_def.descriptions.get(opt, "")
            clean_opt = opt.replace("_", " ").replace("-", " ")
            texts_k = (
                list(desc)
                if isinstance(desc, (list, tuple)) and len(desc) > 0
                else [
                    s.strip()
                    for s in re.split(r"[;,]", str(desc) if desc else clean_opt)
                    if s.strip()
                ]
            )
            for t_str in texts_k:
                for w in re.findall(r"\b\w+\b", str(t_str).lower()):
                    if w not in _ANCHOR_STOPWORDS and len(w) >= 2:
                        st = _stem_word(w)
                        stem_opt_df.setdefault(st, set()).add(idx)
        shared_thresh = max(2, (num_options + 1) // 2)
        shared_stems = {s for s, opts in stem_opt_df.items() if len(opts) >= shared_thresh}

        W_cons = np.zeros((num_options, self.dimension), dtype=np.float32)
        raw_sub_banks: List[np.ndarray] = []
        for idx, opt in enumerate(self.field_def.options):
            desc = self.field_def.descriptions.get(opt, "")
            clean_opt = opt.replace("_", " ").replace("-", " ")
            texts_k = (
                list(desc)
                if isinstance(desc, (list, tuple)) and len(desc) > 0
                else [
                    s.strip()
                    for s in re.split(r"[;,]", str(desc) if desc else clean_opt)
                    if s.strip()
                ]
            )
            filtered_clauses: List[str] = []
            sub_vecs: List[np.ndarray] = []
            for ex in texts_k:
                ex_str = str(ex).strip()
                if not ex_str:
                    continue
                ex_words = re.findall(r"\b\w+\b", ex_str.lower())
                uniq_words = [
                    w
                    for w in ex_words
                    if w not in _ANCHOR_STOPWORDS and _stem_word(w) not in shared_stems
                ]
                clause_text = " ".join(uniq_words) if len(uniq_words) >= 2 else ex_str
                filtered_clauses.append(clause_text)
                v_sub = ex_proj._project_concept_aware(clause_text)
                n_sub = float(np.linalg.norm(v_sub))
                sub_vecs.append(v_sub / (n_sub if n_sub > 1e-12 else 1.0))

            cons_text = " ".join(filtered_clauses).strip() or clean_opt
            v_cons = ex_proj._project_concept_aware(cons_text)
            n_cons = float(np.linalg.norm(v_cons))
            W_cons[idx] = v_cons / (n_cons if n_cons > 1e-12 else 1.0)
            if sub_vecs:
                raw_sub_banks.append(np.stack(sub_vecs, axis=0).astype(np.float32))
            else:
                raw_sub_banks.append(W_cons[idx : idx + 1].copy())

        mu_cons = np.mean(W_cons, axis=0, keepdims=True)
        W_cons_c = W_cons - mu_cons
        norms_c = np.linalg.norm(W_cons_c, axis=1, keepdims=True)
        norms_c = np.where(norms_c < 1e-12, 1.0, norms_c)
        W_cons_norm = (W_cons_c / norms_c).astype(np.float32)

        centered_sub_banks: List[np.ndarray] = []
        for bank in raw_sub_banks:
            b_c = bank - mu_cons
            b_norms = np.linalg.norm(b_c, axis=1, keepdims=True)
            b_norms = np.where(b_norms < 1e-12, 1.0, b_norms)
            centered_sub_banks.append((b_c / b_norms).astype(np.float32))
        self._exemplar_mean = mu_cons.flatten().astype(np.float32)
        self._exemplar_bank = (W_cons_norm, centered_sub_banks)

    def _init_head(self) -> None:
        if self.projector is None:
            self.projector = DeterministicSemanticProjector(dimension=self.dimension)
        projector = self.projector

        if isinstance(self.field_def, ChoiceField):
            num_options = len(self.field_def.options)
            W = np.zeros((num_options, self.dimension), dtype=np.float32)
            has_multi_exemplars = False
            for idx, opt in enumerate(self.field_def.options):
                desc = self.field_def.descriptions.get(opt, "")
                clean_opt = opt.replace("_", " ").replace("-", " ")
                if isinstance(desc, (list, tuple)) and len(desc) > 0:
                    has_multi_exemplars = True
                    ex_vecs = []
                    for ex in desc:
                        ex_text = str(ex).strip()
                        if ex_text:
                            v = projector.project(ex_text)
                            norm_v = float(np.linalg.norm(v))
                            ex_vecs.append(v / (norm_v if norm_v > 1e-12 else 1.0))
                    if ex_vecs:
                        centroid = np.mean(ex_vecs, axis=0)
                        norm_c = float(np.linalg.norm(centroid))
                        W[idx] = centroid / (norm_c if norm_c > 1e-12 else 1.0)
                    else:
                        semantic_text = f"{self.field_def.name} option {opt} {clean_opt}".strip()
                        v = projector.project(semantic_text)
                        norm_v = float(np.linalg.norm(v))
                        W[idx] = v / (norm_v if norm_v > 1e-12 else 1.0)
                else:
                    semantic_text = f"{self.field_def.name} option {opt} {clean_opt}: {desc}".strip()
                    v = projector.project(semantic_text)
                    norm_v = float(np.linalg.norm(v))
                    W[idx] = v / (norm_v if norm_v > 1e-12 else 1.0)

            has_delimited_exemplar_lists = (
                len(self.field_def.descriptions) == num_options
                and all(
                    isinstance(self.field_def.descriptions.get(opt, ""), str)
                    and (
                        ";" in str(self.field_def.descriptions.get(opt, ""))
                        or str(self.field_def.descriptions.get(opt, "")).count(",") >= 3
                    )
                    for opt in self.field_def.options
                )
            )

            # Contrastive centering and whitening across choices
            if self.contrastive_whitening and num_options > 1:
                mu = np.mean(W, axis=0, keepdims=True)
                W_centered = W - mu
                norms = np.linalg.norm(W_centered, axis=1, keepdims=True)
                norms = np.where(norms < 1e-12, 1.0, norms)
                self.weights = (W_centered / norms).astype(np.float32)

                if has_multi_exemplars or has_delimited_exemplar_lists or num_options > 8:
                    self._build_concept_aware_exemplar_bank()
            else:
                norms = np.linalg.norm(W, axis=1, keepdims=True)
                norms = np.where(norms < 1e-12, 1.0, norms)
                self.weights = (W / norms).astype(np.float32)

            self._initial_weights = _owned_readonly_array(self.weights, dtype=np.float32)
            self.biases = np.zeros(num_options, dtype=np.float32)

        elif isinstance(self.field_def, BooleanField):
            t_text = f"{self.field_def.name}: {self.field_def.true_description}"
            f_text = f"{self.field_def.name}: {self.field_def.false_description}"
            t_vec = projector.project(t_text)
            f_vec = projector.project(f_text)
            t_norm = t_vec / (np.linalg.norm(t_vec) or 1.0)
            f_norm = f_vec / (np.linalg.norm(f_vec) or 1.0)
            diff = t_norm - f_norm
            norm = np.linalg.norm(diff)
            w = (diff / norm if norm > 0 else t_norm).astype(np.float32)
            self.weights = w.reshape(1, self.dimension)
            thresh = self.field_def.threshold
            b0 = math.log(thresh / (1.0 - thresh)) if 0.0 < thresh < 1.0 else 0.0
            self.biases = np.array([-b0], dtype=np.float32)

        elif isinstance(self.field_def, MultiChoiceField):
            num_options = len(self.field_def.options)
            W = np.zeros((num_options, self.dimension), dtype=np.float32)
            for idx, opt in enumerate(self.field_def.options):
                desc = self.field_def.descriptions.get(opt, "")
                clean_opt = opt.replace("_", " ").replace("-", " ")
                if isinstance(desc, (list, tuple)) and len(desc) > 0:
                    ex_vecs = []
                    for ex in desc:
                        ex_text = str(ex).strip()
                        if ex_text:
                            v = projector.project(ex_text)
                            norm_v = float(np.linalg.norm(v))
                            ex_vecs.append(v / (norm_v if norm_v > 1e-12 else 1.0))
                    if ex_vecs:
                        centroid = np.mean(ex_vecs, axis=0)
                        norm_c = float(np.linalg.norm(centroid))
                        W[idx] = centroid / (norm_c if norm_c > 1e-12 else 1.0)
                    else:
                        semantic_text = f"{self.field_def.name} tag {opt} {clean_opt}".strip()
                        v = projector.project(semantic_text)
                        norm_v = float(np.linalg.norm(v))
                        W[idx] = v / (norm_v if norm_v > 1e-12 else 1.0)
                else:
                    semantic_text = f"{self.field_def.name} tag {opt} {clean_opt}: {desc}".strip()
                    v = projector.project(semantic_text)
                    norm_v = float(np.linalg.norm(v))
                    W[idx] = v / (norm_v if norm_v > 1e-12 else 1.0)

            norms = np.linalg.norm(W, axis=1, keepdims=True)
            norms = np.where(norms < 1e-12, 1.0, norms)
            self.weights = (W / norms).astype(np.float32)

            thresh = self.field_def.threshold
            b0 = (0.25 * math.log(thresh / (1.0 - thresh))) if 0.0 < thresh < 1.0 else 0.0
            # Apply baseline margin to prevent unflagged background text from spuriously triggering tags
            self.biases = np.full(num_options, b0 - 0.15, dtype=np.float32)

        elif isinstance(self.field_def, ScoreField):
            l_text = f"{self.field_def.name} low: {self.field_def.low_description}"
            h_text = f"{self.field_def.name} high: {self.field_def.high_description}"
            l_vec = projector.project(l_text)
            h_vec = projector.project(h_text)
            l_norm = l_vec / (np.linalg.norm(l_vec) or 1.0)
            h_norm = h_vec / (np.linalg.norm(h_vec) or 1.0)
            diff = h_norm - l_norm
            norm = np.linalg.norm(diff)
            w = (diff / norm if norm > 0 else h_norm).astype(np.float32)
            self.weights = w.reshape(1, self.dimension)
            self.biases = np.zeros(1, dtype=np.float32)
        else:
            raise TypeError(f"Unsupported field type: {type(self.field_def).__name__}")

        if self.backend == "mlx" and HAS_MLX and mx is not None:
            self.mx_weights = mx.array(self.weights)
            self.mx_biases = mx.array(self.biases)

    def set_weights(
        self,
        weights: np.ndarray,
        biases: Optional[np.ndarray] = None,
        *,
        clear_exemplar_bank: bool = True,
    ) -> None:
        """Updates head weights and biases, synchronizing MLX buffers if active."""
        raw_w_in = _assert_real_numeric_array_like(weights, "Head weights")
        default_rows = raw_w_in.shape[0] if raw_w_in.ndim == 2 else 1
        raw_b_in = (
            _assert_real_numeric_array_like(biases, "Head biases")
            if biases is not None
            else np.zeros(default_rows, dtype=np.float32)
        )
        _validate_head_weight_bias_shapes(
            self.field_def,
            raw_w_in,
            raw_b_in,
            self.dimension,
            getattr(self.field_def, "name", ""),
        )
        f32_dt = np.dtype(np.float32)
        clone_spec = _validate_2d_layout_cloneable(raw_w_in, f32_dt)
        with np.errstate(over="ignore", invalid="ignore"):
            if clone_spec is not None and raw_w_in.dtype != f32_dt:
                target_mod, s0, s1, min_off, span_bytes = clone_spec
                w_f32 = _alloc_strided_2d_array(
                    (int(raw_w_in.shape[0]), int(raw_w_in.shape[1])),
                    f32_dt,
                    target_mod,
                    s0,
                    s1,
                    min_off,
                    span_bytes,
                )
                np.copyto(w_f32, np.asarray(raw_w_in, dtype=np.float32))
            else:
                w_f32 = np.asarray(raw_w_in, dtype=np.float32)
            b_f32 = np.asarray(raw_b_in, dtype=np.float32)
        if not bool(np.all(np.isfinite(w_f32))) or not bool(np.all(np.isfinite(b_f32))):
            raise ValueError("Head weights and biases must be finite in float32")
        if clear_exemplar_bank:
            self._exemplar_bank = None
            self._exemplar_mean = None
            self._online_shots_p = None
            self._online_shots_c = None
            self._shot_centroid_cache = None
            self._exemplar_vectors_raw = None
            self._exemplar_vectors_bank_ids = ()
            self._exemplar_vectors_layout = None
            self._shots_p_raw = None
            self._shots_p_row_ids = ()
            self._shots_p_layout = None
            self._shots_c_raw = None
            self._shots_c_row_ids = ()
            self._shots_c_layout = None
        self.weights = w_f32
        self.biases = b_f32
        if self.backend == "mlx" and HAS_MLX and mx is not None:
            self.mx_weights = mx.array(self.weights)
            self.mx_biases = mx.array(self.biases)

    def set_hierarchical_weights(
        self,
        *,
        cluster_assignments: Sequence[int],
        coarse_weights: np.ndarray,
        coarse_biases: np.ndarray,
        fine_weights: Optional[np.ndarray] = None,
        fine_biases: Optional[np.ndarray] = None,
    ) -> None:
        """Configures two-stage coarse-to-fine hierarchical routing parameters."""
        if (fine_weights is None) != (fine_biases is None):
            raise ValueError("fine_weights and fine_biases must both be provided or both be None")
        if any(
            isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer))
            for c in cluster_assignments
        ):
            raise ValueError("cluster_assignments must contain integer indices")
        cw_in = _assert_real_numeric_array_like(coarse_weights, "coarse_weights")
        cb_raw = _assert_real_numeric_array_like(coarse_biases, "coarse_biases")
        fw_in = _assert_real_numeric_array_like(fine_weights, "fine_weights") if fine_weights is not None else None
        fb_raw = _assert_real_numeric_array_like(fine_biases, "fine_biases") if fine_biases is not None else None
        with np.errstate(over="ignore", invalid="ignore"):
            if cb_raw.ndim != 1:
                raise ValueError(f"coarse_biases must be 1D, got shape {cb_raw.shape}")
            f32_dt = np.dtype(np.float32)
            _validate_2d_layout_cloneable(cw_in, f32_dt)
            cw = cw_in if cw_in.dtype == f32_dt else _clone_preserving_2d_layout(cw_in, dtype=f32_dt, writeable=True)
            cb = np.asarray(cb_raw, dtype=f32_dt)
            if fw_in is not None and fb_raw is not None:
                if fb_raw.ndim != 1:
                    raise ValueError(f"fine_biases must be 1D, got shape {fb_raw.shape}")
                _validate_2d_layout_cloneable(fw_in, f32_dt)
                fw = fw_in if fw_in.dtype == f32_dt else _clone_preserving_2d_layout(fw_in, dtype=f32_dt, writeable=True)
                fb = np.asarray(fb_raw, dtype=f32_dt)
            else:
                fw = None
                fb = None
        if (
            not bool(np.all(np.isfinite(cw)))
            or not bool(np.all(np.isfinite(cb)))
            or (fw is not None and not bool(np.all(np.isfinite(fw))))
            or (fb is not None and not bool(np.all(np.isfinite(fb))))
        ):
            raise ValueError("Hierarchical weights and biases must be finite in float32")
        assign = tuple(int(c) for c in cluster_assignments)
        if cw.ndim != 2 or cw.shape[1] != self.dimension or cb.shape[0] != cw.shape[0]:
            raise ValueError("coarse_weights and coarse_biases shape mismatch")
        if fw is not None and fb is not None:
            if fw.ndim != 2 or fw.shape != (self.weights.shape[0], self.dimension) or fb.shape != (fw.shape[0],):
                raise ValueError("fine_weights and fine_biases shape mismatch")
        if any(c < 0 or c >= cw.shape[0] for c in assign):
            raise ValueError("cluster_assignments contains out-of-bounds cluster index")
        self.hierarchical = True
        self.cluster_assignments = assign
        self.coarse_weights = cw
        self.coarse_biases = cb
        self.fine_weights = fw
        self.fine_biases = fb

    def init_covariance(
        self,
        P: Optional[np.ndarray] = None,
        B: Optional[np.ndarray] = None,
        regularization: float = 1.0,
    ) -> None:
        """Initializes covariance inverse P and cross-covariance B for Sherman-Morrison online distillation.

        If P is None, initializes P = (1/lambda) * I_(D+1) and B = lambda * [W, b]^T,
        so (P B)^T == [W, b] identically reproducing existing weights.
        """
        reg_raw = _validate_real_scalar(regularization, "regularization")
        eff_reg = max(1e-4, reg_raw)
        D = self.dimension
        K = self.weights.shape[0]
        f32_dt = np.dtype(np.float32)
        p_in = _assert_real_numeric_array_like(P, "Covariance matrix P") if P is not None else None
        b_in = _assert_real_numeric_array_like(B, "Cross-covariance matrix B") if B is not None else None
        with np.errstate(over="ignore", invalid="ignore"):
            if p_in is not None:
                p_raw = p_in
                if p_raw.ndim != 2 or p_raw.shape != (D + 1, D + 1):
                    raise ValueError(f"Covariance matrix P must have shape ({D + 1}, {D + 1}), got {p_raw.shape}")
                _validate_2d_layout_cloneable(p_raw, f32_dt)
                p_f32 = p_raw if p_raw.dtype == f32_dt else _clone_preserving_2d_layout(p_raw, dtype=f32_dt, writeable=True)
            else:
                p_f32 = ((1.0 / eff_reg) * np.eye(D + 1, dtype=np.float32)).astype(np.float32)
            if not bool(np.all(np.isfinite(p_f32))):
                raise ValueError("Covariance matrix P must be finite in float32")

            if b_in is not None:
                b_raw = b_in
                if b_raw.ndim != 2 or b_raw.shape != (D + 1, K):
                    raise ValueError(f"Cross-covariance matrix B must have shape ({D + 1}, {K}), got {b_raw.shape}")
                _validate_2d_layout_cloneable(b_raw, f32_dt)
                b_f32 = b_raw if b_raw.dtype == f32_dt else _clone_preserving_2d_layout(b_raw, dtype=f32_dt, writeable=True)
            else:
                w_mat = self.weights  # shape (K, D)
                b_vec = np.broadcast_to(self.biases.reshape(-1, 1), (w_mat.shape[0], 1))  # shape (K, 1)
                w_aug = np.hstack([w_mat, b_vec])  # shape (K, D+1)
                b_f32 = (eff_reg * w_aug.T).astype(np.float32)
            if not bool(np.all(np.isfinite(b_f32))):
                raise ValueError("Cross-covariance matrix B must be finite in float32")

        self.regularization = eff_reg
        self.covariance_inv = p_f32
        self.cross_covariance = b_f32

    def format_target_vector(self, target_value: Any) -> np.ndarray:
        """Converts high-level field target value into numeric regression target vector y*."""
        if isinstance(self.field_def, ChoiceField):
            opts = self.field_def.options
            y = np.zeros(len(opts), dtype=np.float32)
            if target_value in opts:
                idx = opts.index(target_value)
                y[idx] = 1.0
            elif isinstance(target_value, int) and 0 <= target_value < len(opts):
                y[target_value] = 1.0
            return y
        elif isinstance(self.field_def, BooleanField):
            val = bool(target_value)
            return np.array([1.0 if val else -1.0], dtype=np.float32)
        elif isinstance(self.field_def, ScoreField):
            val = float(target_value)
            # Inverse sigmoid logit transformation matching _solve_ridge:
            # prob = sigmoid(z / 0.25) => z = 0.25 * ln(r / (1 - r))
            ratio = _score_to_unit_ratio(val, self.field_def.min_value, self.field_def.max_value)
            r = float(np.clip(ratio, 1e-4, 1.0 - 1e-4))
            logit_target = 0.25 * math.log(r / (1.0 - r))
            return np.array([logit_target], dtype=np.float32)
        elif isinstance(self.field_def, MultiChoiceField):
            opts = self.field_def.options
            y = np.full(len(opts), -1.0, dtype=np.float32)
            if isinstance(target_value, (list, tuple, set)):
                for idx, opt in enumerate(opts):
                    if opt in target_value:
                        y[idx] = 1.0
            elif target_value in opts:
                y[opts.index(target_value)] = 1.0
            return y
        return np.asarray(target_value, dtype=np.float32)

    def export_exemplar_state(self) -> Optional[Dict[str, Any]]:
        """Snapshot the nonlinear routing state that cannot be recovered from weights."""
        if self._exemplar_bank is None:
            return None
        centroids, banks = self._exemplar_bank
        arrays = {"exemplar_centroids": _owned_readonly_array(centroids, dtype=np.float32)}
        counts: Dict[str, List[int]] = {}
        group_specs = (
            ("exemplar_vectors", banks, self._exemplar_vectors_raw, self._exemplar_vectors_bank_ids, True, self._exemplar_vectors_layout),
            ("shots_p", self._online_shots_p, self._shots_p_raw, self._shots_p_row_ids, False, self._shots_p_layout),
            ("shots_c", self._online_shots_c, self._shots_c_raw, self._shots_c_row_ids, False, self._shots_c_layout),
        )
        for key, groups, cached_raw, cached_ids, is_2d_groups, layout_hint in group_specs:
            if groups is not None:
                counts[key] = [len(group) for group in groups]
                arrays[key] = _concat_exemplar_groups_preserving_layout(
                    groups,
                    self.dimension,
                    cached_raw,
                    cached_ids,
                    is_2d_groups=is_2d_groups,
                    layout_hint=layout_hint,
                )
        if self._exemplar_mean is not None:
            arrays["exemplar_mean"] = self._exemplar_mean.copy()
        if self._initial_weights is not None:
            arrays["initial_w"] = _owned_readonly_array(self._initial_weights, dtype=np.float32)
        return {"arrays": arrays, "counts": counts,
                "online_shots_are_pseudo": bool(getattr(self, "_online_shots_are_pseudo", False))}

    def restore_exemplar_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise ValueError("Saved exemplar state must be a mapping")
        arrays = state.get("arrays")
        counts = state.get("counts")
        if not isinstance(arrays, Mapping) or not isinstance(counts, Mapping):
            raise ValueError("Saved exemplar state requires 'arrays' and 'counts' mappings")
        allowed_arrays = {
            "exemplar_centroids",
            "exemplar_vectors",
            "shots_p",
            "shots_c",
            "exemplar_mean",
            "initial_w",
        }
        if set(arrays.keys()) - allowed_arrays or set(counts.keys()) - {"exemplar_vectors", "shots_p", "shots_c"}:
            raise ValueError("Saved exemplar state contains unsupported keys")
        if ("shots_p" in arrays) != ("shots_c" in arrays) or ("shots_p" in counts) != ("shots_c" in counts):
            raise ValueError("Saved exemplar state requires both shots_p and shots_c when online shots are present")
        online_shots_are_pseudo = state.get("online_shots_are_pseudo", False)
        if not isinstance(online_shots_are_pseudo, bool):
            raise ValueError("Saved exemplar state 'online_shots_are_pseudo' must be a boolean")
        width = len(self.field_def.options) if isinstance(self.field_def, ChoiceField) else 0
        if not width or self.hierarchical or "exemplar_centroids" not in arrays or "exemplar_vectors" not in arrays:
            raise ValueError("Saved exemplar state requires a non-hierarchical choice head")
        allowed_array_keys = {
            "exemplar_centroids",
            "exemplar_vectors",
            "shots_p",
            "shots_c",
            "exemplar_mean",
            "initial_w",
        }
        allowed_count_keys = {"exemplar_vectors", "shots_p", "shots_c"}
        if not set(arrays.keys()) <= allowed_array_keys or not set(counts.keys()) <= allowed_count_keys:
            raise ValueError("Saved exemplar state contains unexpected keys")
        norm_arrays: Dict[str, np.ndarray] = {}
        f32_dt = np.dtype(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            for key, arr in arrays.items():
                if not isinstance(arr, np.ndarray):
                    raise ValueError(f"Saved exemplar array {key!r} must be a numpy ndarray")
                _assert_real_numeric_array_like(arr, f"Saved exemplar array {key!r}")
                expected = (self.dimension,) if key == "exemplar_mean" else (width, self.dimension)
                if key in allowed_count_keys:
                    sizes = counts.get(key)
                    if (
                        not isinstance(sizes, (list, tuple))
                        or len(sizes) != width
                        or any(type(n) is not int or n < 0 for n in sizes)
                    ):
                        raise ValueError("Saved exemplar group counts are invalid")
                    expected = (sum(sizes), self.dimension)
                if arr.shape != expected or not bool(np.all(np.isfinite(arr))):
                    raise ValueError(f"Saved exemplar array {key!r} is invalid")
                if arr.ndim == 2:
                    _validate_2d_layout_cloneable(arr, f32_dt)
                    norm_arr = (
                        arr
                        if (arr.dtype == f32_dt and not arr.flags.writeable)
                        else _owned_readonly_array(arr, dtype=f32_dt)
                    )
                else:
                    norm_arr = np.array(arr, dtype=f32_dt, copy=True)
                if not bool(np.all(np.isfinite(norm_arr))):
                    raise ValueError(f"Saved exemplar array {key!r} overflows float32")
                norm_arrays[key] = norm_arr
        groups: Dict[str, List[np.ndarray]] = {}
        for key in ("exemplar_vectors", "shots_p", "shots_c"):
            if key in norm_arrays:
                groups[key] = list(np.split(norm_arrays[key], np.cumsum(counts[key])[:-1]))
        self._exemplar_bank = (norm_arrays["exemplar_centroids"], groups["exemplar_vectors"])
        self._exemplar_vectors_raw = norm_arrays["exemplar_vectors"]
        self._exemplar_vectors_bank_ids = tuple(id(g) for g in groups["exemplar_vectors"])
        self._exemplar_vectors_layout = _extract_2d_layout_hint(norm_arrays["exemplar_vectors"])
        self._exemplar_mean = norm_arrays.get("exemplar_mean")
        self._initial_weights = norm_arrays.get("initial_w")
        if "shots_p" in groups:
            shots_p_lists = [list(group) for group in groups["shots_p"]]
            self._online_shots_p = shots_p_lists
            self._shots_p_raw = norm_arrays["shots_p"]
            self._shots_p_row_ids = tuple(tuple(id(v) for v in g) for g in shots_p_lists)
            self._shots_p_layout = _extract_2d_layout_hint(norm_arrays["shots_p"])
        else:
            self._online_shots_p = None
            self._shots_p_raw = None
            self._shots_p_row_ids = ()
            self._shots_p_layout = None
        if "shots_c" in groups:
            shots_c_lists = [list(group) for group in groups["shots_c"]]
            self._online_shots_c = shots_c_lists
            self._shots_c_raw = norm_arrays["shots_c"]
            self._shots_c_row_ids = tuple(tuple(id(v) for v in g) for g in shots_c_lists)
            self._shots_c_layout = _extract_2d_layout_hint(norm_arrays["shots_c"])
        else:
            self._online_shots_c = None
            self._shots_c_raw = None
            self._shots_c_row_ids = ()
            self._shots_c_layout = None
        self._shot_centroid_cache = None
        self._online_shots_are_pseudo = online_shots_are_pseudo
        self._exemplar_projector = DeterministicSemanticProjector(dimension=self.dimension)

    def _snapshot_state(self) -> Dict[str, Any]:
        """Capture reversible head state for atomic transactional updates."""
        cov_p = self.covariance_inv
        cov_b = self.cross_covariance
        return {
            "weights": self.weights,
            "biases": self.biases,
            "mx_weights": self.mx_weights,
            "mx_biases": self.mx_biases,
            "covariance_inv": (
                cov_p,
                cov_p.copy() if (cov_p is not None and cov_p.flags.writeable) else None,
            ),
            "cross_covariance": (
                cov_b,
                cov_b.copy() if (cov_b is not None and cov_b.flags.writeable) else None,
            ),
            "regularization": self.regularization,
            "hierarchical": self.hierarchical,
            "cluster_assignments": self.cluster_assignments,
            "coarse_weights": self.coarse_weights,
            "coarse_biases": self.coarse_biases,
            "fine_weights": self.fine_weights,
            "fine_biases": self.fine_biases,
            "_exemplar_bank": (
                (self._exemplar_bank[0], list(self._exemplar_bank[1]))
                if self._exemplar_bank is not None
                else None
            ),
            "_exemplar_mean": self._exemplar_mean,
            "_exemplar_projector": self._exemplar_projector,
            "_initial_weights": self._initial_weights,
            "_exemplar_vectors_raw": self._exemplar_vectors_raw,
            "_exemplar_vectors_bank_ids": self._exemplar_vectors_bank_ids,
            "_exemplar_vectors_layout": self._exemplar_vectors_layout,
            "_online_shots_p": (
                [list(g) for g in self._online_shots_p]
                if self._online_shots_p is not None
                else None
            ),
            "_online_shots_c": (
                [list(g) for g in self._online_shots_c]
                if self._online_shots_c is not None
                else None
            ),
            "_shots_p_raw": self._shots_p_raw,
            "_shots_p_row_ids": self._shots_p_row_ids,
            "_shots_p_layout": self._shots_p_layout,
            "_shots_c_raw": self._shots_c_raw,
            "_shots_c_row_ids": self._shots_c_row_ids,
            "_shots_c_layout": self._shots_c_layout,
            "_has_online_shots_are_pseudo": "_online_shots_are_pseudo" in self.__dict__,
            "_online_shots_are_pseudo": self.__dict__.get("_online_shots_are_pseudo", False),
            "_has_logit_adjustments": "logit_adjustments" in self.__dict__,
            "logit_adjustments": self.__dict__.get("logit_adjustments", None),
        }

    def _restore_state(self, snap: Dict[str, Any]) -> None:
        """Restore head state captured by `_snapshot_state`."""
        self.weights = snap["weights"]
        self.biases = snap["biases"]
        self.mx_weights = snap["mx_weights"]
        self.mx_biases = snap["mx_biases"]
        p_orig, p_copy = snap["covariance_inv"]
        if p_orig is None:
            self.covariance_inv = None
        elif p_copy is not None:
            p_orig[:] = p_copy
            self.covariance_inv = p_orig
        else:
            self.covariance_inv = p_orig
        b_orig, b_copy = snap["cross_covariance"]
        if b_orig is None:
            self.cross_covariance = None
        elif b_copy is not None:
            b_orig[:] = b_copy
            self.cross_covariance = b_orig
        else:
            self.cross_covariance = b_orig
        self.regularization = snap["regularization"]
        self.hierarchical = snap["hierarchical"]
        self.cluster_assignments = snap["cluster_assignments"]
        self.coarse_weights = snap["coarse_weights"]
        self.coarse_biases = snap["coarse_biases"]
        self.fine_weights = snap["fine_weights"]
        self.fine_biases = snap["fine_biases"]
        self._exemplar_bank = snap["_exemplar_bank"]
        self._exemplar_mean = snap["_exemplar_mean"]
        self._exemplar_projector = snap["_exemplar_projector"]
        self._initial_weights = snap["_initial_weights"]
        self._exemplar_vectors_raw = snap["_exemplar_vectors_raw"]
        self._exemplar_vectors_bank_ids = snap["_exemplar_vectors_bank_ids"]
        self._exemplar_vectors_layout = snap["_exemplar_vectors_layout"]
        self._online_shots_p = snap["_online_shots_p"]
        self._online_shots_c = snap["_online_shots_c"]
        self._shot_centroid_cache = None
        self._shots_p_raw = snap["_shots_p_raw"]
        self._shots_p_row_ids = snap["_shots_p_row_ids"]
        self._shots_p_layout = snap["_shots_p_layout"]
        self._shots_c_raw = snap["_shots_c_raw"]
        self._shots_c_row_ids = snap["_shots_c_row_ids"]
        self._shots_c_layout = snap["_shots_c_layout"]
        if snap["_has_online_shots_are_pseudo"]:
            self._online_shots_are_pseudo = snap["_online_shots_are_pseudo"]
        else:
            self.__dict__.pop("_online_shots_are_pseudo", None)
        if snap["_has_logit_adjustments"]:
            self.logit_adjustments = snap["logit_adjustments"]
        else:
            self.__dict__.pop("logit_adjustments", None)

    def _update_exemplar_bank_entry(
        self,
        emb_feat: np.ndarray,
        target_k: int,
        prompt: Optional[str] = None,
        *,
        blend_rate: float = 0.28,
        attenuate_competitors: bool = True,
        concept_embedding: Optional[np.ndarray] = None,
    ) -> None:
        """Updates the live multi-exemplar sub-prototype bank for ChoiceField class target_k."""
        if not isinstance(self.field_def, ChoiceField) or self.hierarchical:
            return
        K = self.weights.shape[0]
        D = self.dimension
        if target_k < 0 or target_k >= K:
            return
        if self._exemplar_bank is None:
            return
        mean_arr = (
            self._exemplar_mean
            if (self._exemplar_mean is not None and len(self._exemplar_mean) == D)
            else None
        )
        if (concept_embedding is not None or prompt is not None) and self._exemplar_projector is not None:
            if concept_embedding is not None:
                c_vec = _coerce_real_1d_f32(concept_embedding, "concept_embedding")
                if len(c_vec) != D:
                    raise ValueError(f"concept_embedding must be a finite vector of length {D}")
            else:
                assert prompt is not None
                c_vec = self._exemplar_projector._project_concept_aware(prompt)
            c_full = _center_and_normalize_f32_safe(c_vec, mean_arr)
            if c_full is None:
                return
            if prompt is not None:
                # Boost novel co-occurring vocabulary not already present in the initial description of target_k
                if target_k < len(self._known_stems_per_option):
                    known_stems_k = self._known_stems_per_option[target_k]
                else:
                    opt_name = self.field_def.options[target_k]
                    desc_k = self.field_def.descriptions.get(opt_name, "")
                    txts_k = desc_k if isinstance(desc_k, (list, tuple)) else [str(desc_k), opt_name.replace("_", " ")]
                    known_stems_k = {
                        _stem_word(w)
                        for t in txts_k
                        for w in _WORD_RE.findall(str(t).lower())
                    }
                words = _WORD_RE.findall(prompt.lower())
                novel_words = [
                    w
                    for w in words
                    if w not in _ANCHOR_STOPWORDS and _stem_word(w) not in known_stems_k
                ]
                if novel_words and len(novel_words) < len(words):
                    c_nov_raw = self._exemplar_projector._project_concept_aware(" ".join(novel_words))
                    c_nov = _center_and_normalize_f32_safe(c_nov_raw, mean_arr)
                    if c_nov is not None:
                        c_mix = 0.45 * c_full.astype(np.float64) + 0.55 * c_nov.astype(np.float64)
                        c_mixed_unit = _center_and_normalize_f32_safe(c_mix)
                        c_unit = c_mixed_unit if c_mixed_unit is not None else c_full
                    else:
                        c_unit = c_full
                else:
                    c_unit = c_full
            else:
                c_unit = c_full
        else:
            c_raw = _coerce_real_1d_f32(emb_feat, "emb_feat")[:D].copy()
            c_unit_opt = _center_and_normalize_f32_safe(c_raw, mean_arr)
            if c_unit_opt is None:
                return
            c_unit = c_unit_opt

        w_cons, sub_banks = self._exemplar_bank
        w_cons_new = _clone_preserving_2d_layout(w_cons, dtype=w_cons.dtype, writeable=True)
        w_blend = (1.0 - float(blend_rate)) * w_cons_new[target_k].astype(np.float64) + float(blend_rate) * c_unit.astype(np.float64)
        w_blend_unit = _center_and_normalize_f32_safe(w_blend)
        if w_blend_unit is not None:
            w_cons_new[target_k] = w_blend_unit

        sim_w_thresh = 0.35 if K > 8 else 0.15
        sim_b_thresh = 0.42 if K > 8 else 0.20

        new_sub_banks = list(sub_banks)
        for k_idx in range(K):
            if k_idx == target_k:
                bank_k = new_sub_banks[k_idx]
                if bank_k.size > 0:
                    updated_bank = np.vstack([bank_k[-63:], c_unit.reshape(1, -1)]).astype(np.float32)
                else:
                    updated_bank = c_unit.reshape(1, -1).astype(np.float32)
                new_sub_banks[k_idx] = updated_bank
            elif attenuate_competitors:
                sim_w = float(w_cons_new[k_idx].astype(np.float64) @ c_unit.astype(np.float64))
                if sim_w > sim_w_thresh:
                    w_orth = w_cons_new[k_idx].astype(np.float64) - 0.35 * sim_w * c_unit.astype(np.float64)
                    w_orth_unit = _center_and_normalize_f32_safe(w_orth)
                    if w_orth_unit is not None:
                        w_cons_new[k_idx] = w_orth_unit
                bank_k = new_sub_banks[k_idx]
                if bank_k.size > 0:
                    sims_b = bank_k.astype(np.float64) @ c_unit.astype(np.float64)
                    mask_high = sims_b > sim_b_thresh
                    if np.any(mask_high):
                        b_mod = bank_k.astype(np.float64)
                        b_mod[mask_high] = b_mod[mask_high] - 0.45 * np.outer(sims_b[mask_high], c_unit.astype(np.float64))
                        new_sub_banks[k_idx] = _normalize_rows_2d_f32_safe_keep_small(b_mod)
        if not bool(np.all(np.isfinite(w_cons_new))) or not all(
            bool(np.all(np.isfinite(sb))) for sb in new_sub_banks
        ):
            raise ValueError("Exemplar bank update produced non-finite vectors")
        eff_bank_hint = self._exemplar_vectors_layout
        if eff_bank_hint is None:
            for prev_b in new_sub_banks:
                eff_bank_hint = _extract_2d_layout_hint(prev_b)
                if eff_bank_hint is not None:
                    break
        if eff_bank_hint is not None:
            concat_raw = _concat_exemplar_groups_preserving_layout(
                new_sub_banks,
                D,
                is_2d_groups=True,
                layout_hint=eff_bank_hint,
            )
            new_sub_banks = list(np.split(concat_raw, np.cumsum([len(b) for b in new_sub_banks])[:-1]))
            self._exemplar_vectors_layout = eff_bank_hint
            self._exemplar_vectors_raw = concat_raw
            self._exemplar_vectors_bank_ids = tuple(id(g) for g in new_sub_banks)
        else:
            self._exemplar_vectors_raw = None
            self._exemplar_vectors_bank_ids = ()
        self._exemplar_bank = (w_cons_new, new_sub_banks)

    def adapt_zero_shot(
        self,
        embeddings: np.ndarray,
        prompts: Optional[Union[str, Sequence[str]]] = None,
        *,
        margin_threshold: float = 0.18,
        learning_rate: float = 0.25,
    ) -> Dict[str, Any]:
        """Unsupervised test-time zero-shot prototype and exemplar adaptation.

        Refines class prototypes and appends high-margin domain exemplars from
        unlabeled inputs whose zero-shot probability margin exceeds ``margin_threshold``,
        bridging co-occurring domain vocabulary without requiring teacher calls.
        """
        margin_th_f = _validate_real_scalar(margin_threshold, "margin_threshold")
        _ = _validate_real_scalar(learning_rate, "learning_rate")
        margin_threshold = margin_th_f
        raw_embs = _assert_real_numeric_array_like(embeddings, "embeddings")
        with np.errstate(over="ignore", invalid="ignore"):
            embs = np.asarray(raw_embs, dtype=np.float32)
        if embs.ndim == 1:
            embs = embs.reshape(1, -1)
        elif embs.ndim != 2:
            raise ValueError(f"Expected 1D or 2D embeddings in adapt_zero_shot, got shape {embs.shape}")
        if not bool(np.all(np.isfinite(embs))):
            raise ValueError("embeddings in adapt_zero_shot must contain only finite values")
        if embs.size > 0 and embs.shape[1] != self.dimension:
            raise ValueError(f"Expected embeddings width {self.dimension}, got {embs.shape[1]}")
        if embs.size == 0 or not isinstance(self.field_def, ChoiceField):
            return {"adapted_samples": 0, "class_counts": {}}

        prompt_list: Optional[List[str]] = None
        if isinstance(prompts, str):
            prompt_list = [prompts]
        elif prompts is not None:
            prompt_list = [str(p) for p in prompts]

        # Ensure _exemplar_bank exists on non-hierarchical ChoiceField in proper concept-aware space
        if self._exemplar_bank is None and not self.hierarchical:
            if isinstance(self.projector, DeterministicSemanticProjector):
                self._build_concept_aware_exemplar_bank()
            else:
                K_init = self.weights.shape[0]
                w_init = self.weights.copy()
                b_init = [self.weights[idx : idx + 1].copy() for idx in range(K_init)]
                self._exemplar_bank = (w_init, b_init)

        raw_logits = self.compute_logits(embs, prompts=prompts)
        if raw_logits.ndim == 1:
            raw_logits = raw_logits.reshape(1, -1)
        probs = _stable_softmax(raw_logits / 0.25, temperature=1.0)
        N, K = probs.shape
        if K < 2:
            return {"adapted_samples": 0, "class_counts": {}}

        # High-cardinality multi-class orthogonal subspace adaptation (K > 8)
        if K > 8 and prompt_list is not None and len(prompt_list) == N and self._exemplar_projector is not None:
            logits_sorted = np.sort(raw_logits, axis=1)
            logit_margins = logits_sorted[:, -1] - logits_sorted[:, -2]
            preds = np.argmax(raw_logits, axis=1)
            shots_p: List[List[np.ndarray]] = [[] for _ in range(K)]
            shots_c: List[List[np.ndarray]] = [[] for _ in range(K)]
            class_counts: Dict[str, int] = {}
            adapted_samples = 0
            m_th = 0.10
            top_m = 3
            for k_idx in range(K):
                idxs = [
                    i
                    for i in range(N)
                    if int(preds[i]) == k_idx and float(logit_margins[i]) >= m_th
                ]
                idxs.sort(key=lambda i: float(logit_margins[i]), reverse=True)
                selected = idxs[:top_m]
                if selected:
                    opt_name = self.field_def.options[k_idx]
                    class_counts[opt_name] = len(selected)
                    adapted_samples += len(selected)
                    for i in selected:
                        vp = _center_and_normalize_f32_safe(embs[i])
                        if vp is not None:
                            shots_p[k_idx].append(vp)
                        vc = _center_and_normalize_f32_safe(
                            self._exemplar_projector._project_concept_aware(prompt_list[i])
                        )
                        if vc is not None:
                            shots_c[k_idx].append(vc)
            if adapted_samples > 0 and (
                self._online_shots_p is None or getattr(self, "_online_shots_are_pseudo", False)
            ):
                self._online_shots_p = shots_p
                self._online_shots_c = shots_c
                self._shot_centroid_cache = None
                self._shots_p_raw = None
                self._shots_p_row_ids = ()
                self._shots_c_raw = None
                self._shots_c_row_ids = ()
                self._online_shots_are_pseudo = True
            return {"adapted_samples": adapted_samples, "class_counts": class_counts}

        mu_bg = np.mean(self.weights.astype(np.float64), axis=0)
        if N >= 4:
            valid_embs = [
                embs[i].astype(np.float64)
                for i in range(N)
                if _center_and_normalize_f32_safe(embs[i]) is not None
            ]
            if len(valid_embs) >= 4:
                mu_bg = 0.70 * mu_bg + 0.30 * np.mean(valid_embs, axis=0)

        class_vecs: Dict[int, List[np.ndarray]] = {}
        class_weights_map: Dict[int, List[float]] = {}
        class_counts = {}
        adapted_samples = 0

        for i in range(N):
            emb_i = embs[i]
            if _center_and_normalize_f32_safe(emb_i) is None:
                continue
            p_i = probs[i]
            sorted_p = np.sort(p_i)
            margin = float(sorted_p[-1] - sorted_p[-2])
            if margin < margin_threshold:
                continue
            k_best = int(np.argmax(p_i))
            conf_w = float(
                min(1.0, (margin - margin_threshold) / max(0.1, 1.0 - margin_threshold) + 0.35)
            )
            u_unit = _center_and_normalize_f32_safe(emb_i, mu_bg)
            if u_unit is not None:
                class_vecs.setdefault(k_best, []).append(u_unit)
                class_weights_map.setdefault(k_best, []).append(conf_w)
                opt_name = self.field_def.options[k_best]
                class_counts[opt_name] = class_counts.get(opt_name, 0) + 1
                adapted_samples += 1
                p_str = prompt_list[i] if (prompt_list is not None and i < len(prompt_list)) else None
                self._update_exemplar_bank_entry(
                    emb_i,
                    k_best,
                    prompt=p_str,
                    blend_rate=float(min(0.35, learning_rate * conf_w)),
                    attenuate_competitors=False,
                )

        if adapted_samples > 0:
            new_W = self.weights.copy()
            for k_idx, vecs in class_vecs.items():
                ws = np.asarray(class_weights_map[k_idx], dtype=np.float64).reshape(-1, 1)
                pseudo_proto = np.sum(np.stack(vecs, axis=0).astype(np.float64) * ws, axis=0) / max(1e-6, float(np.sum(ws)))
                pseudo_unit = _center_and_normalize_f32_safe(pseudo_proto)
                if pseudo_unit is not None:
                    eff_lr = float(min(0.45, learning_rate * min(1.5, 0.7 + 0.15 * len(vecs))))
                    w_blended = (1.0 - eff_lr) * new_W[k_idx].astype(np.float64) + eff_lr * pseudo_unit.astype(np.float64)
                    wb_unit = _center_and_normalize_f32_safe(w_blended)
                    if wb_unit is not None:
                        new_W[k_idx] = wb_unit
            self.set_weights(new_W, self.biases, clear_exemplar_bank=False)

        return {"adapted_samples": adapted_samples, "class_counts": class_counts}

    def online_update(
        self,
        x_aug: np.ndarray,
        y_target: np.ndarray,
        forgetting_factor: Optional[float] = None,
        *,
        prompt: Optional[str] = None,
        preserve_calibration: bool = False,
        reward_scale: float = 1.0,
        concept_embedding: Optional[np.ndarray] = None,
    ) -> float:
        r"""Closed-form rank-1 Sherman-Morrison update with exponential forgetting factor.

        P_{t+1} = (1 / \lambda_f) [ P_t - (P_t x x^T P_t) / (\lambda_f + x^T P_t x) ]
        B_{t+1} = \lambda_f B_t + x y^T
        W_{t+1} = (P_{t+1} B_{t+1})^T
        """
        t0 = time.perf_counter()
        lam_f = _validate_forgetting_factor(
            forgetting_factor if forgetting_factor is not None else self.forgetting_factor
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            lam_f32 = np.float32(lam_f)
            inv_lam_f32 = np.float32(1.0 / lam_f)

        D = self.dimension
        K = self.weights.shape[0]
        reward_scale_f = _validate_real_scalar(reward_scale, "reward_scale")

        ce_arr: Optional[np.ndarray] = None
        x = _coerce_real_1d_f32(x_aug, "x_aug")
        if len(x) == D:
            # If prompt embedding without bias 1, augment
            x = np.append(x, np.float32(1.0))
        elif len(x) != D + 1:
            raise ValueError(f"Expected x_aug of length {D} or {D+1}, got {len(x)}")

        y = _coerce_real_1d_f32(y_target, "y_target")
        if isinstance(self.field_def, (BooleanField, ScoreField)) and len(y) == 1 and K == 2:
            y = np.array([y[0], -y[0] if isinstance(self.field_def, BooleanField) else 0.0], dtype=np.float32)
        if len(y) != K:
            raise ValueError(f"Expected target vector y of length {K}, got {len(y)}")

        if concept_embedding is not None:
            ce_arr = _coerce_real_1d_f32(concept_embedding, "concept_embedding")
            if len(ce_arr) != D or not bool(np.all(np.isfinite(ce_arr))):
                raise ValueError(f"concept_embedding must be a finite vector of length {D}")

        f32_dt = np.dtype(np.float32)
        w_cur = np.asarray(self.weights)
        b_cur = np.asarray(self.biases)
        _validate_head_weight_bias_shapes(
            self.field_def,
            w_cur,
            b_cur,
            D,
            getattr(self.field_def, "name", ""),
        )
        _validate_2d_layout_cloneable(w_cur, f32_dt)
        if not (bool(np.all(np.isfinite(w_cur))) and bool(np.all(np.isfinite(b_cur)))):
            raise ValueError("Head weights and biases must be finite before online_update")

        if self.covariance_inv is not None:
            p_cur = np.asarray(self.covariance_inv)
            if p_cur.ndim != 2 or p_cur.shape != (D + 1, D + 1) or not bool(np.all(np.isfinite(p_cur))):
                raise ValueError(f"Covariance matrix P must be finite with shape ({D + 1}, {D + 1})")
            _validate_2d_layout_cloneable(p_cur, np.dtype(p_cur.dtype))
        if self.cross_covariance is not None:
            b_cov_cur = np.asarray(self.cross_covariance)
            if b_cov_cur.ndim != 2 or b_cov_cur.shape != (D + 1, K) or not bool(np.all(np.isfinite(b_cov_cur))):
                raise ValueError(f"Cross-covariance matrix B must be finite with shape ({D + 1}, {K})")
            _validate_2d_layout_cloneable(b_cov_cur, np.dtype(b_cov_cur.dtype))

        is_hier_update = bool(not isinstance(self.field_def, BooleanField) and self.hierarchical)
        cw_h: Optional[np.ndarray] = None
        cb_h: Optional[np.ndarray] = None
        fw_h: Optional[np.ndarray] = None
        fb_h: Optional[np.ndarray] = None
        assign_h: Tuple[int, ...] = ()
        if is_hier_update:
            if self.coarse_weights is None or self.coarse_biases is None:
                raise ValueError("Hierarchical head missing coarse_weights/coarse_biases in online_update")
            cw_h = np.asarray(self.coarse_weights)
            cb_h = np.asarray(self.coarse_biases)
            if (
                cw_h.ndim != 2
                or cw_h.shape[0] < 1
                or cw_h.shape[1] != D
                or cb_h.ndim != 1
                or cb_h.shape != (cw_h.shape[0],)
            ):
                raise ValueError(
                    f"Hierarchical coarse shape mismatch in online_update: got {cw_h.shape} and {cb_h.shape}"
                )
            _validate_2d_layout_cloneable(cw_h, np.dtype(cw_h.dtype))
            if not (bool(np.all(np.isfinite(cw_h))) and bool(np.all(np.isfinite(cb_h)))):
                raise ValueError("Hierarchical coarse weights and biases must be finite in online_update")
            assign_h = tuple(int(c) for c in self.cluster_assignments)
            if len(assign_h) != K or any(c < 0 or c >= cw_h.shape[0] for c in assign_h):
                raise ValueError("Invalid hierarchical cluster_assignments in online_update")
            has_fw_u = self.fine_weights is not None
            has_fb_u = self.fine_biases is not None
            if has_fw_u != has_fb_u:
                raise ValueError("Hierarchical fine_weights and fine_biases must both be provided or both be None")
            if has_fw_u and has_fb_u:
                fw_h = np.asarray(self.fine_weights)
                fb_h = np.asarray(self.fine_biases)
                if fw_h.ndim != 2 or fw_h.shape != (K, D) or fb_h.ndim != 1 or fb_h.shape != (K,):
                    raise ValueError(
                        f"Hierarchical fine shape mismatch in online_update: got {fw_h.shape} and {fb_h.shape}"
                    )
                _validate_2d_layout_cloneable(fw_h, np.dtype(fw_h.dtype))
                if not (bool(np.all(np.isfinite(fw_h))) and bool(np.all(np.isfinite(fb_h)))):
                    raise ValueError("Hierarchical fine weights and biases must be finite in online_update")

        if not self.hierarchical and isinstance(self.field_def, ChoiceField) and self._exemplar_bank is not None:
            if not isinstance(self._exemplar_bank, tuple) or len(self._exemplar_bank) != 2:
                raise ValueError("Invalid _exemplar_bank structure in online_update")
            w_cons_chk, sub_banks_chk = self._exemplar_bank
            w_cons_arr = _coerce_inference_array_f32_or_f64(w_cons_chk, "Exemplar bank consensus weights")
            if w_cons_arr.ndim != 2 or w_cons_arr.shape != (K, D):
                raise ValueError(f"Exemplar bank consensus weights shape mismatch: got {w_cons_arr.shape}")
            _validate_2d_layout_cloneable(w_cons_arr, f32_dt)
            if (
                isinstance(sub_banks_chk, (str, bytes, bytearray))
                or not isinstance(sub_banks_chk, Sequence)
                or len(sub_banks_chk) != K
            ):
                raise ValueError("Invalid exemplar sub-banks sequence in online_update")
            for sb_chk in sub_banks_chk:
                sb_arr = _coerce_inference_array_f32_or_f64(sb_chk, "Exemplar sub-bank array")
                if sb_arr.ndim != 2 or sb_arr.shape[1] != D:
                    raise ValueError(f"Exemplar sub-bank array shape mismatch: got {sb_arr.shape}")

        reg_raw = float(self.regularization)
        if not math.isfinite(reg_raw):
            raise ValueError(f"regularization must be finite, got {self.regularization!r}")

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if self.covariance_inv is None or self.cross_covariance is None:
                eff_reg = max(1e-4, reg_raw)
                P_cand = ((1.0 / eff_reg) * np.eye(D + 1, dtype=f32_dt)).astype(f32_dt)
                w_mat_init = self.weights
                b_vec_init = np.broadcast_to(self.biases.reshape(-1, 1), (w_mat_init.shape[0], 1))
                w_aug_init = np.hstack([w_mat_init, b_vec_init])
                B_cand = (eff_reg * w_aug_init.T).astype(f32_dt)
            else:
                eff_reg = reg_raw
                P_cand = _clone_preserving_2d_layout(self.covariance_inv, dtype=f32_dt, writeable=True)
                B_cand = _clone_preserving_2d_layout(self.cross_covariance, dtype=f32_dt, writeable=True)
            if not (bool(np.all(np.isfinite(P_cand))) and bool(np.all(np.isfinite(B_cand)))):
                raise ValueError("Covariance matrices P/B overflow float32")

            eff_reward_scale = float(min(1.0, max(0.0, reward_scale_f)))
            x_step = x
            y_step = y
            if not preserve_calibration and isinstance(self.field_def, ChoiceField) and K > 8:
                pos_max = float(np.max(y))
                if pos_max > 0.0:
                    neg_balanced = -pos_max / float(max(1, K - 1))
                    y_step = np.where(y > 0.0, y, neg_balanced).astype(f32_dt)

            v: Optional[np.ndarray] = None
            z_curr_dir: Optional[np.ndarray] = None
            if preserve_calibration and float(np.linalg.norm(x[:D].astype(np.float64))) > 1e-12:
                x_step = np.empty(D + 1, dtype=f32_dt)
                x_step[:D] = x[:D]
                x_step[D] = 0.0
                v_dir = P_cand @ x_step
                g = float(x_step @ v_dir)
                if g > 1e-12 and math.isfinite(g):
                    v = v_dir
                    z0 = (self.weights @ x[:D]).astype(np.float64) + self.biases.astype(np.float64)
                    b0 = self.biases.astype(np.float64)
                    z_desired = z0.copy()
                    if isinstance(self.field_def, ChoiceField) and K >= 2:
                        t_idx = int(np.argmax(y))
                        for i in range(K):
                            if i != t_idx and z0[i] > 0.15:
                                z_desired[i] = 0.05
                        comp_after = float(max(z_desired[i] for i in range(K) if i != t_idx))
                        z_desired[t_idx] = max(float(z0[t_idx]), comp_after + 1.45, 1.45)
                    elif isinstance(self.field_def, BooleanField):
                        sign = 1.0 if float(y[0]) >= 0.0 else -1.0
                        z_desired[0] = sign * max(abs(float(z0[0])), 1.45)
                    elif isinstance(self.field_def, MultiChoiceField):
                        for i in range(K):
                            sign = 1.0 if float(y[i]) >= 0.0 else -1.0
                            z_desired[i] = sign * max(abs(float(z0[i])), 0.90)
                    elif isinstance(self.field_def, ScoreField):
                        z_desired[0] = float(y[0])
                    if eff_reward_scale < 1.0:
                        z_desired = z0 + eff_reward_scale * (z_desired - z0)
                    y_des = z_desired - b0
                    z_curr_dir = z0 - b0
                    y_step = (((lam_f + g) * y_des - lam_f * z_curr_dir) / g).astype(f32_dt)
                    if not bool(np.all(np.isfinite(y_step))):
                        raise ValueError("online_update target adjustment overflows float32")

            if v is None:
                v = P_cand @ x_step
            denom = float(lam_f + float(x_step @ v))
            if denom <= 1e-12 or not math.isfinite(denom):
                # Degenerate input or numerical singularity: preserve internal state
                return (time.perf_counter() - t0) * 1000.0
            inv_denom_f32 = np.float32(1.0 / denom)
            if not bool(np.isfinite(inv_denom_f32)):
                return (time.perf_counter() - t0) * 1000.0

            # Staged rank-1 P update using preallocated scratch buffer
            if self._p_tmp_buf is None or self._p_tmp_buf.shape != P_cand.shape or self._p_tmp_buf.dtype != P_cand.dtype:
                self._p_tmp_buf = np.empty_like(P_cand)
            buf = self._p_tmp_buf
            np.multiply.outer(v, v, out=buf)
            buf *= inv_denom_f32
            P_cand -= buf
            if lam_f != 1.0:
                P_cand *= inv_lam_f32

            # Staged cross-covariance update: B_{t+1} = lam_f * B_t + x y^T
            if lam_f != 1.0:
                B_cand *= lam_f32
            if self._b_tmp_buf is None or self._b_tmp_buf.shape != B_cand.shape or self._b_tmp_buf.dtype != B_cand.dtype:
                self._b_tmp_buf = np.empty_like(B_cand)
            np.multiply.outer(x_step, y_step, out=self._b_tmp_buf)
            B_cand += self._b_tmp_buf
            if not (bool(np.all(np.isfinite(P_cand))) and bool(np.all(np.isfinite(B_cand)))):
                raise ValueError("Covariance update P/B overflowed float32 in online_update")

            # Covariance bounding via diagonal view: prevent covariance windup along unexcited directions
            p_diag = P_cand.diagonal()
            p_max = float(50.0 / max(1e-4, eff_reg))
            max_d = float(np.max(p_diag))
            clamped = False
            if max_d > p_max and max_d > 0.0:
                scale = np.float32(p_max / max_d)
                inv_scale = np.float32(1.0 / float(scale)) if float(scale) > 0.0 else np.float32(np.inf)
                if not (bool(np.isfinite(scale)) and bool(np.isfinite(inv_scale))):
                    raise ValueError("Covariance rescaling factor overflowed float32 in online_update")
                P_cand *= scale
                B_cand *= inv_scale
                clamped = True

            # Enforce strict positive-definiteness on diagonal against floating-point drift
            if float(np.min(p_diag)) < 1e-6:
                idx = np.arange(P_cand.shape[0])
                small = p_diag < 1e-6
                P_cand[idx[small], idx[small]] = np.float32(1e-6)
                clamped = True

            if not (bool(np.all(np.isfinite(P_cand))) and bool(np.all(np.isfinite(B_cand)))):
                raise ValueError("Covariance matrices P/B overflowed float32 after bounding in online_update")

            # Exact O(D*K) Sherman-Morrison weight update when un-clamped
            if not clamped:
                if z_curr_dir is not None and x_step[D] == 0.0:
                    z_curr = z_curr_dir.astype(f32_dt)
                else:
                    z_curr = self.weights @ x_step[:D]
                    if x_step[D] != 0.0:
                        z_curr = z_curr + self.biases * x_step[D]
                gain = (v * inv_denom_f32).astype(f32_dt)
                err = (y_step - z_curr).astype(f32_dt)
                new_W = self.weights + np.multiply.outer(err, gain[:D])
                if gain[D] != 0.0:
                    b_curr = np.broadcast_to(self.biases.reshape(-1), (K,))
                    new_b = b_curr + err * gain[D]
                else:
                    new_b = self.biases
            else:
                P_cand[:] = np.float32(0.5) * (P_cand + P_cand.T)
                W_aug = (P_cand @ B_cand).T
                new_W = W_aug[:, :D].astype(f32_dt)
                new_b = W_aug[:, D].astype(f32_dt)

            new_W_f32 = _preserve_2d_layout_update(self.weights, new_W)
            new_b_f32 = np.asarray(new_b, dtype=f32_dt)
            if not (bool(np.all(np.isfinite(new_W_f32))) and bool(np.all(np.isfinite(new_b_f32)))):
                raise ValueError("Updated head weights/biases overflow float32 in online_update")

            # Stage hierarchical router update before committing any state
            new_cw_h: Optional[np.ndarray] = None
            new_fw_h: Optional[np.ndarray] = None
            if is_hier_update and cw_h is not None and cb_h is not None:
                target_k_h = int(np.argmax(y))
                if 0 <= target_k_h < K and float(y[target_k_h]) > 0.0:
                    target_c = assign_h[target_k_h]
                    if 0 <= target_c < cw_h.shape[0]:
                        x_feat = x[:D]
                        c_logits = cw_h @ x_feat + cb_h
                        if not bool(np.all(np.isfinite(c_logits))):
                            raise ValueError("Hierarchical coarse logits overflowed in online_update")
                        err_c = np.zeros_like(c_logits)
                        if c_logits[target_c] < 1.2:
                            err_c[target_c] = 1.2 - c_logits[target_c]
                        for c_idx in range(len(c_logits)):
                            if c_idx != target_c and c_logits[c_idx] > 0.1:
                                err_c[c_idx] = -0.1 - c_logits[c_idx]
                        step = float(min(0.35, 1.0 / max(1.0, float(x_feat @ x_feat))))
                        cw_cand = _preserve_2d_layout_update(
                            cw_h, (cw_h + step * np.outer(err_c, x_feat)).astype(f32_dt)
                        )
                        if not bool(np.all(np.isfinite(cw_cand))):
                            raise ValueError("Updated hierarchical coarse_weights overflowed float32")
                        new_cw_h = cw_cand
                        if fw_h is not None and fb_h is not None:
                            f_logits = fw_h @ x_feat + fb_h
                            if not bool(np.all(np.isfinite(f_logits))):
                                raise ValueError("Hierarchical fine logits overflowed in online_update")
                            err_f = np.zeros_like(f_logits)
                            if f_logits[target_k_h] < 1.5:
                                err_f[target_k_h] = 1.5 - f_logits[target_k_h]
                            for k_idx in range(K):
                                if k_idx != target_k_h and f_logits[k_idx] > 0.1:
                                    err_f[k_idx] = -0.1 - f_logits[k_idx]
                            fw_cand = _preserve_2d_layout_update(
                                fw_h, (fw_h + step * np.outer(err_f, x_feat)).astype(f32_dt)
                            )
                            if not bool(np.all(np.isfinite(fw_cand))):
                                raise ValueError("Updated hierarchical fine_weights overflowed float32")
                            new_fw_h = fw_cand

        snap = self._snapshot_state()
        try:
            self.regularization = eff_reg
            if (
                self.covariance_inv is not None
                and self.covariance_inv.flags.writeable
                and self.covariance_inv.dtype == P_cand.dtype
                and self.covariance_inv.shape == P_cand.shape
            ):
                np.copyto(self.covariance_inv, P_cand)
            else:
                self.covariance_inv = P_cand
            if (
                self.cross_covariance is not None
                and self.cross_covariance.flags.writeable
                and self.cross_covariance.dtype == B_cand.dtype
                and self.cross_covariance.shape == B_cand.shape
            ):
                np.copyto(self.cross_covariance, B_cand)
            else:
                self.cross_covariance = B_cand

            # Update live cold-start exemplar bank if active
            if not self.hierarchical and isinstance(self.field_def, ChoiceField):
                if self._exemplar_bank is not None:
                    target_k = int(np.argmax(y))
                    if 0 <= target_k < K and float(y[target_k]) > 0.0:
                        if K <= 8:
                            self._update_exemplar_bank_entry(
                                x[:D],
                                target_k,
                                prompt=prompt,
                                blend_rate=(0.35 if preserve_calibration else 0.28) * eff_reward_scale,
                                attenuate_competitors=(eff_reward_scale >= 0.5),
                                concept_embedding=ce_arr,
                            )
                        elif eff_reward_scale >= 0.5 and isinstance(self.projector, DeterministicSemanticProjector):
                            if self._online_shots_p is None or getattr(self, "_online_shots_are_pseudo", False):
                                self._online_shots_p = [[] for _ in range(K)]
                                self._online_shots_c = [[] for _ in range(K)]
                                self._online_shots_are_pseudo = False
                            self._shot_centroid_cache = None
                            xp_u = _center_and_normalize_f32_safe(x[:D])
                            if xp_u is not None:
                                grp_p = self._online_shots_p[target_k]
                                grp_p.append(xp_u)
                                del grp_p[:-MAX_ONLINE_SHOTS_PER_CLASS]
                                self._shots_p_raw = None
                                self._shots_p_row_ids = ()
                            if (ce_arr is not None or prompt is not None) and self._exemplar_projector is not None:
                                xc = (
                                    ce_arr
                                    if ce_arr is not None
                                    else self._exemplar_projector._project_concept_aware(prompt or "")
                                )
                                xc_u = _center_and_normalize_f32_safe(xc)
                                if xc_u is not None:
                                    grp_c = self._online_shots_c[target_k]
                                    grp_c.append(xc_u)
                                    del grp_c[:-MAX_ONLINE_SHOTS_PER_CLASS]
                                    self._shots_c_raw = None
                                    self._shots_c_row_ids = ()

            if new_cw_h is not None:
                self.coarse_weights = new_cw_h
            if new_fw_h is not None:
                self.fine_weights = new_fw_h

            # Atomic commit (preserve _exemplar_bank across online updates)
            self.set_weights(new_W_f32, new_b_f32, clear_exemplar_bank=False)
        except BaseException:
            self._restore_state(snap)
            raise
        return (time.perf_counter() - t0) * 1000.0

    def evaluate_logits(self, logits: np.ndarray) -> RawFieldEvaluation:
        """Constructs a RawFieldEvaluation from precomputed logits."""
        logits_chk = _assert_real_numeric_array_like(logits, "logits")
        logits = np.asarray(logits_chk, dtype=np.float64).flatten()
        if isinstance(self.field_def, (ChoiceField, MultiChoiceField)):
            if logits_chk.ndim == 0 or logits_chk.ndim > 2 or (logits_chk.ndim == 2 and logits_chk.shape[0] != 1):
                raise ValueError(
                    f"logits for {self.field_def.name!r} must be a 1D vector, got shape {logits_chk.shape}"
                )
            expected_len = len(self.field_def.options)
            if logits.shape[0] != expected_len:
                raise ValueError(
                    f"logits length {logits.shape[0]} for {self.field_def.name!r} does not match expected {expected_len}"
                )
        elif isinstance(self.field_def, (BooleanField, ScoreField)):
            if logits_chk.ndim == 0 or logits_chk.ndim > 2 or (logits_chk.ndim == 2 and logits_chk.shape[0] != 1):
                raise ValueError(
                    f"logits for {self.field_def.name!r} must be a 1D vector, got shape {logits_chk.shape}"
                )
            if logits.shape[0] not in (1, 2):
                raise ValueError(
                    f"logits length {logits.shape[0]} for {self.field_def.name!r} must be 1 or 2"
                )
        with np.errstate(over="ignore", invalid="ignore"):
            if isinstance(self.field_def, ChoiceField):
                scaled_logits = logits / 0.25
                probs = _stable_softmax(scaled_logits, temperature=1.0)
                best_idx = int(np.argmax(probs))
                selected = self.field_def.options[best_idx]
                conf = float(probs[best_idx])
                return RawFieldEvaluation(
                    field_name=self.field_def.name,
                    field_type=self.field_def.field_type,
                    logits=scaled_logits,
                    raw_probabilities=probs,
                    options=self.field_def.options,
                    selected_value=selected,
                    confidence=conf,
                )

            elif isinstance(self.field_def, BooleanField):
                prob = float(_stable_sigmoid(logits, temperature=0.25)[0])
                val = bool(prob >= self.field_def.threshold)
                conf = prob if val else (1.0 - prob)
                scaled_z = float(logits[0] / 0.25)
                two_class_logits = np.array([-scaled_z / 2.0, scaled_z / 2.0], dtype=np.float64)
                return RawFieldEvaluation(
                    field_name=self.field_def.name,
                    field_type=self.field_def.field_type,
                    logits=two_class_logits,
                    raw_probabilities=np.array([1.0 - prob, prob], dtype=np.float64),
                    options=("False", "True"),
                    selected_value=val,
                    confidence=conf,
                )

            elif isinstance(self.field_def, MultiChoiceField):
                scaled_logits = logits / 0.25
                probs = _stable_sigmoid(scaled_logits, temperature=1.0)
                selected = tuple(
                    self.field_def.options[i]
                    for i, p in enumerate(probs)
                    if p >= self.field_def.threshold
                )
                conf = float(np.mean([max(p, 1.0 - p) for p in probs])) if len(probs) > 0 else 1.0
                return RawFieldEvaluation(
                    field_name=self.field_def.name,
                    field_type=self.field_def.field_type,
                    logits=scaled_logits,
                    raw_probabilities=probs,
                    options=self.field_def.options,
                    selected_value=selected,
                    confidence=conf,
                )

            elif isinstance(self.field_def, ScoreField):
                scaled_logits = logits / 0.25
                prob = float(_stable_sigmoid(scaled_logits, temperature=1.0)[0])
                val = _score_from_unit_prob(prob, self.field_def.min_value, self.field_def.max_value)
                return RawFieldEvaluation(
                    field_name=self.field_def.name,
                    field_type=self.field_def.field_type,
                    logits=scaled_logits,
                    raw_probabilities=np.array([prob], dtype=np.float64),
                    options=(),
                    selected_value=float(val),
                    confidence=float(max(prob, 1.0 - prob)),
                )

        raise TypeError(f"Unknown field type: {self.field_def}")

    def _shot_centroid_matrices(self) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
        """Per-class centroids of the online shots and the shot count, or None without shots.

        The matrices depend only on the stored shots, so they are computed once and
        reused until a shot is added, dropped, or the lists are replaced.
        """
        shots_p = self._online_shots_p
        if shots_p is None:
            return None
        shots_c = self._online_shots_c
        K_cls = self.weights.shape[0]
        D_dim = self.dimension
        lens_p = tuple(map(len, shots_p))
        lens_c = tuple(map(len, shots_c)) if shots_c is not None else None
        cached = self._shot_centroid_cache
        if (
            cached is not None
            and cached[0] is shots_p
            and cached[1] == lens_p
            and cached[2] is shots_c
            and cached[3] == lens_c
            and cached[4] == (K_cls, D_dim)
        ):
            return cached[5]

        all_p = [v for k in range(K_cls) for v in shots_p[k]]
        all_c = [v for k in range(K_cls) for v in shots_c[k]] if shots_c is not None else []
        result: Optional[Tuple[np.ndarray, np.ndarray, int]] = None
        if all_p:
            mu_p = np.mean(all_p, axis=0)
            mu_c = np.mean(all_c, axis=0) if all_c else np.zeros(D_dim, dtype=np.float32)
            W_shot_p = np.zeros((K_cls, D_dim), dtype=np.float32)
            W_shot_c = np.zeros((K_cls, D_dim), dtype=np.float32)
            for k in range(K_cls):
                if shots_p[k]:
                    cp = np.mean(shots_p[k], axis=0) - mu_p
                    np_n = float(np.linalg.norm(cp))
                    if np_n > 1e-12:
                        W_shot_p[k] = (cp / np_n).astype(np.float32)
                if shots_c is not None and shots_c[k]:
                    cc = np.mean(shots_c[k], axis=0) - mu_c
                    nc_n = float(np.linalg.norm(cc))
                    if nc_n > 1e-12:
                        W_shot_c[k] = (cc / nc_n).astype(np.float32)
            W_shot_p.setflags(write=False)
            W_shot_c.setflags(write=False)
            result = (W_shot_p, W_shot_c, len(all_p))
        self._shot_centroid_cache = (shots_p, lens_p, shots_c, lens_c, (K_cls, D_dim), result)
        return result

    def compute_logits(
        self,
        embedding: np.ndarray,
        prompts: Optional[Union[str, Sequence[str]]] = None,
        *,
        concept_embedding: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute raw logits (including two-stage coarse-to-fine routing when active)."""
        is_scalar_head = isinstance(self.field_def, (BooleanField, ScoreField))
        w_cur = _coerce_inference_array_f32_or_f64(
            self.weights, "Head weights", active_first_only=is_scalar_head
        )
        b_cur = _coerce_inference_array_f32_or_f64(
            self.biases, "Head biases", active_first_only=is_scalar_head
        )
        _validate_head_weight_bias_shapes(
            self.field_def,
            w_cur,
            b_cur,
            self.dimension,
            getattr(self.field_def, "name", ""),
        )
        _validate_2d_layout_cloneable(w_cur, np.dtype(w_cur.dtype))
        if isinstance(embedding, np.ndarray) and embedding.dtype == np.float32:
            emb = embedding
        else:
            raw_emb = _assert_real_numeric_array_like(embedding, "embedding")
            with np.errstate(over="ignore", invalid="ignore"):
                emb = np.asarray(raw_emb, dtype=np.float32)
        single = emb.ndim == 1
        if single:
            emb = emb.reshape(1, -1)

        if (
            self.backend == "mlx"
            and HAS_MLX
            and mx is not None
            and self.mx_weights is not None
            and not self.hierarchical
            and self._exemplar_bank is None
        ):
            mx_emb = mx.array(emb)
            mx_logits = mx.matmul(mx_emb, mx.transpose(self.mx_weights)) + self.mx_biases
            mx.eval(mx_logits)
            logits = np.array(mx_logits)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                logits = emb @ w_cur.T + b_cur
                if self._exemplar_bank is not None and not self.hierarchical:
                    w_cons, sub_banks = self._exemplar_bank
                    if concept_embedding is not None:
                        if isinstance(concept_embedding, np.ndarray) and concept_embedding.dtype == np.float32:
                            c_emb = concept_embedding
                        else:
                            raw_c_emb = _assert_real_numeric_array_like(concept_embedding, "concept_embedding")
                            c_emb = np.asarray(raw_c_emb, dtype=np.float32)
                        if c_emb.ndim == 1:
                            c_emb = c_emb.reshape(1, -1)
                    elif prompts is not None and self._exemplar_projector is not None:
                        if isinstance(prompts, str):
                            c_emb = self._exemplar_projector._project_concept_aware(prompts).reshape(1, -1)
                        else:
                            c_emb = np.stack(
                                [self._exemplar_projector._project_concept_aware(str(p)) for p in prompts],
                                axis=0,
                            ).astype(np.float32)
                    else:
                        c_emb = emb
                    cons_logits = c_emb @ w_cons.T
                    max_ex = np.zeros_like(logits)
                    for k, bank in enumerate(sub_banks):
                        if bank.size > 0:
                            max_ex[:, k] = np.max(c_emb @ bank.T, axis=1)
                    w0_logits = (
                        emb @ self._initial_weights.T
                        if self._online_shots_p is not None and self._initial_weights is not None
                        else logits
                    )
                    base_logits = (0.20 * w0_logits + 0.40 * cons_logits + 0.60 * max_ex).astype(np.float32)
                    if self._online_shots_p is not None and self.weights.shape[0] > 8:
                        shot_state = self._shot_centroid_matrices()
                        if shot_state is not None:
                            W_shot_p, W_shot_c, n_shots = shot_state
                            shot_logits = 0.55 * (emb @ W_shot_p.T) + 0.45 * (c_emb @ W_shot_c.T)
                            avg_shots = float(n_shots) / float(max(1, self.weights.shape[0]))
                            alpha = min(0.65, 0.28 * avg_shots / (1.0 + 0.25 * avg_shots))
                            base_logits = ((1.0 - alpha) * base_logits + alpha * shot_logits).astype(np.float32)
                    logits = base_logits
                elif not isinstance(self.field_def, BooleanField) and self.hierarchical:
                    if self.coarse_weights is None or self.coarse_biases is None:
                        raise ValueError("Hierarchical head missing coarse_weights/coarse_biases")
                    logits = _compute_hierarchical_logits_np(
                        emb,
                        logits,
                        self.coarse_weights,
                        self.coarse_biases,
                        self.cluster_assignments,
                        self.fine_weights,
                        self.fine_biases,
                    )

        return logits.flatten() if single else logits

    def forward(
        self,
        embedding: np.ndarray,
        prompt: Optional[str] = None,
        *,
        concept_embedding: Optional[np.ndarray] = None,
    ) -> RawFieldEvaluation:
        """Projects dense embedding into logits and raw probabilities."""
        logits = self.compute_logits(embedding, prompts=prompt, concept_embedding=concept_embedding)
        return self.evaluate_logits(logits)


class SystemOneModel:
    """Complete non-autoregressive decision model executing single-pass schema evaluation.

    Encodes input text into a high-dimensional dense representation and routes it
    through calibrated multi-task decision heads.
    Supports Apple Silicon Metal (MLX) GPU execution and optimized NumPy BLAS.
    """

    def __init__(
        self,
        schema: Union[DecisionSchema, Type[DecisionSchema]],
        *,
        dimension: int = 384,
        backend: str = "auto",
        projector: Optional[Any] = None,
        contrastive_whitening: bool = True,
        forgetting_factor: float = 0.995,
        recency_weighted: bool = False,
    ) -> None:
        if isinstance(schema, type) and issubclass(schema, DecisionSchema):
            self.schema: DecisionSchema = schema()
        elif isinstance(schema, DecisionSchema):
            self.schema = schema
        else:
            raise TypeError(f"Expected DecisionSchema subclass or instance, got {type(schema).__name__}")

        self.dimension = dimension
        self.backend = self._resolve_backend(backend)
        self.contrastive_whitening = contrastive_whitening
        self.forgetting_factor = _validate_forgetting_factor(forgetting_factor)
        self.recency_weighted = bool(recency_weighted)
        if projector is not None:
            self.projector = projector
            if hasattr(projector, "dimension"):
                self.dimension = projector.dimension
        else:
            self.projector = DeterministicSemanticProjector(
                dimension=self.dimension,
                recency_weighted=self.recency_weighted,
            )

        self.telemetry_projector = TelemetryProjector(embedding_dim=self.dimension)

        self.heads: Dict[str, DecisionFieldHead] = {
            name: DecisionFieldHead(
                f,
                dimension=self.dimension,
                backend=self.backend,
                projector=self.projector,
                contrastive_whitening=self.contrastive_whitening,
                forgetting_factor=self.forgetting_factor,
            )
            for name, f in self.schema.fields.items()
        }

        self._lock = threading.RLock()

        # Pre-warm backend kernels (e.g. Metal GPU JIT shader pipeline compilation)
        if self.backend == "mlx" and HAS_MLX and mx is not None:
            dummy_emb = np.zeros((1, self.dimension), dtype=np.float32)
            for head in self.heads.values():
                head.forward(dummy_emb)

    def _resolve_backend(self, backend: str) -> str:
        if backend == "auto":
            return "mlx" if HAS_MLX else "numpy"
        if backend == "mlx":
            if not HAS_MLX:
                raise RuntimeError("MLX requested but mlx is not installed on this system")
            return "mlx"
        return "numpy"

    def _encode_with_norm(
        self,
        prompt: str,
        telemetry: Optional[Any] = None,
        recency_weighted: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Optional[float]]:
        if not isinstance(prompt, str):
            raise TypeError(f"Prompt must be a string, got {type(prompt).__name__}")
        use_recency = self.recency_weighted if recency_weighted is None else bool(recency_weighted)
        raw_norm: Optional[float] = None
        pwn_fn = getattr(self.projector, "project_with_norm", None)
        proj_fn = getattr(self.projector, "project", None)
        pwn_rw = _accepts_recency_weighted(pwn_fn)
        proj_rw = _accepts_recency_weighted(proj_fn)
        if callable(pwn_fn) and telemetry is None and (pwn_rw or not proj_rw):
            emb, raw_norm = (
                pwn_fn(prompt, recency_weighted=use_recency) if pwn_rw else pwn_fn(prompt)
            )
        elif callable(proj_fn):
            emb = proj_fn(prompt, recency_weighted=use_recency) if proj_rw else proj_fn(prompt)
            if callable(pwn_fn) and telemetry is None:
                _, raw_norm = pwn_fn(prompt)
        else:
            emb = self.projector(prompt)
        emb = _normalize_raw_projection(emb, self.dimension, zero_unit0=False)
        if telemetry is not None:
            emb = self.telemetry_projector.fuse(emb, telemetry)
        return emb, raw_norm

    def encode(
        self,
        prompt: str,
        telemetry: Optional[Any] = None,
        recency_weighted: Optional[bool] = None,
    ) -> np.ndarray:
        """Encodes prompt into a normalized dense embedding vector, fusing continuous telemetry if present."""
        return self._encode_with_norm(prompt, telemetry=telemetry, recency_weighted=recency_weighted)[0]

    def encode_batch(
        self,
        prompts: Sequence[str],
        telemetry: Optional[Sequence[Any]] = None,
        recency_weighted: Optional[bool] = None,
    ) -> np.ndarray:
        """Encodes a sequence of prompts (and optional telemetry) into normalized dense embedding vectors."""
        if prompts is None:
            raise TypeError("prompts must be a sequence of strings, got None")
        if not hasattr(prompts, "__iter__"):
            raise TypeError(f"prompts must be a sequence of strings, got {type(prompts).__name__}")
        if len(prompts) == 0:
            return np.empty((0, self.dimension), dtype=np.float32)
        for idx, p in enumerate(prompts):
            if not isinstance(p, str):
                raise TypeError(f"All elements in prompts must be strings, got {type(p).__name__} at index {idx}")
        use_recency = self.recency_weighted if recency_weighted is None else bool(recency_weighted)
        if telemetry is not None and len(telemetry) == len(prompts):
            return np.stack([self.encode(p, telemetry[i], recency_weighted=use_recency) for i, p in enumerate(prompts)], axis=0).astype(np.float32)
        return np.stack([self.encode(p, recency_weighted=use_recency) for p in prompts], axis=0).astype(np.float32)

    def forward_single(
        self,
        prompt: str,
        telemetry: Optional[Any] = None,
        embedding: Optional[np.ndarray] = None,
        recency_weighted: Optional[bool] = None,
        *,
        concept_embedding: Optional[np.ndarray] = None,
        use_cache: Optional[bool] = None,
    ) -> ModelInferenceResult:
        """Executes a single non-autoregressive forward pass over the schema."""
        _ = use_cache
        start_t = time.perf_counter()
        use_recency = self.recency_weighted if recency_weighted is None else bool(recency_weighted)
        raw_norm: Optional[float] = None
        c_emb: Optional[np.ndarray] = (
            _assert_real_numeric_array_like(concept_embedding, "concept_embedding")
            if concept_embedding is not None
            else None
        )
        if embedding is not None:
            raw_emb = _assert_real_numeric_array_like(embedding, "embedding")
            with np.errstate(over="ignore", invalid="ignore"):
                emb = np.asarray(raw_emb, dtype=np.float32).flatten()
            if emb.shape[0] != self.dimension:
                raise ValueError(
                    f"embedding dimension mismatch: expected {self.dimension}, got {emb.shape[0]}"
                )
        elif (
            telemetry is None
            and type(self.projector) is DeterministicSemanticProjector
            and any(h._exemplar_bank is not None and not h.hierarchical for h in self.heads.values())
        ):
            if not isinstance(prompt, str):
                raise TypeError(f"Prompt must be a string, got {type(prompt).__name__}")
            emb_raw, c_emb = self.projector.project_both(
                prompt,
                recency_weighted=use_recency,
                need_base=True,
                need_concept=True,
            )
            assert emb_raw is not None
            emb = _normalize_raw_projection(emb_raw, self.dimension, zero_unit0=False)
        else:
            emb, raw_norm = self._encode_with_norm(prompt, telemetry=telemetry, recency_weighted=use_recency)

        field_results: Dict[str, RawFieldEvaluation] = {}
        prompt_for_head = prompt if embedding is None else None
        for name, head in self.heads.items():
            field_results[name] = head.forward(emb, prompt=prompt_for_head, concept_embedding=c_emb)

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        return ModelInferenceResult(
            prompt=prompt,
            embedding=emb,
            fields=field_results,
            inference_latency_ms=elapsed_ms,
            raw_norm=raw_norm,
        )

    def evaluate(
        self,
        prompt: str,
        telemetry: Optional[Any] = None,
        embedding: Optional[np.ndarray] = None,
        recency_weighted: Optional[bool] = None,
        *,
        use_cache: Optional[bool] = None,
    ) -> ModelInferenceResult:
        """Alias for forward_single with optional continuous telemetry vector and precomputed embedding."""
        return self.forward_single(
            prompt,
            telemetry=telemetry,
            embedding=embedding,
            recency_weighted=recency_weighted,
            use_cache=use_cache,
        )

    def learn_from_tier2(
        self,
        prompt: str,
        target: Union[Mapping[str, Any], Any],
        telemetry: Optional[Any] = None,
        embedding: Optional[np.ndarray] = None,
        forgetting_factor: Optional[float] = None,
        recency_weighted: Optional[bool] = None,
        preserve_calibration: bool = False,
        *,
        reward_scale: float = 1.0,
        concept_embedding: Optional[np.ndarray] = None,
        allow_prompt_for_head: bool = False,
    ) -> Dict[str, Any]:
        """Closed-form rank-1 Sherman-Morrison online update on the metal (<0.1ms)."""
        with self._lock:
            target_dict = self.schema.validate_lesson(target, allow_unknown=True)
            eff_ff = _validate_forgetting_factor(
                forgetting_factor if forgetting_factor is not None else self.forgetting_factor
            )
            _validate_real_scalar(reward_scale, "reward_scale")
            t0 = time.perf_counter()
            c_emb = concept_embedding
            needs_concept = any(
                f_name in self.heads
                and self.heads[f_name]._exemplar_bank is not None
                and not self.heads[f_name].hierarchical
                for f_name in target_dict
            )
            if embedding is not None:
                emb = _coerce_real_1d_f32(embedding, "embedding")
            elif (
                needs_concept
                and telemetry is None
                and type(self.projector) is DeterministicSemanticProjector
                and isinstance(prompt, str)
                and prompt.strip()
            ):
                use_recency = self.recency_weighted if recency_weighted is None else bool(recency_weighted)
                emb_raw, c_emb = self.projector.project_both(
                    prompt,
                    recency_weighted=use_recency,
                    need_base=True,
                    need_concept=True,
                )
                assert emb_raw is not None
                norm = np.linalg.norm(emb_raw)
                emb = (emb_raw / norm).astype(np.float32) if norm > 0 else emb_raw
            else:
                emb = self.encode(prompt, telemetry=telemetry, recency_weighted=recency_weighted)
            if len(emb) != self.dimension:
                raise ValueError(f"Expected embedding of length {self.dimension}, got {len(emb)}")
            if not np.all(np.isfinite(emb)):
                raise ValueError("embedding contains NaN or Inf non-finite values")
            x_aug = np.append(emb, 1.0).astype(np.float32)

            updated_fields: List[str] = []
            update_durations_ms: List[float] = []
            prompt_for_head = (
                prompt
                if ((embedding is None or allow_prompt_for_head) and isinstance(prompt, str) and prompt.strip())
                else None
            )

            head_snaps = {
                f_name: self.heads[f_name]._snapshot_state()
                for f_name in target_dict
                if f_name in self.heads and hasattr(self.heads[f_name], "_snapshot_state")
            }
            try:
                for f_name, target_val in target_dict.items():
                    if f_name in self.heads:
                        head = self.heads[f_name]
                        y_target = head.format_target_vector(target_val)
                        dt = head.online_update(
                            x_aug,
                            y_target,
                            forgetting_factor=eff_ff,
                            prompt=prompt_for_head,
                            preserve_calibration=preserve_calibration,
                            reward_scale=reward_scale,
                            concept_embedding=c_emb,
                        )
                        update_durations_ms.append(dt)
                        updated_fields.append(f_name)
            except BaseException:
                for snap_head_name, snap in head_snaps.items():
                    self.heads[snap_head_name]._restore_state(snap)
                raise

            rank1_ms = float(sum(update_durations_ms)) if update_durations_ms else 0.0
            total_ms = (time.perf_counter() - t0) * 1000.0

            return {
                "status": "updated",
                "update_latency_ms": round(rank1_ms, 4),
                "total_latency_ms": round(total_ms, 4),
                "updated_fields": updated_fields,
            }

    def adapt_zero_shot(
        self,
        prompts: Union[str, Sequence[str]],
        *,
        telemetry: Optional[Sequence[Any]] = None,
        margin_threshold: float = 0.18,
        learning_rate: float = 0.25,
        recency_weighted: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Unsupervised test-time zero-shot prototype and exemplar adaptation across schema heads."""
        margin_th_f = _validate_real_scalar(margin_threshold, "margin_threshold")
        lr_f = _validate_real_scalar(learning_rate, "learning_rate")
        with self._lock:
            t0 = time.perf_counter()
            if isinstance(prompts, str):
                prompt_seq: Sequence[str] = [prompts]
            else:
                prompt_seq = list(prompts)
            if len(prompt_seq) == 0:
                return {"status": "no_op", "adapted_fields": {}, "adapted_samples": 0, "latency_ms": 0.0}

            embs = self.encode_batch(prompt_seq, telemetry=telemetry, recency_weighted=recency_weighted)
            adapted_fields: Dict[str, Any] = {}
            total_adapted = 0
            for f_name, head in self.heads.items():
                if hasattr(head, "adapt_zero_shot"):
                    info = head.adapt_zero_shot(
                        embs,
                        prompts=prompt_seq,
                        margin_threshold=margin_threshold,
                        learning_rate=learning_rate,
                    )
                    if info.get("adapted_samples", 0) > 0:
                        adapted_fields[f_name] = info
                        total_adapted = max(total_adapted, int(info["adapted_samples"]))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "status": "adapted" if adapted_fields else "no_op",
                "adapted_fields": adapted_fields,
                "adapted_samples": total_adapted,
                "latency_ms": round(elapsed_ms, 4),
            }

    # Cognitive dual-process and execution pipeline aliases
    learn_from_system2 = learn_from_tier2
    learn_from_tier3 = learn_from_tier2

    def learn(
        self,
        prompt: str,
        target: Union[Mapping[str, Any], Any] = None,
        telemetry: Optional[Any] = None,
        embedding: Optional[np.ndarray] = None,
        forgetting_factor: Optional[float] = None,
        recency_weighted: Optional[bool] = None,
        *,
        preserve_calibration: bool = True,
        outcome: Optional[Any] = None,
        reward: Optional[float] = None,
    ) -> Dict[str, Any]:
        """First-class online teaching method that preserves calibration by default."""
        if forgetting_factor is not None:
            _validate_forgetting_factor(forgetting_factor)
        eff_ff = forgetting_factor
        eff_reward_scale = 1.0
        if reward is not None:
            r_val = _validate_real_scalar(reward, "reward")
            if r_val <= 0.0:
                skipped: Dict[str, Any] = {
                    "status": "skipped_non_positive_reward",
                    "update_latency_ms": 0.0,
                    "total_latency_ms": 0.0,
                    "updated_fields": [],
                    "reward": r_val,
                }
                if outcome is not None:
                    skipped["outcome_recorded"] = True
                return skipped
            eff_reward_scale = float(np.clip(r_val, 0.0, 1.0))
            if r_val != 1.0:
                base_ff = _validate_forgetting_factor(
                    forgetting_factor if forgetting_factor is not None else self.forgetting_factor
                )
                eff_ff = float(np.clip(1.0 - (1.0 - base_ff) * min(r_val, 2.0), 0.5, 1.0))

        resolved_target = target
        if resolved_target is None and outcome is not None:
            if (
                isinstance(outcome, Mapping)
                and "target" in outcome
                and not (set(outcome.keys()) & set(self.schema.fields.keys()))
            ):
                resolved_target = outcome["target"]
            else:
                resolved_target = outcome
        if resolved_target is None:
            raise ValueError("learn() requires a target label/mapping or outcome")
        resolved_target = self.schema.validate_lesson(resolved_target)

        res = self.learn_from_tier2(
            prompt,
            resolved_target,
            telemetry=telemetry,
            embedding=embedding,
            forgetting_factor=eff_ff,
            recency_weighted=recency_weighted,
            preserve_calibration=preserve_calibration,
            reward_scale=eff_reward_scale,
        )
        if outcome is not None:
            res["outcome_recorded"] = True
        if reward is not None:
            res["reward"] = float(reward)
        return res

    def learn_from_outcome(
        self,
        prompt: str,
        target: Union[Mapping[str, Any], Any] = None,
        telemetry: Optional[Any] = None,
        embedding: Optional[np.ndarray] = None,
        forgetting_factor: Optional[float] = None,
        recency_weighted: Optional[bool] = None,
        *,
        preserve_calibration: bool = True,
        outcome: Optional[Any] = None,
        reward: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Online teaching from application context, user actions, or business outcomes."""
        return self.learn(
            prompt,
            target,
            telemetry=telemetry,
            embedding=embedding,
            forgetting_factor=forgetting_factor,
            recency_weighted=recency_weighted,
            preserve_calibration=preserve_calibration,
            outcome=outcome,
            reward=reward,
        )

    def forward_batch(
        self,
        prompts: Sequence[str],
        telemetry: Optional[Sequence[Any]] = None,
        recency_weighted: Optional[bool] = None,
    ) -> List[ModelInferenceResult]:
        """Batched forward pass over multiple inputs with Metal GPU and NumPy BLAS optimization."""
        if prompts is None:
            raise TypeError("prompts must be a sequence of strings, got None")
        if not hasattr(prompts, "__iter__"):
            raise TypeError(f"prompts must be a sequence of strings, got {type(prompts).__name__}")
        if len(prompts) == 0:
            return []

        start_t = time.perf_counter()
        use_recency = self.recency_weighted if recency_weighted is None else bool(recency_weighted)
        embs = self.encode_batch(prompts, telemetry=telemetry, recency_weighted=use_recency)

        head_logits: Dict[str, np.ndarray] = {}
        for name, head in self.heads.items():
            head_logits[name] = head.compute_logits(embs, prompts=prompts)

        total_elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        per_sample_latency = total_elapsed_ms / len(prompts)

        results: List[ModelInferenceResult] = []
        for i, p in enumerate(prompts):
            f_res: Dict[str, RawFieldEvaluation] = {}
            for name, head in self.heads.items():
                f_res[name] = head.evaluate_logits(head_logits[name][i])
            results.append(
                ModelInferenceResult(
                    prompt=p,
                    embedding=embs[i],
                    fields=f_res,
                    inference_latency_ms=per_sample_latency,
                )
            )
        return results


def _fast_deterministic_project(
    proj: DeterministicSemanticProjector,
    text: str,
    recency_weighted: Optional[bool] = None,
) -> np.ndarray:
    """Bit-equivalent single-pass projection for DeterministicSemanticProjector."""
    return proj.project(text, recency_weighted=recency_weighted)


_VALID_PACKED_STORAGE_MODES = ("float32", "float16", "float16_upcast")


class PackedMultiQuestionKernel:
    """Contiguous multi-head kernel packing Choice, Boolean, and Score heads into one GEMM/GEMV."""

    def __init__(
        self,
        *,
        projector: Any,
        dimension: int,
        strict_mode: bool,
        alpha: float,
        enable_margin_gating: bool,
        margin_threshold: Optional[float],
        recency_weighted: bool,
        W_packed: np.ndarray,
        b_packed: np.ndarray,
        choice_names: Tuple[str, ...],
        c_options: Tuple[Tuple[str, ...], ...],
        c_K: np.ndarray,
        c_offsets: np.ndarray,
        c_seg_idx: np.ndarray,
        c_qhat: np.ndarray,
        c_is_cal: np.ndarray,
        c_is_lac: np.ndarray,
        c_eff_m: np.ndarray,
        c_gamma: np.ndarray,
        c_tau0: np.ndarray,
        bool_names: Tuple[str, ...],
        b_thresh: np.ndarray,
        b_qhat: np.ndarray,
        b_is_cal: np.ndarray,
        b_is_lac: np.ndarray,
        b_eff_m: np.ndarray,
        b_gamma: np.ndarray,
        b_tau0: np.ndarray,
        score_names: Tuple[str, ...],
        s_min: np.ndarray,
        s_range: np.ndarray,
        s_norm_margin: np.ndarray,
        s_raw_scale: np.ndarray,
        s_is_cal: np.ndarray,
        storage_mode: str = "float32",
        c_escalate: Optional[np.ndarray] = None,
        b_escalate: Optional[np.ndarray] = None,
        s_escalate: Optional[np.ndarray] = None,
        learned_overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
        model_learned_overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
        c_temp: Optional[np.ndarray] = None,
        c_adj_div_temp: Optional[Tuple[np.ndarray, ...]] = None,
        c_zero_head: Optional[np.ndarray] = None,
        b_temp: Optional[np.ndarray] = None,
        b_adj_div_temp: Optional[np.ndarray] = None,
        b_zero_head: Optional[np.ndarray] = None,
        s_zero_head: Optional[np.ndarray] = None,
        c_adj: Optional[Tuple[np.ndarray, ...]] = None,
        b_adj0: Optional[np.ndarray] = None,
        b_adj1: Optional[np.ndarray] = None,
        c_raw_w: Optional[Tuple[np.ndarray, ...]] = None,
        c_raw_b: Optional[Tuple[np.ndarray, ...]] = None,
        b_raw_w: Optional[Tuple[np.ndarray, ...]] = None,
        b_raw_b: Optional[Tuple[np.ndarray, ...]] = None,
        s_raw_w: Optional[Tuple[np.ndarray, ...]] = None,
        s_raw_b: Optional[Tuple[np.ndarray, ...]] = None,
        s_default: Optional[np.ndarray] = None,
        zero_emb_unit0: bool = False,
        c_k_gt_n: Optional[np.ndarray] = None,
        b_k_gt_n: Optional[np.ndarray] = None,
        s_max: Optional[np.ndarray] = None,
    ) -> None:
        self.projector = projector
        self.dimension = dimension
        self.strict = strict_mode
        self.alpha = alpha
        self.enable_margin_gating = enable_margin_gating
        self.margin_threshold = margin_threshold
        self.recency_weighted = recency_weighted
        self.storage_mode = storage_mode

        self.W_packed = _owned_readonly_array(W_packed)
        self.b_packed = _owned_readonly_array(b_packed)
        self.M_total = int(self.W_packed.shape[1])

        self.choice_names = choice_names
        self.c_options = c_options
        self.c_K = _owned_readonly_array(c_K, dtype=np.int32)
        self.Q_c = len(choice_names)
        self.M_c = int(np.sum(self.c_K)) if self.Q_c else 0
        self.c_offsets = _owned_readonly_array(c_offsets, dtype=np.int32)
        self.c_seg_idx = _owned_readonly_array(c_seg_idx, dtype=np.int32)
        self.c_qhat = _owned_readonly_array(c_qhat, dtype=np.float64)
        self.c_is_cal = _owned_readonly_array(c_is_cal, dtype=bool)
        self.c_is_lac = _owned_readonly_array(c_is_lac, dtype=bool)
        self.c_k_gt_n = _owned_readonly_array(
            c_k_gt_n if c_k_gt_n is not None else np.zeros(self.Q_c, dtype=bool),
            dtype=bool,
        )
        self.c_eff_m = _owned_readonly_array(c_eff_m, dtype=np.float64)
        self.c_gamma = _owned_readonly_array(c_gamma, dtype=np.float64)
        self.c_tau0 = _owned_readonly_array(c_tau0, dtype=np.float64)
        self.c_all_lac = bool(self.Q_c and np.all(self.c_is_lac) and np.all(self.c_is_cal))
        self.c_all_aps_cal = bool(self.Q_c and np.all(~self.c_is_lac) and np.all(self.c_is_cal))
        self.K_max = int(self.c_K.max()) if self.Q_c else 0
        self.c_pad_rows = _owned_readonly_array(
            np.repeat(np.arange(self.Q_c, dtype=np.int32), self.c_K)
            if self.Q_c
            else np.empty(0, dtype=np.int32),
            dtype=np.int32,
        )
        self.c_pad_cols = _owned_readonly_array(
            np.concatenate([np.arange(int(k), dtype=np.int32) for k in self.c_K])
            if self.Q_c
            else np.empty(0, dtype=np.int32),
            dtype=np.int32,
        )
        self.c_conf_floor = _owned_readonly_array(
            (1.0 / np.maximum(1.0, self.c_K)) + self.c_tau0
            if self.Q_c
            else np.empty(0, dtype=np.float64),
            dtype=np.float64,
        )

        self.bool_names = bool_names
        self.Q_b = len(bool_names)
        self.b_thresh = _owned_readonly_array(b_thresh, dtype=np.float64)
        self.b_qhat = _owned_readonly_array(b_qhat, dtype=np.float64)
        self.b_is_cal = _owned_readonly_array(b_is_cal, dtype=bool)
        self.b_is_lac = _owned_readonly_array(b_is_lac, dtype=bool)
        self.b_k_gt_n = _owned_readonly_array(
            b_k_gt_n if b_k_gt_n is not None else np.zeros(self.Q_b, dtype=bool),
            dtype=bool,
        )
        self.b_eff_m = _owned_readonly_array(b_eff_m, dtype=np.float64)
        self.b_gamma = _owned_readonly_array(b_gamma, dtype=np.float64)
        self.b_tau0 = _owned_readonly_array(b_tau0, dtype=np.float64)
        self.b_all_lac = bool(self.Q_b and np.all(self.b_is_lac) and np.all(self.b_is_cal))
        self.b_all_aps_cal = bool(self.Q_b and np.all(~self.b_is_lac) and np.all(self.b_is_cal))
        self.b_conf_floor = _owned_readonly_array(
            0.5 + self.b_tau0 if self.Q_b else np.empty(0, dtype=np.float64),
            dtype=np.float64,
        )

        self.score_names = score_names
        self.Q_s = len(score_names)
        self.s_min = _owned_readonly_array(s_min, dtype=np.float64)
        self.s_range = _owned_readonly_array(s_range, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            eff_s_max = self.s_min + self.s_range if s_max is None else np.asarray(s_max, dtype=np.float64)
        self.s_max = _owned_readonly_array(eff_s_max, dtype=np.float64)
        self.s_default = _owned_readonly_array(
            self.s_min if s_default is None else s_default,
            dtype=np.float64,
        )
        self.s_norm_margin = _owned_readonly_array(s_norm_margin, dtype=np.float64)
        self.s_raw_scale = _owned_readonly_array(s_raw_scale, dtype=np.float64)
        self.s_is_cal = _owned_readonly_array(s_is_cal, dtype=bool)
        self.eff_score_thresh = (
            float(margin_threshold)
            if (enable_margin_gating and margin_threshold is not None)
            else 0.5
        )
        self.c_escalate = _owned_readonly_array(
            np.ones(self.Q_c, dtype=bool)
            if c_escalate is None
            else np.asarray(c_escalate, dtype=bool).reshape(-1),
            dtype=bool,
        )
        self.b_escalate = _owned_readonly_array(
            np.ones(self.Q_b, dtype=bool)
            if b_escalate is None
            else np.asarray(b_escalate, dtype=bool).reshape(-1),
            dtype=bool,
        )
        self.s_escalate = _owned_readonly_array(
            np.ones(self.Q_s, dtype=bool)
            if s_escalate is None
            else np.asarray(s_escalate, dtype=bool).reshape(-1),
            dtype=bool,
        )
        self.c_any_escalate = bool(self.Q_c and np.any(self.c_escalate))
        self.b_any_escalate = bool(self.Q_b and np.any(self.b_escalate))
        self.s_any_escalate = bool(self.Q_s and np.any(self.s_escalate))
        self.any_escalating_field = self.c_any_escalate or self.b_any_escalate or self.s_any_escalate
        from system1.core.text import TfidfProjector

        self.is_tfidf_projector = isinstance(projector, TfidfProjector)
        self.learned_overrides: Dict[str, Dict[str, Any]] = (
            {str(k): dict(v) for k, v in learned_overrides.items()}
            if learned_overrides
            else {}
        )
        self.model_learned_overrides: Dict[str, Dict[str, Any]] = (
            {str(k): dict(v) for k, v in model_learned_overrides.items()}
            if model_learned_overrides
            else {}
        )
        self.c_temp = _owned_readonly_array(
            c_temp if c_temp is not None else np.ones(self.Q_c, dtype=np.float64),
            dtype=np.float64,
        )
        if c_adj is not None:
            self.c_adj: Tuple[np.ndarray, ...] = tuple(
                _owned_readonly_array(np.asarray(arr, dtype=np.float64).reshape(-1), dtype=np.float64)
                for arr in c_adj
            )
            with np.errstate(over="ignore", invalid="ignore"):
                self.c_adj_div_temp = tuple(
                    _owned_readonly_array(arr / float(t), dtype=np.float64)
                    for arr, t in zip(self.c_adj, self.c_temp)
                )
        elif c_adj_div_temp is not None:
            self.c_adj_div_temp = tuple(
                _owned_readonly_array(np.asarray(arr, dtype=np.float64).reshape(-1), dtype=np.float64)
                for arr in c_adj_div_temp
            )
            with np.errstate(over="ignore", invalid="ignore"):
                self.c_adj = tuple(
                    _owned_readonly_array(arr * float(t), dtype=np.float64)
                    for arr, t in zip(self.c_adj_div_temp, self.c_temp)
                )
        else:
            self.c_adj = tuple(
                _owned_readonly_array(np.zeros(int(k), dtype=np.float64), dtype=np.float64)
                for k in self.c_K
            )
            self.c_adj_div_temp = tuple(
                _owned_readonly_array(np.zeros(int(k), dtype=np.float64), dtype=np.float64)
                for k in self.c_K
            )
        self.c_adj_flat = _owned_readonly_array(
            np.concatenate(self.c_adj) if self.Q_c else np.empty(0, dtype=np.float64),
            dtype=np.float64,
        )
        self.c_temp_flat = _owned_readonly_array(
            self.c_temp[self.c_seg_idx] if self.Q_c else np.empty(0, dtype=np.float64),
            dtype=np.float64,
        )
        self.c_zero_head = _owned_readonly_array(
            c_zero_head if c_zero_head is not None else np.zeros(self.Q_c, dtype=bool),
            dtype=bool,
        )
        self.b_temp = _owned_readonly_array(
            b_temp if b_temp is not None else np.ones(self.Q_b, dtype=np.float64),
            dtype=np.float64,
        )
        if b_adj0 is not None and b_adj1 is not None:
            self.b_adj0 = _owned_readonly_array(
                np.asarray(b_adj0, dtype=np.float64).reshape(-1), dtype=np.float64
            )
            self.b_adj1 = _owned_readonly_array(
                np.asarray(b_adj1, dtype=np.float64).reshape(-1), dtype=np.float64
            )
            with np.errstate(over="ignore", invalid="ignore"):
                self.b_adj_div_temp = _owned_readonly_array(
                    (self.b_adj1 - self.b_adj0) / self.b_temp, dtype=np.float64
                )
        elif b_adj_div_temp is not None:
            self.b_adj_div_temp = _owned_readonly_array(
                np.asarray(b_adj_div_temp, dtype=np.float64).reshape(-1), dtype=np.float64
            )
            self.b_adj0 = _owned_readonly_array(
                np.zeros(self.Q_b, dtype=np.float64), dtype=np.float64
            )
            with np.errstate(over="ignore", invalid="ignore"):
                self.b_adj1 = _owned_readonly_array(
                    self.b_adj_div_temp * self.b_temp, dtype=np.float64
                )
        else:
            self.b_adj0 = _owned_readonly_array(
                np.zeros(self.Q_b, dtype=np.float64), dtype=np.float64
            )
            self.b_adj1 = _owned_readonly_array(
                np.zeros(self.Q_b, dtype=np.float64), dtype=np.float64
            )
            self.b_adj_div_temp = _owned_readonly_array(
                np.zeros(self.Q_b, dtype=np.float64), dtype=np.float64
            )
        self.b_zero_head = _owned_readonly_array(
            b_zero_head if b_zero_head is not None else np.zeros(self.Q_b, dtype=bool),
            dtype=bool,
        )
        self.s_zero_head = _owned_readonly_array(
            s_zero_head if s_zero_head is not None else np.zeros(self.Q_s, dtype=bool),
            dtype=bool,
        )
        self.Q_total = self.Q_c + self.Q_b + self.Q_s
        self.zero_emb_unit0 = bool(zero_emb_unit0)
        self._inference_sig: Optional[Tuple[Any, ...]] = None

        def _freeze_raw_tuple(
            seq: Optional[Tuple[np.ndarray, ...]],
        ) -> Tuple[np.ndarray, ...]:
            if not seq:
                return ()
            frozen: List[np.ndarray] = []
            for item in seq:
                arr = np.asarray(item)
                dt = arr.dtype if arr.dtype in (np.float32, np.float64) else np.float32
                frozen.append(_owned_readonly_array(arr, dtype=dt))
            return tuple(frozen)

        self.c_raw_w = _freeze_raw_tuple(c_raw_w)
        self.c_raw_b = _freeze_raw_tuple(c_raw_b)
        self.c_has_raw_f64 = _owned_readonly_array(
            np.array(
                [
                    (i < len(self.c_raw_w) and self.c_raw_w[i].dtype == np.float64)
                    or (i < len(self.c_raw_b) and self.c_raw_b[i].dtype == np.float64)
                    for i in range(self.Q_c)
                ],
                dtype=bool,
            )
            if self.Q_c > 0
            else np.empty(0, dtype=bool),
            dtype=bool,
        )
        self.b_raw_w = _freeze_raw_tuple(b_raw_w)
        self.b_raw_b = _freeze_raw_tuple(b_raw_b)
        self.b_has_raw_f64 = _owned_readonly_array(
            np.array(
                [
                    (i < len(self.b_raw_w) and self.b_raw_w[i].dtype == np.float64)
                    or (i < len(self.b_raw_b) and self.b_raw_b[i].dtype == np.float64)
                    for i in range(self.Q_b)
                ],
                dtype=bool,
            )
            if self.Q_b > 0
            else np.empty(0, dtype=bool),
            dtype=bool,
        )
        self.s_raw_w = _freeze_raw_tuple(s_raw_w)
        self.s_raw_b = _freeze_raw_tuple(s_raw_b)
        self.s_has_raw_f64 = tuple(
            (i < len(self.s_raw_w) and self.s_raw_w[i].dtype == np.float64)
            or (i < len(self.s_raw_b) and self.s_raw_b[i].dtype == np.float64)
            for i in range(self.Q_s)
        )
        self._proj_accepts_recency = _accepts_recency_weighted(getattr(projector, "project", None))
        self._pwn_accepts_recency = _accepts_recency_weighted(getattr(projector, "project_with_norm", None))
        with np.errstate(over="ignore", invalid="ignore"):
            self.c_w_l1_max = _owned_readonly_array(
                np.array(
                    [
                        float(np.max(np.sum(np.abs(np.asarray(w, dtype=np.float64)), axis=1))) if w.size else 0.0
                        for w in self.c_raw_w
                    ],
                    dtype=np.float64,
                )
                if len(self.c_raw_w) == self.Q_c and self.Q_c > 0
                else np.empty(0, dtype=np.float64),
                dtype=np.float64,
            )
            self.c_b_abs_max = _owned_readonly_array(
                np.array(
                    [float(np.max(np.abs(np.asarray(b, dtype=np.float64)))) if b.size else 0.0 for b in self.c_raw_b],
                    dtype=np.float64,
                )
                if len(self.c_raw_b) == self.Q_c and self.Q_c > 0
                else np.empty(0, dtype=np.float64),
                dtype=np.float64,
            )
            self.b_w_l1 = _owned_readonly_array(
                np.array(
                    [float(np.sum(np.abs(np.asarray(w, dtype=np.float64)))) if w.size else 0.0 for w in self.b_raw_w],
                    dtype=np.float64,
                )
                if len(self.b_raw_w) == self.Q_b and self.Q_b > 0
                else np.empty(0, dtype=np.float64),
                dtype=np.float64,
            )
            self.b_b_abs = _owned_readonly_array(
                np.array(
                    [float(np.max(np.abs(np.asarray(b, dtype=np.float64)))) if b.size else 0.0 for b in self.b_raw_b],
                    dtype=np.float64,
                )
                if len(self.b_raw_b) == self.Q_b and self.Q_b > 0
                else np.empty(0, dtype=np.float64),
                dtype=np.float64,
            )

    @classmethod
    def from_engine(
        cls,
        eng: Any,
        *,
        storage_mode: str = "float32",
        alpha: Optional[float] = None,
        strict: Optional[bool] = None,
        margin_threshold: Optional[float] = None,
        relative_odds_ratio: Optional[float] = None,
        confidence_floor_tau0: Optional[float] = None,
        recency_weighted: Optional[bool] = None,
    ) -> "PackedMultiQuestionKernel":
        if storage_mode not in _VALID_PACKED_STORAGE_MODES:
            raise ValueError(
                f"storage_mode must be one of {_VALID_PACKED_STORAGE_MODES}, got {storage_mode!r}"
            )
        eng_lock = getattr(eng, "_lock", None)
        mdl_lock = getattr(getattr(eng, "model", None), "_lock", None)
        with (eng_lock if eng_lock is not None else nullcontext()), (
            mdl_lock if mdl_lock is not None else nullcontext()
        ):
            return cls._from_engine_locked(
                eng,
                storage_mode=storage_mode,
                alpha=alpha,
                strict=strict,
                margin_threshold=margin_threshold,
                relative_odds_ratio=relative_odds_ratio,
                confidence_floor_tau0=confidence_floor_tau0,
                recency_weighted=recency_weighted,
            )

    @classmethod
    def _from_engine_locked(
        cls,
        eng: Any,
        *,
        storage_mode: str = "float32",
        alpha: Optional[float] = None,
        strict: Optional[bool] = None,
        margin_threshold: Optional[float] = None,
        relative_odds_ratio: Optional[float] = None,
        confidence_floor_tau0: Optional[float] = None,
        recency_weighted: Optional[bool] = None,
    ) -> "PackedMultiQuestionKernel":
        _validate_packed_engine_support(eng)
        fields = eng.schema.fields
        model = eng.model
        aci_tracker = getattr(eng, "aci_tracker", None)
        heads = model.heads
        field_heads = getattr(model, "_field_heads", {})
        raw_alpha = (
            (aci_tracker.alpha_t if aci_tracker is not None else eng.default_alpha)
            if alpha is None
            else alpha
        )
        if (
            isinstance(raw_alpha, bool)
            or not isinstance(raw_alpha, (int, float))
            or not math.isfinite(float(raw_alpha))
            or not (0.0 < float(raw_alpha) < 1.0)
        ):
            raise ValueError(f"alpha must be in (0, 1), got {raw_alpha!r}")
        eff_alpha = float(raw_alpha)
        strict_mode = bool(eng.strict_mode if strict is None else strict)
        enable_margin_gating = bool(getattr(eng, "enable_margin_gating", False))
        eng_margin_threshold = eng.margin_threshold if margin_threshold is None else margin_threshold
        eng_rel_odds = getattr(eng, "relative_odds_ratio", None) if relative_odds_ratio is None else relative_odds_ratio
        eng_tau0 = getattr(eng, "confidence_floor_tau0", None) if confidence_floor_tau0 is None else confidence_floor_tau0
        eff_recency = bool(getattr(eng, "recency_weighted", False) if recency_weighted is None else recency_weighted)
        default_ov_rec = bool(getattr(eng, "recency_weighted", False))
        learned_overrides_map: Dict[str, Dict[str, Any]] = {}
        model_overrides_map: Dict[str, Dict[str, Any]] = {}
        has_model_override_eval = hasattr(model, "_build_override_eval")
        for src_obj in (model, eng):
            src_ov = getattr(src_obj, "_learned_prompt_overrides", None)
            src_rec = getattr(src_obj, "_learned_prompt_override_recency", {})
            if isinstance(src_ov, Mapping):
                for p_key, f_map in src_ov.items():
                    if isinstance(p_key, str) and isinstance(f_map, Mapping):
                        rec_flag = src_rec.get(p_key, default_ov_rec) if isinstance(src_rec, Mapping) else default_ov_rec
                        if bool(rec_flag) == eff_recency:
                            learned_overrides_map.setdefault(p_key, {}).update(f_map)
                            if src_obj is model and has_model_override_eval:
                                model_overrides_map.setdefault(p_key, {}).update(f_map)

        def _resolve_gate_params(cp_obj: Any) -> Tuple[float, float, float]:
            if strict_mode or not enable_margin_gating:
                eff_m = 0.0
            elif eng_margin_threshold is not None:
                eff_m = float(eng_margin_threshold)
            elif getattr(cp_obj, "margin_threshold", None) is not None:
                eff_m = float(cp_obj.margin_threshold)
            else:
                eff_m = float(getattr(cp_obj, "calibrated_margin_threshold", 0.0))

            eff_gamma = (
                float(eng_rel_odds)
                if eng_rel_odds is not None
                else float(getattr(cp_obj, "relative_odds_ratio", 1.5))
            )
            eff_tau0 = (
                float(eng_tau0)
                if eng_tau0 is not None
                else float(getattr(cp_obj, "confidence_floor_tau0", 0.15))
            )
            return eff_m, eff_gamma, eff_tau0

        W_cols: List[np.ndarray] = []
        b_cols: List[np.ndarray] = []

        choice_names: List[str] = []
        c_options: List[Tuple[str, ...]] = []
        c_K: List[int] = []
        c_offsets: List[int] = []
        c_seg_idx: List[int] = []
        c_qhat: List[float] = []
        c_is_cal: List[bool] = []
        c_is_lac: List[bool] = []
        c_k_gt_n: List[bool] = []
        c_eff_m: List[float] = []
        c_gamma: List[float] = []
        c_tau0: List[float] = []
        c_escalate: List[bool] = []
        c_temp: List[float] = []
        c_adj: List[np.ndarray] = []
        c_zero_head: List[bool] = []
        c_raw_w: List[np.ndarray] = []
        c_raw_b: List[np.ndarray] = []

        bool_names: List[str] = []
        b_thresh: List[float] = []
        b_qhat: List[float] = []
        b_is_cal: List[bool] = []
        b_is_lac: List[bool] = []
        b_k_gt_n: List[bool] = []
        b_eff_m: List[float] = []
        b_gamma: List[float] = []
        b_tau0: List[float] = []
        b_escalate: List[bool] = []
        b_temp: List[float] = []
        b_adj0: List[float] = []
        b_adj1: List[float] = []
        b_zero_head: List[bool] = []
        b_raw_w: List[np.ndarray] = []
        b_raw_b: List[np.ndarray] = []

        score_names: List[str] = []
        s_min: List[float] = []
        s_max: List[float] = []
        s_range: List[float] = []
        s_default: List[float] = []
        s_norm_margin: List[float] = []
        s_raw_scale: List[float] = []
        s_is_cal: List[bool] = []
        s_escalate: List[bool] = []
        s_zero_head: List[bool] = []
        s_raw_w: List[np.ndarray] = []
        s_raw_b: List[np.ndarray] = []

        def _validate_head(fname: str) -> Any:
            f_def = fields[fname]
            exec_h, meta_h = _resolve_authoritative_head(model, fname)
            candidates = (exec_h,) if (meta_h is None or meta_h is exec_h) else (exec_h, meta_h)
            for cand in candidates:
                if not isinstance(f_def, BooleanField) and getattr(cand, "hierarchical", False):
                    raise ValueError(f"PackedMultiQuestionKernel does not support hierarchical head {fname!r}")
                if getattr(cand, "_exemplar_bank", None) is not None:
                    raise ValueError(f"PackedMultiQuestionKernel does not support exemplar bank on {fname!r}")
                fam_h = float(getattr(cand, "familiarity_threshold", 0.0))
                if not math.isfinite(fam_h) or fam_h > 0.0:
                    raise ValueError(f"PackedMultiQuestionKernel does not support familiarity_threshold on {fname!r}")
                proto_h = float(getattr(cand, "prototype_threshold", 0.0))
                if not math.isfinite(proto_h) or proto_h > 0.0:
                    raise ValueError(f"PackedMultiQuestionKernel does not support prototype_threshold on {fname!r}")
            return exec_h

        def _validate_cp(fname: str) -> Any:
            cp = eng.conformal_predictors[fname]
            if getattr(cp, "mondrian", False) and getattr(cp, "class_calibration_scores", None):
                raise ValueError(f"PackedMultiQuestionKernel does not support Mondrian predictor on {fname!r}")
            if float(getattr(cp, "familiarity_threshold", 0.0)) > 0.0:
                raise ValueError(f"PackedMultiQuestionKernel does not support familiarity_threshold on {fname!r}")
            if float(getattr(cp, "prototype_threshold", 0.0)) > 0.0:
                raise ValueError(f"PackedMultiQuestionKernel does not support prototype_threshold on {fname!r}")
            return cp

        for fname, f_def in fields.items():
            if not isinstance(f_def, (ChoiceField, BooleanField, ScoreField)):
                raise ValueError(
                    f"PackedMultiQuestionKernel does not support field {fname!r} of type {type(f_def).__name__}"
                )

        dim = int(eng.dimension)
        cursor = 0
        for fname, f_def in fields.items():
            if isinstance(f_def, ChoiceField):
                head = _validate_head(fname)
                cp = _validate_cp(fname)
                ci = len(choice_names)
                choice_names.append(fname)
                c_options.append(tuple(f_def.options))
                K = len(f_def.options)
                c_K.append(K)
                cal = eng.calibrators[fname]
                temp = _validate_real_scalar(cal.temperature, f"Calibrator temperature for {fname!r}")
                if not math.isfinite(temp) or temp <= 0.0:
                    raise ValueError(f"Invalid calibrator temperature for {fname!r}: {temp!r}")
                w_coerced = _coerce_inference_array_f32_or_f64(
                    head.weights, f"Choice head {fname!r} weights"
                )
                b_coerced = _coerce_inference_array_f32_or_f64(
                    head.biases, f"Choice head {fname!r} biases"
                )
                raw_w_arr = np.asarray(head.weights)
                raw_b_arr = np.asarray(head.biases)
                if raw_w_arr.ndim != 2 or raw_w_arr.shape != (K, dim) or raw_b_arr.ndim != 1 or raw_b_arr.shape != (K,):
                    raise ValueError(
                        f"Choice head {fname!r} shape mismatch: expected ({K}, {dim}) and ({K},), got {raw_w_arr.shape} and {raw_b_arr.shape}"
                    )
                if raw_w_arr.dtype not in (np.float32, np.float64):
                    raw_w_arr = w_coerced
                if raw_b_arr.dtype not in (np.float32, np.float64):
                    raw_b_arr = b_coerced
                if not (np.all(np.isfinite(raw_w_arr)) and np.all(np.isfinite(raw_b_arr))):
                    raise ValueError(f"Choice head weights for {fname!r} contain non-finite values")
                W = np.asarray(raw_w_arr, dtype=np.float64)
                b = np.asarray(raw_b_arr, dtype=np.float64)
                c_raw_w.append(
                    _owned_readonly_array(
                        raw_w_arr,
                        dtype=raw_w_arr.dtype if raw_w_arr.dtype in (np.float32, np.float64) else np.float32,
                    )
                )
                c_raw_b.append(
                    _owned_readonly_array(
                        raw_b_arr,
                        dtype=raw_b_arr.dtype if raw_b_arr.dtype in (np.float32, np.float64) else np.float32,
                    )
                )
                raw_adj = getattr(cal, "logit_adjustments", None)
                if raw_adj is not None:
                    adj_chk = _assert_real_numeric_array_like(
                        raw_adj, f"Calibrator logit_adjustments for {fname!r}"
                    )
                    adj_vec = np.asarray(adj_chk, dtype=np.float64)
                    if adj_vec.ndim != 1 or adj_vec.shape != (K,) or not np.all(np.isfinite(adj_vec)):
                        raise ValueError(f"Invalid calibrator logit_adjustments for {fname!r}")
                else:
                    adj_vec = np.zeros(K, dtype=np.float64)
                c_temp.append(temp)
                c_adj.append(adj_vec)
                c_zero_head.append(bool(not np.any(raw_w_arr) and not np.any(raw_b_arr)))
                W_cols.append(W.T)
                b_cols.append(b)
                c_offsets.append(cursor)
                c_seg_idx.extend([ci] * K)
                cursor += K

                n_cal = len(cp.calibration_scores)
                cal_ok = bool(cp.is_calibrated and n_cal > 0)
                c_is_cal.append(cal_ok)
                c_is_lac.append(cp.score_method == "lac")
                if cal_ok:
                    k_idx = math.ceil((n_cal + 1) * (1.0 - eff_alpha))
                    c_k_gt_n.append(k_idx > n_cal)
                    c_qhat.append(1.0 if k_idx > n_cal else float(cp.calibration_scores[k_idx - 1]))
                else:
                    c_k_gt_n.append(False)
                    c_qhat.append(1.0 - eff_alpha)
                gm, gg, gt = _resolve_gate_params(cp)
                c_eff_m.append(gm)
                c_gamma.append(gg)
                c_tau0.append(gt)
                c_escalate.append(bool(getattr(f_def, "escalate_on_ambiguity", True)))

        for fname, f_def in fields.items():
            if isinstance(f_def, BooleanField):
                head = _validate_head(fname)
                cp = _validate_cp(fname)
                bool_names.append(fname)
                cal = eng.calibrators[fname]
                temp = _validate_real_scalar(cal.temperature, f"Calibrator temperature for {fname!r}")
                if not math.isfinite(temp) or temp <= 0.0:
                    raise ValueError(f"Invalid calibrator temperature for {fname!r}: {temp!r}")
                w_coerced = _coerce_inference_array_f32_or_f64(
                    head.weights, f"Boolean head {fname!r} weights", active_first_only=True
                )
                b_coerced = _coerce_inference_array_f32_or_f64(
                    head.biases, f"Boolean head {fname!r} biases", active_first_only=True
                )
                raw_w_full = np.asarray(head.weights)
                raw_b_full = np.asarray(head.biases)
                if (
                    raw_w_full.ndim != 2
                    or raw_w_full.shape[0] not in (1, 2)
                    or raw_w_full.shape[1] != dim
                    or raw_b_full.ndim != 1
                    or raw_b_full.shape[0] not in (1, raw_w_full.shape[0])
                ):
                    raise ValueError(
                        f"Boolean head {fname!r} shape mismatch: expected ((1|2), {dim}) and (1|K,), got {raw_w_full.shape} and {raw_b_full.shape}"
                    )
                if raw_w_full.dtype not in (np.float32, np.float64):
                    raw_w_full = w_coerced
                if raw_b_full.dtype not in (np.float32, np.float64):
                    raw_b_full = b_coerced
                raw_w_arr = raw_w_full[:1]
                raw_b_arr = raw_b_full[:1]
                if not (np.all(np.isfinite(raw_w_arr)) and np.all(np.isfinite(raw_b_arr))):
                    raise ValueError(f"Boolean head weights for {fname!r} contain non-finite values")
                W = np.asarray(raw_w_arr, dtype=np.float64)
                b = np.asarray(raw_b_arr, dtype=np.float64)
                b_raw_w.append(
                    _owned_readonly_array(
                        raw_w_full,
                        dtype=raw_w_full.dtype if raw_w_full.dtype in (np.float32, np.float64) else np.float32,
                    )
                )
                b_raw_b.append(
                    _owned_readonly_array(
                        raw_b_full,
                        dtype=raw_b_full.dtype if raw_b_full.dtype in (np.float32, np.float64) else np.float32,
                    )
                )
                adj = getattr(cal, "logit_adjustments", None)
                if adj is not None:
                    adj_chk = _assert_real_numeric_array_like(
                        adj, f"Calibrator logit_adjustments for {fname!r}"
                    )
                    adj_arr = np.asarray(adj_chk, dtype=np.float64)
                    if adj_arr.ndim != 1 or adj_arr.shape != (2,) or not np.all(np.isfinite(adj_arr)):
                        raise ValueError(f"Invalid calibrator logit_adjustments for {fname!r}")
                    adj0_val = float(adj_arr[0])
                    adj1_val = float(adj_arr[1])
                else:
                    adj0_val = 0.0
                    adj1_val = 0.0
                b_temp.append(temp)
                b_adj0.append(adj0_val)
                b_adj1.append(adj1_val)
                b_zero_head.append(bool(not np.any(raw_w_arr) and not np.any(raw_b_arr)))
                W_cols.append(W.T)
                b_cols.append(b)
                b_thresh.append(float(f_def.threshold))

                n_cal = len(cp.calibration_scores)
                cal_ok = bool(cp.is_calibrated and n_cal > 0)
                b_is_cal.append(cal_ok)
                b_is_lac.append(cp.score_method == "lac")
                if cal_ok:
                    k_idx = math.ceil((n_cal + 1) * (1.0 - eff_alpha))
                    b_k_gt_n.append(k_idx > n_cal)
                    b_qhat.append(1.0 if k_idx > n_cal else float(cp.calibration_scores[k_idx - 1]))
                else:
                    b_k_gt_n.append(False)
                    b_qhat.append(1.0 - eff_alpha)
                gm, gg, gt = _resolve_gate_params(cp)
                b_eff_m.append(gm)
                b_gamma.append(gg)
                b_tau0.append(gt)
                b_escalate.append(bool(getattr(f_def, "escalate_on_ambiguity", True)))

        for fname, f_def in fields.items():
            if isinstance(f_def, ScoreField):
                head = _validate_head(fname)
                score_names.append(fname)
                cal = eng.calibrators[fname]
                raw_t = _validate_real_scalar(cal.temperature, f"Calibrator temperature for {fname!r}")
                if not math.isfinite(raw_t) or raw_t <= 0.0:
                    raise ValueError(f"Invalid calibrator temperature for {fname!r}: {raw_t!r}")
                if getattr(cal, "logit_adjustments", None) is not None:
                    raise ValueError(
                        f"Field {fname!r} of type ScoreField does not support logit_adjustments"
                    )
                temp = max(1e-4, raw_t)
                w_coerced = _coerce_inference_array_f32_or_f64(
                    head.weights, f"Score head {fname!r} weights", active_first_only=True
                )
                b_coerced = _coerce_inference_array_f32_or_f64(
                    head.biases, f"Score head {fname!r} biases", active_first_only=True
                )
                raw_w_full = np.asarray(head.weights)
                raw_b_full = np.asarray(head.biases)
                if (
                    raw_w_full.ndim != 2
                    or raw_w_full.shape[0] not in (1, 2)
                    or raw_w_full.shape[1] != dim
                    or raw_b_full.ndim != 1
                    or raw_b_full.shape[0] not in (1, raw_w_full.shape[0])
                ):
                    raise ValueError(
                        f"Score head {fname!r} shape mismatch: expected ((1|2), {dim}) and (1|K,), got {raw_w_full.shape} and {raw_b_full.shape}"
                    )
                if raw_w_full.dtype not in (np.float32, np.float64):
                    raw_w_full = w_coerced
                if raw_b_full.dtype not in (np.float32, np.float64):
                    raw_b_full = b_coerced
                raw_w_arr = raw_w_full[:1]
                raw_b_arr = raw_b_full[:1]
                if not (np.all(np.isfinite(raw_w_arr)) and np.all(np.isfinite(raw_b_arr))):
                    raise ValueError(f"Score head weights for {fname!r} contain non-finite values")
                W = np.asarray(raw_w_arr, dtype=np.float64)
                b = np.asarray(raw_b_arr, dtype=np.float64)
                s_raw_w.append(
                    _owned_readonly_array(
                        raw_w_full,
                        dtype=raw_w_full.dtype if raw_w_full.dtype in (np.float32, np.float64) else np.float32,
                    )
                )
                s_raw_b.append(
                    _owned_readonly_array(
                        raw_b_full,
                        dtype=raw_b_full.dtype if raw_b_full.dtype in (np.float32, np.float64) else np.float32,
                    )
                )
                W_cols.append(W.T)
                b_cols.append(b)
                s_raw_scale.append(temp)
                with np.errstate(over="ignore", invalid="ignore"):
                    rng_val = float(f_def.max_value - f_def.min_value)
                s_min.append(float(f_def.min_value))
                s_max.append(float(f_def.max_value))
                s_range.append(rng_val)
                s_default.append(
                    float(f_def.default)
                    if getattr(f_def, "default", None) is not None
                    else float(f_def.min_value)
                )
                rcp = eng.regression_conformal_predictors[fname]
                n_res = len(rcp.residuals)
                cal_ok = bool(rcp.is_calibrated and n_res > 0)
                s_is_cal.append(cal_ok)
                if cal_ok:
                    k_idx = math.ceil((n_res + 1) * (1.0 - eff_alpha))
                    if k_idx > n_res:
                        norm_m = 1.0
                    else:
                        norm_m = _score_normalized_margin(
                            float(rcp.residuals[k_idx - 1]),
                            f_def.min_value,
                            f_def.max_value,
                        )
                else:
                    norm_m = 1.0 if strict_mode else (1.0 - eff_alpha) / 2.0
                s_norm_margin.append(norm_m)
                s_escalate.append(bool(getattr(f_def, "escalate_on_ambiguity", True)))
                s_zero_head.append(bool(not np.any(raw_w_arr) and not np.any(raw_b_arr)))

        arr_dtype = np.float32 if storage_mode == "float32" else np.float16
        with np.errstate(over="ignore", invalid="ignore"):
            W_packed = np.ascontiguousarray(np.hstack(W_cols), dtype=arr_dtype)
            b_packed = np.ascontiguousarray(np.concatenate(b_cols), dtype=arr_dtype)
        if not (np.all(np.isfinite(W_packed)) and np.all(np.isfinite(b_packed))):
            raise ValueError(
                f"PackedMultiQuestionKernel weights/biases non-finite or overflowed {storage_mode}"
            )

        proj_obj = getattr(model, "projector", eng.projector)
        zero_emb_unit0 = _model_zero_unit0(model, proj_obj)
        kernel = cls(
            projector=proj_obj,
            dimension=int(eng.dimension),
            strict_mode=strict_mode,
            alpha=eff_alpha,
            enable_margin_gating=enable_margin_gating,
            margin_threshold=eng_margin_threshold,
            recency_weighted=eff_recency,
            W_packed=W_packed,
            b_packed=b_packed,
            choice_names=tuple(choice_names),
            c_options=tuple(c_options),
            c_K=np.asarray(c_K, dtype=np.int32),
            c_offsets=np.asarray(c_offsets, dtype=np.int32),
            c_seg_idx=np.asarray(c_seg_idx, dtype=np.int32),
            c_qhat=np.asarray(c_qhat, dtype=np.float64),
            c_is_cal=np.asarray(c_is_cal, dtype=bool),
            c_is_lac=np.asarray(c_is_lac, dtype=bool),
            c_eff_m=np.asarray(c_eff_m, dtype=np.float64),
            c_gamma=np.asarray(c_gamma, dtype=np.float64),
            c_tau0=np.asarray(c_tau0, dtype=np.float64),
            bool_names=tuple(bool_names),
            b_thresh=np.asarray(b_thresh, dtype=np.float64),
            b_qhat=np.asarray(b_qhat, dtype=np.float64),
            b_is_cal=np.asarray(b_is_cal, dtype=bool),
            b_is_lac=np.asarray(b_is_lac, dtype=bool),
            b_eff_m=np.asarray(b_eff_m, dtype=np.float64),
            b_gamma=np.asarray(b_gamma, dtype=np.float64),
            b_tau0=np.asarray(b_tau0, dtype=np.float64),
            score_names=tuple(score_names),
            s_min=np.asarray(s_min, dtype=np.float64),
            s_max=np.asarray(s_max, dtype=np.float64),
            s_range=np.asarray(s_range, dtype=np.float64),
            s_norm_margin=np.asarray(s_norm_margin, dtype=np.float64),
            s_raw_scale=np.asarray(s_raw_scale, dtype=np.float64),
            s_is_cal=np.asarray(s_is_cal, dtype=bool),
            storage_mode=storage_mode,
            c_escalate=np.asarray(c_escalate, dtype=bool),
            b_escalate=np.asarray(b_escalate, dtype=bool),
            s_escalate=np.asarray(s_escalate, dtype=bool),
            learned_overrides=learned_overrides_map,
            model_learned_overrides=model_overrides_map,
            c_temp=np.asarray(c_temp, dtype=np.float64),
            c_zero_head=np.asarray(c_zero_head, dtype=bool),
            b_temp=np.asarray(b_temp, dtype=np.float64),
            b_zero_head=np.asarray(b_zero_head, dtype=bool),
            s_zero_head=np.asarray(s_zero_head, dtype=bool),
            c_adj=tuple(c_adj),
            b_adj0=np.asarray(b_adj0, dtype=np.float64),
            b_adj1=np.asarray(b_adj1, dtype=np.float64),
            c_raw_w=tuple(c_raw_w),
            c_raw_b=tuple(c_raw_b),
            b_raw_w=tuple(b_raw_w),
            b_raw_b=tuple(b_raw_b),
            s_raw_w=tuple(s_raw_w),
            s_raw_b=tuple(s_raw_b),
            s_default=np.asarray(s_default, dtype=np.float64),
            zero_emb_unit0=zero_emb_unit0,
            c_k_gt_n=np.asarray(c_k_gt_n, dtype=bool),
            b_k_gt_n=np.asarray(b_k_gt_n, dtype=bool),
        )
        kernel._inference_sig = _compute_engine_inference_signature(
            eng, storage_mode, effective_alpha=eff_alpha
        )
        return kernel

    def forward_embeddings(
        self, X: np.ndarray, *, prompts: Optional[Sequence[str]] = None
    ) -> Dict[str, Any]:
        """Single contiguous BLAS GEMV (B=1) / GEMM (B>1) + vectorized postprocessing."""
        if not (isinstance(X, np.ndarray) and X.dtype in (np.float32, np.float64, np.float16)):
            X = _assert_real_numeric_array_like(X, "embeddings")
        is_1d = X.ndim == 1
        B_in = 1 if is_1d else int(X.shape[0])
        if B_in == 0:
            return {
                "p_c": np.empty((0, self.M_c), dtype=np.float64),
                "best_idx": np.empty((0, self.Q_c), dtype=np.int32),
                "c_conf": np.empty((0, self.Q_c), dtype=np.float64),
                "in_c": np.empty((0, self.Q_c), dtype=np.int32),
                "p_true": np.empty((0, self.Q_b), dtype=np.float64),
                "b_val": np.empty((0, self.Q_b), dtype=bool),
                "b_conf": np.empty((0, self.Q_b), dtype=np.float64),
                "in_b": np.empty((0, self.Q_b), dtype=np.int32),
                "s_val": np.empty((0, self.Q_s), dtype=np.float64),
                "p_s": np.empty((0, self.Q_s), dtype=np.float64),
                "s_conf": np.empty((0, self.Q_s), dtype=np.float64),
                "is_ambiguous": np.empty((0,), dtype=bool),
            }

        with np.errstate(over="ignore", invalid="ignore"):
            if self.storage_mode == "float32":
                Xm = X if X.dtype == np.float32 else X.astype(np.float32, copy=False)
                logits = Xm @ self.W_packed + self.b_packed
            elif self.storage_mode == "float16":
                Xm = X if X.dtype == np.float16 else X.astype(np.float16, copy=False)
                logits = Xm @ self.W_packed + self.b_packed
            else:
                Xm = X if X.dtype == np.float32 else X.astype(np.float32, copy=False)
                logits = Xm @ self.W_packed.astype(np.float32) + self.b_packed.astype(np.float32)

        x_row_nonfin = (
            np.array([not bool(np.all(np.isfinite(Xm)))], dtype=bool)
            if is_1d
            else (~np.all(np.isfinite(Xm), axis=1))
        )

        if logits.dtype != np.float64:
            logits = logits.astype(np.float64)
        if is_1d:
            logits = logits[None, :]
        B = logits.shape[0]
        Xm_2d = Xm.reshape(1, -1) if is_1d else Xm
        c_model_ov = np.zeros((B, self.Q_c), dtype=bool)
        b_model_ov = np.zeros((B, self.Q_b), dtype=bool)
        s_model_ov = np.zeros((B, self.Q_s), dtype=bool)

        if prompts is not None and self.model_learned_overrides:
            if not logits.flags.writeable:
                logits = logits.copy()
            for r, raw_p in enumerate(prompts):
                if r >= B:
                    break
                if bool(x_row_nonfin[r]):
                    continue
                if not isinstance(raw_p, str) or not raw_p.strip():
                    continue
                norm_key = " ".join(raw_p.strip().casefold().split())
                m_ov = self.model_learned_overrides.get(norm_key)
                if not m_ov:
                    continue
                is_zero_r = not bool(np.any(Xm if is_1d else Xm[r]))
                for ci, fname in enumerate(self.choice_names):
                    if fname in m_ov and (is_zero_r or bool(self.c_zero_head[ci])):
                        s0 = int(self.c_offsets[ci])
                        K = int(self.c_K[ci])
                        z_ov = np.full(K, -12.0, dtype=np.float64)
                        if m_ov[fname] in self.c_options[ci]:
                            z_ov[self.c_options[ci].index(m_ov[fname])] = 12.0
                        logits[r, s0 : s0 + K] = z_ov
                        c_model_ov[r, ci] = True
                for bi, fname in enumerate(self.bool_names):
                    if fname in m_ov and (is_zero_r or bool(self.b_zero_head[bi])):
                        logits[r, self.M_c + bi] = 12.0 if bool(m_ov[fname]) else -12.0
                        b_model_ov[r, bi] = True
                for si, fname in enumerate(self.score_names):
                    if fname in m_ov and (is_zero_r or bool(self.s_zero_head[si])):
                        val_f = float(m_ov[fname])
                        unit_r = _score_to_unit_ratio(val_f, float(self.s_min[si]), float(self.s_max[si]))
                        ratio = float(np.clip(unit_r, 1e-4, 1.0 - 1e-4))
                        logit_t = float(np.float32(0.25 * math.log(ratio / (1.0 - ratio))))
                        logits[r, self.M_c + self.Q_b + si] = logit_t
                        s_model_ov[r, si] = True

        zc = logits[:, : self.M_c]
        zb = logits[:, self.M_c : self.M_c + self.Q_b]
        zs = logits[:, self.M_c + self.Q_b :]

        if self.Q_c > 0:
            with np.errstate(over="ignore", invalid="ignore"):
                zc_cal = ((zc / 0.25) + self.c_adj_flat[None, :]) / self.c_temp_flat[None, :]
                seg_max = np.maximum.reduceat(zc_cal, self.c_offsets, axis=1)
                exp_z = np.exp(zc_cal - seg_max[:, self.c_seg_idx])
                seg_sum = np.add.reduceat(exp_z, self.c_offsets, axis=1)
                p_c = exp_z / seg_sum[:, self.c_seg_idx]

            p_pad = np.full((B, self.Q_c, self.K_max), -1.0, dtype=np.float64)
            p_pad[:, self.c_pad_rows, self.c_pad_cols] = p_c
            best_idx = np.argmax(p_pad, axis=2)
            c_order = np.argsort(-p_pad, axis=2, kind="mergesort")
            p_sorted = np.take_along_axis(p_pad, c_order, axis=2)
            c_conf = p_sorted[:, :, 0]
            bad_c_col = (~np.isfinite(zc)) | (~np.isfinite(zc_cal)) | (~np.isfinite(p_c))
            bad_c_pad = np.zeros((B, self.Q_c, self.K_max), dtype=bool)
            bad_c_pad[:, self.c_pad_rows, self.c_pad_cols] = bad_c_col
            c_nonfin = np.any(bad_c_pad, axis=2) | (~np.isfinite(c_conf)) | x_row_nonfin[:, None]

            x_inf = None
            if (
                self.storage_mode == "float32"
                and len(self.c_raw_w) == self.Q_c
                and self.c_w_l1_max.shape[0] == self.Q_c
            ):
                with np.errstate(over="ignore", invalid="ignore"):
                    x_inf = np.max(
                        np.abs(np.where(np.isfinite(Xm_2d), Xm_2d, 0.0)), axis=1
                    ).astype(np.float64)
                    c_mag = x_inf[:, None] * self.c_w_l1_max[None, :] + self.c_b_abs_max[None, :]
                    pot_ovf_c = (~np.isfinite(c_mag)) | (c_mag >= 1e37)
                    dz_bound_c = (
                        4.0
                        * (float(self.dimension) + 4.0)
                        * _FLOAT32_EPS
                        * c_mag
                    )
                    dz_cal_bound_c = (dz_bound_c / 0.25) / self.c_temp[None, :]
                    dp_bound_c = np.minimum(1.0, dz_cal_bound_c + 1e-9)

                    z_cal_pad = np.full((B, self.Q_c, self.K_max), -np.inf, dtype=np.float64)
                    z_cal_pad[:, self.c_pad_rows, self.c_pad_cols] = zc_cal
                    z_cal_sorted = -np.sort(-z_cal_pad, axis=2)
                    if self.K_max >= 2:
                        near_c = ((z_cal_sorted[:, :, 0] - z_cal_sorted[:, :, 1]) <= 2.0 * dz_cal_bound_c) | (
                            ~np.isfinite(dp_bound_c)
                        )
                    else:
                        near_c = ~np.isfinite(dp_bound_c)

                    csum_chk = np.cumsum(np.maximum(p_sorted, 0.0), axis=2)
                    prev_csum_chk = np.concatenate(
                        [np.zeros((B, self.Q_c, 1), dtype=np.float64), csum_chk[:, :, :-1]],
                        axis=2,
                    )
                    lac_thr_c = self.c_qhat[None, :, None] + 1e-7
                    near_lac_c = np.any(
                        (p_pad >= 0.0)
                        & (np.abs((1.0 - p_pad) - lac_thr_c) <= dp_bound_c[:, :, None]),
                        axis=2,
                    )
                    aps_cal_thr_c = self.c_qhat[None, :, None] + (1e-7 if self.strict else -1e-7)
                    uncal_thr_c = (1.0 - self.alpha) + (1e-7 if self.strict else -1e-7)
                    aps_thr_pad_c = np.where(
                        self.c_is_cal[None, :, None], aps_cal_thr_c, uncal_thr_c
                    )
                    aps_buf_c = (float(self.K_max) + 1.0) * dp_bound_c[:, :, None] + 1e-6
                    near_aps_c = np.any(
                        (p_sorted >= 0.0)
                        & (
                            (np.abs(csum_chk - aps_thr_pad_c) <= aps_buf_c)
                            | (np.abs(prev_csum_chk - aps_thr_pad_c) <= aps_buf_c)
                        ),
                        axis=2,
                    )
                    near_c |= np.where(
                        self.c_is_cal[None, :],
                        np.where(self.c_is_lac[None, :], near_lac_c, near_aps_c),
                        np.zeros((B, self.Q_c), dtype=bool) if self.strict else near_aps_c,
                    )
                    if not self.strict and np.any(self.c_eff_m > 0.0):
                        ru_chk = (
                            np.maximum(0.0, p_sorted[:, :, 1])
                            if self.K_max >= 2
                            else np.zeros((B, self.Q_c), dtype=np.float64)
                        )
                        marg_chk = c_conf - ru_chk
                        near_mg_c = (self.c_eff_m[None, :] > 0.0) & (
                            (np.abs(marg_chk - self.c_eff_m[None, :]) <= 2.0 * dp_bound_c + 1e-9)
                            | (np.abs(c_conf - self.c_conf_floor[None, :]) <= dp_bound_c + 1e-9)
                            | (
                                np.abs(c_conf - self.c_gamma[None, :] * np.maximum(1e-6, ru_chk))
                                <= (1.0 + self.c_gamma[None, :]) * dp_bound_c + 1e-9
                            )
                            | (np.abs(ru_chk - 1e-6) <= dp_bound_c + 1e-9)
                        )
                        near_c |= near_mg_c

                    near_c = near_c | c_nonfin | pot_ovf_c
                    if np.any(self.c_has_raw_f64):
                        near_c = np.where(self.c_has_raw_f64[None, :], True, near_c)
                    near_c &= (~x_row_nonfin[:, None]) & (~self.c_zero_head[None, :]) & (~c_model_ov)
                if np.any(near_c):
                    r_idxs, c_idxs = np.nonzero(near_c)
                    for r_pos, ci_pos in zip(r_idxs.tolist(), c_idxs.tolist()):
                        s0 = int(self.c_offsets[ci_pos])
                        K = int(self.c_K[ci_pos])
                        p_ex, ok_ex = _exact_choice_probs_row(
                            Xm_2d[r_pos : r_pos + 1],
                            self.c_raw_w[ci_pos],
                            self.c_raw_b[ci_pos],
                            self.c_adj[ci_pos],
                            float(self.c_temp[ci_pos]),
                        )
                        if ok_ex:
                            p_c[r_pos, s0 : s0 + K] = p_ex
                            p_pad[r_pos, ci_pos, :K] = p_ex
                            best_i_ex = int(np.argmax(p_ex))
                            best_idx[r_pos, ci_pos] = best_i_ex
                            c_conf[r_pos, ci_pos] = float(p_ex[best_i_ex])
                            ord_ex = np.argsort(-p_pad[r_pos, ci_pos], kind="mergesort")
                            c_order[r_pos, ci_pos] = ord_ex
                            p_sorted[r_pos, ci_pos] = p_pad[r_pos, ci_pos, ord_ex]
                            c_nonfin[r_pos, ci_pos] = False
                        else:
                            p_c[r_pos, s0 : s0 + K] = np.nan
                            p_pad[r_pos, ci_pos, :K] = np.nan
                            best_idx[r_pos, ci_pos] = 0
                            c_conf[r_pos, ci_pos] = np.nan
                            c_nonfin[r_pos, ci_pos] = True

            valid_mask = (
                np.arange(self.K_max, dtype=np.int32)[None, None, :] < self.c_K[None, :, None]
            )
            total_mass_c = np.sum(np.where(valid_mask, p_pad, 0.0), axis=2)
            c_unit_mass = np.all(
                np.where(valid_mask, np.isfinite(p_pad) & (p_pad >= 0.0), True),
                axis=2,
            ) & (np.abs(total_mass_c - 1.0) <= (1e-8 + 1e-5))
            sorted_valid = c_order < self.c_K[None, :, None]

            if self.c_all_lac:
                in_lac = np.where(
                    c_unit_mass,
                    np.sum(
                        valid_mask & ((1.0 - p_pad) <= self.c_qhat[None, :, None] + 1e-7),
                        axis=2,
                    ),
                    0,
                )
                in_c = np.where(self.c_k_gt_n[None, :], self.c_K[None, :], in_lac)
            elif self.c_all_aps_cal:
                csum = np.cumsum(np.where(sorted_valid, p_sorted, 0.0), axis=2)
                if self.strict:
                    in_aps = np.where(
                        c_unit_mass,
                        np.sum(
                            sorted_valid & (csum <= self.c_qhat[None, :, None] + 1e-7),
                            axis=2,
                        ),
                        0,
                    )
                    in_c = np.where(self.c_k_gt_n[None, :], self.c_K[None, :], in_aps)
                else:
                    prev_csum = np.concatenate(
                        [np.zeros((B, self.Q_c, 1), dtype=np.float64), csum[:, :, :-1]],
                        axis=2,
                    )
                    raw_cnt = np.maximum(
                        1,
                        np.sum(
                            sorted_valid & (prev_csum < self.c_qhat[None, :, None] - 1e-7),
                            axis=2,
                        ),
                    )
                    in_c = np.where(
                        (total_mass_c >= self.c_qhat[None, :] - 1e-7) & (total_mass_c >= 0.5),
                        raw_cnt,
                        0,
                    )
            else:
                csum = np.cumsum(np.where(sorted_valid, p_sorted, 0.0), axis=2)
                prev_csum = np.concatenate(
                    [np.zeros((B, self.Q_c, 1), dtype=np.float64), csum[:, :, :-1]],
                    axis=2,
                )
                in_lac = np.where(
                    self.c_k_gt_n[None, :],
                    self.c_K[None, :],
                    np.where(
                        c_unit_mass,
                        np.sum(
                            valid_mask & ((1.0 - p_pad) <= self.c_qhat[None, :, None] + 1e-7),
                            axis=2,
                        ),
                        0,
                    ),
                )
                if self.strict:
                    in_aps = np.where(
                        self.c_k_gt_n[None, :],
                        self.c_K[None, :],
                        np.where(
                            c_unit_mass,
                            np.sum(
                                sorted_valid & (csum <= self.c_qhat[None, :, None] + 1e-7),
                                axis=2,
                            ),
                            0,
                        ),
                    )
                    in_uncal = np.broadcast_to(self.c_K[None, :], (B, self.Q_c))
                else:
                    raw_aps = np.maximum(
                        1,
                        np.sum(
                            sorted_valid & (prev_csum < self.c_qhat[None, :, None] - 1e-7),
                            axis=2,
                        ),
                    )
                    in_aps = np.where(
                        (total_mass_c >= self.c_qhat[None, :] - 1e-7) & (total_mass_c >= 0.5),
                        raw_aps,
                        0,
                    )
                    uncal_thr = 1.0 - self.alpha
                    raw_uncal = np.maximum(
                        1,
                        np.sum(
                            sorted_valid & (prev_csum < (uncal_thr - 1e-7)),
                            axis=2,
                        ),
                    )
                    in_uncal = np.where(
                        (total_mass_c >= uncal_thr - 1e-7) & (total_mass_c >= 0.5),
                        raw_uncal,
                        0,
                    )
                in_c = np.where(
                    self.c_is_cal[None, :],
                    np.where(self.c_is_lac[None, :], in_lac, in_aps),
                    in_uncal,
                )

            if self.strict:
                c_ambig = (in_c != 1) | (~self.c_is_cal[None, :])
            else:
                runner_up = (
                    np.maximum(0.0, p_sorted[:, :, 1]) if self.K_max >= 2 else np.zeros((B, self.Q_c))
                )
                margin = c_conf - runner_up
                odds = c_conf / np.maximum(1e-6, runner_up)
                mg = (
                    (in_c > 1)
                    & (self.c_eff_m[None, :] > 0.0)
                    & (margin >= self.c_eff_m[None, :])
                    & (c_conf >= self.c_conf_floor[None, :])
                    & (odds >= self.c_gamma[None, :])
                )
                c_ambig = (in_c == 0) | ((in_c > 1) & (~mg))
            pos_idx = np.arange(self.K_max, dtype=np.int32)[None, None, :]
            pred_in_aps = np.any(
                (c_order == best_idx[:, :, None]) & (pos_idx < in_c[:, :, None]),
                axis=2,
            )
            pred_in_lac = self.c_k_gt_n[None, :] | (
                c_unit_mass & ((1.0 - c_conf) <= self.c_qhat[None, :] + 1e-7)
            )
            pred_in_c = np.where(
                self.c_is_cal[None, :] & self.c_is_lac[None, :],
                pred_in_lac,
                pred_in_aps,
            )
            c_ambig |= ~pred_in_c
            if np.any(c_nonfin):
                best_idx = np.array(best_idx, dtype=np.int32, copy=True)
                best_idx[c_nonfin] = 0
                in_c = np.array(in_c, dtype=np.int32, copy=True)
                in_c[c_nonfin] = 0
                c_ambig[c_nonfin] = True
                c_conf[c_nonfin] = np.nan
        else:
            p_c = np.empty((B, 0), dtype=np.float64)
            best_idx = in_c = np.empty((B, 0), dtype=np.int32)
            c_conf = np.empty((B, 0), dtype=np.float64)
            c_ambig = c_nonfin = np.empty((B, 0), dtype=bool)

        if self.Q_b > 0:
            with np.errstate(over="ignore", invalid="ignore"):
                scaled_zb = zb / 0.25
                s0 = (-0.5 * scaled_zb + self.b_adj0[None, :]) / self.b_temp[None, :]
                s1 = (0.5 * scaled_zb + self.b_adj1[None, :]) / self.b_temp[None, :]
                mb = np.maximum(s0, s1)
                e0 = np.exp(s0 - mb)
                e1 = np.exp(s1 - mb)
                denom_b = e0 + e1
                p_false = e0 / denom_b
                p_true = e1 / denom_b
                b_val = p_true >= self.b_thresh[None, :]
                b_conf = np.where(b_val, p_true, p_false)
                b_top = np.maximum(p_true, p_false)
            b_nonfin = (
                (~np.isfinite(zb))
                | (~np.isfinite(s0))
                | (~np.isfinite(s1))
                | (~np.isfinite(p_true))
                | (~np.isfinite(p_false))
                | (~np.isfinite(b_conf))
                | x_row_nonfin[:, None]
            )

            if (
                self.storage_mode == "float32"
                and len(self.b_raw_w) == self.Q_b
                and self.b_w_l1.shape[0] == self.Q_b
            ):
                with np.errstate(over="ignore", invalid="ignore"):
                    if self.Q_c == 0 or x_inf is None:
                        x_inf = np.max(
                            np.abs(np.where(np.isfinite(Xm_2d), Xm_2d, 0.0)), axis=1
                        ).astype(np.float64)
                    b_mag = x_inf[:, None] * self.b_w_l1[None, :] + self.b_b_abs[None, :]
                    pot_ovf_b = (~np.isfinite(b_mag)) | (b_mag >= 1e37)
                    dz_bound_b = (
                        4.0
                        * (float(self.dimension) + 4.0)
                        * _FLOAT32_EPS
                        * b_mag
                    )
                    dz_cal_b = (dz_bound_b / 0.25) / self.b_temp[None, :]
                    dp_bound_b = np.minimum(1.0, 0.5 * dz_cal_b + 1e-9)

                    near_b = (
                        (np.abs(p_true - self.b_thresh[None, :]) <= dp_bound_b)
                        | (np.abs(p_true - 0.5) <= dp_bound_b)
                        | (~np.isfinite(dp_bound_b))
                    )
                    lac_thr_b = self.b_qhat[None, :] + 1e-7
                    near_lac_b = (
                        np.abs((1.0 - p_true) - lac_thr_b) <= dp_bound_b
                    ) | (np.abs((1.0 - p_false) - lac_thr_b) <= dp_bound_b)
                    aps_cal_thr_b = self.b_qhat[None, :] + (1e-7 if self.strict else -1e-7)
                    uncal_thr_b = (1.0 - self.alpha) + (1e-7 if self.strict else -1e-7)
                    aps_thr_b = np.where(self.b_is_cal[None, :], aps_cal_thr_b, uncal_thr_b)
                    near_aps_b = np.abs(b_top - aps_thr_b) <= dp_bound_b
                    near_b |= np.where(
                        self.b_is_cal[None, :],
                        np.where(self.b_is_lac[None, :], near_lac_b, near_aps_b),
                        np.zeros((B, self.Q_b), dtype=bool) if self.strict else near_aps_b,
                    )
                    if not self.strict and np.any(self.b_eff_m > 0.0):
                        b_bot_chk = 1.0 - b_top
                        marg_b_chk = b_top - b_bot_chk
                        near_mg_b = (self.b_eff_m[None, :] > 0.0) & (
                            (np.abs(marg_b_chk - self.b_eff_m[None, :]) <= 2.0 * dp_bound_b + 1e-9)
                            | (np.abs(b_top - self.b_conf_floor[None, :]) <= dp_bound_b + 1e-9)
                            | (
                                np.abs(b_top - self.b_gamma[None, :] * np.maximum(1e-6, b_bot_chk))
                                <= (1.0 + self.b_gamma[None, :]) * dp_bound_b + 1e-9
                            )
                            | (np.abs(b_bot_chk - 1e-6) <= dp_bound_b + 1e-9)
                        )
                        near_b |= near_mg_b

                    near_b = near_b | b_nonfin | pot_ovf_b
                    if np.any(self.b_has_raw_f64):
                        near_b = np.where(self.b_has_raw_f64[None, :], True, near_b)
                    near_b &= (~x_row_nonfin[:, None]) & (~self.b_zero_head[None, :]) & (~b_model_ov)
                if np.any(near_b):
                    r_idxs, b_idxs = np.nonzero(near_b)
                    for r_pos, bi_pos in zip(r_idxs.tolist(), b_idxs.tolist()):
                        zv_ex, s0_ex, s1_ex, pt_ex, pf_ex, ok_ex = _exact_bool_probs_row(
                            Xm_2d[r_pos : r_pos + 1],
                            self.b_raw_w[bi_pos],
                            self.b_raw_b[bi_pos],
                            float(self.b_adj0[bi_pos]),
                            float(self.b_adj1[bi_pos]),
                            float(self.b_temp[bi_pos]),
                        )
                        if ok_ex:
                            bv_ex = bool(pt_ex >= float(self.b_thresh[bi_pos]))
                            p_true[r_pos, bi_pos] = pt_ex
                            b_val[r_pos, bi_pos] = bv_ex
                            b_conf[r_pos, bi_pos] = pt_ex if bv_ex else pf_ex
                            b_top[r_pos, bi_pos] = pt_ex if pt_ex >= pf_ex else pf_ex
                            zb[r_pos, bi_pos] = zv_ex
                            s0[r_pos, bi_pos] = s0_ex
                            s1[r_pos, bi_pos] = s1_ex
                            p_false[r_pos, bi_pos] = pf_ex
                            b_nonfin[r_pos, bi_pos] = False
                        else:
                            p_true[r_pos, bi_pos] = float("nan")
                            p_false[r_pos, bi_pos] = float("nan")
                            b_val[r_pos, bi_pos] = False
                            b_conf[r_pos, bi_pos] = float("nan")
                            b_nonfin[r_pos, bi_pos] = True

            top_is_true_b = p_true > p_false
            total_mass_b = p_false + p_true
            b_unit_mass = (
                np.isfinite(total_mass_b)
                & (p_false >= 0.0)
                & (p_true >= 0.0)
                & (np.abs(total_mass_b - 1.0) <= (1e-8 + 1e-5))
            )
            if self.b_all_lac:
                true_in_b = self.b_k_gt_n[None, :] | (
                    b_unit_mass & ((1.0 - p_true) <= self.b_qhat[None, :] + 1e-7)
                )
                false_in_b = self.b_k_gt_n[None, :] | (
                    b_unit_mass & ((1.0 - p_false) <= self.b_qhat[None, :] + 1e-7)
                )
                in_b = true_in_b.astype(np.int32) + false_in_b.astype(np.int32)
                pred_in_b = np.where(b_val, true_in_b, false_in_b)
            elif self.b_all_aps_cal:
                if self.strict:
                    b_in1 = b_unit_mass & (b_top <= self.b_qhat[None, :] + 1e-7)
                    b_in2 = b_unit_mass & (total_mass_b <= self.b_qhat[None, :] + 1e-7)
                    in_b = np.where(
                        self.b_k_gt_n[None, :],
                        2,
                        b_in1.astype(np.int32) + b_in2.astype(np.int32),
                    )
                else:
                    b_pass = (total_mass_b >= self.b_qhat[None, :] - 1e-7) & (total_mass_b >= 0.5)
                    in_b = np.where(
                        b_pass,
                        1 + (b_top < self.b_qhat[None, :] - 1e-7).astype(np.int32),
                        0,
                    )
                pred_in_b = (in_b >= 2) | ((in_b == 1) & (b_val == top_is_true_b))
            else:
                true_in_lac = self.b_k_gt_n[None, :] | (
                    b_unit_mass & ((1.0 - p_true) <= self.b_qhat[None, :] + 1e-7)
                )
                false_in_lac = self.b_k_gt_n[None, :] | (
                    b_unit_mass & ((1.0 - p_false) <= self.b_qhat[None, :] + 1e-7)
                )
                in_lac_b = true_in_lac.astype(np.int32) + false_in_lac.astype(np.int32)
                pred_in_lac_b = np.where(b_val, true_in_lac, false_in_lac)
                if self.strict:
                    b_aps1 = b_unit_mass & (b_top <= self.b_qhat[None, :] + 1e-7)
                    b_aps2 = b_unit_mass & (total_mass_b <= self.b_qhat[None, :] + 1e-7)
                    in_aps_b = np.where(
                        self.b_k_gt_n[None, :],
                        2,
                        b_aps1.astype(np.int32) + b_aps2.astype(np.int32),
                    )
                    in_uncal_b = np.full((B, self.Q_b), 2, dtype=np.int32)
                else:
                    b_aps_pass = (total_mass_b >= self.b_qhat[None, :] - 1e-7) & (total_mass_b >= 0.5)
                    in_aps_b = np.where(
                        b_aps_pass,
                        1 + (b_top < self.b_qhat[None, :] - 1e-7).astype(np.int32),
                        0,
                    )
                    b_unc_thr = 1.0 - self.alpha
                    b_unc_pass = (total_mass_b >= b_unc_thr - 1e-7) & (total_mass_b >= 0.5)
                    in_uncal_b = np.where(
                        b_unc_pass,
                        1 + (b_top < (b_unc_thr - 1e-7)).astype(np.int32),
                        0,
                    )
                in_aps_or_uncal = np.where(self.b_is_cal[None, :], in_aps_b, in_uncal_b)
                pred_in_aps_or_uncal = (in_aps_or_uncal >= 2) | (
                    (in_aps_or_uncal == 1) & (b_val == top_is_true_b)
                )
                in_b = np.where(
                    self.b_is_cal[None, :],
                    np.where(self.b_is_lac[None, :], in_lac_b, in_aps_b),
                    in_uncal_b,
                )
                pred_in_b = np.where(
                    self.b_is_cal[None, :] & self.b_is_lac[None, :],
                    pred_in_lac_b,
                    pred_in_aps_or_uncal,
                )

            if self.strict:
                b_ambig = (in_b != 1) | (~self.b_is_cal[None, :])
            else:
                b_bot = 1.0 - b_top
                margin_b = b_top - b_bot
                odds_b = b_top / np.maximum(1e-6, b_bot)
                mg_b = (
                    (in_b > 1)
                    & (self.b_eff_m[None, :] > 0.0)
                    & (margin_b >= self.b_eff_m[None, :])
                    & (b_top >= self.b_conf_floor[None, :])
                    & (odds_b >= self.b_gamma[None, :])
                )
                b_ambig = (in_b == 0) | ((in_b > 1) & (~mg_b))
            b_ambig |= ~pred_in_b
            if np.any(b_nonfin):
                b_val[b_nonfin] = False
                in_b[b_nonfin] = 0
                b_ambig[b_nonfin] = True
                b_conf[b_nonfin] = np.nan
        else:
            p_true = b_conf = np.empty((B, 0), dtype=np.float64)
            b_val = b_ambig = b_nonfin = np.empty((B, 0), dtype=bool)
            in_b = np.empty((B, 0), dtype=np.int32)

        if self.Q_s > 0:
            zs = np.array(logits[:, self.M_c + self.Q_b :], dtype=np.float64, copy=True)
            if (
                self.storage_mode == "float32"
                and len(self.s_raw_w) == self.Q_s
                and len(self.s_raw_b) == self.Q_s
            ):
                with np.errstate(over="ignore", invalid="ignore"):
                    for si in range(self.Q_s):
                        valid_s = (~x_row_nonfin) & (~s_model_ov[:, si])
                        if not np.any(valid_s):
                            continue
                        if self.s_zero_head[si]:
                            zs[valid_s, si] = 0.0
                        else:
                            w_s = self.s_raw_w[si]
                            b_s = self.s_raw_b[si]
                            for r_pos in np.flatnonzero(valid_s).tolist():
                                lin_s = Xm_2d[r_pos : r_pos + 1] @ w_s.T
                                zs[r_pos, si] = (
                                    float((lin_s + b_s)[0, 0])
                                    if math.isfinite(float(lin_s.ravel()[0]))
                                    else float("nan")
                                )
            with np.errstate(over="ignore", invalid="ignore"):
                scaled_zs = zs / 0.25
                zs_cal = scaled_zs / self.s_raw_scale[None, :]
                p_s = _stable_sigmoid(zs_cal)
                fin_rng = np.isfinite(self.s_range[None, :])
                s_lo = self.s_min[None, :]
                s_hi = self.s_max[None, :]
                s_rng_safe = np.where(fin_rng, self.s_range[None, :], 0.0)
                s_interp = np.where(
                    fin_rng,
                    s_lo + s_rng_safe * p_s,
                    (1.0 - p_s) * s_lo + p_s * s_hi,
                )
                s_val = np.where(
                    p_s <= 0.0,
                    np.broadcast_to(s_lo, p_s.shape),
                    np.where(
                        p_s >= 1.0,
                        np.broadcast_to(s_hi, p_s.shape),
                        np.where(
                            s_interp < s_lo,
                            s_lo,
                            np.where(s_interp > s_hi, s_hi, s_interp),
                        ),
                    ),
                )
                p_s_raw = _stable_sigmoid(scaled_zs)
                s_conf = np.maximum(p_s_raw, 1.0 - p_s_raw)
            s_nonfin = (
                (~np.isfinite(zs))
                | (~np.isfinite(scaled_zs))
                | (~np.isfinite(zs_cal))
                | (~np.isfinite(p_s))
                | (~np.isfinite(s_val))
                | (~np.isfinite(p_s_raw))
                | (~np.isfinite(s_conf))
                | x_row_nonfin[:, None]
            )
            if self.strict:
                s_ambig = np.broadcast_to(
                    (~self.s_is_cal) | (self.s_norm_margin > self.eff_score_thresh),
                    (B, self.Q_s),
                )
            else:
                s_ambig = np.zeros((B, self.Q_s), dtype=bool)
            if np.any(s_nonfin):
                if not s_ambig.flags.writeable:
                    s_ambig = np.array(s_ambig, dtype=bool, copy=True)
                s_ambig[s_nonfin] = True
                s_val[s_nonfin] = np.broadcast_to(self.s_default[None, :], s_val.shape)[s_nonfin]
                s_conf[s_nonfin] = np.nan
        else:
            p_s = s_val = s_conf = np.empty((B, 0), dtype=np.float64)
            s_ambig = s_nonfin = np.empty((B, 0), dtype=bool)

        if self.is_tfidf_projector:
            zero_rows = (
                np.array([not bool(np.any(Xm))], dtype=bool)
                if is_1d
                else (~np.any(Xm, axis=1))
            )
            if np.any(zero_rows):
                if self.Q_c:
                    in_c[zero_rows, :] = 0
                    c_ambig[zero_rows, :] = True
                if self.Q_b:
                    in_b[zero_rows, :] = 0
                    b_ambig[zero_rows, :] = True
                if self.Q_s:
                    if not s_ambig.flags.writeable:
                        s_ambig = np.array(s_ambig, dtype=bool, copy=True)
                    s_ambig[zero_rows, :] = True

        if prompts is not None and self.learned_overrides:
            for r, raw_p in enumerate(prompts):
                if r >= B:
                    break
                if not isinstance(raw_p, str) or not raw_p.strip():
                    continue
                norm_key = " ".join(raw_p.strip().casefold().split())
                ov = self.learned_overrides.get(norm_key)
                if not ov:
                    continue
                is_zero_r = not bool(np.any(Xm if is_1d else Xm[r]))
                for ci, fname in enumerate(self.choice_names):
                    if (
                        not c_nonfin[r, ci]
                        and fname in ov
                        and (is_zero_r or self.c_options[ci][int(best_idx[r, ci])] == ov[fname])
                    ):
                        in_c[r, ci] = 1
                        c_ambig[r, ci] = False
                for bi, fname in enumerate(self.bool_names):
                    if (
                        not b_nonfin[r, bi]
                        and fname in ov
                        and (is_zero_r or bool(b_val[r, bi]) == bool(ov[fname]))
                    ):
                        in_b[r, bi] = 1
                        b_ambig[r, bi] = False
                for si, fname in enumerate(self.score_names):
                    if not s_nonfin[r, si] and fname in ov:
                        if not s_ambig.flags.writeable:
                            s_ambig = np.array(s_ambig, dtype=bool, copy=True)
                        s_ambig[r, si] = False

        any_nonfin_row = x_row_nonfin.copy()
        if self.Q_c:
            any_nonfin_row |= np.any(c_nonfin, axis=1)
        if self.Q_b:
            any_nonfin_row |= np.any(b_nonfin, axis=1)
        if self.Q_s:
            any_nonfin_row |= np.any(s_nonfin, axis=1)

        row_ambig = (
            (np.any(c_ambig[:, self.c_escalate], axis=1) if self.c_any_escalate else np.zeros(B, dtype=bool))
            | (np.any(b_ambig[:, self.b_escalate], axis=1) if self.b_any_escalate else np.zeros(B, dtype=bool))
            | (np.any(s_ambig[:, self.s_escalate], axis=1) if self.s_any_escalate else np.zeros(B, dtype=bool))
            | any_nonfin_row
        )

        return {
            "p_c": p_c,
            "best_idx": best_idx,
            "c_conf": c_conf,
            "in_c": in_c,
            "p_true": p_true,
            "b_val": b_val,
            "b_conf": b_conf,
            "in_b": in_b,
            "s_val": s_val,
            "p_s": p_s,
            "s_conf": s_conf,
            "is_ambiguous": row_ambig,
        }

    def encode_one(self, prompt: str) -> np.ndarray:
        if type(self.projector) is DeterministicSemanticProjector:
            raw = _fast_deterministic_project(
                self.projector, prompt, recency_weighted=self.recency_weighted
            )
            return _normalize_raw_projection(
                raw, self.dimension, zero_unit0=self.zero_emb_unit0
            )
        if not isinstance(prompt, str):
            raise TypeError(f"Prompt must be a string, got {type(prompt).__name__}")
        return _encode_projector_one(
            self.projector,
            prompt,
            self.dimension,
            recency_weighted=self.recency_weighted,
            zero_unit0=self.zero_emb_unit0,
            accepts_recency=self._proj_accepts_recency,
            pwn_accepts_recency=self._pwn_accepts_recency,
        )

    def encode_batch(self, prompts: Sequence[str]) -> np.ndarray:
        if len(prompts) == 0:
            return np.zeros((0, self.dimension), dtype=np.float32)
        for idx, p in enumerate(prompts):
            if not isinstance(p, str):
                raise TypeError(
                    f"All elements in prompts must be strings, got {type(p).__name__} at index {idx}"
                )
        return np.stack([self.encode_one(p) for p in prompts], axis=0).astype(np.float32, copy=False)

    def decide_prompt(self, prompt: str) -> Dict[str, Any]:
        return self.forward_embeddings(self.encode_one(prompt), prompts=(prompt,))

    def decide_batch(self, prompts: Sequence[str]) -> Dict[str, Any]:
        return self.forward_embeddings(self.encode_batch(prompts), prompts=prompts)


class FastDecisionOutput:
    """Slotted decision output avoiding per-call Pydantic/receipt overhead on hot paths."""

    __slots__ = ("values", "confidences", "is_ambiguous")

    def __init__(
        self,
        values: Dict[str, Any],
        confidences: Dict[str, float],
        is_ambiguous: bool,
    ) -> None:
        self.values = values
        self.confidences = confidences
        self.is_ambiguous = is_ambiguous

    def to_dict(self) -> Dict[str, Any]:
        return {
            "values": self.values,
            "confidences": self.confidences,
            "is_ambiguous": self.is_ambiguous,
        }


@dataclass(frozen=True, slots=True)
class _BoundCallableState:
    kernel: PackedMultiQuestionKernel
    projector: Any
    recency_weighted: bool
    is_det_proj: bool
    small_q: bool
    W_t: np.ndarray
    b: np.ndarray
    strict: bool
    alpha: float
    Q_c: int
    Q_b: int
    Q_s: int
    c_options: Tuple[Tuple[str, ...], ...]
    c_names: Tuple[str, ...]
    c_K_list: Tuple[int, ...]
    c_starts: Tuple[int, ...]
    c_temp: Tuple[float, ...]
    c_adj: Tuple[Tuple[float, ...], ...]
    c_qhats: Tuple[float, ...]
    c_cals: Tuple[bool, ...]
    c_lacs: Tuple[bool, ...]
    c_eff_m: Tuple[float, ...]
    c_gamma: Tuple[float, ...]
    c_conf_floor: Tuple[float, ...]
    b_names: Tuple[str, ...]
    b_thresh: Tuple[float, ...]
    b_temp: Tuple[float, ...]
    b_adj0: Tuple[float, ...]
    b_adj1: Tuple[float, ...]
    b_qhats: Tuple[float, ...]
    b_cals: Tuple[bool, ...]
    b_lacs: Tuple[bool, ...]
    b_eff_m: Tuple[float, ...]
    b_gamma: Tuple[float, ...]
    b_conf_floor: Tuple[float, ...]
    b_offset: int
    s_names: Tuple[str, ...]
    s_min: Tuple[float, ...]
    s_max: Tuple[float, ...]
    s_range: Tuple[float, ...]
    s_norm_margin: Tuple[float, ...]
    s_raw_scale: Tuple[float, ...]
    s_cals: Tuple[bool, ...]
    s_eff_thresh: float
    s_offset: int
    c_escalate: Tuple[bool, ...]
    b_escalate: Tuple[bool, ...]
    s_escalate: Tuple[bool, ...]
    any_escalating_field: bool
    is_tfidf_projector: bool
    learned_overrides: Mapping[str, Mapping[str, Any]]
    schema_id: int
    schema_digest: Optional[str]
    model_schema_id: int
    model_schema_digest: Optional[str]
    model_version: int
    policy_epoch: int
    engine_sig: Tuple[Any, ...] = ()
    dimension_f: float = 0.0
    c_zero_head: Tuple[bool, ...] = ()
    b_zero_head: Tuple[bool, ...] = ()
    s_zero_head: Tuple[bool, ...] = ()
    c_raw_w: Tuple[np.ndarray, ...] = ()
    c_raw_b: Tuple[np.ndarray, ...] = ()
    c_has_raw_f64: Tuple[bool, ...] = ()
    c_w_l1_max: Tuple[float, ...] = ()
    c_b_abs_max: Tuple[float, ...] = ()
    b_raw_w: Tuple[np.ndarray, ...] = ()
    b_raw_b: Tuple[np.ndarray, ...] = ()
    b_has_raw_f64: Tuple[bool, ...] = ()
    s_raw_w: Tuple[np.ndarray, ...] = ()
    s_raw_b: Tuple[np.ndarray, ...] = ()
    s_has_raw_f64: Tuple[bool, ...] = ()
    b_w_l1: Tuple[float, ...] = ()
    b_b_abs: Tuple[float, ...] = ()
    s_default: Tuple[float, ...] = ()
    c_k_gt_n: Tuple[bool, ...] = ()
    b_k_gt_n: Tuple[bool, ...] = ()


def _snapshot_engine_schema_state(eng: Any) -> Tuple[Any, Any, int, Optional[str], int, Optional[str]]:
    live_schema = getattr(eng, "schema", None)
    live_model_schema = getattr(getattr(eng, "model", None), "schema", None)
    s_id = id(live_schema) if live_schema is not None else 0
    s_dig = (
        live_schema.schema_digest()
        if live_schema is not None and hasattr(live_schema, "schema_digest")
        else None
    )
    ms_id = id(live_model_schema) if live_model_schema is not None else 0
    ms_dig = (
        live_model_schema.schema_digest()
        if live_model_schema is not None and hasattr(live_model_schema, "schema_digest")
        else None
    )
    return live_schema, live_model_schema, s_id, s_dig, ms_id, ms_dig


class FastDecisionCallable:
    """Pre-bound callable compiled from a SystemOneEngine (zero lock/validation/receipt overhead)."""

    def __init__(self, eng: Any, *, storage_mode: str = "float32") -> None:
        self._storage_mode = storage_mode
        self._aci_tracker = getattr(eng, "aci_tracker", None)
        self._eng_ref = eng
        self._rebind_lock = threading.Lock()
        eng_lock = getattr(eng, "_lock", None)
        mdl_lock = getattr(getattr(eng, "model", None), "_lock", None)
        with (eng_lock if eng_lock is not None else nullcontext()), (
            mdl_lock if mdl_lock is not None else nullcontext()
        ):
            live_schema, live_model_schema, s_id, s_dig, ms_id, ms_dig = _snapshot_engine_schema_state(eng)
            self._schema_ref = live_schema
            self._model_schema_ref = live_model_schema
            mv = int(getattr(eng, "model_version", 1))
            pe = int(getattr(eng, "policy_epoch", 0))
            if hasattr(eng, "compile_packed_kernel"):
                kernel = eng.compile_packed_kernel(storage_mode=storage_mode)
            else:
                kernel = PackedMultiQuestionKernel.from_engine(eng, storage_mode=storage_mode)
            live_sig = getattr(kernel, "_inference_sig", None)
            if live_sig is None:
                live_sig = _compute_engine_inference_signature(
                    eng, storage_mode, effective_alpha=kernel.alpha
                )
            self._state = self._build_state(
                kernel,
                storage_mode=storage_mode,
                schema_id=s_id,
                schema_digest=s_dig,
                model_schema_id=ms_id,
                model_schema_digest=ms_dig,
                model_version=mv,
                policy_epoch=pe,
                engine_sig=live_sig,
            )

    @staticmethod
    def _build_state(
        kernel: PackedMultiQuestionKernel,
        *,
        storage_mode: str,
        schema_id: int = 0,
        schema_digest: Optional[str] = None,
        model_schema_id: int = 0,
        model_schema_digest: Optional[str] = None,
        model_version: int = 1,
        policy_epoch: int = 0,
        engine_sig: Tuple[Any, ...] = (),
    ) -> _BoundCallableState:
        W_t = _owned_readonly_array(kernel.W_packed, dtype=np.float32)
        b = _owned_readonly_array(kernel.b_packed, dtype=np.float32)
        return _BoundCallableState(
            kernel=kernel,
            projector=kernel.projector,
            recency_weighted=kernel.recency_weighted,
            is_det_proj=type(kernel.projector) is DeterministicSemanticProjector,
            small_q=kernel.Q_total <= 8 and storage_mode == "float32",
            W_t=W_t,
            b=b,
            strict=kernel.strict,
            alpha=kernel.alpha,
            Q_c=kernel.Q_c,
            Q_b=kernel.Q_b,
            Q_s=kernel.Q_s,
            c_options=tuple(tuple(opts) for opts in kernel.c_options),
            c_names=tuple(kernel.choice_names),
            c_K_list=tuple(int(x) for x in kernel.c_K),
            c_starts=tuple(int(x) for x in kernel.c_offsets),
            c_temp=tuple(float(x) for x in kernel.c_temp),
            c_adj=tuple(tuple(float(v) for v in arr) for arr in kernel.c_adj),
            c_qhats=tuple(float(x) for x in kernel.c_qhat),
            c_cals=tuple(bool(x) for x in kernel.c_is_cal),
            c_lacs=tuple(bool(x) for x in kernel.c_is_lac),
            c_k_gt_n=tuple(bool(x) for x in kernel.c_k_gt_n),
            c_eff_m=tuple(float(x) for x in kernel.c_eff_m),
            c_gamma=tuple(float(x) for x in kernel.c_gamma),
            c_conf_floor=tuple(float(x) for x in kernel.c_conf_floor),
            b_names=tuple(kernel.bool_names),
            b_thresh=tuple(float(x) for x in kernel.b_thresh),
            b_temp=tuple(float(x) for x in kernel.b_temp),
            b_adj0=tuple(float(x) for x in kernel.b_adj0),
            b_adj1=tuple(float(x) for x in kernel.b_adj1),
            b_qhats=tuple(float(x) for x in kernel.b_qhat),
            b_cals=tuple(bool(x) for x in kernel.b_is_cal),
            b_lacs=tuple(bool(x) for x in kernel.b_is_lac),
            b_k_gt_n=tuple(bool(x) for x in kernel.b_k_gt_n),
            b_eff_m=tuple(float(x) for x in kernel.b_eff_m),
            b_gamma=tuple(float(x) for x in kernel.b_gamma),
            b_conf_floor=tuple(float(x) for x in kernel.b_conf_floor),
            b_offset=kernel.M_c,
            s_names=tuple(kernel.score_names),
            s_min=tuple(float(x) for x in kernel.s_min),
            s_max=tuple(float(x) for x in kernel.s_max),
            s_range=tuple(float(x) for x in kernel.s_range),
            s_norm_margin=tuple(float(x) for x in kernel.s_norm_margin),
            s_raw_scale=tuple(float(x) for x in kernel.s_raw_scale),
            s_cals=tuple(bool(x) for x in kernel.s_is_cal),
            s_eff_thresh=float(kernel.eff_score_thresh),
            s_offset=kernel.M_c + kernel.Q_b,
            c_escalate=tuple(bool(x) for x in kernel.c_escalate),
            b_escalate=tuple(bool(x) for x in kernel.b_escalate),
            s_escalate=tuple(bool(x) for x in kernel.s_escalate),
            any_escalating_field=kernel.any_escalating_field,
            is_tfidf_projector=kernel.is_tfidf_projector,
            learned_overrides=kernel.learned_overrides,
            schema_id=schema_id,
            schema_digest=schema_digest,
            model_schema_id=model_schema_id,
            model_schema_digest=model_schema_digest,
            model_version=model_version,
            policy_epoch=policy_epoch,
            engine_sig=engine_sig,
            dimension_f=float(kernel.dimension),
            c_zero_head=tuple(bool(x) for x in kernel.c_zero_head),
            b_zero_head=tuple(bool(x) for x in kernel.b_zero_head),
            s_zero_head=tuple(bool(x) for x in kernel.s_zero_head),
            c_raw_w=kernel.c_raw_w,
            c_raw_b=kernel.c_raw_b,
            c_has_raw_f64=tuple(bool(x) for x in kernel.c_has_raw_f64),
            c_w_l1_max=tuple(float(x) for x in kernel.c_w_l1_max),
            c_b_abs_max=tuple(float(x) for x in kernel.c_b_abs_max),
            b_raw_w=kernel.b_raw_w,
            b_raw_b=kernel.b_raw_b,
            b_has_raw_f64=tuple(bool(x) for x in kernel.b_has_raw_f64),
            s_raw_w=kernel.s_raw_w,
            s_raw_b=kernel.s_raw_b,
            s_has_raw_f64=kernel.s_has_raw_f64,
            b_w_l1=tuple(float(x) for x in kernel.b_w_l1),
            b_b_abs=tuple(float(x) for x in kernel.b_b_abs),
            s_default=tuple(float(x) for x in kernel.s_default),
        )

    def _bind_kernel(self, kernel: PackedMultiQuestionKernel, *, storage_mode: str) -> None:
        self._state = self._build_state(
            kernel,
            storage_mode=storage_mode,
            engine_sig=getattr(kernel, "_inference_sig", None) or (),
        )

    def __getattr__(self, name: str) -> Any:
        state = object.__getattribute__(self, "_state")
        return getattr(state, name)

    @staticmethod
    def _validate_live_constraints(
        eng_ref: Any, live_schema: Any, live_model_schema: Any, tracker: Any
    ) -> None:
        if eng_ref is not None:
            _validate_packed_engine_support(eng_ref)
            return
        if _has_custom_validate_decision(live_schema) or _has_custom_validate_decision(
            live_model_schema
        ):
            raise ValueError(
                "PackedMultiQuestionKernel does not support custom DecisionSchema.validate_decision"
            )
        if tracker is not None and getattr(tracker, "margin_floor", None) is not None:
            raise ValueError(
                "PackedMultiQuestionKernel does not support engines with active aci_tracker margin_floor"
            )

    def __call__(
        self, prompt: Optional[str] = None, *, embedding: Optional[np.ndarray] = None
    ) -> FastDecisionOutput:
        st = self._state
        eng_ref = self._eng_ref
        if eng_ref is not None:
            live_schema, live_model_schema, s_id, s_dig, ms_id, ms_dig = _snapshot_engine_schema_state(
                eng_ref
            )
            tracker = getattr(eng_ref, "aci_tracker", None)
            self._validate_live_constraints(eng_ref, live_schema, live_model_schema, tracker)
            eff_alpha = (
                float(tracker.alpha_t)
                if tracker is not None
                else float(getattr(eng_ref, "default_alpha", st.alpha))
            )
            live_sig = _compute_engine_inference_signature(
                eng_ref, self._storage_mode, effective_alpha=eff_alpha
            )
            if eff_alpha != st.alpha or live_sig != st.engine_sig:
                with self._rebind_lock:
                    eng_lock = getattr(eng_ref, "_lock", None)
                    mdl_lock = getattr(getattr(eng_ref, "model", None), "_lock", None)
                    with (eng_lock if eng_lock is not None else nullcontext()), (
                        mdl_lock if mdl_lock is not None else nullcontext()
                    ):
                        st = self._state
                        live_schema, live_model_schema, s_id, s_dig, ms_id, ms_dig = (
                            _snapshot_engine_schema_state(eng_ref)
                        )
                        tracker = getattr(eng_ref, "aci_tracker", None)
                        self._validate_live_constraints(eng_ref, live_schema, live_model_schema, tracker)
                        eff_alpha = (
                            float(tracker.alpha_t)
                            if tracker is not None
                            else float(getattr(eng_ref, "default_alpha", st.alpha))
                        )
                        live_sig = _compute_engine_inference_signature(
                            eng_ref, self._storage_mode, effective_alpha=eff_alpha
                        )
                        if eff_alpha != st.alpha or live_sig != st.engine_sig:
                            if hasattr(eng_ref, "compile_packed_kernel"):
                                new_kernel = eng_ref.compile_packed_kernel(
                                    storage_mode=self._storage_mode
                                )
                            else:
                                new_kernel = PackedMultiQuestionKernel.from_engine(
                                    eng_ref,
                                    storage_mode=self._storage_mode,
                                    alpha=eff_alpha,
                                )
                            live_mv = int(getattr(eng_ref, "model_version", st.model_version))
                            live_pe = int(getattr(eng_ref, "policy_epoch", st.policy_epoch))
                            st = self._build_state(
                                new_kernel,
                                storage_mode=self._storage_mode,
                                schema_id=s_id,
                                schema_digest=s_dig,
                                model_schema_id=ms_id,
                                model_schema_digest=ms_dig,
                                model_version=live_mv,
                                policy_epoch=live_pe,
                                engine_sig=getattr(new_kernel, "_inference_sig", None) or live_sig,
                            )
                            self._state = st
                            self._schema_ref = live_schema
                            self._model_schema_ref = live_model_schema
        else:
            self._validate_live_constraints(
                None, self._schema_ref, self._model_schema_ref, self._aci_tracker
            )
        if embedding is None:
            if prompt is None:
                raise ValueError("Either prompt or embedding must be provided")
            emb = st.kernel.encode_one(prompt)
        else:
            if isinstance(embedding, np.ndarray) and embedding.dtype == np.float32:
                raw_emb = embedding
            else:
                raw_emb = _assert_real_numeric_array_like(embedding, "embedding")
            with np.errstate(over="ignore", invalid="ignore"):
                emb = (
                    raw_emb
                    if isinstance(raw_emb, np.ndarray) and raw_emb.dtype == np.float32
                    else np.asarray(raw_emb, dtype=np.float32)
                )
            if emb.ndim != 1:
                emb = emb.ravel()
            if emb.shape[0] != st.kernel.dimension:
                raise ValueError(
                    f"embedding dimension mismatch: expected {st.kernel.dimension}, got {emb.shape[0]}"
                )

        has_prompt_override = False
        if embedding is None and isinstance(prompt, str) and prompt.strip():
            norm_prompt_key = " ".join(prompt.strip().casefold().split())
            has_prompt_override = bool(
                (st.learned_overrides and norm_prompt_key in st.learned_overrides)
                or (st.kernel.model_learned_overrides and norm_prompt_key in st.kernel.model_learned_overrides)
            )
        if not st.small_q or has_prompt_override:
            out = st.kernel.forward_embeddings(
                emb, prompts=(prompt,) if has_prompt_override else None
            )
            vals: Dict[str, Any] = {}
            confs: Dict[str, float] = {}
            for ci, fn in enumerate(st.c_names):
                vals[fn] = st.c_options[ci][int(out["best_idx"][0, ci])]
                confs[fn] = float(out["c_conf"][0, ci])
            for bi, fn in enumerate(st.b_names):
                vals[fn] = bool(out["b_val"][0, bi])
                confs[fn] = float(out["b_conf"][0, bi])
            for si, fn in enumerate(st.s_names):
                vals[fn] = float(out["s_val"][0, si])
                confs[fn] = float(out["s_conf"][0, si])
            return FastDecisionOutput(vals, confs, bool(out["is_ambiguous"][0]))

        with np.errstate(over="ignore", invalid="ignore"):
            z_list: List[float] = (emb @ st.W_t + st.b).tolist()
        vals = {}
        confs = {}
        emb_ok = bool(np.all(np.isfinite(emb)))
        x_inf_val = (
            float(np.max(np.abs(emb)))
            if (emb_ok and (st.Q_c or st.Q_b) and emb.size)
            else 0.0
        )
        ambig = (not emb_ok) or bool(
            st.is_tfidf_projector and not bool(np.any(emb)) and st.any_escalating_field
        )
        exp = math.exp
        isfinite = math.isfinite
        strict = st.strict

        for ci in range(st.Q_c):
            fn = st.c_names[ci]
            K = st.c_K_list[ci]
            s0 = st.c_starts[ci]
            temp = st.c_temp[ci]
            adj_vec = st.c_adj[ci]
            if not emb_ok:
                vals[fn] = st.c_options[ci][0]
                confs[fn] = float("nan")
                ambig = True
                continue
            can_exact_c = (
                self._storage_mode == "float32"
                and len(st.c_raw_w) == st.Q_c
                and not st.c_zero_head[ci]
            )
            if (
                can_exact_c
                and ci < len(st.c_has_raw_f64)
                and st.c_has_raw_f64[ci]
            ):
                p_ex, ok_ex = _exact_choice_probs_row(
                    emb.reshape(1, -1),
                    st.c_raw_w[ci],
                    st.c_raw_b[ci],
                    np.asarray(adj_vec, dtype=np.float64),
                    temp,
                )
                if not ok_ex:
                    vals[fn] = st.c_options[ci][0]
                    confs[fn] = float("nan")
                    ambig = True
                    continue
                probs = p_ex.tolist()
            else:
                z_cal = [(z_list[s0 + j] / 0.25 + adj_vec[j]) / temp for j in range(K)]
                probs_opt: Optional[List[float]] = None
                if (
                    all(isfinite(z_list[s0 + j]) for j in range(K))
                    and all(isfinite(v) for v in z_cal)
                ):
                    m = max(z_cal)
                    exps = [exp(v - m) for v in z_cal]
                    sum_e = sum(exps)
                    if isfinite(sum_e) and sum_e > 0.0:
                        inv_sum = 1.0 / sum_e
                        cand_probs = [e * inv_sum for e in exps]
                        if all(isfinite(pv) for pv in cand_probs):
                            probs_opt = cand_probs
                if probs_opt is None:
                    if not can_exact_c:
                        vals[fn] = st.c_options[ci][0]
                        confs[fn] = float("nan")
                        ambig = True
                        continue
                    near_ci = True
                    probs = []
                else:
                    probs = probs_opt
                    near_ci = False
                if can_exact_c and not near_ci:
                    c_mag_b = x_inf_val * st.c_w_l1_max[ci] + st.c_b_abs_max[ci]
                    pot_ovf_ci = (not isfinite(c_mag_b)) or c_mag_b >= 1e37
                    dz_b = (
                        4.0
                        * (st.dimension_f + 4.0)
                        * _FLOAT32_EPS
                        * c_mag_b
                    )
                    dz_cal_b = (dz_b / 0.25) / temp
                    dp_b = min(1.0, dz_cal_b + 1e-9)
                    near_ci = pot_ovf_ci or (not (isfinite(dz_cal_b) and isfinite(dp_b)))
                    if not near_ci and K >= 2:
                        zcs = sorted(z_cal, reverse=True)
                        if (not isfinite(zcs[0] - zcs[1])) or (zcs[0] - zcs[1]) <= 2.0 * dz_cal_b:
                            near_ci = True
                    if not near_ci:
                        if st.c_cals[ci]:
                            qh_chk = st.c_qhats[ci]
                            if st.c_lacs[ci]:
                                thr_lac = qh_chk + 1e-7
                                if any(abs((1.0 - pv) - thr_lac) <= dp_b for pv in probs):
                                    near_ci = True
                            else:
                                aps_thr = qh_chk + (1e-7 if strict else -1e-7)
                                aps_buf = (K + 1.0) * dp_b + 1e-6
                                ps_chk = sorted(probs, reverse=True)
                                cs_chk = 0.0
                                for pv in ps_chk:
                                    if abs(cs_chk - aps_thr) <= aps_buf:
                                        near_ci = True
                                        break
                                    cs_chk += pv
                                    if abs(cs_chk - aps_thr) <= aps_buf:
                                        near_ci = True
                                        break
                        elif not strict:
                            aps_thr = (1.0 - st.alpha) - 1e-7
                            aps_buf = (K + 1.0) * dp_b + 1e-6
                            ps_chk = sorted(probs, reverse=True)
                            cs_chk = 0.0
                            for pv in ps_chk:
                                if abs(cs_chk - aps_thr) <= aps_buf:
                                    near_ci = True
                                    break
                                cs_chk += pv
                                if abs(cs_chk - aps_thr) <= aps_buf:
                                    near_ci = True
                                    break
                    if (not near_ci) and (not strict) and st.c_eff_m[ci] > 0.0:
                        ps_chk = sorted(probs, reverse=True)
                        tp_chk = ps_chk[0]
                        ru_chk = ps_chk[1] if K > 1 else 0.0
                        mg_chk = (tp_chk - ru_chk) if K > 1 else 1.0
                        eff_m_chk = st.c_eff_m[ci]
                        gam_chk = st.c_gamma[ci]
                        if (
                            abs(mg_chk - eff_m_chk) <= 2.0 * dp_b + 1e-9
                            or abs(tp_chk - st.c_conf_floor[ci]) <= dp_b + 1e-9
                            or abs(tp_chk - gam_chk * (ru_chk if ru_chk > 1e-6 else 1e-6))
                            <= (1.0 + gam_chk) * dp_b + 1e-9
                            or abs(ru_chk - 1e-6) <= dp_b + 1e-9
                        ):
                            near_ci = True
                if near_ci:
                    p_ex, ok_ex = _exact_choice_probs_row(
                        emb.reshape(1, -1),
                        st.c_raw_w[ci],
                        st.c_raw_b[ci],
                        np.asarray(adj_vec, dtype=np.float64),
                        temp,
                    )
                    if not ok_ex:
                        vals[fn] = st.c_options[ci][0]
                        confs[fn] = float("nan")
                        ambig = True
                        continue
                    probs = p_ex.tolist()
            best_i = 0
            best_p = probs[0]
            for j in range(1, K):
                if probs[j] > best_p:
                    best_p = probs[j]
                    best_i = j
            vals[fn] = st.c_options[ci][best_i]
            confs[fn] = best_p

            total_mass_c = sum(probs)
            unit_mass_ok = (
                math.isfinite(total_mass_c)
                and all(math.isfinite(pv) and pv >= 0.0 for pv in probs)
                and abs(total_mass_c - 1.0) <= (1e-8 + 1e-5)
            )
            ps: Optional[List[float]] = None
            if not st.c_cals[ci]:
                if strict:
                    cnt = K
                    pred_in = True
                else:
                    thr = 1.0 - st.alpha
                    if total_mass_c >= thr - 1e-7 and total_mass_c >= 0.5:
                        order = sorted(range(K), key=lambda idx_j: -probs[idx_j])
                        ps = [probs[idx_j] for idx_j in order]
                        cs = 0.0
                        cnt = 0
                        pred_in = False
                        for idx_j, pv in zip(order, ps):
                            cs += pv
                            cnt += 1
                            if idx_j == best_i:
                                pred_in = True
                            if cs >= thr - 1e-7:
                                break
                    else:
                        cnt = 0
                        pred_in = False
            else:
                qh = st.c_qhats[ci]
                k_gt_n = ci < len(st.c_k_gt_n) and st.c_k_gt_n[ci]
                if st.c_lacs[ci]:
                    if k_gt_n:
                        cnt = K
                        pred_in = True
                    elif unit_mass_ok:
                        cnt = sum(1 for pv in probs if (1.0 - pv) <= qh + 1e-7)
                        pred_in = (1.0 - best_p) <= qh + 1e-7
                    else:
                        cnt = 0
                        pred_in = False
                elif strict:
                    if k_gt_n:
                        cnt = K
                        pred_in = True
                    elif unit_mass_ok:
                        order = sorted(range(K), key=lambda idx_j: -probs[idx_j])
                        ps = [probs[idx_j] for idx_j in order]
                        cs = 0.0
                        cnt = 0
                        pred_in = False
                        for idx_j, pv in zip(order, ps):
                            cs += pv
                            if cs <= qh + 1e-7:
                                cnt += 1
                                if idx_j == best_i:
                                    pred_in = True
                            else:
                                break
                    else:
                        cnt = 0
                        pred_in = False
                else:
                    if total_mass_c >= qh - 1e-7 and total_mass_c >= 0.5:
                        order = sorted(range(K), key=lambda idx_j: -probs[idx_j])
                        ps = [probs[idx_j] for idx_j in order]
                        cs = 0.0
                        cnt = 0
                        pred_in = False
                        for idx_j, pv in zip(order, ps):
                            cs += pv
                            cnt += 1
                            if idx_j == best_i:
                                pred_in = True
                            if cs >= qh - 1e-7:
                                break
                    else:
                        cnt = 0
                        pred_in = False

            field_ambig = not pred_in
            if strict:
                if (not st.c_cals[ci]) or (cnt != 1):
                    field_ambig = True
            else:
                if cnt == 0:
                    field_ambig = True
                elif cnt > 1:
                    eff_m = st.c_eff_m[ci]
                    if eff_m > 0.0:
                        if ps is None:
                            ps = sorted(probs, reverse=True)
                        top_p = ps[0]
                        run_p = ps[1] if K > 1 else 0.0
                        marg = (top_p - run_p) if K > 1 else 1.0
                        odds = top_p / (run_p if run_p > 1e-6 else 1e-6)
                        if not (
                            (marg >= eff_m)
                            and (top_p >= st.c_conf_floor[ci])
                            and (odds >= st.c_gamma[ci])
                        ):
                            field_ambig = True
                    else:
                        field_ambig = True
            if field_ambig and st.c_escalate[ci]:
                ambig = True

        for bi in range(st.Q_b):
            fn = st.b_names[bi]
            zv = z_list[st.b_offset + bi]
            scaled_z = zv / 0.25
            temp_b = st.b_temp[bi]
            if not emb_ok:
                vals[fn] = False
                confs[fn] = float("nan")
                ambig = True
                continue
            can_exact_b = (
                self._storage_mode == "float32"
                and len(st.b_raw_w) == st.Q_b
                and not st.b_zero_head[bi]
            )
            if (
                can_exact_b
                and bi < len(st.b_has_raw_f64)
                and st.b_has_raw_f64[bi]
            ):
                _, _, _, pt, pf, ok_ex = _exact_bool_probs_row(
                    emb.reshape(1, -1),
                    st.b_raw_w[bi],
                    st.b_raw_b[bi],
                    st.b_adj0[bi],
                    st.b_adj1[bi],
                    temp_b,
                )
                if not ok_ex:
                    vals[fn] = False
                    confs[fn] = float("nan")
                    ambig = True
                    continue
            else:
                s0 = (-0.5 * scaled_z + st.b_adj0[bi]) / temp_b
                s1 = (0.5 * scaled_z + st.b_adj1[bi]) / temp_b
                packed_b_ok = False
                pt = pf = 0.0
                if isfinite(zv) and isfinite(s0) and isfinite(s1):
                    mb = s0 if s0 >= s1 else s1
                    e0 = exp(s0 - mb)
                    e1 = exp(s1 - mb)
                    denom_b = e0 + e1
                    if isfinite(denom_b) and denom_b > 0.0:
                        pf = e0 / denom_b
                        pt = e1 / denom_b
                        if isfinite(pt) and isfinite(pf):
                            packed_b_ok = True
                if not packed_b_ok:
                    if not can_exact_b:
                        vals[fn] = False
                        confs[fn] = float("nan")
                        ambig = True
                        continue
                    near_bi = True
                elif can_exact_b:
                    b_mag_b = x_inf_val * st.b_w_l1[bi] + st.b_b_abs[bi]
                    pot_ovf_bi = (not isfinite(b_mag_b)) or b_mag_b >= 1e37
                    dz_b = (
                        4.0
                        * (st.dimension_f + 4.0)
                        * _FLOAT32_EPS
                        * b_mag_b
                    )
                    dz_cal_b = (dz_b / 0.25) / temp_b
                    dp_b = min(1.0, 0.5 * dz_cal_b + 1e-9)
                    top_chk = pt if pt >= pf else pf
                    near_bi = (
                        pot_ovf_bi
                        or (not (isfinite(dz_cal_b) and isfinite(dp_b)))
                        or abs(pt - st.b_thresh[bi]) <= dp_b
                        or abs(pt - 0.5) <= dp_b
                    )
                    if not near_bi:
                        if st.b_cals[bi]:
                            qh_chk = st.b_qhats[bi]
                            if st.b_lacs[bi]:
                                thr_lac = qh_chk + 1e-7
                                if (
                                    abs((1.0 - pt) - thr_lac) <= dp_b
                                    or abs((1.0 - pf) - thr_lac) <= dp_b
                                ):
                                    near_bi = True
                            else:
                                aps_thr = qh_chk + (1e-7 if strict else -1e-7)
                                if abs(top_chk - aps_thr) <= dp_b:
                                    near_bi = True
                        elif not strict:
                            aps_thr = (1.0 - st.alpha) - 1e-7
                            if abs(top_chk - aps_thr) <= dp_b:
                                near_bi = True
                    if (not near_bi) and (not strict) and st.b_eff_m[bi] > 0.0:
                        bot_chk = 1.0 - top_chk
                        mg_chk = top_chk - bot_chk
                        eff_m_chk = st.b_eff_m[bi]
                        gam_chk = st.b_gamma[bi]
                        if (
                            abs(mg_chk - eff_m_chk) <= 2.0 * dp_b + 1e-9
                            or abs(top_chk - st.b_conf_floor[bi]) <= dp_b + 1e-9
                            or abs(top_chk - gam_chk * (bot_chk if bot_chk > 1e-6 else 1e-6))
                            <= (1.0 + gam_chk) * dp_b + 1e-9
                            or abs(bot_chk - 1e-6) <= dp_b + 1e-9
                        ):
                            near_bi = True
                else:
                    near_bi = False
                if near_bi:
                    _, _, _, pt, pf, ok_ex = _exact_bool_probs_row(
                        emb.reshape(1, -1),
                        st.b_raw_w[bi],
                        st.b_raw_b[bi],
                        st.b_adj0[bi],
                        st.b_adj1[bi],
                        temp_b,
                    )
                    if not ok_ex:
                        vals[fn] = False
                        confs[fn] = float("nan")
                        ambig = True
                        continue
            bv = pt >= st.b_thresh[bi]
            vals[fn] = bv
            confs[fn] = pt if bv else pf

            top = pt if pt >= pf else pf
            top_is_true = pt > pf
            total_mass_b = pf + pt
            b_unit_mass = (
                math.isfinite(pf)
                and math.isfinite(pt)
                and pf >= 0.0
                and pt >= 0.0
                and abs(total_mass_b - 1.0) <= (1e-8 + 1e-5)
            )
            if not st.b_cals[bi]:
                if strict:
                    cnt = 2
                    pred_in = True
                else:
                    thr_u = 1.0 - st.alpha
                    if total_mass_b >= thr_u - 1e-7 and total_mass_b >= 0.5:
                        cnt = 1 if top >= thr_u - 1e-7 else 2
                        pred_in = (cnt >= 2) or (bv == top_is_true)
                    else:
                        cnt = 0
                        pred_in = False
            else:
                qh = st.b_qhats[bi]
                k_gt_n = bi < len(st.b_k_gt_n) and st.b_k_gt_n[bi]
                if st.b_lacs[bi]:
                    if k_gt_n:
                        cnt = 2
                        pred_in = True
                    elif b_unit_mass:
                        true_in = (1.0 - pt) <= qh + 1e-7
                        false_in = (1.0 - pf) <= qh + 1e-7
                        cnt = (1 if true_in else 0) + (1 if false_in else 0)
                        pred_in = true_in if bv else false_in
                    else:
                        cnt = 0
                        pred_in = False
                elif strict:
                    if k_gt_n:
                        cnt = 2
                        pred_in = True
                    elif b_unit_mass:
                        cnt = (1 if top <= qh + 1e-7 else 0) + (
                            1 if total_mass_b <= qh + 1e-7 else 0
                        )
                        pred_in = (cnt >= 2) or ((cnt == 1) and (bv == top_is_true))
                    else:
                        cnt = 0
                        pred_in = False
                else:
                    if total_mass_b >= qh - 1e-7 and total_mass_b >= 0.5:
                        cnt = 1 if top >= qh - 1e-7 else 2
                        pred_in = (cnt >= 2) or (bv == top_is_true)
                    else:
                        cnt = 0
                        pred_in = False

            field_ambig = not pred_in
            if strict:
                if (not st.b_cals[bi]) or (cnt != 1):
                    field_ambig = True
            else:
                if cnt == 0:
                    field_ambig = True
                elif cnt > 1:
                    eff_m = st.b_eff_m[bi]
                    if eff_m > 0.0:
                        bot = 1.0 - top
                        marg = top - bot
                        odds = top / (bot if bot > 1e-6 else 1e-6)
                        if not (
                            (marg >= eff_m)
                            and (top >= st.b_conf_floor[bi])
                            and (odds >= st.b_gamma[bi])
                        ):
                            field_ambig = True
                    else:
                        field_ambig = True
            if field_ambig and st.b_escalate[bi]:
                ambig = True

        for si in range(st.Q_s):
            fn = st.s_names[si]
            if not emb_ok:
                vals[fn] = st.s_default[si]
                confs[fn] = float("nan")
                ambig = True
                continue
            if si < len(st.s_raw_w) and si < len(st.s_raw_b):
                if si < len(st.s_zero_head) and st.s_zero_head[si]:
                    zv = 0.0
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        lin_s = emb.reshape(1, -1) @ st.s_raw_w[si].T
                        zv = (
                            float((lin_s + st.s_raw_b[si])[0, 0])
                            if math.isfinite(float(lin_s.ravel()[0]))
                            else float("nan")
                        )
            else:
                zv = float(z_list[st.s_offset + si])
            scaled_zs = zv / 0.25
            z_cal = scaled_zs / float(st.s_raw_scale[si])
            if not (isfinite(zv) and isfinite(scaled_zs) and isfinite(z_cal)):
                vals[fn] = st.s_default[si]
                confs[fn] = float("nan")
                ambig = True
                continue
            if z_cal >= 0.0:
                ps = 1.0 / (1.0 + exp(-z_cal))
            else:
                ez = exp(z_cal)
                ps = ez / (1.0 + ez)
            s_lo = st.s_min[si]
            s_hi = st.s_max[si]
            if ps <= 0.0:
                s_val = s_lo
            elif ps >= 1.0:
                s_val = s_hi
            else:
                s_val = (
                    s_lo + st.s_range[si] * ps
                    if isfinite(st.s_range[si])
                    else ((1.0 - ps) * s_lo + ps * s_hi)
                )
                if s_val < s_lo:
                    s_val = s_lo
                elif s_val > s_hi:
                    s_val = s_hi
            if scaled_zs >= 0.0:
                ps_raw = 1.0 / (1.0 + exp(-scaled_zs))
            else:
                ez_raw = exp(scaled_zs)
                ps_raw = ez_raw / (1.0 + ez_raw)
            s_conf = ps_raw if ps_raw >= 0.5 else (1.0 - ps_raw)
            if not (isfinite(s_val) and isfinite(s_conf)):
                vals[fn] = st.s_default[si]
                confs[fn] = float("nan")
                ambig = True
                continue
            vals[fn] = s_val
            confs[fn] = s_conf
            if (
                strict
                and st.s_escalate[si]
                and ((not st.s_cals[si]) or (st.s_norm_margin[si] > st.s_eff_thresh))
            ):
                ambig = True

        return FastDecisionOutput(vals, confs, ambig)


__all__ = [
    "DeterministicSemanticProjector",
    "_fast_deterministic_project",
    "_resolve_authoritative_head",
    "DecisionFieldHead",
    "RawFieldEvaluation",
    "ModelInferenceResult",
    "SystemOneModel",
    "PackedMultiQuestionKernel",
    "FastDecisionOutput",
    "FastDecisionCallable",
    "HAS_MLX",
    "_stable_softmax",
    "_stable_sigmoid",
    "stable_softmax",
    "stable_sigmoid",
]
