"""Online shot centroids are cached between lessons, and stored shots are capped per class.

Both apply to `ChoiceField` heads with more than 8 options that are taught online
with the default `DeterministicSemanticProjector`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

import system1.core.model as model_module
from system1 import ChoiceField, DecisionSchema, SystemOneEngine

_WORDS = (
    "alpha", "bravo", "cedar", "delta", "ember", "fjord",
    "glade", "harbor", "ivory", "jasper", "kelp", "lumen",
)
_OPTIONS = tuple(f"topic_{i:02d}" for i in range(len(_WORDS)))


class _TwelveTopicSchema(DecisionSchema):
    intent = ChoiceField(
        options=_OPTIONS,
        descriptions={opt: f"{word} requests and {word} questions" for opt, word in zip(_OPTIONS, _WORDS)},
    )


def _lesson(word: str, n: int) -> str:
    return f"please handle the {word} item number {n} for my {word} account"


def _taught_engine(rounds: int) -> SystemOneEngine:
    engine = SystemOneEngine(_TwelveTopicSchema, strict_mode=False, use_cache=False)
    for n in range(rounds):
        for opt, word in zip(_OPTIONS, _WORDS):
            engine.learn(_lesson(word, n), {"intent": opt})
    return engine


def _reference_centroids(head) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """The centroid computation as `compute_logits` performed it before the cache."""
    shots_p, shots_c = head._online_shots_p, head._online_shots_c
    k_cls, dim = head.weights.shape[0], head.dimension
    all_p = [v for k in range(k_cls) for v in shots_p[k]]
    all_c = [v for k in range(k_cls) for v in shots_c[k]] if shots_c is not None else []
    if not all_p:
        return None
    mu_p = np.mean(all_p, axis=0)
    mu_c = np.mean(all_c, axis=0) if all_c else np.zeros(dim, dtype=np.float32)
    w_p = np.zeros((k_cls, dim), dtype=np.float32)
    w_c = np.zeros((k_cls, dim), dtype=np.float32)
    for k in range(k_cls):
        if shots_p[k]:
            cp = np.mean(shots_p[k], axis=0) - mu_p
            norm = float(np.linalg.norm(cp))
            if norm > 1e-12:
                w_p[k] = (cp / norm).astype(np.float32)
        if shots_c is not None and shots_c[k]:
            cc = np.mean(shots_c[k], axis=0) - mu_c
            norm = float(np.linalg.norm(cc))
            if norm > 1e-12:
                w_c[k] = (cc / norm).astype(np.float32)
    return w_p, w_c, len(all_p)


def _assert_matches_reference(head) -> None:
    got = head._shot_centroid_matrices()
    want = _reference_centroids(head)
    assert got is not None and want is not None
    assert np.array_equal(got[0], want[0])
    assert np.array_equal(got[1], want[1])
    assert got[2] == want[2]


def test_centroids_are_reused_across_decisions_and_match_the_uncached_result():
    engine = _taught_engine(rounds=3)
    head = engine.model.heads["intent"]
    prompt = "can you handle the cedar item for my account"

    first = engine.decide(prompt, record_receipt=False)
    cache = head._shot_centroid_cache
    assert cache is not None
    engine.decide("a harbor question about my harbor account", record_receipt=False)
    assert head._shot_centroid_cache is cache

    _assert_matches_reference(head)
    head._shot_centroid_cache = None
    cold = engine.decide(prompt, record_receipt=False)
    assert cold.values == first.values
    assert cold.probabilities == first.probabilities
    assert cold.conformal_sets == first.conformal_sets


def test_a_new_lesson_refreshes_the_cached_centroids():
    engine = _taught_engine(rounds=2)
    head = engine.model.heads["intent"]
    engine.decide("handle the delta item", record_receipt=False)
    before = head._shot_centroid_matrices()
    assert before is not None

    engine.learn(_lesson("delta", 99), {"intent": "topic_03"})

    after = head._shot_centroid_matrices()
    assert after is not None
    assert after[2] == before[2] + 1
    assert not np.array_equal(after[0], before[0])
    _assert_matches_reference(head)


def test_restoring_a_snapshot_discards_centroids_from_the_rolled_back_state():
    engine = _taught_engine(rounds=2)
    head = engine.model.heads["intent"]
    prompt = "handle the ember item for my ember account"
    emb = engine.model.encode(prompt)
    before = head.compute_logits(emb, prompts=prompt).copy()

    snap = head._snapshot_state()
    engine.learn(_lesson("ember", 77), {"intent": "topic_04"})
    assert not np.array_equal(head.compute_logits(emb, prompts=prompt), before)
    head._restore_state(snap)

    assert np.array_equal(head.compute_logits(emb, prompts=prompt), before)
    _assert_matches_reference(head)


def test_cached_centroid_matrices_are_read_only():
    engine = _taught_engine(rounds=1)
    state = engine.model.heads["intent"]._shot_centroid_matrices()
    assert state is not None
    assert not state[0].flags.writeable
    assert not state[1].flags.writeable


def test_shots_are_capped_per_class_and_the_newest_are_kept(monkeypatch):
    monkeypatch.setattr(model_module, "MAX_ONLINE_SHOTS_PER_CLASS", 4)
    engine = _taught_engine(rounds=1)
    head = engine.model.heads["intent"]

    appended_p: List[np.ndarray] = [head._online_shots_p[2][-1]]
    appended_c: List[np.ndarray] = [head._online_shots_c[2][-1]]
    for n in range(1, 8):
        engine.learn(_lesson("cedar", n), {"intent": "topic_02"})
        appended_p.append(head._online_shots_p[2][-1])
        appended_c.append(head._online_shots_c[2][-1])

    assert len(head._online_shots_p[2]) == 4
    assert len(head._online_shots_c[2]) == 4
    assert all(kept is new for kept, new in zip(head._online_shots_p[2], appended_p[-4:]))
    assert all(kept is new for kept, new in zip(head._online_shots_c[2], appended_c[-4:]))
    assert [len(g) for i, g in enumerate(head._online_shots_p) if i != 2] == [1] * 11

    _assert_matches_reference(head)
    result = engine.decide("handle the cedar item number 7 for my cedar account", record_receipt=False)
    assert result.values["intent"] == "topic_02"


def test_default_cap_bounds_a_class_that_keeps_receiving_lessons():
    assert model_module.MAX_ONLINE_SHOTS_PER_CLASS == 64
    engine = _taught_engine(rounds=1)
    head = engine.model.heads["intent"]
    for n in range(1, 70):
        engine.learn(_lesson("kelp", n), {"intent": "topic_10"})
    assert len(head._online_shots_p[10]) == 64
    assert len(head._online_shots_c[10]) == 64


def test_capped_shots_round_trip_and_a_larger_saved_bank_is_trimmed_on_its_next_lesson(tmp_path, monkeypatch):
    engine = _taught_engine(rounds=6)
    path = tmp_path / "twelve_topics.s1m"
    engine.save(str(path))

    monkeypatch.setattr(model_module, "MAX_ONLINE_SHOTS_PER_CLASS", 4)
    reloaded = SystemOneEngine.load(str(path))
    head = reloaded.model._field_heads["intent"]
    assert [len(g) for g in head._online_shots_p] == [6] * 12

    reloaded.learn(_lesson("glade", 50), {"intent": "topic_06"})
    head = reloaded.model._field_heads["intent"]
    assert len(head._online_shots_p[6]) == 4
    assert len(head._online_shots_c[6]) == 4
    assert [len(g) for i, g in enumerate(head._online_shots_p) if i != 6] == [6] * 11

    capped_path = tmp_path / "twelve_topics_capped.s1m"
    reloaded.save(str(capped_path))
    again = SystemOneEngine.load(str(capped_path))
    assert [len(g) for g in again.model._field_heads["intent"]._online_shots_p] == [6] * 6 + [4] + [6] * 5
