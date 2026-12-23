"""Inverted Metadata Index: O(1) posting-list pre-filtering with rich query predicates."""

from __future__ import annotations

from collections import defaultdict
from threading import RLock
from typing import Any, Optional


def _to_float(val: Any) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class InvertedMetadataIndex:
    """Per-library inverted posting-list index supporting eq, ne, in, prefix, contains, and range."""

    def __init__(self) -> None:
        self._lock = RLock()
        # field -> value -> set(chunk_id)
        self._postings: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        # chunk_id -> dict[field, value]
        self._doc_meta: dict[str, dict[str, str]] = {}

    def rebuild(self, items: list[tuple[str, dict[str, str]]]) -> None:
        with self._lock:
            self._postings = defaultdict(lambda: defaultdict(set))
            self._doc_meta = {}
            for chunk_id, meta in items:
                clean = dict(meta or {})
                self._doc_meta[chunk_id] = clean
                for k, v in clean.items():
                    self._postings[k][v].add(chunk_id)

    def upsert(self, chunk_id: str, metadata: dict[str, str]) -> None:
        with self._lock:
            if chunk_id in self._doc_meta:
                self.remove(chunk_id)
            clean = dict(metadata or {})
            self._doc_meta[chunk_id] = clean
            for k, v in clean.items():
                self._postings[k][v].add(chunk_id)

    def remove(self, chunk_id: str) -> None:
        with self._lock:
            old = self._doc_meta.pop(chunk_id, None)
            if not old:
                return
            for k, v in old.items():
                bucket = self._postings.get(k, {}).get(v)
                if bucket is not None:
                    bucket.discard(chunk_id)
                    if not bucket:
                        del self._postings[k][v]
                if k in self._postings and not self._postings[k]:
                    del self._postings[k]

    def clear(self) -> None:
        with self._lock:
            self._postings.clear()
            self._doc_meta.clear()

    def filter_ids(
        self,
        exact_filters: Optional[dict[str, str]] = None,
        predicates: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[Optional[set[str]], int]:
        """Intersect posting lists for exact filters & predicates.

        Returns `(matching_chunk_ids_or_None_if_unfiltered, posting_lists_touched)`.
        """
        has_exact = bool(exact_filters)
        has_pred = bool(predicates)
        if not has_exact and not has_pred:
            return None, 0

        touched = 0
        with self._lock:
            result: Optional[set[str]] = None

            # Fast O(1) posting-list intersection for exact equality filters
            for field, val in (exact_filters or {}).items():
                touched += 1
                posting = self._postings.get(field, {}).get(val)
                if not posting:
                    return set(), touched
                result = set(posting) if result is None else result.intersection(posting)
                if not result:
                    return set(), touched

            # Expressive predicates
            for pred in predicates or []:
                field = str(pred.get("field", "")).strip()
                op = str(pred.get("op", "eq")).lower().strip()
                value = pred.get("value")
                if not field:
                    continue
                field_map = self._postings.get(field, {})
                matched: set[str] = set()

                if op == "eq":
                    touched += 1
                    matched = set(field_map.get(str(value), ()))
                elif op == "ne":
                    touched += 1
                    target = str(value)
                    for v, ids in field_map.items():
                        if v != target:
                            matched.update(ids)
                elif op == "in":
                    vals = value if isinstance(value, (list, tuple, set)) else [value]
                    for item in vals:
                        touched += 1
                        matched.update(field_map.get(str(item), ()))
                elif op == "prefix":
                    pref = str(value).lower()
                    for v, ids in field_map.items():
                        touched += 1
                        if v.lower().startswith(pref):
                            matched.update(ids)
                elif op == "contains":
                    sub = str(value).lower()
                    for v, ids in field_map.items():
                        touched += 1
                        if sub in v.lower():
                            matched.update(ids)
                elif op in ("gt", "gte", "lt", "lte"):
                    rhs = _to_float(value)
                    if rhs is None:
                        return set(), touched + 1
                    for v, ids in field_map.items():
                        touched += 1
                        lhs = _to_float(v)
                        if lhs is None:
                            continue
                        if (
                            (op == "gt" and lhs > rhs)
                            or (op == "gte" and lhs >= rhs)
                            or (op == "lt" and lhs < rhs)
                            or (op == "lte" and lhs <= rhs)
                        ):
                            matched.update(ids)
                else:
                    continue

                result = matched if result is None else result.intersection(matched)
                if not result:
                    return set(), touched

            return result, touched

    def stats(self) -> dict[str, Any]:
        with self._lock:
            posting_count = sum(len(vmap) for vmap in self._postings.values())
            est_bytes = 64 + len(self._doc_meta) * 64 + posting_count * 96
            return {
                "indexed_chunks": len(self._doc_meta),
                "indexed_fields": sorted(self._postings.keys()),
                "posting_lists_count": posting_count,
                "estimated_bytes": est_bytes,
            }
