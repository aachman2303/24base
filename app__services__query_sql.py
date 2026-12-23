"""MemSQL: Safe zero-dependency SQL-like hybrid query parser & executor over MemCloud.

Supports:
  - SELECT <cols|*> FROM <library_name> [SIMILAR TO '<text>'] [WHERE <cond> (AND <cond>)*] [ORDER BY score|field ASC|DESC] [LIMIT N]
  - SELECT <field>, COUNT(*) FROM <library_name> [WHERE ...] GROUP BY <field> [ORDER BY COUNT(*) DESC] [LIMIT N]
"""

from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any, Optional

from app.services.benchmark_service import hashed_text_embedding

_COND_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(=|!=|<>|>=|<=|>|<|LIKE|IN)\s*(.+?)\s*$",
    re.IGNORECASE,
)

_SELECT_RE = re.compile(
    r"^\s*SELECT\s+(?P<select>.+?)\s+FROM\s+(?P<from>[A-Za-z0-9_.\-]+)"
    r"(?:\s+SIMILAR\s+TO\s+['\"](?P<similar>[^'\"]+)['\"])?"
    r"(?:\s+WHERE\s+(?P<where>.+?))?"
    r"(?:\s+GROUP\s+BY\s+(?P<groupby>[A-Za-z_][A-Za-z0-9_]*))?"
    r"(?:\s+ORDER\s+BY\s+(?P<orderby>.+?))?"
    r"(?:\s+LIMIT\s+(?P<limit>\d+))?"
    r"\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)


def _strip_quotes(val: str) -> str:
    v = val.strip()
    if len(v) >= 2 and ((v[0] == "'" and v[-1] == "'") or (v[0] == '"' and v[-1] == '"')):
        return v[1:-1]
    return v


def _parse_where(clause: Optional[str]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    exact: dict[str, str] = {}
    predicates: list[dict[str, Any]] = []
    if not clause:
        return exact, predicates

    parts = re.split(r"\s+AND\s+", clause.strip(), flags=re.IGNORECASE)
    for part in parts:
        m = _COND_RE.match(part)
        if not m:
            raise ValueError(f"Unsupported WHERE condition: {part!r}")
        field, op_raw, rhs_raw = m.group(1), m.group(2).upper(), m.group(3).strip()
        if op_raw == "=":
            exact[field] = _strip_quotes(rhs_raw)
        elif op_raw in ("!=", "<>"):
            predicates.append({"field": field, "op": "ne", "value": _strip_quotes(rhs_raw)})
        elif op_raw == "LIKE":
            pattern = _strip_quotes(rhs_raw)
            if pattern.endswith("%") and not pattern.startswith("%"):
                predicates.append({"field": field, "op": "prefix", "value": pattern[:-1]})
            else:
                predicates.append(
                    {"field": field, "op": "contains", "value": pattern.strip("%")}
                )
        elif op_raw == "IN":
            inner = rhs_raw.strip()
            if inner.startswith("(") and inner.endswith(")"):
                inner = inner[1:-1]
            vals = [_strip_quotes(x) for x in inner.split(",") if x.strip()]
            predicates.append({"field": field, "op": "in", "value": vals})
        elif op_raw == ">":
            predicates.append({"field": field, "op": "gt", "value": _strip_quotes(rhs_raw)})
        elif op_raw == ">=":
            predicates.append({"field": field, "op": "gte", "value": _strip_quotes(rhs_raw)})
        elif op_raw == "<":
            predicates.append({"field": field, "op": "lt", "value": _strip_quotes(rhs_raw)})
        elif op_raw == "<=":
            predicates.append({"field": field, "op": "lte", "value": _strip_quotes(rhs_raw)})
    return exact, predicates


def execute_memsql(service: Any, query: str) -> dict[str, Any]:
    """Parse and execute a safe read-only MemSQL query directly on MemCloud."""
    t0 = time.perf_counter()
    match = _SELECT_RE.match(query)
    if not match:
        raise ValueError(
            "Invalid MemSQL syntax. Example: "
            "SELECT text, category, score FROM simd-float32-catalog "
            "SIMILAR TO 'cloud shard' WHERE region LIKE 'us-%' LIMIT 5"
        )

    select_raw = match.group("select").strip()
    lib_name = match.group("from").strip()
    similar_text = match.group("similar")
    where_clause = match.group("where")
    groupby = match.group("groupby")
    orderby = match.group("orderby")
    limit = max(1, min(100, int(match.group("limit") or 10)))

    # Resolve library by name or ID and ensure index is ready before acquiring read_lock()
    libs = service.libraries.list_libraries()
    lib = next((item for item in libs if item.name == lib_name or item.id == lib_name), None)
    if lib is None:
        available = ", ".join(item.name for item in libs) or "(none — load demo dataset first)"
        raise LookupError(f"Library {lib_name!r} not found. Available: {available}")

    if hasattr(service.indices, "ensure_index_ready"):
        service.indices.ensure_index_ready(lib.id)

    exact_filters, predicates = _parse_where(where_clause)
    cols = [c.strip() for c in select_raw.split(",") if c.strip()]

    with service.indices.read_lock():
        # Re-resolve inside read_lock() so library, index, and chunks belong to one atomic version
        libs = service.libraries.list_libraries()
        lib = next(
            (item for item in libs if item.name == lib_name or item.id == lib_name),
            None,
        )
        if lib is None:
            available = ", ".join(item.name for item in libs) or "(none — load demo dataset first)"
            raise LookupError(f"Library {lib_name!r} not found. Available: {available}")

        # Execute GROUP BY aggregation using the O(1) inverted index candidate set
        if groupby:
            inv = service.indices._inverted.get(lib.id)
            if (exact_filters or predicates) and inv is not None:
                allowed_ids, postings_touched = inv.filter_ids(
                    exact_filters=exact_filters, predicates=predicates
                )
                chunks = [
                    c
                    for cid in (allowed_ids or set())
                    if (c := service.repository.get_chunk(cid)) is not None
                ]
            else:
                postings_touched = 0
                chunks = service.repository.list_chunks(lib.id)
                if exact_filters:
                    chunks = [
                        c
                        for c in chunks
                        if all(c.metadata.get(k) == v for k, v in exact_filters.items())
                    ]

            counts = Counter(c.metadata.get(groupby, "(null)") for c in chunks)
            pairs = list(counts.items())
            desc = bool(orderby and "DESC" in orderby.upper()) or (orderby is None)
            pairs.sort(key=lambda x: x[1], reverse=desc)
            rows = [{groupby: k, "count": v} for k, v in pairs[:limit]]
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "query": query.strip(),
                "library": lib.name,
                "mode": "aggregation",
                "columns": [groupby, "count"],
                "rows": rows,
                "row_count": len(rows),
                "plan": {
                    "operation": "GROUP BY",
                    "group_field": groupby,
                    "exact_filters": exact_filters,
                    "predicates": predicates,
                    "posting_lists_touched": postings_touched,
                    "execution_time_ms": elapsed_ms,
                    "data_version": service.indices.get_data_version(),
                },
            }

        # Hybrid Vector + SQL query
        if similar_text:
            dim = lib.embedding_dim or 32
            q_vec = hashed_text_embedding(similar_text, dim=dim)
            raw_hits, qp = service.indices.search_with_plan(
                lib.id,
                q_vec,
                limit,
                exact_filters,
                where=predicates,
                filter_mode="auto",
                use_cache=True,
            )
            rows_full: list[dict[str, Any]] = []
            for cid, score in raw_hits:
                chunk = service.repository.get_chunk(cid)
                if not chunk:
                    continue
                row = {
                    "chunk_id": chunk.id[:8],
                    "text": chunk.text,
                    "score": round(score, 4),
                    **chunk.metadata,
                }
                rows_full.append(row)
            exec_plan = {
                "operation": "HYBRID_VECTOR_SQL",
                "similar_to": similar_text,
                "exact_filters": exact_filters,
                "predicates": predicates,
                **qp,
            }
        else:
            # Pure metadata/table scan pushed down to O(1) inverted posting lists
            _, _, _ = service.indices._get_or_rebuild_index(lib.id)
            inv = service.indices._inverted.get(lib.id)
            postings_touched = 0
            if (exact_filters or predicates) and inv is not None:
                allowed_ids, postings_touched = inv.filter_ids(
                    exact_filters=exact_filters, predicates=predicates
                )
                chunks = [
                    c
                    for cid in (allowed_ids or set())
                    if (c := service.repository.get_chunk(cid)) is not None
                ]
            else:
                chunks = service.repository.list_chunks(lib.id)
            rows_full = [
                {
                    "chunk_id": c.id[:8],
                    "text": c.text,
                    "score": 1.0,
                    **c.metadata,
                }
                for c in chunks[:limit]
            ]
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            exec_plan = {
                "operation": "INVERTED_INDEX_SCAN" if (exact_filters or predicates) else "MEMORY_SCAN",
                "exact_filters": exact_filters,
                "predicates": predicates,
                "posting_lists_touched": postings_touched,
                "candidates_scanned": len(rows_full),
                "execution_time_ms": elapsed_ms,
                "data_version": service.indices.get_data_version(),
            }

    # Projection
    if cols == ["*"]:
        out_cols = list(rows_full[0].keys()) if rows_full else ["chunk_id", "text", "score"]
        projected = rows_full
    else:
        out_cols = cols
        projected = [{col: r.get(col) for col in out_cols} for r in rows_full]

    return {
        "query": query.strip(),
        "library": lib.name,
        "mode": "select",
        "columns": out_cols,
        "rows": projected,
        "row_count": len(projected),
        "plan": exec_plan,
    }
