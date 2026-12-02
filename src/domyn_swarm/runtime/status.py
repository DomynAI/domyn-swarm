# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3

from domyn_swarm.runtime.watchdog import ReplicaState


@dataclass
class ReplicaStatusRow:
    swarm_id: str
    replica_id: int
    node: str | None
    port: int | None
    state: str | None
    http_ready: int | None
    exit_code: int | None
    exit_signal: int | None
    fail_reason: str | None
    last_seen: str | None


def read_replica_statuses(db_path: Path, swarm_id: str) -> list[ReplicaStatusRow]:
    if not db_path.exists():
        return []

    try:
        with closing(sqlite3.connect(db_path.as_posix())) as conn:
            cur = conn.execute(
                """
                SELECT swarm_id, replica_id, node, port, state, http_ready,
                       exit_code, exit_signal, fail_reason, last_seen
                FROM replica_status
                WHERE swarm_id = ?
                ORDER BY replica_id
                """,
                (swarm_id,),
            )
            rows = cur.fetchall()
    except sqlite3.Error:
        return []

    return [
        ReplicaStatusRow(
            swarm_id=row[0],
            replica_id=row[1],
            node=row[2],
            port=row[3],
            state=row[4],
            http_ready=row[5],
            exit_code=row[6],
            exit_signal=row[7],
            fail_reason=row[8],
            last_seen=row[9],
        )
        for row in rows
    ]


@dataclass
class SwarmReplicaSummary:
    total: int
    running: int
    http_ready: int
    failed: int

    fail_reasons: dict[str, int]
    example_fail_reason: str | None = None


def read_swarm_summary(db_path: Path, swarm_id: str) -> SwarmReplicaSummary | None:
    """Summarize the replica rows of a swarm in the watchdog database.

    Returns:
        The counts, or ``None`` when the database, its table, or the rows for
        ``swarm_id`` do not exist yet.
    """
    rows = read_replica_statuses(db_path, swarm_id)
    if not rows:
        return None

    failed_rows = [r for r in rows if r.state in (ReplicaState.FAILED, ReplicaState.EXITED)]
    reasons = Counter(r.fail_reason for r in failed_rows if r.fail_reason)
    return SwarmReplicaSummary(
        total=len(rows),
        running=sum(r.state == ReplicaState.RUNNING for r in rows),
        http_ready=sum(bool(r.http_ready) for r in rows),
        failed=len(failed_rows),
        fail_reasons=dict(reasons),
        example_fail_reason=reasons.most_common(1)[0][0] if reasons else None,
    )
