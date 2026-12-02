# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from sqlalchemy.orm import Session

from domyn_swarm.core.state.db import create_engine_for
from domyn_swarm.core.state.models import Base, ReplicaStatus
from domyn_swarm.runtime.status import SwarmReplicaSummary, read_swarm_summary
from domyn_swarm.runtime.watchdog import ReplicaState


def _seed(db_path, rows):
    engine = create_engine_for(db_path)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all([ReplicaStatus(swarm_id=s, replica_id=i, **kw) for s, i, kw in rows])
        session.commit()


def test_summary_counts_states_readiness_and_failure_reasons(tmp_path):
    db_path = tmp_path / "watchdog.db"
    _seed(
        db_path,
        [
            ("s1", 0, dict(state=ReplicaState.RUNNING, http_ready=True)),
            ("s1", 1, dict(state=ReplicaState.RUNNING, http_ready=False)),
            ("s1", 2, dict(state=ReplicaState.FAILED, http_ready=False, fail_reason="oom")),
            ("s1", 3, dict(state=ReplicaState.EXITED, http_ready=False, fail_reason="oom")),
            ("s1", 4, dict(state=ReplicaState.FAILED, http_ready=False, fail_reason="boom")),
            ("s1", 5, dict(state=ReplicaState.EXITED, http_ready=False)),
            ("s1", 6, dict(state=ReplicaState.STARTING, http_ready=True, fail_reason="ignored")),
            ("other", 0, dict(state=ReplicaState.FAILED, http_ready=False, fail_reason="x")),
        ],
    )

    summary = read_swarm_summary(db_path, "s1")

    assert summary == SwarmReplicaSummary(
        total=7,
        running=2,
        http_ready=2,
        failed=4,
        fail_reasons={"oom": 2, "boom": 1},
        example_fail_reason="oom",
    )


def test_summary_is_none_without_rows_for_the_swarm(tmp_path):
    db_path = tmp_path / "watchdog.db"
    _seed(db_path, [("other", 0, dict(state=ReplicaState.RUNNING, http_ready=True))])

    assert read_swarm_summary(db_path, "s1") is None


def test_summary_is_none_without_database_or_table(tmp_path):
    assert read_swarm_summary(tmp_path / "missing.db", "s1") is None

    empty = tmp_path / "empty.db"
    empty.touch()
    assert read_swarm_summary(empty, "s1") is None


def test_summary_is_none_when_database_cannot_be_opened(tmp_path):
    db_path = tmp_path / "watchdog.db"
    db_path.mkdir()

    assert read_swarm_summary(db_path, "s1") is None
