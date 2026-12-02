# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from domyn_swarm.config.settings import get_settings

DB_NAME = "swarm.db"


def state_db_path() -> Path:
    """Return the state database path without triggering a schema upgrade."""
    return get_settings().home / DB_NAME


def make_db_url(db_path: Path) -> str:
    return f"sqlite:///{db_path}"


def create_engine_for(db_path: Path):
    # check_same_thread=False lets us reuse connections in a CLI that may hand
    # off work across threads (Rich, Typer callbacks, etc.).
    return create_engine(
        make_db_url(db_path),
        future=True,
        echo=False,
        connect_args={"check_same_thread": False},
    )


def make_session_factory(db_path: Path):
    engine = create_engine_for(db_path)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
