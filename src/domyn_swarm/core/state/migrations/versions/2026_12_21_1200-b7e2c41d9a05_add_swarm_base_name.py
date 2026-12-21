# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""add swarm base name

Revision ID: b7e2c41d9a05
Revises: 424c918692e9
Create Date: 2026-12-21 12:00:00.000000

"""
from collections.abc import Sequence
import json

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "b7e2c41d9a05"
down_revision: str | Sequence[str] | None = "424c918692e9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("swarm") as batch_op:
        batch_op.add_column(sa.Column("base_name", sa.String(), nullable=True))
        batch_op.create_index("ix_swarm_base_name", ["base_name"], unique=False)

    conn = op.get_bind()
    rows = conn.execute(sa.text("SELECT deployment_name, cfg FROM swarm")).fetchall()
    for deployment_name, cfg in rows:
        if isinstance(cfg, str):
            cfg = json.loads(cfg)
        base_name = cfg.get("name") if isinstance(cfg, dict) else None
        conn.execute(
            sa.text("UPDATE swarm SET base_name = :base_name WHERE deployment_name = :name"),
            {"base_name": base_name, "name": deployment_name},
        )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("swarm") as batch_op:
        batch_op.drop_index("ix_swarm_base_name")
        batch_op.drop_column("base_name")
