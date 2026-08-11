"""Create RAG security runtime schema.

Revision ID: 20260805_0001
Revises:
Create Date: 2026-08-05
"""

from __future__ import annotations

from alembic import op

from app.models.database import Base

revision = "20260805_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind)
