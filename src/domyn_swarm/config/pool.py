# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from pydantic import BaseModel, Field


class SwarmPoolElement(BaseModel):
    name: str = Field(
        description="Label identifying this swarm within the pool.",
    )
    config_path: str = Field(
        description=(
            "Path to a `DomynLLMSwarmConfig` YAML file describing this swarm. Read "
            "with `DomynLLMSwarmConfig.read` when the pool is built."
        ),
    )


class SwarmPoolConfig(BaseModel):
    pool: list[SwarmPoolElement] = Field(
        description="The swarms making up the pool, one entry per swarm.",
    )
