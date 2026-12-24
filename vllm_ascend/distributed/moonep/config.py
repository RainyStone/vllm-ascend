# SPDX-License-Identifier: Apache-2.0
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator

from vllm_ascend.config_utils import config


@config(config=ConfigDict(frozen=True, extra="forbid"))
class MoonEPConfig:
    """MoonEP settings shared by all expert-parallel ranks for the lifetime of a service."""

    enable_moonep: bool = Field(default=False, strict=True)
    transport_type: Literal["mte"] = "mte"
    prefetch_overlap: Literal["none", "dispatch"] = "dispatch"
    cached_expert_count: int = Field(default=0, ge=0, strict=True)
    shmem_bootstrap_type: Literal["ipport", "uid"] = "ipport"
    shmem_bootstrap_port: int = Field(default=28765, ge=1, le=65535, strict=True)
    pool_token_capacity_tiers: tuple[Annotated[int, Field(gt=0, strict=True)], ...] | None = None
    pool_max_tier_count: int = Field(default=32, gt=0, strict=True)
    pool_memory_budget_mib: int = Field(default=2048, strict=True)
    planning_num_cores: Annotated[int, Field(ge=8, le=56, strict=True)] | None = None
    planning_load_stats_barrier_mode: Literal["auto", "push", "pull"] = "auto"

    @field_validator("pool_token_capacity_tiers")
    @classmethod
    def _normalize_tiers(cls, tiers: tuple[int, ...] | None) -> tuple[int, ...] | None:
        return tuple(sorted(set(tiers))) if tiers else None
