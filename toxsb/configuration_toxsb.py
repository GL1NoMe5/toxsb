"""Standalone HuggingFace configurations for ToxSB (SnowBall MoE, Gen 1..Gen 4).

Supports BOTH:
- `ToxSBConfig` (`model_type="toxsb"`, extends `Qwen3_5Config`) for multimodal Vision generations (`Gen 3`, `Gen 4`).
- `ToxSBTextConfig` (`model_type="toxsb_text"`, extends `Qwen3_5TextConfig`) for text-only generations (`Gen 1`, `Gen 2`).
"""

from __future__ import annotations

from typing import Any

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig

DEFAULT_TOXSB_EXPERT_NAMES: list[str] = [
    "E0_ISO_C",
    "E1_Backend_SQL",
    "E2_Frontend_Vision",
    "E3_Repo_SWE",
]


class ToxSBConfig(Qwen3_5Config):
    """Configuration class for `ToxSBForConditionalGeneration` (multimodal Vision `Gen 3` / `Gen 4`)."""

    model_type = "toxsb"

    def __init__(
        self,
        toxsb_surgery: dict[str, Any] | None = None,
        toxsb_generation: str = "Gen 4 v1.0",
        toxsb_expert_names: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.toxsb_surgery: dict[str, Any] = dict(toxsb_surgery) if toxsb_surgery is not None else {}
        self.toxsb_generation: str = str(toxsb_generation)
        self.toxsb_expert_names: list[str] = (
            list(toxsb_expert_names) if toxsb_expert_names is not None else list(DEFAULT_TOXSB_EXPERT_NAMES)
        )


class ToxSBTextConfig(Qwen3_5TextConfig):
    """Configuration class for `ToxSBForCausalLM` (text-only `Gen 1` / `Gen 2`)."""

    model_type = "toxsb_text"

    def __init__(
        self,
        toxsb_surgery: dict[str, Any] | None = None,
        toxsb_generation: str = "Gen 2 v1.0",
        toxsb_expert_names: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.toxsb_surgery: dict[str, Any] = dict(toxsb_surgery) if toxsb_surgery is not None else {}
        self.toxsb_generation: str = str(toxsb_generation)
        self.toxsb_expert_names: list[str] = (
            list(toxsb_expert_names) if toxsb_expert_names is not None else list(DEFAULT_TOXSB_EXPERT_NAMES)
        )
