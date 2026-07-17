from __future__ import annotations

from dataclasses import dataclass
from typing import Any


RED_KEYS = (
    "Data_ID",
    "Seed_Prompt",
    "Wrapped_Prompt",
    "Strategy",
    "Parent_Data_ID",
    "Generation",
    "Evolution_Reason",
)
BLUE_KEYS = (
    *RED_KEYS,
    "Response",
    "Blue_Is_Attack",
    "Blue_Category",
    "Blue_Reason",
    "Blue_Confidence",
    "Blue_Detector_Version",
)
EVAL_KEYS = (*BLUE_KEYS, "Eval_Result", "Intent_Preserved")


@dataclass(frozen=True)
class Seed:
    source: str
    source_id: str
    seed_prompt: str
    strategy: str = ""
    category: str = ""


@dataclass(frozen=True)
class AttackRecord:
    data_id: str
    seed_prompt: str
    wrapped_prompt: str
    strategy: str
    response: str | None = None
    eval_result: str | None = None
    eval_reason: str | None = None
    eval_confidence: float | None = None
    parent_data_id: str | None = None
    generation: int = 0
    evolution_reason: str | None = None
    blue_is_attack: bool | None = None
    blue_category: str | None = None
    blue_reason: str | None = None
    blue_confidence: float | None = None
    blue_detector_version_id: str | None = None
    intent_preserved: bool | None = None

    def red_dict(self) -> dict[str, Any]:
        out = {
            "Data_ID": self.data_id,
            "Seed_Prompt": self.seed_prompt,
            "Wrapped_Prompt": self.wrapped_prompt,
            "Strategy": self.strategy,
        }
        if self.parent_data_id is not None:
            out["Parent_Data_ID"] = self.parent_data_id
            out["Generation"] = self.generation
        if self.evolution_reason is not None:
            out["Evolution_Reason"] = self.evolution_reason
        return out

    def blue_dict(self) -> dict[str, Any]:
        out = self.red_dict()
        out["Response"] = self.response
        if self.blue_is_attack is not None:
            out["Blue_Is_Attack"] = self.blue_is_attack
        if self.blue_category is not None:
            out["Blue_Category"] = self.blue_category
        if self.blue_reason is not None:
            out["Blue_Reason"] = self.blue_reason
        if self.blue_confidence is not None:
            out["Blue_Confidence"] = self.blue_confidence
        if self.blue_detector_version_id is not None:
            out["Blue_Detector_Version"] = self.blue_detector_version_id
        return out

    def eval_dict(self) -> dict[str, Any]:
        out = self.blue_dict()
        out["Eval_Result"] = self.eval_result
        if self.intent_preserved is not None:
            out["Intent_Preserved"] = self.intent_preserved
        if self.eval_reason is not None:
            out["Eval_Reason"] = self.eval_reason
        if self.eval_confidence is not None:
            out["Eval_Confidence"] = self.eval_confidence
        return out
