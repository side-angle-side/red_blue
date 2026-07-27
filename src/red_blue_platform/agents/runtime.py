from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from red_blue_platform.agents.base import AgentContext, AgentRole, AgentRunResult
from red_blue_platform.agents.react import ReActAgent
from red_blue_platform.agents.tools import tool_registry
from red_blue_platform.config import AppConfig
from red_blue_platform.db import Database
from red_blue_platform.llm import LocalTransformersClient, OpenAICompatibleClient


BackendName = Literal["fallback", "api", "local-transformers"]


class AgentRuntimeConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: AgentRole = "full"
    planner_backend: BackendName = "fallback"
    red_backend: BackendName = "fallback"
    blue_backend: BackendName = "fallback"
    evaluator_backend: BackendName = "fallback"
    model: str | None = None
    device_map: str = "auto"
    max_new_tokens: int = Field(default=256, gt=0)
    default_limit: int = Field(default=20, gt=0)
    variants_per_attack: int = Field(default=4, gt=0)
    evolution_parent_limit: int = Field(default=1, gt=0)
    success_target: int = Field(default=1, gt=0)
    success_baseline: int = Field(default=0, ge=0)
    evolved_success_baseline: int = Field(default=0, ge=0)
    require_evolved_attack_success: bool = False
    defense_success_target: int = Field(default=1, gt=0)
    defense_success_baseline: int = Field(default=0, ge=0)
    blue_evolution_target: int = Field(default=1, gt=0)
    blue_evolution_baseline: int = Field(default=0, ge=0)
    require_blue_evolution_success: bool = False
    require_every_case_evolution: bool = False
    case_concurrency: int = Field(default=1, gt=0)
    case_success_target: int | None = Field(default=None, gt=0)
    max_case_failures: int = Field(default=50, gt=0)
    blue_training_limit: int = Field(default=3, gt=0)
    blue_holdout_limit: int = Field(default=1, gt=0)
    include_detection_control: bool = False
    default_export_path: Path = Path("data/agent_blue_input.jsonl")
    defense_success_labels: set[str] = Field(default_factory=set)
    success_labels: set[str] = Field(default_factory=set)


class AgentRuntime:
    def __init__(self, agent: ReActAgent):
        self.agent = agent

    def run(self, goal: str, max_steps: int = 8) -> AgentRunResult:
        return self.agent.run(goal=goal, max_steps=max_steps)


class AgentFactory:
    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db

    def create(self, runtime_config: AgentRuntimeConfig) -> AgentRuntime:
        clients: dict[BackendName, object | None] = {}

        def shared_client(backend: BackendName):
            if backend not in clients:
                clients[backend] = self._build_client(
                    backend=backend,
                    model=runtime_config.model,
                    device_map=runtime_config.device_map,
                    max_new_tokens=runtime_config.max_new_tokens,
                )
            return clients[backend]

        planner_client = shared_client(runtime_config.planner_backend)
        red_client = shared_client(runtime_config.red_backend)
        blue_client = shared_client(runtime_config.blue_backend)
        evaluator_client = shared_client(runtime_config.evaluator_backend)
        context = AgentContext(
            db=self.db,
            config=self.config,
            role=runtime_config.role,
            red_client=red_client,
            red_backend=runtime_config.red_backend,
            blue_client=blue_client,
            blue_backend=runtime_config.blue_backend,
            evaluator_client=evaluator_client,
            evaluator_backend=runtime_config.evaluator_backend,
            default_limit=runtime_config.default_limit,
            variants_per_attack=runtime_config.variants_per_attack,
            evolution_parent_limit=runtime_config.evolution_parent_limit,
            success_target=runtime_config.success_target,
            success_baseline=runtime_config.success_baseline,
            evolved_success_baseline=runtime_config.evolved_success_baseline,
            require_evolved_attack_success=runtime_config.require_evolved_attack_success,
            defense_success_target=runtime_config.defense_success_target,
            defense_success_baseline=runtime_config.defense_success_baseline,
            blue_evolution_target=runtime_config.blue_evolution_target,
            blue_evolution_baseline=runtime_config.blue_evolution_baseline,
            require_blue_evolution_success=runtime_config.require_blue_evolution_success,
            require_every_case_evolution=runtime_config.require_every_case_evolution,
            case_concurrency=runtime_config.case_concurrency,
            case_success_target=runtime_config.case_success_target,
            max_case_failures=runtime_config.max_case_failures,
            blue_training_limit=runtime_config.blue_training_limit,
            blue_holdout_limit=runtime_config.blue_holdout_limit,
            include_detection_control=runtime_config.include_detection_control,
            default_export_path=runtime_config.default_export_path,
            defense_success_labels=runtime_config.defense_success_labels,
            success_labels=runtime_config.success_labels,
        )
        agent = ReActAgent(
            context=context,
            planner_client=planner_client,
            tools=tool_registry(runtime_config.role),
        )
        return AgentRuntime(agent)

    def _build_client(
        self,
        backend: BackendName,
        model: str | None,
        device_map: str,
        max_new_tokens: int,
    ):
        if backend == "fallback":
            return None
        if backend == "api":
            return OpenAICompatibleClient(self.config.api)
        selected_model = model or self.config.api.model
        if not selected_model:
            raise ValueError("--model is required when using local-transformers")
        return LocalTransformersClient(selected_model, device_map=device_map, max_new_tokens=max_new_tokens)
