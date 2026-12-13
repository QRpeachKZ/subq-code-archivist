"""Typed state and telemetry models for subq-code-archivist."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


StrategyName = Literal["NO_CHANGE", "KEEP_ORDER", "APPEND_DELTA", "REORDER"]
EndpointName = Literal["responses", "chat"]


class SymbolInfo(BaseModel):
    """A source symbol extracted from a syntax tree."""

    model_config = ConfigDict(extra="forbid")

    name: str
    type: str = Field(validation_alias=AliasChoices("type", "kind"))
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    signature: str | None = None

    @property
    def kind(self) -> str:
        """Alias for callers that reserve ``type`` as a Python builtin."""

        return self.type


class FileRecord(BaseModel):
    """Persistent metadata for one indexed source file."""

    model_config = ConfigDict(extra="forbid")

    path: str
    language: str
    raw_sha256: str
    code_sha256: str
    raw_tokens: int = Field(ge=0)
    stripped_tokens: int = Field(ge=0)
    mtime_ns: int
    size: int = Field(ge=0)
    symbols: list[SymbolInfo] = Field(default_factory=list)
    commit_count: int = Field(default=0, ge=0)
    last_commit_ts: float | None = None
    local_edit_ema: float = Field(default=0.0, ge=0.0)
    volatility_score: float = Field(default=0.0, ge=0.0)


class DeltaEntry(BaseModel):
    """A compact superseding change appended after a frozen base prefix."""

    model_config = ConfigDict(extra="forbid")

    path: str
    action: Literal["modified", "added", "deleted"]
    sequence: int = Field(ge=1)
    code_sha256: str | None = None
    language: str | None = None
    tokens: int = Field(default=0, ge=0)
    content: str | None = None


class SessionState(BaseModel):
    """Stateful API session metadata persisted in the index."""

    model_config = ConfigDict(extra="forbid")

    endpoint: EndpointName = "responses"
    conversation_id: str | None = None
    last_response_id: str | None = None
    base_response_id: str | None = None
    last_warm_at: str | None = None
    base_sent_hash: str | None = None
    base_ordered_paths: list[str] = Field(default_factory=list)
    base_file_hashes: dict[str, str] = Field(default_factory=dict)
    base_file_languages: dict[str, str] = Field(default_factory=dict)
    turn_count: int = Field(default=0, ge=0)


class IndexState(BaseModel):
    """On-disk representation of ``.archivist/index.json``."""

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    repo_path: str
    files: dict[str, FileRecord] = Field(default_factory=dict)
    ordered_paths: list[str] = Field(default_factory=list)
    delta_queue: list[DeltaEntry] = Field(default_factory=list)
    base_layout_hash: str | None = None
    strip_docstrings: bool = False
    session: SessionState = Field(default_factory=SessionState)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SyncDiff(BaseModel):
    """Result of reconciling the working tree with the persistent index."""

    model_config = ConfigDict(extra="forbid")

    added: list[str] = Field(default_factory=list)
    modified: list[str] = Field(default_factory=list)
    deleted: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.modified or self.deleted)


class CandidateEvaluation(BaseModel):
    """Cache cost forecast for one candidate context-layout action."""

    model_config = ConfigDict(extra="forbid")

    strategy: StrategyName
    immediate_miss_tokens: int = Field(ge=0)
    future_miss_per_edit: float = Field(ge=0)
    total_miss_cost: float = Field(ge=0)
    preserved_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    predicted_cache_hit_rate: float = Field(ge=0.0, le=1.0)
    eligible: bool = True
    reason: str = ""

    @property
    def future_miss(self) -> float:
        """Alias for expected miss caused by one future edit."""

        return self.future_miss_per_edit

    @property
    def total_cost(self) -> float:
        """Alias for the combined immediate-plus-horizon miss cost."""

        return self.total_miss_cost


class OptimizationDecision(BaseModel):
    """Chosen cache-preserving context action and auditable alternatives."""

    model_config = ConfigDict(extra="forbid")

    strategy: StrategyName
    candidates: list[CandidateEvaluation]
    predicted_cache_hit_rate: float = Field(ge=0.0, le=1.0)
    immediate_miss_tokens: int = Field(ge=0)
    future_miss_per_edit: float = Field(ge=0.0)
    total_miss_cost: float = Field(ge=0.0)
    reason: str
    horizon: int = Field(default=8, ge=1)
    ordered_paths: list[str] = Field(default_factory=list)
    delta_entries: list[DeltaEntry] = Field(default_factory=list)

    @property
    def selected_candidate(self) -> CandidateEvaluation | None:
        for candidate in self.candidates:
            if candidate.strategy == self.strategy:
                return candidate
        return None


class QueryMetric(BaseModel):
    """Append-only telemetry record for one model request."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    repo_path: str
    question: str = ""
    endpoint: EndpointName = "responses"
    model: str = "subq-savant-1.4"
    strategy: StrategyName | str = "NO_CHANGE"
    changed_files: int = 0
    prompt_tokens: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_hit_pct: float = 0.0
    predicted_hit_pct: float = 0.0
    completion_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    saved_usd: float = 0.0
    response_id: str | None = None
    conversation_id: str | None = None
    incomplete: bool = False
    finish_reason: str | None = None
    status: str | None = None
    error: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class SimulationTimelineEntry(BaseModel):
    """Per-commit simulator measurements."""

    model_config = ConfigDict(extra="forbid")

    commit: str
    policy: str
    total_tokens: int
    hit_tokens: int
    miss_tokens: int
    cache_hit_rate: float = Field(ge=0.0, le=1.0)
    changed_files: list[str] = Field(default_factory=list)
    action: str = "initial"


class SimulationPolicyResult(BaseModel):
    """Aggregate outcome for one simulated context ordering policy."""

    model_config = ConfigDict(extra="forbid")

    policy: str
    cache_hit_rate: float = Field(ge=0.0, le=1.0)
    total_tokens: int = Field(ge=0)
    hit_tokens: int = Field(ge=0)
    miss_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    cost_saved_vs_alphabetical: float = 0.0
    reorder_count: int = Field(default=0, ge=0)
    delta_count: int = Field(default=0, ge=0)
    timeline: list[SimulationTimelineEntry] = Field(default_factory=list)


class SimulationReport(BaseModel):
    """Comparison of all cache-layout policies over replayed git history."""

    model_config = ConfigDict(extra="forbid")

    repo_path: str
    commits_replayed: int = Field(ge=0)
    horizon: int = Field(default=8, ge=1)
    policies: dict[str, SimulationPolicyResult]
    timeline: list[SimulationTimelineEntry] = Field(default_factory=list)
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def best_policy(self) -> str | None:
        if not self.policies:
            return None
        return max(self.policies, key=lambda key: self.policies[key].cache_hit_rate)


class BenchmarkCase(BaseModel):
    """One CodeRAG/RepoQA-style question answering evaluation case."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    expected_answer: str | None = None
    relevant_files: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkAnswerResult(BaseModel):
    """Telemetry and correctness for one method answering one benchmark case."""

    model_config = ConfigDict(extra="forbid")

    method: str
    answer: str = ""
    correct: bool | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    error: str | None = None


class BenchmarkQuestionResult(BaseModel):
    """Per-question comparison of full-context and chunked-RAG methods."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    expected_answer: str | None = None
    relevant_files: list[str] = Field(default_factory=list)
    retrieved_files: list[str] = Field(default_factory=list)
    retrieval_hit: bool | None = None
    full_answer: str = ""
    rag_answer: str = ""
    full_correct: bool | None = None
    rag_correct: bool | None = None
    methods: dict[str, BenchmarkAnswerResult] = Field(default_factory=dict)


class BenchmarkMethodResult(BaseModel):
    """Aggregate benchmark metrics for one answering method."""

    model_config = ConfigDict(extra="forbid")

    method: str
    questions: int = Field(default=0, ge=0)
    evaluated_questions: int = Field(default=0, ge=0)
    correct: int = Field(default=0, ge=0)
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    prompt_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)
    errors: int = Field(default=0, ge=0)


class BenchmarkReport(BaseModel):
    """Serializable CodeRAG/RepoQA comparison report."""

    model_config = ConfigDict(extra="forbid")

    repo_path: str
    dataset_path: str | None = None
    case_count: int = Field(ge=0)
    dry_run: bool = False
    raw_tokens: int = Field(default=0, ge=0)
    stripped_tokens: int = Field(default=0, ge=0)
    compression_ratio: float = Field(default=0.0, ge=0.0)
    compression_savings_pct: float = Field(default=0.0)
    context_tokens: int = Field(default=0, ge=0)
    retrieval_hit_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    methods: dict[str, BenchmarkMethodResult] = Field(default_factory=dict)
    results: list[BenchmarkQuestionResult] = Field(default_factory=list)
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
