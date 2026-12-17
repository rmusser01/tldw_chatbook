from __future__ import annotations

import math
import re
from typing import (
    Annotated,
    Any,
    Generic,
    Literal,
    NotRequired,
    Self,
    TypedDict,
    TypeVar,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)


PromptStudioStatus = Literal["draft", "active", "archived"]
PromptStudioPromptFormat = Literal["legacy", "structured"]
PromptStudioImportFormat = Literal["csv", "json"]
PromptStudioExportFormat = Literal["csv", "json"]


class PromptStudioStandardResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    success: bool
    data: Any | None = None
    error: str | None = None
    error_code: str | None = None
    metadata: dict[str, Any] | None = None


class PromptStudioListResponse(PromptStudioStandardResponse):
    data: list[Any] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PromptStudioVersionSummary(BaseModel):
    id: int
    uuid: str
    parent_version_id: int | None = None
    name: str
    version_number: int
    experiment_uuid: str | None = None
    experiment_variant: Literal["original_examples", "rewrite_examples"] | None = None


class PromptStudioLineageResponse(PromptStudioListResponse):
    data: list[PromptStudioVersionSummary] = Field(default_factory=list)


class PromptStudioDeleteMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    message: str


class PromptStudioProjectCreate(BaseModel):
    name: str
    description: str | None = None
    status: PromptStudioStatus = "draft"
    metadata: dict[str, Any] | None = None


class PromptStudioProjectUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    status: PromptStudioStatus | None = None
    metadata: dict[str, Any] | None = None


class PromptStudioPromptModule(BaseModel):
    type: str
    enabled: bool = True
    config: dict[str, Any] | None = None


class PromptStudioFewShotExample(BaseModel):
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    explanation: str | None = None


class PromptStudioPromptCreate(BaseModel):
    project_id: int
    name: str
    system_prompt: str | None = None
    user_prompt: str | None = None
    prompt_format: PromptStudioPromptFormat = "legacy"
    prompt_schema_version: int | None = None
    prompt_definition: dict[str, Any] | None = None
    few_shot_examples: list[PromptStudioFewShotExample] | None = None
    modules_config: list[PromptStudioPromptModule] | None = None
    change_description: str | None = None
    signature_id: int | None = None
    parent_version_id: int | None = None


class PromptStudioPromptUpdate(BaseModel):
    name: str | None = None
    system_prompt: str | None = None
    user_prompt: str | None = None
    prompt_format: PromptStudioPromptFormat | None = None
    prompt_schema_version: int | None = None
    prompt_definition: dict[str, Any] | None = None
    few_shot_examples: list[PromptStudioFewShotExample] | None = None
    modules_config: list[PromptStudioPromptModule] | None = None
    change_description: str


class PromptStudioPromptPreviewRequest(BaseModel):
    project_id: int
    signature_id: int | None = None
    prompt_format: PromptStudioPromptFormat = "legacy"
    system_prompt: str | None = None
    user_prompt: str | None = None
    prompt_schema_version: int | None = None
    prompt_definition: dict[str, Any] | None = None
    few_shot_examples: list[PromptStudioFewShotExample] | None = None
    modules_config: list[PromptStudioPromptModule] | None = None
    variables: dict[str, Any] = Field(default_factory=dict)


class PromptStudioPromptConvertRequest(BaseModel):
    project_id: int
    system_prompt: str | None = None
    user_prompt: str | None = None


class PromptStudioPromptExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: int
    inputs: dict[str, Any] = Field(default_factory=dict)
    provider: str | None = "openai"
    model: str | None = "gpt-3.5-turbo"


class PromptStudioPromptExecutionResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    output: str
    tokens_used: int = 0
    execution_time: float = 0.0


class PromptStudioTestCaseBase(BaseModel):
    name: str | None = None
    description: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    expected_outputs: dict[str, Any] | None = None
    tags: list[str] | None = None
    is_golden: bool = False


class PromptStudioReviewCapture(BaseModel):
    """Immutable evidence from one side of a Studio comparison."""

    source_prompt_id: int
    capture_uuid: str
    run_inputs: dict[str, Any]
    observed_output: str
    provider: str
    model: str
    grading_mode: Literal["exact_response", "human_review"]


class PromptStudioTestCaseCreate(PromptStudioTestCaseBase):
    review_capture: PromptStudioReviewCapture | None = None
    project_id: int
    signature_id: int | None = None


class PromptStudioTestCaseUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    inputs: dict[str, Any] | None = None
    expected_outputs: dict[str, Any] | None = None
    tags: list[str] | None = None
    is_golden: bool | None = None


class PromptStudioTestCaseBulkCreate(BaseModel):
    project_id: int
    signature_id: int | None = None
    test_cases: list[PromptStudioTestCaseBase]


class PromptStudioTestCaseImportRequest(BaseModel):
    project_id: int
    format: PromptStudioImportFormat
    data: str
    signature_id: int | None = None
    auto_generate_names: bool = True


class PromptStudioTestCaseExportRequest(BaseModel):
    project_id: int | None = None
    format: PromptStudioExportFormat = "json"
    include_golden_only: bool = False
    tag_filter: list[str] | None = None


class PromptStudioTestCaseGenerateRequest(BaseModel):
    project_id: int
    prompt_id: int | None = None
    signature_id: int | None = None
    num_cases: int = 5
    generation_strategy: str = "diverse"
    base_on_description: str | None = None


class PromptStudioRunTestCasesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: int
    test_case_ids: list[int] = Field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    project_id: int | None = None


class PromptStudioRunTestCasesResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    results: list[dict[str, Any]] = Field(default_factory=list)


class PromptStudioEvaluationMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    custom_metrics: dict[str, Any] | None = None


class PromptStudioEvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_name: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    provider: str | None = None


class PromptStudioEvaluationCreate(BaseModel):
    project_id: int
    prompt_id: int
    test_run_id: int | str | None = None
    name: str | None = None
    description: str | None = None
    metrics: PromptStudioEvaluationMetrics | dict[str, Any] | None = None
    config: PromptStudioEvaluationConfig | dict[str, Any] | None = None
    run_async: bool = False
    test_case_ids: list[int] | None = None
    tags: list[str] | None = None


class PromptStudioEvaluationResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    project_id: int
    prompt_id: int
    status: str
    test_run_id: int | None = None
    name: str | None = None
    description: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    tags: list[str] = Field(default_factory=list)
    uuid: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    completed_at: str | None = None


class PromptStudioEvaluationListResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    evaluations: list[PromptStudioEvaluationResponse] = Field(default_factory=list)
    total: int = 0
    limit: int = 100
    offset: int = 0


class PromptStudioOptimizationConfig(BaseModel):
    model_configuration: dict[str, Any] | None = Field(None, alias="model_config")
    optimizer_type: str
    max_iterations: int = 50
    target_metric: str
    target_value: float | None = None
    early_stopping: bool = True
    early_stopping_patience: int = 5
    temperature_range: list[float] = Field(default_factory=lambda: [0.0, 1.0])
    techniques_to_try: list[str] = Field(default_factory=lambda: ["cot", "few_shot"])
    models_to_test: list[str] | None = None
    budget_limit: float | None = None
    strategy_params: dict[str, Any] = Field(default_factory=dict)


class PromptStudioBootstrapConfig(BaseModel):
    num_samples: int = 50
    selection_method: str = "diverse"
    quality_threshold: float = 0.7
    max_examples_per_prompt: int = 5


class PromptStudioBootstrapPreview(BaseModel):
    model_config = ConfigDict(extra="allow")

    protocol: str
    ready: bool
    digest: str
    raw_count: int
    eligible_count: int
    training_ids: list[int]
    held_out_ids: list[int]
    aliases: dict[str, list[int]]
    exclusions: list[dict[str, Any]]
    target_metric: str
    model_configuration: dict[str, Any] = Field(alias="model_config")


class PromptStudioHeldOutSide(BaseModel):
    outcome: Literal["graded", "failed", "not_run"]
    score: float | None = None
    reason: str | None = None
    run_id: int | None = None


class PromptStudioHeldOutPair(BaseModel):
    case_id: int
    grader: str
    baseline: PromptStudioHeldOutSide
    candidate: PromptStudioHeldOutSide


class PromptStudioHeldOutReport(BaseModel):
    """Paired measurements for saved bootstrap runs with split provenance."""

    protocol: Literal["bootstrap_holdout_v1"]
    eligible_count: int
    held_out_count: int
    graded_pair_count: int
    gained: int
    regressed: int
    unchanged: int
    incomplete: int
    failed_side_count: int
    not_run_side_count: int
    baseline_mean: float | None = None
    candidate_mean: float | None = None
    candidate_prompt_id: int | None = None
    recommended_prompt_id: int | None = None
    decision_reason: str | None = None
    target_metric: str | None = None
    model_configuration: dict[str, Any] = Field(
        default_factory=dict, alias="model_config"
    )
    pairs: list[PromptStudioHeldOutPair] = Field(default_factory=list)


class PromptStudioBootstrapPreviewResponse(PromptStudioStandardResponse):
    data: PromptStudioBootstrapPreview


_StudioId = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Count = Annotated[int, Field(ge=0)]
_Score = Annotated[float, Field(ge=0, le=1)]
_Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_Role = Literal["original", "rewrite", "original_examples", "rewrite_examples"]


class _AblationModel(BaseModel):
    """Require the v1 wire shape and keep reviewed text out of validation messages."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )


class _Parameters(TypedDict):
    temperature: Annotated[float, Field(ge=0, le=2)]
    max_tokens: Annotated[int, Field(ge=1, le=100000)]
    timeout_seconds: NotRequired[Annotated[float, Field(gt=0, le=3600)]]


class _Settings(TypedDict):
    provider: _Name
    model: _Name
    parameters: _Parameters


class _AblationSelection(_AblationModel):
    initial_prompt_id: _StudioId
    rewrite_prompt_id: _StudioId
    max_examples: int = Field(ge=1, le=20)
    target_metric: Literal["aggregate_score"]
    model_configuration: _Settings = Field(alias="model_config")

    @model_validator(mode="after")
    def distinct_versions(self) -> Self:
        if self.initial_prompt_id == self.rewrite_prompt_id:
            raise ValueError("Choose two distinct saved versions")
        return self


class PromptStudioAblationPreviewRequest(_AblationSelection):
    """Only IDs and allowlisted model settings may enter a pending request."""

    project_id: _StudioId
    max_examples: int = Field(default=3, ge=1, le=20)
    test_case_ids: list[_StudioId] = Field(min_length=1, max_length=1000)

    @field_validator("test_case_ids")
    @classmethod
    def unique_cases(cls, ids: list[int]) -> list[int]:
        if len(set(ids)) != len(ids):
            raise ValueError("Select each case only once")
        return ids

    @field_validator("model_configuration", mode="before")
    @classmethod
    def effective_parameters(cls, value: Any) -> Any:
        """Fill the same defaults as the server before approval and persistence."""
        if isinstance(value, dict) and isinstance(
            params := value.get("parameters", {}), dict
        ):
            return {
                **value,
                "parameters": {"temperature": 0.7, "max_tokens": 1000, **params},
            }
        return value


class PromptStudioAblationCreateRequest(PromptStudioAblationPreviewRequest):
    """Bind submission to the reviewed split and approved demonstrations."""

    preview_digest: _Digest
    approved_examples_digest: _Digest


class _ExampleOutputs(TypedDict):
    response: Annotated[str, Field(pattern=r"\S")]


class _Example(TypedDict):
    source_case_id: _StudioId
    source_task_digests: Annotated[list[_Digest], Field(min_length=2, max_length=2)]
    inputs: dict[str, Any]
    outputs: _ExampleOutputs


class _Exclusion(TypedDict):
    case_id: _StudioId
    reason: _Name
    variant: NotRequired[_Role]


def _studio_provider(value: str) -> str:
    """Compare the accepted Studio provider aliases without changing the submitted name."""
    token = value.lower().replace("_", "-")
    aliases = {
        "openai": ("oai",),
        "bedrock": ("aws-bedrock", "amazon-bedrock"),
        "novita": ("novita-ai",),
        "poe": ("poe-api",),
        "together": ("together-ai", "togetherai"),
        "llama.cpp": ("llama-cpp", "llamacpp", "llama"),
        "kobold": ("kobold-cpp", "koboldcpp"),
        "ooba": ("oobabooga", "text-generation-webui"),
        "tabbyapi": ("tabby-api", "tabby"),
        "zai": ("z-ai", "z.ai"),
    }
    for name, spellings in aliases.items():
        if token in spellings:
            return name
    custom = re.fullmatch(
        r"(?:custom-openai(?:-api)?|openai-compatible|customopenai)-?([0-9]+)?(?:-api)?",
        token,
    )
    if custom:
        suffix = custom[1]
        return "custom-openai-api" + (f"-{suffix}" if suffix else "")
    return token


class PromptStudioAblationPreview(_AblationSelection):
    """Provider-free preview of the partition and exact examples awaiting approval."""

    backend: Literal["server"] = Field(default="server", exclude=True)
    protocol: Literal["studio_ablation_v1"]
    ready: bool
    reason: _Name | None
    digest: _Digest
    raw_count: int = Field(ge=1, le=1000)
    eligible_count: _Count
    training_count: _Count
    held_out_count: _Count
    training_ids: list[_StudioId]
    held_out_ids: list[_StudioId]
    aliases: dict[str, list[_StudioId]]
    exclusions: list[_Exclusion]
    examples_digest: _Digest | None
    example_ids: list[_StudioId]
    examples: list[_Example]
    skipped_training: list[_Exclusion]
    evaluation_count: _Count

    def check_request(self, request: PromptStudioAblationPreviewRequest) -> None:
        """Bind every reported case, including excluded and aliased rows, to the request."""
        ids = set(self.training_ids + self.held_out_ids)
        ids.update(item["case_id"] for item in self.exclusions)
        for key, aliases in self.aliases.items():
            ids.add(int(key))
            ids.update(aliases)
        model = self.model_configuration
        target = request.model_configuration
        if (
            self.initial_prompt_id != request.initial_prompt_id
            or self.rewrite_prompt_id != request.rewrite_prompt_id
            or self.max_examples != request.max_examples
            or self.raw_count != len(request.test_case_ids)
            or not ids.issubset(request.test_case_ids)
            or (self.ready and len(ids) != self.raw_count)
            or model["model"] != target["model"]
            or model["parameters"] != target["parameters"]
            or _studio_provider(model["provider"])
            != _studio_provider(target["provider"])
        ):
            raise ValueError(
                "The preview does not match the selected versions, cases or settings"
            )

    @model_validator(mode="after")
    def reviewable_partition(self) -> Self:
        """Reject mismatched examples, duplicate cases or a misleading call estimate."""
        ids = self.training_ids + self.held_out_ids
        examples = [demo["source_case_id"] for demo in self.examples]
        skipped = [skip["case_id"] for skip in self.skipped_training]
        if (
            self.eligible_count > self.raw_count
            or len(ids) != (self.eligible_count if self.eligible_count >= 3 else 0)
            or len(set(ids)) != len(ids)
            or self.training_count != len(self.training_ids)
            or self.held_out_count != len(self.held_out_ids)
            or examples != self.example_ids
            or len(examples) > self.max_examples
            or sorted(examples + skipped) != sorted(self.training_ids)
            or self.ready != (self.examples_digest is not None)
            or self.ready != (self.reason is None)
            or (self.ready and (not examples or self.held_out_count < 2))
            or self.evaluation_count != (4 * self.held_out_count if self.ready else 0)
        ):
            raise ValueError(
                "Inconsistent four-way preview. Review a fresh preview before launching."
            )
        return self


class PromptStudioAblationPreviewResponse(PromptStudioStandardResponse):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)
    success: Literal[True]
    data: PromptStudioAblationPreview


class _Approval(TypedDict):
    rewrite_prompt_id: _StudioId
    preview_digest: _Digest
    approved_examples_digest: _Digest


class _AcceptedConfig(TypedDict):
    optimizer_type: Literal["bootstrap"]
    max_examples: Annotated[int, Field(ge=1, le=20)]
    target_metric: Literal["aggregate_score"]
    model_config: _Settings


class _AcceptedOptimization(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, hide_input_in_errors=True)
    approval: _Approval
    test_case_ids: list[_StudioId] = Field(min_length=1, max_length=1000)
    optimization_config: _AcceptedConfig
    id: _StudioId
    project_id: _StudioId
    initial_prompt_id: _StudioId
    final_metrics: dict

    def check_request(self, request: dict) -> None:
        """Clear the private retry key only after matching the full approved selection."""
        held = self.final_metrics.get("held_out")
        config = self.optimization_config
        model = config["model_config"]
        target = request["model_config"]
        if (
            not isinstance(held, dict)
            or held.get("protocol") != "studio_ablation_v1"
            or self.project_id != request["project_id"]
            or self.initial_prompt_id != request["initial_prompt_id"]
            or any(value != request[key] for key, value in self.approval.items())
            or sorted(self.test_case_ids) != sorted(request["test_case_ids"])
            or config["max_examples"] != request["max_examples"]
            or config["target_metric"] != request["target_metric"]
            or model["model"] != target["model"]
            or model["parameters"] != target["parameters"]
            or _studio_provider(model["provider"])
            != _studio_provider(target["provider"])
        ):
            raise ValueError("Unexpected four-way receipt")


class _AblationReceipt(_AblationModel):
    optimization: _AcceptedOptimization
    job_id: _Name | None


class PromptStudioAblationCreateResponse(PromptStudioStandardResponse):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)
    success: Literal[True]
    data: _AblationReceipt


class PromptStudioAblationCell(_AblationModel):
    """An explicit non-grade is distinct from a measured zero."""

    outcome: Literal["graded", "failed", "not_run"]
    score: _Score | None
    reason: str | None = Field(max_length=128)
    run_id: _StudioId | None

    @model_validator(mode="after")
    def consistent_outcome(self) -> Self:
        if (
            (self.outcome == "graded") != (self.score is not None)
            or self.outcome == "graded"
            and (self.run_id is None or self.reason is not None)
            or self.outcome == "not_run"
            and self.run_id is not None
        ):
            raise ValueError("Invalid four-way grade or run reference")
        return self


_T = TypeVar("_T")


class _Four(_AblationModel, Generic[_T]):
    original: _T
    rewrite: _T
    original_examples: _T
    rewrite_examples: _T


class PromptStudioAblationRow(_AblationModel):
    case_id: _StudioId
    grader: _Name
    cells: _Four[PromptStudioAblationCell]


class _Measurement(TypedDict):
    observed: _Count
    mean: Annotated[float, Field(ge=0)] | None


class _Cost(_Measurement):
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] | None


class _Usage(TypedDict):
    input_tokens: _Measurement
    latency_ms: _Measurement
    cost: _Cost


class PromptStudioAblationVariant(_AblationModel):
    """Saved identity and current availability, separate from scoring evidence."""

    prompt_id: _StudioId | None
    source_prompt_id: _StudioId
    available: bool
    unavailable_reason: _Name | None
    graded: _Count
    failed: _Count
    not_run: _Count
    mean: _Score | None
    gained: _Count
    regressed: _Count
    unchanged: _Count
    usage: _Usage


class _Contrasts(TypedDict):
    rewrite_without_examples: float | None
    rewrite_with_examples: float | None
    examples_on_original: float | None
    examples_on_rewrite: float | None
    combined: float | None
    interaction: float | None


class PromptStudioAblationReport(PromptStudioAblationPreview):
    """Authorized detail only. A redacted list summary cannot supply these fields."""

    rows: list[PromptStudioAblationRow]
    complete_count: _Count
    variants: _Four[PromptStudioAblationVariant]
    contrasts: _Contrasts
    recommended_prompt_id: _StudioId
    decision_reason: _Name

    @model_validator(mode="after")
    def consistent_evidence(self) -> Self:
        """Check case and run identity plus coverage before displaying the saved decision."""
        cells = [cell for row in self.rows for _, cell in row.cells]
        runs = [c.run_id for c in cells if c.run_id is not None]
        prompts = [v.prompt_id for _, v in self.variants if v.prompt_id is not None]
        comparable = [
            row.cells
            for row in self.rows
            if all(c.outcome == "graded" for _, c in row.cells)
        ]
        complete = len(comparable)
        if (
            not self.ready
            or [row.case_id for row in self.rows] != self.held_out_ids
            or len(set(runs)) != len(runs)
            or len(set(prompts)) != len(prompts)
            or self.variants.original.prompt_id != self.initial_prompt_id
            or self.variants.rewrite.prompt_id != self.rewrite_prompt_id
            or self.recommended_prompt_id not in prompts
            or (self.recommended_prompt_id != self.initial_prompt_id)
            != (self.decision_reason == "variant_improved")
            or (
                complete != self.held_out_count
                and self.decision_reason in ("variant_improved", "original_best", "tie")
            )
            or self.complete_count != complete
            or any(
                (value is None) != (complete == 0) for value in self.contrasts.values()
            )
        ):
            raise ValueError("Inconsistent four-way report")
        if complete:
            totals = {}
            for role, variant in self.variants:
                scores = [getattr(row, role).score for row in comparable]
                total = math.fsum(scores)
                totals[variant.prompt_id] = total
                if (
                    variant.mean is None
                    or not math.isclose(variant.mean, total / complete, abs_tol=1e-12)
                    or variant.gained
                    != sum(
                        getattr(row, role).score > row.original.score
                        for row in comparable
                    )
                    or variant.regressed
                    != sum(
                        getattr(row, role).score < row.original.score
                        for row in comparable
                    )
                ):
                    raise ValueError("Inconsistent four-way scores")
            best = max(totals.values())
            leaders = [pid for pid, total in totals.items() if total == best]
            if self.decision_reason == "tie" and len(leaders) < 2:
                raise ValueError("No four-way tie")
            if self.decision_reason in (
                "original_best",
                "variant_improved",
            ) and leaders != [self.recommended_prompt_id]:
                raise ValueError("No unique four-way winner")
            o, r, oe, rewrite_examples = (v.mean for _, v in self.variants)
            differences = {
                "rewrite_without_examples": r - o,
                "rewrite_with_examples": rewrite_examples - oe,
                "examples_on_original": oe - o,
                "examples_on_rewrite": rewrite_examples - r,
                "combined": rewrite_examples - o,
                "interaction": math.fsum([rewrite_examples, -r, -oe, o]),
            }
            if any(
                not math.isclose(self.contrasts[k], v, abs_tol=1e-12)
                for k, v in differences.items()
            ):
                raise ValueError("Inconsistent four-way differences")
        for role, variant in self.variants:
            source = getattr(self.variants, role.removesuffix("_examples"))
            outcomes = [getattr(row.cells, role).outcome for row in self.rows]
            if (
                variant.source_prompt_id != source.prompt_id
                or variant.available != (variant.unavailable_reason is None)
                or (
                    variant.prompt_id is None
                    and (variant.available or variant.not_run != self.held_out_count)
                )
                or any(
                    getattr(variant, outcome) != outcomes.count(outcome)
                    for outcome in ("graded", "failed", "not_run")
                )
                or variant.gained + variant.regressed + variant.unchanged != complete
                or (variant.mean is None) != (complete == 0)
                or any(m["observed"] > complete for m in variant.usage.values())
            ):
                raise ValueError(
                    "Inconsistent four-way counts or saved version identity"
                )
        return self


class _AblationRun(_AblationModel):
    optimization_uuid: _Name
    protocol: Literal["studio_ablation_v1"]
    variant: _Role
    case_id: _StudioId
    prompt_id: _StudioId
    preview_digest: _Digest


class PromptStudioRunDetail(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    scores: dict[str, Any] | None = None
    outputs: dict[str, Any] | None = None
    ablation: _AblationRun | None = None
    output_state: Literal["complete", "truncated", "unavailable"] | None = None
    output_limit: _StudioId | None = None

    @model_validator(mode="after")
    def verify_ablation_run(self) -> Self:
        """A four-way run must identify its own case, version and storage boundary."""
        binding = self.ablation
        if (
            binding is not None
            or (self.scores or {}).get("protocol") == "studio_ablation_v1"
        ):
            if (
                binding is None
                or self.output_state is None
                or self.output_limit is None
                or getattr(self, "test_case_id", None) != binding.case_id
                or getattr(self, "prompt_id", None) != binding.prompt_id
            ):
                raise ValueError("Incomplete or mismatched four-way run detail")
        return self


class PromptStudioRunDetailResponse(PromptStudioStandardResponse):
    data: PromptStudioRunDetail


class PromptStudioOptimizationCreate(BaseModel):
    preview_digest: str | None = None
    project_id: int
    initial_prompt_id: int
    optimization_config: PromptStudioOptimizationConfig
    bootstrap_config: PromptStudioBootstrapConfig | None = None
    test_case_ids: list[int] | None = None
    name: str | None = None
    description: str | None = None


class PromptStudioOptimizationSimpleCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: int | None = None
    initial_prompt_id: int | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    project_id: int | None = None
    strategy: str | None = None

    @model_validator(mode="after")
    def _require_prompt_identity(self) -> PromptStudioOptimizationSimpleCreateRequest:
        if self.prompt_id is None and self.initial_prompt_id is None:
            raise ValueError("One of prompt_id or initial_prompt_id must be provided")
        return self


class PromptStudioSimpleJobResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    status: str


class PromptStudioOptimizationIterationCreate(BaseModel):
    iteration_number: int
    prompt_variant: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    tokens_used: int | None = None
    cost: float | None = None
    note: str | None = None


class PromptStudioCompareStrategiesRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    prompt_id: int
    project_id: int | None = None
    test_case_ids: list[int]
    strategies: list[str]
    model_configuration: dict[str, Any] = Field(default_factory=dict, alias="config")


class PromptStudioStatusResponse(PromptStudioStandardResponse):
    data: dict[str, Any] = Field(default_factory=dict)
