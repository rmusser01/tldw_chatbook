# eval_runner.py
# Description: Evaluation runner for different LLM task types
#
"""
Evaluation Runner for LLM Tasks
------------------------------

Executes evaluation tasks against LLM providers with support for:
- Question-Answer tasks
- Log probability evaluation
- Text generation tasks
- Classification tasks

Handles dataset loading, prompt formatting, model inference, and metric calculation.
"""

import asyncio
import inspect
import json
import math
import re
import threading
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, Union, Tuple
from pathlib import Path
import csv

from loguru import logger
from tldw_chatbook.TTS._async_lifecycle import join_retained_task

try:
    from datasets import load_dataset, Dataset  # noqa: F401

    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False

from .task_loader import TaskConfig

# Use existing Chat infrastructure for LLM calls
from tldw_chatbook.Chat.Chat_Functions import chat_api_call
from tldw_chatbook.model_capabilities import (
    deepseek_model_supports_reasoning_effort,
    google_model_thinks_inside_output_cap,
    model_always_reasons,
    moonshot_model_returns_reasoning_content,
    openai_model_requires_max_completion_tokens,
)
from tldw_chatbook.Provider_Contract import (
    ChatProviderError as EvalProviderError,
    ChatAPIError as EvalAPIError,
    ChatAuthenticationError as EvalAuthenticationError,
    ChatConfigurationError as EvalConfigurationError,
    ChatRateLimitError as EvalRateLimitError,
)
from .eval_errors import (
    get_error_handler,
    EvaluationError,
    DatasetLoadingError,
    APIError,
    ExecutionError,
    ModelConfigurationError,
    ErrorContext,
    ErrorCategory,
    ErrorSeverity,
)
from tldw_chatbook.Metrics.metrics_logger import log_counter, log_histogram


def _positive_integer(name: str, value: object) -> int:
    """Return a positive integer execution bound."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_integer(name: str, value: object) -> int:
    """Return a non-negative integer execution bound."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _finite_number(name: str, value: object, *, positive: bool) -> float:
    """Return a finite numeric execution bound."""
    numeric_value = None
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        try:
            numeric_value = float(value)
        except (OverflowError, ValueError):
            pass
    if (
        numeric_value is None
        or not math.isfinite(numeric_value)
        or (numeric_value <= 0 if positive else numeric_value < 0)
    ):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be a {qualifier} finite number")
    return numeric_value


async def _invoke_callback(callback, *args) -> None:
    """Invoke a callback and await an awaitable return value."""
    if callback is None:
        return
    result = callback(*args)
    if inspect.isawaitable(result):
        await result


def _reject_nonfinite_numbers(value: Any, label: str) -> Any:
    """Recursively replace non-finite floats with ``None`` (TASK-38583).

    ``float("-inf")``/``nan`` serialize as ``-Infinity``/``NaN`` under
    ``json.dumps`` (the EvalsDB persist path), which is invalid strict JSON
    on export. This is the belt-and-braces guard at the metrics boundary:
    the runners must not produce non-finite values, and any that slip
    through become ``None`` with a warning instead of being persisted.
    """
    if isinstance(value, float) and not math.isfinite(value):
        logger.warning(
            f"{label}: non-finite float ({value}) replaced with None so "
            "persisted metrics stay strict-JSON valid"
        )
        return None
    if isinstance(value, dict):
        return {
            key: _reject_nonfinite_numbers(item, label)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_reject_nonfinite_numbers(item, label) for item in value]
    return value


class EvalError(Exception):
    """Base exception for evaluation errors."""

    pass


@dataclass
class EvalProgress:
    """Progress tracking for evaluation runs."""

    current: int
    total: int
    current_task: Optional[str] = None

    @property
    def percentage(self) -> float:
        return (self.current / self.total * 100) if self.total > 0 else 0


@dataclass
class EvalRunResult:
    """Result of an evaluation run."""

    task_name: str
    metrics: Dict[str, Any]
    samples_evaluated: int
    duration_seconds: float
    timestamp: str
    errors: List[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


@dataclass
class EvalSample:
    """Individual evaluation sample."""

    id: str
    input_text: str
    expected_output: Optional[str] = None
    choices: Optional[List[str]] = None
    metadata: Dict[str, Any] = None
    instructions: Optional[str] = None
    expected_format: Optional[Any] = None
    context: Optional[str] = None
    dialogue_history: Optional[List[Dict[str, Any]]] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class EvalSampleResult:
    """Result of evaluating a single sample."""

    sample_id: str
    input_text: str
    expected_output: Optional[str]
    actual_output: str
    logprobs: Optional[Dict[str, Any]] = None
    metrics: Dict[str, float] = None
    metadata: Dict[str, Any] = None
    processing_time: float = 0.0
    error_info: Optional[Dict[str, Any]] = None
    retry_count: int = 0

    def __post_init__(self):
        if self.metrics is None:
            self.metrics = {}
        if self.metadata is None:
            self.metadata = {}
        if self.error_info is None:
            self.error_info = {}
        # Persist boundary guard (TASK-38583): every sample result flows
        # into EvalsDB.store_result via json.dumps; non-finite floats would
        # be persisted as invalid strict JSON. Sanitize before anything
        # downstream can observe them.
        self.metrics = _reject_nonfinite_numbers(self.metrics, "metrics")
        self.logprobs = _reject_nonfinite_numbers(self.logprobs, "logprobs")


class DatasetLoader:
    """Loads datasets from various sources."""

    @staticmethod
    def load_dataset_samples(
        task_config: TaskConfig, split: str = None, max_samples: int = None
    ) -> List[EvalSample]:
        """Load samples from dataset based on task configuration with enhanced error handling."""
        error_handler = get_error_handler()

        try:
            if split is None:
                split = task_config.split

            dataset_name = task_config.dataset_name

            # Validate dataset name
            if not dataset_name:
                raise DatasetLoadingError.missing_required_fields(["dataset_name"])

            # Handle different dataset sources with specific error handling
            if (
                Path(dataset_name).exists()
                or task_config.metadata.get("dataset_source") == "local_path"
            ):
                return DatasetLoader._load_local_dataset(dataset_name, max_samples)
            elif "/" in dataset_name:
                return DatasetLoader._load_huggingface_dataset(
                    task_config, split, max_samples
                )
            else:
                raise DatasetLoadingError(
                    ErrorContext(
                        category=ErrorCategory.DATASET_LOADING,
                        severity=ErrorSeverity.ERROR,
                        message=f"Cannot determine dataset type for: {dataset_name}",
                        suggestion="Provide a valid local file path or HuggingFace dataset name (format: 'owner/dataset')",
                        is_retryable=False,
                    )
                )

        except EvaluationError:
            raise
        except Exception as e:
            error_context = error_handler.handle_error(
                e,
                {
                    "dataset_name": dataset_name,
                    "split": split,
                    "max_samples": max_samples,
                },
            )
            raise EvaluationError(error_context, e)

    @staticmethod
    def _load_local_dataset(
        dataset_path: str, max_samples: int = None
    ) -> List[EvalSample]:
        """Load dataset from local file with enhanced error handling."""
        path = Path(dataset_path)

        # Check file exists
        if not path.exists():
            raise DatasetLoadingError.file_not_found(str(path))

        # Check file is readable
        if not path.is_file():
            raise DatasetLoadingError(
                ErrorContext(
                    category=ErrorCategory.DATASET_LOADING,
                    severity=ErrorSeverity.ERROR,
                    message=f"Path is not a file: {path}",
                    suggestion="Provide a path to a valid dataset file",
                    is_retryable=False,
                )
            )

        # Check file size
        file_size = path.stat().st_size
        if file_size == 0:
            raise DatasetLoadingError(
                ErrorContext(
                    category=ErrorCategory.DATASET_LOADING,
                    severity=ErrorSeverity.ERROR,
                    message=f"Dataset file is empty: {path}",
                    suggestion="Ensure the dataset file contains data",
                    is_retryable=False,
                )
            )

        if file_size > 1_000_000_000:  # 1GB warning
            logger.warning(
                f"Large dataset file ({file_size / 1_000_000:.1f} MB): {path}"
            )

        # Load based on extension
        try:
            if path.suffix.lower() == ".json":
                return DatasetLoader._load_json_dataset(path, max_samples)
            elif path.suffix.lower() in [".csv", ".tsv"]:
                return DatasetLoader._load_csv_dataset(path, max_samples)
            else:
                raise DatasetLoadingError(
                    ErrorContext(
                        category=ErrorCategory.DATASET_LOADING,
                        severity=ErrorSeverity.ERROR,
                        message=f"Unsupported file format: {path.suffix}",
                        suggestion="Use JSON (.json) or CSV/TSV (.csv, .tsv) format",
                        is_retryable=False,
                    )
                )
        except EvaluationError:
            raise
        except Exception as e:
            raise DatasetLoadingError.invalid_format(str(path), str(e))

    @staticmethod
    def _load_json_dataset(path: Path, max_samples: int = None) -> List[EvalSample]:
        """Load JSON dataset with enhanced error handling."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise DatasetLoadingError.invalid_format(
                str(path), f"Invalid JSON at line {e.lineno}, column {e.colno}: {e.msg}"
            )
        except UnicodeDecodeError as e:
            raise DatasetLoadingError(
                ErrorContext(
                    category=ErrorCategory.DATASET_LOADING,
                    severity=ErrorSeverity.ERROR,
                    message=f"File encoding error in {path}",
                    details=str(e),
                    suggestion="Ensure the file is UTF-8 encoded",
                    is_retryable=False,
                )
            )

        if not isinstance(data, list):
            raise DatasetLoadingError.invalid_format(
                str(path),
                "JSON file must contain an array of samples at the root level",
            )

        if len(data) == 0:
            raise DatasetLoadingError(
                ErrorContext(
                    category=ErrorCategory.DATASET_LOADING,
                    severity=ErrorSeverity.ERROR,
                    message=f"No samples found in {path}",
                    suggestion="Add sample data to the JSON array",
                    is_retryable=False,
                )
            )

        samples = []
        errors = []

        for i, item in enumerate(data[:max_samples] if max_samples else data):
            try:
                # Validate required fields
                if not isinstance(item, dict):
                    errors.append(f"Sample {i}: Not a JSON object")
                    continue

                sample_id = item.get("id", str(i))
                input_text = item.get(
                    "input", item.get("question", item.get("text", ""))
                )

                if not input_text:
                    errors.append(
                        f"Sample {sample_id}: Missing input text (checked 'input', 'question', 'text' fields)"
                    )
                    continue

                expected_output = item.get(
                    "output", item.get("answer", item.get("target"))
                )
                choices = item.get("choices", item.get("options"))

                samples.append(
                    EvalSample(
                        id=sample_id,
                        input_text=input_text,
                        expected_output=expected_output,
                        choices=choices,
                        metadata=item,
                    )
                )

            except Exception as e:
                errors.append(f"Sample {i}: {str(e)}")

        # Report errors if any samples failed
        if errors:
            error_summary = "\n".join(errors[:10])  # Show first 10 errors
            if len(errors) > 10:
                error_summary += f"\n... and {len(errors) - 10} more errors"

            logger.warning(
                f"Failed to load {len(errors)} samples from {path}:\n{error_summary}"
            )

        if not samples:
            raise DatasetLoadingError(
                ErrorContext(
                    category=ErrorCategory.DATASET_LOADING,
                    severity=ErrorSeverity.ERROR,
                    message=f"No valid samples could be loaded from {path}",
                    details=error_summary if errors else None,
                    suggestion="Fix the sample format errors and try again",
                    is_retryable=False,
                )
            )

        return samples

    @staticmethod
    def _load_csv_dataset(path: Path, max_samples: int = None) -> List[EvalSample]:
        """Load CSV/TSV dataset."""
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","

        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            rows = list(reader)

        samples = []
        for i, row in enumerate(rows[:max_samples] if max_samples else rows):
            sample_id = row.get("id", str(i))

            # Try common column names for input
            input_text = (
                row.get("input")
                or row.get("question")
                or row.get("text")
                or row.get("prompt", "")
            )

            # Try common column names for expected output
            expected_output = (
                row.get("output")
                or row.get("answer")
                or row.get("target")
                or row.get("label")
            )

            # Handle choices for multiple choice
            choices = None
            choice_keys = [
                k
                for k in row.keys()
                if k.startswith("choice") or k.startswith("option")
            ]
            if choice_keys:
                choices = [row[k] for k in sorted(choice_keys) if row[k]]

            samples.append(
                EvalSample(
                    id=sample_id,
                    input_text=input_text,
                    expected_output=expected_output,
                    choices=choices,
                    metadata=dict(row),
                )
            )

        return samples

    @staticmethod
    def _load_huggingface_dataset(
        task_config: TaskConfig, split: str, max_samples: int = None
    ) -> List[EvalSample]:
        """Load HuggingFace dataset."""
        if not HF_DATASETS_AVAILABLE:
            raise DatasetLoadingError(
                ErrorContext(
                    category=ErrorCategory.DATASET_LOADING,
                    severity=ErrorSeverity.ERROR,
                    message="HuggingFace dataset support is unavailable",
                    suggestion="Install it with: pip install datasets",
                    is_retryable=False,
                )
            )

        try:
            dataset = load_dataset(
                task_config.dataset_name, task_config.dataset_config, split=split
            )

            if max_samples:
                dataset = dataset.select(range(min(max_samples, len(dataset))))

            samples = []
            for i, item in enumerate(dataset):
                sample_id = item.get("id", str(i))

                # Apply doc_to_text template if provided
                if task_config.doc_to_text:
                    input_text = DatasetLoader._apply_template(
                        task_config.doc_to_text, item
                    )
                else:
                    input_text = item.get(
                        "input", item.get("question", item.get("text", str(item)))
                    )

                # Apply doc_to_target template if provided
                expected_output = None
                if task_config.doc_to_target:
                    expected_output = DatasetLoader._apply_template(
                        task_config.doc_to_target, item
                    )
                else:
                    expected_output = item.get(
                        "output", item.get("answer", item.get("target"))
                    )

                # Handle choices for classification tasks
                choices = None
                if task_config.doc_to_choice:
                    choices_text = DatasetLoader._apply_template(
                        task_config.doc_to_choice, item
                    )
                    choices = choices_text.split("\n") if choices_text else None
                elif "choices" in item:
                    choices = item["choices"]

                samples.append(
                    EvalSample(
                        id=sample_id,
                        input_text=input_text,
                        expected_output=expected_output,
                        choices=choices,
                        metadata=dict(item),
                    )
                )

            return samples

        except Exception as e:
            raise ValueError(
                f"Failed to load HuggingFace dataset {task_config.dataset_name}: {e}"
            )

    @staticmethod
    def _apply_template(template: str, item: Dict[str, Any]) -> str:
        """Apply template to dataset item."""
        try:
            # Check if this is a Jinja2-style template
            if "{{" in template and "}}" in template:
                # Use Jinja2 for template rendering
                from jinja2 import Template

                jinja_template = Template(template)
                return jinja_template.render(**item)
            else:
                # Simple template substitution - replace {field} with item[field]
                result = template
                for key, value in item.items():
                    placeholder = f"{{{key}}}"
                    if placeholder in result:
                        result = result.replace(placeholder, str(value))
                return result
        except Exception as e:
            logger.warning(f"Template application failed: {e}")
            return str(item)


# Process-level singleton for the semantic-similarity embedding model.
# Constructing SentenceTransformer("all-MiniLM-L6-v2") per scored sample
# dominated eval runs (one model load per non-exact-match sample), so the
# model is built lazily once per process and reused. The lazy import stays
# so sentence-transformers remains an optional dependency.
_SEMANTIC_MODEL = None
_SEMANTIC_MODEL_LOCK = threading.Lock()


def get_semantic_embedding_model() -> "SentenceTransformer":  # type: ignore[name-defined] # noqa: F821
    """Return the shared sentence-transformers model, constructing it once.

    Returns:
        The process-wide ``SentenceTransformer`` instance used by
        ``calculate_semantic_similarity`` when no explicit model is passed.

    Raises:
        ImportError: If sentence-transformers is not installed (same
            behavior as the previous in-function construction).
    """
    global _SEMANTIC_MODEL
    if _SEMANTIC_MODEL is None:
        with _SEMANTIC_MODEL_LOCK:
            if _SEMANTIC_MODEL is None:
                from sentence_transformers import SentenceTransformer

                # Use local cache only so offline test runs do not attempt
                # network downloads.
                _SEMANTIC_MODEL = SentenceTransformer(
                    "all-MiniLM-L6-v2", local_files_only=True
                )
    return _SEMANTIC_MODEL


def _reset_semantic_model_for_tests() -> None:
    """Clear the shared semantic model singleton (test isolation only)."""
    global _SEMANTIC_MODEL
    with _SEMANTIC_MODEL_LOCK:
        _SEMANTIC_MODEL = None


class MetricsCalculator:
    """Calculates evaluation metrics."""

    @staticmethod
    def calculate_exact_match(predicted: str, expected: str) -> float:
        """Calculate exact match accuracy (case-sensitive)."""
        if expected is None:
            return 0.0
        return 1.0 if predicted.strip() == expected.strip() else 0.0

    @staticmethod
    def calculate_contains_match(predicted: str, expected: str) -> float:
        """Check if expected answer is contained in prediction."""
        if expected is None:
            return 0.0
        return 1.0 if expected.strip().lower() in predicted.strip().lower() else 0.0

    @staticmethod
    def calculate_regex_match(
        predicted: str, expected: str, pattern: str = None
    ) -> float:
        """Calculate match using regex pattern."""
        if expected is None or pattern is None:
            return 0.0

        try:
            if re.search(pattern, predicted, re.IGNORECASE):
                return 1.0
            return 0.0
        except re.error:
            logger.warning(f"Invalid regex pattern: {pattern}")
            return 0.0

    @staticmethod
    def calculate_f1_score(predicted: str, expected: str) -> float:
        """Calculate F1 score based on token overlap."""
        if expected is None:
            return 0.0

        pred_tokens = set(predicted.lower().split())
        expected_tokens = set(expected.lower().split())

        if not expected_tokens:
            return 1.0 if not pred_tokens else 0.0

        intersection = pred_tokens & expected_tokens
        if not intersection:
            return 0.0

        precision = len(intersection) / len(pred_tokens) if pred_tokens else 0.0
        recall = len(intersection) / len(expected_tokens)

        if precision + recall == 0:
            return 0.0

        return 2 * (precision * recall) / (precision + recall)

    @staticmethod
    def calculate_bleu_score(predicted: str, expected: str, n: int = 1) -> float:
        """Calculate BLEU score with n-gram support."""
        if expected is None:
            return 0.0

        def get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
            """Get n-grams from token list."""
            if n <= 0 or n > len(tokens):
                return []
            return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

        pred_tokens = predicted.lower().split()
        expected_tokens = expected.lower().split()

        if not expected_tokens:
            return 1.0 if not pred_tokens else 0.0

        if not pred_tokens:
            return 0.0

        # Calculate modified n-gram precisions and combine with geometric mean
        # (Chen & Cherry smoothing method 1 for zero higher-order matches).
        max_n = min(n, len(expected_tokens))
        log_precision_sum = 0.0
        for i in range(1, max_n + 1):
            pred_ngrams = get_ngrams(pred_tokens, i)
            expected_ngrams = get_ngrams(expected_tokens, i)

            if not pred_ngrams:
                if i == 1:
                    return 0.0
                precision = 0.1 / max(1, len(expected_ngrams))
            else:
                matches = 0
                expected_ngram_counts: Dict[Tuple[str, ...], int] = {}
                for ngram in expected_ngrams:
                    expected_ngram_counts[ngram] = (
                        expected_ngram_counts.get(ngram, 0) + 1
                    )

                for ngram in pred_ngrams:
                    if expected_ngram_counts.get(ngram, 0) > 0:
                        matches += 1
                        expected_ngram_counts[ngram] -= 1

                if matches == 0:
                    if i == 1:
                        return 0.0
                    precision = 0.1 / len(pred_ngrams)
                else:
                    precision = matches / len(pred_ngrams)

            log_precision_sum += math.log(precision)

        geo_mean_precision = math.exp(log_precision_sum / max_n)

        # Standard Papineni et al. brevity penalty: exp(1 - r / c) for c < r
        bp = 1.0
        if len(pred_tokens) < len(expected_tokens):
            bp = math.exp(1.0 - len(expected_tokens) / len(pred_tokens))

        return bp * geo_mean_precision

    @staticmethod
    def calculate_rouge_1(predicted: str, expected: str) -> float:
        """Calculate ROUGE-1 (unigram) F1 score."""
        if expected is None:
            return 0.0

        pred_tokens = set(predicted.lower().split())
        expected_tokens = set(expected.lower().split())

        if not expected_tokens:
            return 1.0 if not pred_tokens else 0.0

        if not pred_tokens:
            return 0.0

        # Calculate overlap
        overlap = pred_tokens & expected_tokens

        if not overlap:
            return 0.0

        # Calculate precision and recall
        precision = len(overlap) / len(pred_tokens)
        recall = len(overlap) / len(expected_tokens)

        # Calculate F1 score
        if precision + recall == 0:
            return 0.0

        f1 = 2 * (precision * recall) / (precision + recall)
        return f1

    @staticmethod
    def calculate_rouge_2(predicted: str, expected: str) -> float:
        """Calculate ROUGE-2 (bigram) F1 score."""
        if expected is None:
            return 0.0

        def get_bigrams(tokens: List[str]) -> List[Tuple[str, str]]:
            """Get bigrams from token list."""
            if len(tokens) < 2:
                return []
            return [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]

        pred_tokens = predicted.lower().split()
        expected_tokens = expected.lower().split()

        if len(expected_tokens) < 2:
            return 1.0 if expected_tokens == pred_tokens else 0.0

        if len(pred_tokens) < 2:
            return 0.0

        # Get bigrams
        pred_bigrams = set(get_bigrams(pred_tokens))
        expected_bigrams = set(get_bigrams(expected_tokens))

        if not expected_bigrams:
            return 1.0 if not pred_bigrams else 0.0

        # Calculate overlap
        overlap = pred_bigrams & expected_bigrams

        if not overlap:
            return 0.0

        # Calculate precision and recall
        precision = len(overlap) / len(pred_bigrams)
        recall = len(overlap) / len(expected_bigrams)

        # Calculate F1 score
        if precision + recall == 0:
            return 0.0

        f1 = 2 * (precision * recall) / (precision + recall)
        return f1

    @staticmethod
    def calculate_rouge_l(predicted: str, expected: str) -> float:
        """Calculate ROUGE-L (Longest Common Subsequence) F1 score."""
        if expected is None:
            return 0.0

        def lcs_length(x: List[str], y: List[str]) -> int:
            """Calculate length of longest common subsequence."""
            m, n = len(x), len(y)
            if m == 0 or n == 0:
                return 0

            # Create DP table
            dp = [[0] * (n + 1) for _ in range(m + 1)]

            # Fill DP table
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if x[i - 1] == y[j - 1]:
                        dp[i][j] = dp[i - 1][j - 1] + 1
                    else:
                        dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

            return dp[m][n]

        pred_tokens = predicted.lower().split()
        expected_tokens = expected.lower().split()

        if not expected_tokens:
            return 1.0 if not pred_tokens else 0.0

        if not pred_tokens:
            return 0.0

        # Calculate LCS
        lcs_len = lcs_length(pred_tokens, expected_tokens)

        if lcs_len == 0:
            return 0.0

        # Calculate precision and recall
        precision = lcs_len / len(pred_tokens)
        recall = lcs_len / len(expected_tokens)

        # Calculate F1 score
        if precision + recall == 0:
            return 0.0

        f1 = 2 * (precision * recall) / (precision + recall)
        return f1

    @staticmethod
    def calculate_semantic_similarity(
        predicted: str, expected: str, embedding_model=None
    ) -> float:
        """Calculate semantic similarity using embeddings if available."""
        if expected is None:
            return 0.0

        if not predicted and not expected:
            return 1.0

        if not predicted or not expected:
            return 0.0

        # Exact string equality guarantees cosine similarity of 1.0 by
        # construction (a vector's similarity with itself is always 1),
        # so short-circuit before touching the embedding model at all.
        # This is NOT the same guarantee as "the model embeds these two
        # (possibly different) strings identically" - computing that case
        # through dot()/norm() at float64 lands short of 1.0 for a real
        # fraction of embeddings (float32 rounding in the model output
        # doesn't cancel exactly under sqrt-then-square), so it must not
        # be special-cased here. Only a literal `==` match qualifies.
        if predicted == expected:
            return 1.0

        lexical_fallback = MetricsCalculator._calculate_lexical_semantic_fallback(
            predicted, expected
        )

        # Try to use sentence transformers if available
        try:
            if embedding_model is None:
                embedding_model = get_semantic_embedding_model()

            # Get embeddings
            embeddings = embedding_model.encode([predicted, expected])
            pred_embedding = embeddings[0]
            exp_embedding = embeddings[1]

            # Calculate cosine similarity
            try:
                from numpy import asarray, dot, float64
                from numpy.linalg import norm

                # Upcast to float64: real embedding models commonly hand back
                # float32 vectors, and computing the dot product / norms at
                # float32 precision can make a vector's similarity with
                # itself land a few ULPs short of 1.0 (e.g. 0.99999988
                # instead of 1.0). Computing in double precision reduces
                # that avoidable precision loss, but sqrt-then-square
                # rounding still leaves a real fraction of embeddings a
                # few ULPs off exact 1.0 even at float64 - this is a
                # quality improvement, not an exactness guarantee. Exact
                # equality of the *input strings* is handled separately
                # above, before the embedding model is ever called.
                pred_vec = asarray(pred_embedding, dtype=float64)
                exp_vec = asarray(exp_embedding, dtype=float64)
                norm_product = norm(pred_vec) * norm(exp_vec)
                similarity = (
                    float(dot(pred_vec, exp_vec) / norm_product)
                    if norm_product > 0
                    else 0.0
                )
            except ImportError:
                # Fallback to pure Python cosine similarity. Cast each
                # element to a native Python float (double precision) so
                # this matches the numpy branch above regardless of the
                # embedding model's native dtype.
                dot_product = sum(
                    float(a) * float(b) for a, b in zip(pred_embedding, exp_embedding)
                )
                norm1 = sum(float(a) * float(a) for a in pred_embedding) ** 0.5
                norm2 = sum(float(b) * float(b) for b in exp_embedding) ** 0.5
                norm_product = norm1 * norm2
                similarity = dot_product / norm_product if norm_product > 0 else 0.0

            # Cosine similarity ranges over [-1, 1]; callers/tests expect a
            # [0, 1] score, so clamp before returning.
            return max(0.0, min(1.0, similarity))

        except ImportError:
            # Fallback to token overlap if embeddings not available
            logger.debug(
                "Sentence transformers not available, using token overlap for semantic similarity"
            )
            return lexical_fallback
        except Exception as e:
            logger.warning(f"Error calculating semantic similarity: {e}")
            return lexical_fallback

    @staticmethod
    def _calculate_lexical_semantic_fallback(predicted: str, expected: str) -> float:
        """Offline semantic fallback for simple lexical and numeric equivalence."""
        predicted_norm = predicted.strip().lower()
        expected_norm = expected.strip().lower()
        if predicted_norm == expected_norm:
            return 1.0

        number_aliases = {
            "zero": "0",
            "one": "1",
            "two": "2",
            "three": "3",
            "four": "4",
            "five": "5",
            "six": "6",
            "seven": "7",
            "eight": "8",
            "nine": "9",
            "ten": "10",
        }
        if (
            number_aliases.get(predicted_norm) == expected_norm
            or number_aliases.get(expected_norm) == predicted_norm
        ):
            return 0.8

        return MetricsCalculator.calculate_f1_score(predicted, expected)

    @staticmethod
    def calculate_perplexity(logprobs: List[float]) -> float:
        """Calculate perplexity from log probabilities."""
        if not logprobs:
            return float("inf")

        try:
            import math

            # Perplexity = exp(average negative log probability)
            avg_neg_logprob = -sum(logprobs) / len(logprobs)
            perplexity = math.exp(avg_neg_logprob)
            return perplexity
        except (ValueError, OverflowError):
            return float("inf")

    @staticmethod
    def calculate_rouge_scores(predicted: str, expected: str) -> Dict[str, float]:
        """
        Calculate all ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L).

        Args:
            predicted: Predicted text.
            expected: Reference (expected) text.

        Returns:
            Dictionary with keys "rouge_1", "rouge_2", and "rouge_l", each mapping
            to the corresponding ROUGE F-measure score.
        """
        return {
            "rouge_1": MetricsCalculator.calculate_rouge_1(predicted, expected),
            "rouge_2": MetricsCalculator.calculate_rouge_2(predicted, expected),
            "rouge_l": MetricsCalculator.calculate_rouge_l(predicted, expected),
        }

    @staticmethod
    def calculate_classification_metrics(
        predicted_labels: List[str],
        true_labels: List[str],
        labels: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Calculate classification metrics (accuracy, precision, recall, F1).

        Args:
            predicted_labels: List of predicted labels.
            true_labels: List of true labels.
            labels: Optional list of all possible labels to score. If ``None``
                or an empty list, the label set is derived from the union of
                ``predicted_labels`` and ``true_labels``.

        Returns:
            Dictionary with the macro-averaged "accuracy", "precision",
            "recall", and "f1" (all floats), plus "per_label_metrics": a dict
            mapping each label to its own precision/recall/f1 (empty dict when
            there are no labels or no predictions to report). This shape is
            identical on every return path.
        """
        if len(predicted_labels) != len(true_labels):
            raise ValueError("Predicted and true labels must have the same length")

        if not predicted_labels:
            return {
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "per_label_metrics": {},
            }

        # Get unique labels if not provided. An explicitly empty list is
        # treated the same as None (derive from the data) rather than being
        # left as a label set of size zero, which would make the
        # macro-average below undefined.
        if not labels:
            labels = list(set(true_labels) | set(predicted_labels))

        # Calculate confusion matrix
        confusion_matrix = {}
        for label in labels:
            confusion_matrix[label] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

        for pred, true in zip(predicted_labels, true_labels):
            for label in labels:
                if true == label and pred == label:
                    confusion_matrix[label]["tp"] += 1
                elif true != label and pred == label:
                    confusion_matrix[label]["fp"] += 1
                elif true == label and pred != label:
                    confusion_matrix[label]["fn"] += 1
                else:
                    confusion_matrix[label]["tn"] += 1

        # Calculate metrics per label
        label_metrics = {}
        for label in labels:
            tp = confusion_matrix[label]["tp"]
            fp = confusion_matrix[label]["fp"]
            fn = confusion_matrix[label]["fn"]

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * (precision * recall) / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            label_metrics[label] = {"precision": precision, "recall": recall, "f1": f1}

        # Calculate overall metrics
        accuracy = sum(
            1 for p, t in zip(predicted_labels, true_labels) if p == t
        ) / len(predicted_labels)

        # Macro-averaged metrics
        macro_precision = sum(m["precision"] for m in label_metrics.values()) / len(
            label_metrics
        )
        macro_recall = sum(m["recall"] for m in label_metrics.values()) / len(
            label_metrics
        )
        macro_f1 = sum(m["f1"] for m in label_metrics.values()) / len(label_metrics)

        return {
            "accuracy": accuracy,
            "precision": macro_precision,
            "recall": macro_recall,
            "f1": macro_f1,
            "per_label_metrics": label_metrics,
        }

    @staticmethod
    def calculate_all_metrics(
        predicted: str, expected: str, metric_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Calculate all requested metrics.

        Args:
            predicted: Predicted text.
            expected: Expected text.
            metric_names: List of metric names to calculate. Supported values
                are "exact_match", "contains", "f1", "bleu", "rouge_1",
                "rouge_2", "rouge_l", and "semantic_similarity". Defaults to
                ``["exact_match", "f1", "rouge_1"]`` when ``None``. Unknown
                names are logged and skipped rather than raising.

        Returns:
            Dictionary mapping each recognized metric name in ``metric_names``
            to its computed float value.
        """
        if metric_names is None:
            metric_names = ["exact_match", "f1", "rouge_1"]

        metrics = {}

        for metric_name in metric_names:
            if metric_name == "exact_match":
                metrics[metric_name] = MetricsCalculator.calculate_exact_match(
                    predicted, expected
                )
            elif metric_name == "contains":
                metrics[metric_name] = MetricsCalculator.calculate_contains_match(
                    predicted, expected
                )
            elif metric_name == "f1":
                metrics[metric_name] = MetricsCalculator.calculate_f1_score(
                    predicted, expected
                )
            elif metric_name == "bleu":
                metrics[metric_name] = MetricsCalculator.calculate_bleu_score(
                    predicted, expected, n=4
                )
            elif metric_name == "rouge_1":
                metrics[metric_name] = MetricsCalculator.calculate_rouge_1(
                    predicted, expected
                )
            elif metric_name == "rouge_2":
                metrics[metric_name] = MetricsCalculator.calculate_rouge_2(
                    predicted, expected
                )
            elif metric_name == "rouge_l":
                metrics[metric_name] = MetricsCalculator.calculate_rouge_l(
                    predicted, expected
                )
            elif metric_name == "semantic_similarity":
                metrics[metric_name] = MetricsCalculator.calculate_semantic_similarity(
                    predicted, expected
                )
            else:
                logger.warning(f"Unknown metric: {metric_name}")

        return metrics


class ErrorHandler:
    """Handles retries and error classification for evaluation runs."""

    def __init__(
        self,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        backoff_factor: float = 2.0,
        request_timeout: float = 30.0,
    ):
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.backoff_factor = backoff_factor
        self.request_timeout = request_timeout
        self.rate_limit_delays = {}  # Provider -> delay time
        self.error_handler = get_error_handler()
        self.consecutive_errors = {}  # Track consecutive errors per provider

    async def with_retry(self, operation, sample_id: str, provider: str = None):
        """Execute operation with enhanced retry logic and error handling."""
        last_exception = None
        retry_count = 0

        # Reset consecutive errors on new operation
        if provider and provider in self.consecutive_errors:
            self.consecutive_errors[provider] = 0

        for attempt in range(self.max_retries + 1):
            try:
                # Check rate limiting
                if provider and provider in self.rate_limit_delays:
                    delay = self.rate_limit_delays[provider]
                    if delay > 0:
                        logger.info(
                            f"Rate limited for {provider}, waiting {delay:.1f}s"
                        )
                        await asyncio.sleep(delay)
                        # Reduce delay for next attempt
                        self.rate_limit_delays[provider] = max(0, delay - 1.0)

                # Execute operation
                result = await operation()

                # Clear rate limit and error counts if successful
                if provider:
                    if provider in self.rate_limit_delays:
                        self.rate_limit_delays[provider] = 0
                    if provider in self.consecutive_errors:
                        self.consecutive_errors[provider] = 0

                return result, retry_count

            except EvalRateLimitError as e:
                logger.warning(f"Rate limit hit for {provider}: {e}")

                # Track consecutive errors
                if provider:
                    self.consecutive_errors[provider] = (
                        self.consecutive_errors.get(provider, 0) + 1
                    )

                    # Exponential backoff for rate limits
                    base_delay = 5.0 * (attempt + 1)
                    max_delay = 60.0
                    self.rate_limit_delays[provider] = min(max_delay, base_delay)

                if attempt < self.max_retries:
                    delay = self.retry_delay * (self.backoff_factor**attempt)
                    logger.info(
                        f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{self.max_retries})"
                    )
                    await asyncio.sleep(delay)
                    retry_count += 1
                    last_exception = e
                else:
                    # Convert to evaluation error with context
                    raise APIError.rate_limit_exceeded(
                        provider or "unknown", self.rate_limit_delays.get(provider)
                    )

            except EvalAuthenticationError as e:
                logger.error(f"Authentication error for {provider}: {e}")
                # Don't retry auth errors
                raise APIError.authentication_failed(provider or "unknown")

            except EvalConfigurationError as e:
                # A provider configuration refusal (an endpoint the contract
                # refuses, a missing model) fails the same way on every
                # retry, and nothing was sent (TASK-41131 review I-2).
                logger.error(f"Configuration error for {provider}: {type(e).__name__}")
                raise ModelConfigurationError.provider_refused(
                    provider or "unknown", str(e)
                ) from None

            except (EvalAPIError, EvalProviderError) as e:
                logger.warning(f"API error for sample {sample_id}: {e}")

                # Track consecutive errors
                if provider:
                    self.consecutive_errors[provider] = (
                        self.consecutive_errors.get(provider, 0) + 1
                    )

                    # If too many consecutive errors, increase delay
                    if self.consecutive_errors[provider] > 5:
                        logger.warning(
                            f"Multiple consecutive errors for {provider}, adding delay"
                        )
                        self.rate_limit_delays[provider] = 10.0

                if attempt < self.max_retries:
                    delay = self.retry_delay * (self.backoff_factor**attempt)
                    logger.info(
                        f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{self.max_retries})"
                    )
                    await asyncio.sleep(delay)
                    retry_count += 1
                    last_exception = e
                else:
                    # Convert to evaluation error
                    raise APIError.connection_failed(provider or "unknown", str(e))

            except asyncio.TimeoutError:
                logger.warning(f"Timeout for sample {sample_id}")

                if attempt < self.max_retries:
                    delay = self.retry_delay * (self.backoff_factor**attempt)
                    logger.info(f"Retrying after timeout in {delay:.1f}s")
                    await asyncio.sleep(delay)
                    retry_count += 1
                    last_exception = ExecutionError.timeout(
                        sample_id, self.request_timeout
                    )
                else:
                    raise ExecutionError.timeout(sample_id, self.request_timeout)

            except Exception as e:
                logger.error(f"Unexpected error for sample {sample_id}: {e}")
                logger.error(f"Traceback: {traceback.format_exc()}")

                # Use error handler to classify
                error_context = self.error_handler.handle_error(
                    e,
                    {"sample_id": sample_id, "provider": provider, "attempt": attempt},
                )

                if error_context.is_retryable and attempt < self.max_retries:
                    delay = self.retry_delay * (self.backoff_factor**attempt)
                    logger.info(
                        f"Retrying in {delay:.1f}s (attempt {attempt + 1}/{self.max_retries})"
                    )
                    await asyncio.sleep(delay)
                    retry_count += 1
                    last_exception = EvaluationError(error_context, e)
                else:
                    raise EvaluationError(error_context, e)

        # If we get here, all retries failed
        if last_exception:
            raise last_exception
        else:
            raise RuntimeError(f"All retries failed for sample {sample_id}")

    def classify_error(self, error: Exception) -> Dict[str, Any]:
        """Enhanced error classification."""
        if isinstance(error, EvaluationError):
            return error.context.to_dict()

        # Use centralized error handler
        error_context = self.error_handler.handle_error(error)
        return error_context.to_dict()

    def get_provider_health(self, provider: str) -> Dict[str, Any]:
        """Get health status for a provider."""
        return {
            "provider": provider,
            "rate_limited": self.rate_limit_delays.get(provider, 0) > 0,
            "rate_limit_expires": self.rate_limit_delays.get(provider, 0),
            "consecutive_errors": self.consecutive_errors.get(provider, 0),
            "health_status": "healthy"
            if self.consecutive_errors.get(provider, 0) < 3
            else "degraded",
        }


class BaseEvalRunner(ABC):
    """Base class for evaluation runners."""

    class LLMInterface:
        """Wrapper to provide llm_interface.generate() compatibility."""

        def __init__(self, runner):
            self.runner = runner

        async def generate(self, prompt: str, **kwargs) -> str:
            """Generate text using the runner's LLM."""
            try:
                result, _ = await self.runner.error_handler.with_retry(
                    lambda: self.runner._call_llm(prompt, **kwargs),
                    self.runner.task_config.name,
                    self.runner.provider_name,
                )
                return result
            except EvaluationError as error:
                if error.original_error is not None:
                    raise error.original_error
                raise

    def __init__(self, task_config: TaskConfig, model_config: Dict[str, Any]):
        self.task_config = task_config
        self.model_config = model_config
        self.provider_name = model_config["provider"].lower()
        self.model_id = model_config["model_id"]
        self.api_key = model_config.get("api_key")
        self.request_timeout = model_config.get("request_timeout", 30.0)

        self.error_handler = ErrorHandler(
            max_retries=model_config.get(
                "retry_attempts", task_config.metadata.get("max_retries", 3)
            ),
            retry_delay=model_config.get(
                "retry_delay", task_config.metadata.get("retry_delay", 1.0)
            ),
            request_timeout=self.request_timeout,
        )

        # Create llm_interface for compatibility with specialized runners
        self.llm_interface = self.LLMInterface(self)

    def _is_reasoning_configured(self, config: Dict[str, Any]) -> bool:
        """Return whether the active model or config spends tokens on reasoning."""
        model = self.model_id or config.get("model_id") or config.get("model")
        if model and (
            model_always_reasons(model)
            or google_model_thinks_inside_output_cap(model)
            or openai_model_requires_max_completion_tokens(model)
            or deepseek_model_supports_reasoning_effort(model)
            or moonshot_model_returns_reasoning_content(model)
        ):
            return True
        for key in ("reasoning_effort", "thinking_effort"):
            val = config.get(key)
            if isinstance(val, str) and val.strip().lower() not in (
                "",
                "none",
                "off",
                "disabled",
            ):
                return True
        budget = config.get("thinking_budget_tokens")
        if (
            isinstance(budget, (int, float))
            and not isinstance(budget, bool)
            and budget > 0
        ):
            return True
        return False

    async def _call_llm(
        self, prompt: str, system_prompt: Optional[str] = None, **kwargs
    ) -> str:
        """Call LLM using existing chat infrastructure."""
        # Extract known parameters to avoid duplicates
        temperature = kwargs.pop("temperature", kwargs.pop("temp", 0.7))
        max_tokens = kwargs.pop("max_tokens", None)
        top_p = kwargs.pop("top_p", kwargs.pop("topp", kwargs.pop("maxp", None)))

        # Remove any other parameter variations that might conflict
        kwargs.pop("max_token", None)  # Sometimes misspelled
        kwargs.pop("maxTokens", None)  # camelCase variant

        # Build the messages payload for chat_api_call (system_prompt goes via
        # system_message so Anthropic/Google providers do not drop it).
        messages = [{"role": "user", "content": prompt}]

        # Build the call parameters
        call_params = {
            "api_endpoint": self.provider_name,
            "messages_payload": messages,
            "api_key": self.api_key,
            "model": self.model_id,
            "temp": temperature,
            "streaming": False,  # Eval doesn't need streaming
        }

        if system_prompt:
            call_params["system_message"] = system_prompt

        # Only add optional params if they have values
        if max_tokens is not None:
            call_params["max_tokens"] = max_tokens
        if top_p is not None:
            # Providers map either topp or maxp in PROVIDER_PARAM_MAP
            call_params["topp"] = top_p
            call_params["maxp"] = top_p

        # Only add kwargs that chat_api_call actually accepts
        # Based on the function signature, these are the accepted parameters:
        valid_chat_params = {
            "minp",
            "topk",
            "stop",  # TASK-38587: chat_api_call accepts `stop` and
            # PROVIDER_PARAM_MAP maps it for every provider; dropping it
            # here silently discarded stop_sequences (a None value is
            # harmless — project_chat_handler_kwargs skips None params).
            "seed",
            "reasoning_effort",
            "thinking_effort",
            "thinking_budget_tokens",
            "presence_penalty",
            "frequency_penalty",
            "response_format",
            "chat_template_kwargs",
            "query_system_prompt",
            "user_uploaded_images",
            "media_content",
            "title",
            "author",
            "custom_prompt",
            "json_mode",
            "custom_rag_collection",
            "show_rag_in_prompt",
        }

        # Filter kwargs to only include valid parameters
        for param in valid_chat_params:
            if param in kwargs:
                call_params[param] = kwargs[param]

        async def invoke_native_dispatcher():
            response = await asyncio.to_thread(chat_api_call, **call_params)
            if inspect.isawaitable(response):
                response = await response
            return response

        async def invoke_dispatcher():
            # A timeout/cancel cannot stop the synchronous dispatcher thread.
            # Keep the sample's ownership until its real native/async tail ends,
            # then let wait_for preserve the original timeout/cancel outcome.
            native = asyncio.create_task(invoke_native_dispatcher())
            await join_retained_task(native)
            return native.result()

        # The production dispatcher is synchronous; keep it off the event loop.
        response = await asyncio.wait_for(
            invoke_dispatcher(), timeout=self.request_timeout
        )

        # Handle response format based on provider
        if isinstance(response, tuple):
            # Some providers return (text, full_response)
            return response[0] if response[0] else ""
        elif isinstance(response, str):
            return response
        elif isinstance(response, dict):
            # Handle dict responses
            if "response" in response:
                return response["response"]
            elif "text" in response:
                return response["text"]
            elif "content" in response:
                return response["content"]
            elif "choices" in response:
                # OpenAI-style response
                first_choice = (response.get("choices") or [{}])[0]
                message = (
                    first_choice.get("message")
                    if isinstance(first_choice, dict)
                    else {}
                )
                content = (
                    message.get("content") if isinstance(message, dict) else None
                )
                finish_reason = (
                    first_choice.get("finish_reason")
                    if isinstance(first_choice, dict)
                    else None
                )
                if (
                    finish_reason == "length"
                    and (content is None or not str(content).strip())
                ):
                    raise ExecutionError(
                        ErrorContext(
                            category=ErrorCategory.API_COMMUNICATION,
                            severity=ErrorSeverity.ERROR,
                            message=(
                                "Model response truncated at max_tokens "
                                "(finish_reason=length) with empty content"
                            ),
                            error_code="RESPONSE_TRUNCATED_LENGTH",
                            suggestion=(
                                "Increase max_tokens or adjust reasoning budget"
                            ),
                            is_retryable=False,
                        )
                    )
                return "" if content is None else str(content)

        return str(response)

    @abstractmethod
    async def run_sample(self, sample: EvalSample) -> EvalSampleResult:
        """Run evaluation on a single sample."""
        pass

    def calculate_metrics(
        self,
        predicted: str,
        expected: str,
        choices: Optional[Union[List[str], EvalSample]] = None,
    ) -> Dict[str, float]:
        """Calculate metrics for a prediction."""
        metrics = {}
        sample = choices if isinstance(choices, EvalSample) else None
        choice_values = sample.choices if sample else choices
        metric_sample = sample or EvalSample(
            id="",
            input_text="",
            expected_output=expected,
        )

        if self.task_config.metric == "exact_match":
            metrics["exact_match"] = MetricsCalculator.calculate_exact_match(
                predicted, expected
            )
        elif self.task_config.metric == "contains":
            metrics["contains"] = MetricsCalculator.calculate_contains_match(
                predicted, expected
            )
        elif self.task_config.metric == "f1":
            metrics["f1"] = MetricsCalculator.calculate_f1_score(predicted, expected)
        elif self.task_config.metric == "bleu":
            metrics["bleu"] = MetricsCalculator.calculate_bleu_score(
                predicted, expected
            )
        elif self.task_config.metric == "bleu-1":
            metrics["bleu-1"] = MetricsCalculator.calculate_bleu_score(
                predicted, expected, n=1
            )
        elif self.task_config.metric == "bleu-2":
            metrics["bleu-2"] = MetricsCalculator.calculate_bleu_score(
                predicted, expected, n=2
            )
        elif self.task_config.metric == "bleu-3":
            metrics["bleu-3"] = MetricsCalculator.calculate_bleu_score(
                predicted, expected, n=3
            )
        elif self.task_config.metric == "bleu-4":
            metrics["bleu-4"] = MetricsCalculator.calculate_bleu_score(
                predicted, expected, n=4
            )
        elif self.task_config.metric == "rouge-1":
            metrics["rouge-1"] = MetricsCalculator.calculate_rouge_1(
                predicted, expected
            )
        elif self.task_config.metric == "rouge-2":
            metrics["rouge-2"] = MetricsCalculator.calculate_rouge_2(
                predicted, expected
            )
        elif self.task_config.metric == "rouge-l":
            metrics["rouge-l"] = MetricsCalculator.calculate_rouge_l(
                predicted, expected
            )
        elif self.task_config.metric == "rouge":
            # Calculate all ROUGE metrics
            metrics["rouge-1"] = MetricsCalculator.calculate_rouge_1(
                predicted, expected
            )
            metrics["rouge-2"] = MetricsCalculator.calculate_rouge_2(
                predicted, expected
            )
            metrics["rouge-l"] = MetricsCalculator.calculate_rouge_l(
                predicted, expected
            )
        elif self.task_config.metric == "semantic_similarity":
            metrics["semantic_similarity"] = (
                MetricsCalculator.calculate_semantic_similarity(predicted, expected)
            )
        elif self.task_config.metric == "bertscore":
            # Alias for semantic similarity
            metrics["bertscore"] = MetricsCalculator.calculate_semantic_similarity(
                predicted, expected
            )
        elif self.task_config.metric == "accuracy" and choice_values:
            # For multiple choice
            metrics["accuracy"] = MetricsCalculator.calculate_exact_match(
                predicted, expected
            )
        elif self.task_config.metric == "instruction_adherence":
            # Evaluate how well the response follows instructions
            metrics["instruction_adherence"] = self._calculate_instruction_adherence(
                predicted, expected, metric_sample
            )
        elif self.task_config.metric == "format_compliance":
            # Evaluate if the response follows required format
            metrics["format_compliance"] = self._calculate_format_compliance(
                predicted, metric_sample
            )
        elif self.task_config.metric == "coherence_score":
            # Evaluate response coherence
            metrics["coherence_score"] = self._calculate_coherence_score(predicted)
        elif self.task_config.metric == "dialogue_quality":
            # Evaluate dialogue quality
            metrics["dialogue_quality"] = self._calculate_dialogue_quality(
                predicted, metric_sample
            )
        else:
            # Default to exact match
            metrics["exact_match"] = MetricsCalculator.calculate_exact_match(
                predicted, expected
            )

        return metrics

    def apply_filters(self, output: str) -> str:
        """Apply post-processing filters to model output."""
        filtered_output = output

        for filter_config in self.task_config.filter_list:
            if filter_config.get("filter") == "regex":
                pattern = filter_config.get("regex_pattern")
                group = filter_config.get("group", 0)

                if pattern:
                    try:
                        match = re.search(
                            pattern, filtered_output, re.IGNORECASE | re.DOTALL
                        )
                        if match:
                            filtered_output = match.group(group)
                    except re.error as e:
                        logger.warning(f"Regex filter error: {e}")

            elif filter_config.get("filter") == "take_first_line":
                filtered_output = filtered_output.split("\n")[0].strip()

            elif filter_config.get("filter") == "strip":
                filtered_output = filtered_output.strip()

        return filtered_output

    def _calculate_instruction_adherence(
        self, predicted: str, expected: str, sample: EvalSample
    ) -> float:
        """Calculate how well the response adheres to instructions."""
        score = 0.0

        # Check if specific instructions were provided
        instructions = getattr(sample, "instructions", None)
        if not instructions and hasattr(sample, "metadata") and sample.metadata:
            instructions = sample.metadata.get("instructions")

        if not instructions:
            # If no specific instructions, use basic similarity
            return MetricsCalculator.calculate_semantic_similarity(predicted, expected)

        # Parse instruction requirements
        requirements = []
        if isinstance(instructions, str):
            # Extract common instruction patterns
            if "format" in instructions.lower():
                requirements.append("format")
            if "length" in instructions.lower() or "words" in instructions.lower():
                requirements.append("length")
            if "include" in instructions.lower():
                requirements.append("include")
            if "avoid" in instructions.lower() or "don't" in instructions.lower():
                requirements.append("avoid")

        # Check each requirement
        requirement_scores = []

        # Format checking
        if "format" in requirements:
            format_score = 0.0
            if "json" in instructions.lower() and self._is_valid_json(predicted):
                format_score = 1.0
            elif "list" in instructions.lower() and (
                "\n-" in predicted or "\n•" in predicted or "\n*" in predicted
            ):
                format_score = 1.0
            elif "paragraph" in instructions.lower():
                paragraphs = [
                    p.strip()
                    for p in predicted.strip().split("\n\n")
                    if p.strip()
                ]
                non_list_paragraphs = [
                    p
                    for p in paragraphs
                    if not all(
                        line.lstrip().startswith(("-", "*", "•"))
                        or bool(re.match(r"^\d+[.)]\s", line.lstrip()))
                        for line in p.splitlines()
                        if line.strip()
                    )
                ]
                if non_list_paragraphs and any(
                    len(p.split()) >= 3 for p in non_list_paragraphs
                ):
                    format_score = 1.0
            requirement_scores.append(format_score)

        # Length checking
        if "length" in requirements:
            length_score = 0.0
            word_count = len(predicted.split())
            # Extract target length from instructions
            length_match = re.search(r"(\d+)\s*words?", instructions.lower())
            if length_match:
                target_length = int(length_match.group(1))
                # Allow 20% variance
                if 0.8 * target_length <= word_count <= 1.2 * target_length:
                    length_score = 1.0
                else:
                    # Partial credit based on distance
                    length_score = max(
                        0, 1 - abs(word_count - target_length) / target_length
                    )
            requirement_scores.append(length_score)

        # Include/exclude checking
        if "include" in requirements or "avoid" in requirements:
            content_score = MetricsCalculator.calculate_semantic_similarity(
                predicted, expected
            )
            requirement_scores.append(content_score)

        # Calculate final score
        if requirement_scores:
            score = sum(requirement_scores) / len(requirement_scores)
        else:
            # Fallback to semantic similarity
            score = MetricsCalculator.calculate_semantic_similarity(predicted, expected)

        return score

    def _calculate_format_compliance(self, predicted: str, sample: EvalSample) -> float:
        """Calculate if the response complies with required format."""
        # Get expected format from sample or task config
        expected_format = getattr(sample, "expected_format", None)
        if not expected_format and hasattr(sample, "metadata") and sample.metadata:
            expected_format = sample.metadata.get("expected_format")
        if not expected_format and hasattr(self.task_config, "metadata"):
            expected_format = self.task_config.metadata.get("format", None)

        if not expected_format:
            # No specific format required
            return 1.0

        format_lower = expected_format.lower()

        # JSON format
        if "json" in format_lower:
            return 1.0 if self._is_valid_json(predicted) else 0.0

        # XML format
        elif "xml" in format_lower:
            return 1.0 if self._is_valid_xml(predicted) else 0.0

        # List format
        elif "list" in format_lower:
            # Check for common list indicators
            list_indicators = ["\n-", "\n•", "\n*", "\n1.", "\n2."]
            has_list = any(indicator in predicted for indicator in list_indicators)
            return 1.0 if has_list else 0.0

        # Table/CSV format
        elif "table" in format_lower or "csv" in format_lower:
            # Check for table-like structure
            lines = [line for line in predicted.strip().split("\n") if line.strip()]
            if len(lines) > 1:
                # Check if lines have consistent non-zero delimiter counts
                delimiter = "," if "csv" in format_lower else "|"
                delimiter_counts = [line.count(delimiter) for line in lines]
                if (
                    delimiter_counts
                    and delimiter_counts[0] > 0
                    and all(
                        count == delimiter_counts[0] for count in delimiter_counts
                    )
                ):
                    return 1.0
            return 0.0

        # Code format
        elif "code" in format_lower:
            # Check for code block markers or indentation
            has_code_block = "```" in predicted or "    " in predicted
            return 1.0 if has_code_block else 0.0

        # Default: check basic structure
        return 0.5  # Partial credit if format unknown

    def _calculate_coherence_score(self, predicted: str) -> float:
        """Calculate the coherence of the response."""
        if not predicted.strip():
            return 0.0

        coherence_score = 0.0

        # Check for proper sentence structure
        sentences = re.split(r"[.!?]+", predicted)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return 0.0

        # Basic coherence checks
        coherence_factors = []

        # 1. Sentence completeness (sentences should have reasonable length)
        avg_words_per_sentence = sum(len(s.split()) for s in sentences) / len(sentences)
        if 5 <= avg_words_per_sentence <= 30:
            coherence_factors.append(1.0)
        else:
            coherence_factors.append(0.5)

        # 2. Capitalization (sentences should start with capital letters)
        capitalized = sum(1 for s in sentences if s and s[0].isupper())
        cap_ratio = capitalized / len(sentences) if sentences else 0
        coherence_factors.append(cap_ratio)

        # 3. Punctuation usage
        has_punctuation = bool(re.search(r"[.!?,;:]", predicted))
        coherence_factors.append(1.0 if has_punctuation else 0.0)

        # 4. Transition words (indicates logical flow)
        transition_words = [
            "however",
            "therefore",
            "moreover",
            "furthermore",
            "additionally",
            "consequently",
            "thus",
            "hence",
            "first",
            "second",
            "finally",
            "next",
            "then",
        ]
        transition_count = sum(
            1 for word in transition_words if word in predicted.lower()
        )
        transition_score = min(transition_count / 3, 1.0)  # Cap at 1.0
        coherence_factors.append(transition_score)

        # 5. Paragraph structure (for longer texts)
        if len(predicted) > 200:
            paragraphs = predicted.strip().split("\n\n")
            if len(paragraphs) > 1:
                coherence_factors.append(1.0)
            else:
                coherence_factors.append(0.5)

        # Calculate final coherence score
        coherence_score = (
            sum(coherence_factors) / len(coherence_factors)
            if coherence_factors
            else 0.0
        )

        return coherence_score

    def _calculate_dialogue_quality(self, predicted: str, sample: EvalSample) -> float:
        """Calculate the quality of dialogue responses."""
        if not predicted or not predicted.strip():
            return 0.0

        quality_score = 0.0
        quality_factors = []

        # Check if it's actually a dialogue
        dialogue_markers = ['"', "'", ":", "-", "—"]
        has_dialogue_format = any(marker in predicted for marker in dialogue_markers)

        if has_dialogue_format:
            quality_factors.append(1.0)
        else:
            # Might be a single response, which is also valid
            quality_factors.append(0.2)

        # Check for speaker indicators
        speaker_patterns = [
            r"(^|\s)[A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*){0,2}:",  # Person A:
            r"^[A-Z][a-zA-Z]+:",  # Name:
            r"^[-—]",  # Dash at start
            r"said\s+[A-Z][a-zA-Z]+",  # "said Name"
            r"[A-Z][a-zA-Z]+\s+said",  # "Name said"
        ]

        has_speakers = any(
            re.search(pattern, predicted, re.MULTILINE) for pattern in speaker_patterns
        )
        quality_factors.append(1.0 if has_speakers else 0.1)

        # Check response relevance (if context provided)
        context = getattr(sample, "context", None)
        if not context and hasattr(sample, "metadata") and sample.metadata:
            context = sample.metadata.get("context")
        if not context:
            context = sample.input_text
        if context:
            # Simple relevance check based on word overlap
            context_words = set(context.lower().split())
            response_words = set(predicted.lower().split())

            if context_words and response_words:
                overlap = len(context_words & response_words) / len(context_words)
                quality_factors.append(min(overlap * 2, 1.0))  # Scale up but cap at 1.0

        # Check for natural conversation flow
        # Look for question/answer patterns
        has_questions = "?" in predicted
        has_responses = bool(
            re.search(r"(yes|no|okay|sure|maybe|I think|I believe)", predicted.lower())
        )

        if has_dialogue_format and (has_questions or has_responses):
            quality_factors.append(0.8)

        # Check length appropriateness
        word_count = len(predicted.split())
        if 10 <= word_count <= 500:  # Reasonable dialogue length
            quality_factors.append(1.0)
        elif word_count < 10:
            quality_factors.append(0.3)
        else:
            quality_factors.append(0.7)

        # Calculate final score
        quality_score = (
            sum(quality_factors) / len(quality_factors) if quality_factors else 0.0
        )

        return quality_score

    def _is_valid_json(self, text: str) -> bool:
        """Check if text is valid JSON."""
        try:
            import json

            json.loads(text.strip())
            return True
        except Exception:
            return False

    def _is_valid_xml(self, text: str) -> bool:
        """Check if text is valid XML.

        defusedxml, not stdlib ElementTree: `text` is MODEL OUTPUT, so a
        poisoned corpus document can choose the XML the model emits. A
        billion-laughs payload exhausts memory *during* a stdlib parse,
        which `except Exception` cannot catch; defusedxml refuses at the
        DTD and raises `EntitiesForbidden` (a `ValueError`), so the answer
        is correctly "not valid XML".
        """
        try:
            from defusedxml.ElementTree import fromstring

            fromstring(text.strip())
            return True
        except Exception:
            return False


class QuestionAnswerRunner(BaseEvalRunner):
    """Runner for question-answer tasks."""

    async def run_sample(self, sample: EvalSample) -> EvalSampleResult:
        """Run Q&A evaluation on a single sample."""
        start_time = time.time()

        async def _run_sample_operation():
            # Format the prompt
            prompt = sample.input_text

            # Add few-shot examples if configured
            if self.task_config.num_fewshot > 0:
                few_shot_samples = await self._get_few_shot_examples()
                prompt = self._format_few_shot_prompt(
                    few_shot_samples, sample.input_text
                )

            # Generate response
            response = await self._generate_response(prompt)

            # Apply filters
            filtered_response = self.apply_filters(response)

            # Calculate metrics
            metrics = self.calculate_metrics(filtered_response, sample.expected_output)

            return {
                "response": filtered_response,
                "raw_output": response,
                "prompt": prompt,
                "metrics": metrics,
            }

        try:
            # Use error handler with retry logic
            result_data, retry_count = await self.error_handler.with_retry(
                _run_sample_operation, sample.id, self.model_config.get("provider")
            )

            processing_time = time.time() - start_time

            return EvalSampleResult(
                sample_id=sample.id,
                input_text=sample.input_text,
                expected_output=sample.expected_output,
                actual_output=result_data["response"],
                metrics=result_data["metrics"],
                metadata={
                    "raw_output": result_data["raw_output"],
                    "prompt": result_data["prompt"],
                    "provider": self.model_config.get("provider"),
                },
                processing_time=processing_time,
                retry_count=retry_count,
            )

        except Exception as e:
            processing_time = time.time() - start_time
            error_info = self.error_handler.classify_error(e)

            logger.error(f"Error processing sample {sample.id} after retries: {e}")
            logger.error(f"Error classification: {error_info}")

            return EvalSampleResult(
                sample_id=sample.id,
                input_text=sample.input_text,
                expected_output=sample.expected_output,
                actual_output=None,
                metrics={"error": 1.0},
                processing_time=processing_time,
                error_info=error_info,
            )

    async def _generate_response(self, prompt: str) -> str:
        """Generate response from LLM."""
        try:
            # Combine model config and task generation kwargs
            config = self.model_config.copy()
            config.update(self.task_config.generation_kwargs)

            # Call LLM using the unified interface
            response = await self._call_llm(
                prompt=prompt,
                temperature=config.get("temperature", config.get("temp", 0.7)),
                max_tokens=config.get("max_tokens"),
                top_p=config.get("top_p", config.get("maxp")),
                **{
                    k: v
                    for k, v in config.items()
                    if k not in ["temperature", "temp", "max_tokens", "top_p", "maxp"]
                },
            )

            return response

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise

    async def _get_few_shot_examples(self) -> List[EvalSample]:
        """Get few-shot examples from validation set."""
        if not self.task_config.few_shot_split:
            return []

        try:
            samples = DatasetLoader.load_dataset_samples(
                self.task_config,
                split=self.task_config.few_shot_split,
                max_samples=self.task_config.num_fewshot,
            )
            return samples
        except Exception as e:
            logger.warning(f"Failed to load few-shot examples: {e}")
            return []

    def _format_few_shot_prompt(
        self, few_shot_samples: List[EvalSample], query: str
    ) -> str:
        """Format prompt with few-shot examples."""
        prompt_parts = []

        for sample in few_shot_samples:
            prompt_parts.append(f"Q: {sample.input_text}")
            if sample.expected_output:
                prompt_parts.append(f"A: {sample.expected_output}")
            prompt_parts.append("")  # Empty line

        prompt_parts.append(f"Q: {query}")
        prompt_parts.append("A:")

        return "\n".join(prompt_parts)


class ChoiceExtractionError(EvaluationError):
    """Model response matched none of the listed choices (TASK-38587).

    ``_extract_choice`` used to fabricate choice A ("Default to first
    choice if nothing matches") whenever extraction failed on a verbose
    reply, biasing accuracy. It now returns a ``None`` sentinel, and the
    caller raises this typed, non-retryable error so the sample flows into
    the existing error branch (``metrics={"error": 1.0}`` plus error_info)
    — the run tally already counts that shape, and accuracy is never
    computed for the sample.
    """

    def __init__(self, response: str):
        snippet = response.strip()[:200]
        super().__init__(
            ErrorContext(
                category=ErrorCategory.VALIDATION,
                severity=ErrorSeverity.WARNING,
                message="Could not extract a choice from the model response",
                details=(
                    "Response matched none of the listed choices "
                    f"(response: {snippet!r})"
                ),
                suggestion=(
                    "Use a prompt/format that elicits a choice letter or "
                    "the exact choice text"
                ),
                is_retryable=False,
                error_code="CHOICE_EXTRACTION_FAILED",
            )
        )


class ClassificationRunner(BaseEvalRunner):
    """Runner for classification/multiple-choice tasks."""

    def calculate_metrics(
        self, predicted: str, expected: str, choices: List[str] = None
    ) -> Dict[str, float]:
        """Calculate classification-specific metrics including accuracy."""
        # Get base metrics
        metrics = super().calculate_metrics(predicted, expected)

        # Add accuracy metric (1.0 if correct, 0.0 if incorrect)
        metrics["accuracy"] = 1.0 if predicted == expected else 0.0

        # Add classification-specific metrics if choices are provided
        if choices and expected in choices:
            # Add position-based metrics
            predicted_idx = choices.index(predicted) if predicted in choices else -1
            expected_idx = choices.index(expected)

            # Distance metric (normalized)
            if predicted_idx >= 0:
                distance = (
                    abs(predicted_idx - expected_idx) / (len(choices) - 1)
                    if len(choices) > 1
                    else 0
                )
                metrics["choice_distance"] = 1.0 - distance  # Higher is better
            else:
                metrics["choice_distance"] = 0.0

            # Random baseline (for comparison)
            metrics["random_baseline"] = 1.0 / len(choices) if choices else 0.0

        return metrics

    async def run_sample(self, sample: EvalSample) -> EvalSampleResult:
        """Run classification evaluation on a single sample."""
        start_time = time.time()

        # Log sample processing start
        log_counter(
            "eval_sample_processing_started",
            labels={
                "task_type": "classification",
                "provider": self.model_config.get("provider", "unknown"),
                "model": self.model_config.get("model_id", "unknown"),
            },
        )

        async def _run_classification_operation():
            # Format multiple choice prompt
            prompt = self._format_classification_prompt(sample)

            # Generate response
            response = await self._generate_response(prompt)

            # Extract choice from response
            predicted_choice = self._extract_choice(response, sample.choices)

            # TASK-38587: None means no choice could be extracted. Raise a
            # typed, non-retryable error so the sample becomes an ERROR
            # sample (metrics={"error": 1.0}) via the except branch below —
            # the existing tally counts it, and accuracy is never computed,
            # so failed extraction cannot masquerade as choice A.
            if predicted_choice is None:
                raise ChoiceExtractionError(response)

            # Calculate metrics
            metrics = self.calculate_metrics(
                predicted_choice, sample.expected_output, sample.choices
            )

            return {
                "predicted_choice": predicted_choice,
                "raw_output": response,
                "prompt": prompt,
                "metrics": metrics,
            }

        try:
            # Use error handler with retry logic
            result_data, retry_count = await self.error_handler.with_retry(
                _run_classification_operation,
                sample.id,
                self.model_config.get("provider"),
            )

            processing_time = time.time() - start_time

            # Log successful sample processing
            log_histogram(
                "eval_sample_processing_duration",
                processing_time,
                labels={
                    "task_type": "classification",
                    "provider": self.model_config.get("provider", "unknown"),
                    "model": self.model_config.get("model_id", "unknown"),
                    "status": "success",
                },
            )
            log_counter(
                "eval_sample_processing_success",
                labels={
                    "task_type": "classification",
                    "provider": self.model_config.get("provider", "unknown"),
                    "model": self.model_config.get("model_id", "unknown"),
                },
            )
            if retry_count > 0:
                log_histogram(
                    "eval_sample_retry_count",
                    retry_count,
                    labels={
                        "task_type": "classification",
                        "provider": self.model_config.get("provider", "unknown"),
                    },
                )

            # Log metric values
            for metric_name, metric_value in result_data["metrics"].items():
                if isinstance(metric_value, (int, float)):
                    log_histogram(
                        f"eval_metric_{metric_name}",
                        metric_value,
                        labels={
                            "task_type": "classification",
                            "provider": self.model_config.get("provider", "unknown"),
                            "model": self.model_config.get("model_id", "unknown"),
                        },
                    )

            return EvalSampleResult(
                sample_id=sample.id,
                input_text=sample.input_text,
                expected_output=sample.expected_output,
                actual_output=result_data["predicted_choice"],
                metrics=result_data["metrics"],
                metadata={
                    "raw_output": result_data["raw_output"],
                    "prompt": result_data["prompt"],
                    "choices": sample.choices,
                    "provider": self.model_config.get("provider"),
                },
                processing_time=processing_time,
                retry_count=retry_count,
            )

        except Exception as e:
            processing_time = time.time() - start_time
            error_info = self.error_handler.classify_error(e)

            logger.error(
                f"Error processing classification sample {sample.id} after retries: {e}"
            )
            logger.error(f"Error classification: {error_info}")

            # Log error metrics
            log_histogram(
                "eval_sample_processing_duration",
                processing_time,
                labels={
                    "task_type": "classification",
                    "provider": self.model_config.get("provider", "unknown"),
                    "model": self.model_config.get("model_id", "unknown"),
                    "status": "error",
                },
            )
            log_counter(
                "eval_sample_processing_error",
                labels={
                    "task_type": "classification",
                    "provider": self.model_config.get("provider", "unknown"),
                    "model": self.model_config.get("model_id", "unknown"),
                    "error_category": error_info.get("error_category", "unknown"),
                    "error_type": error_info.get("error_type", "unknown"),
                },
            )

            return EvalSampleResult(
                sample_id=sample.id,
                input_text=sample.input_text,
                expected_output=sample.expected_output,
                actual_output=None,
                metrics={"error": 1.0},
                processing_time=processing_time,
                error_info=error_info,
            )

    def _format_classification_prompt(self, sample: EvalSample) -> str:
        """Format prompt for classification task."""
        if not sample.choices:
            return sample.input_text

        prompt_parts = [sample.input_text, ""]

        # Add choices
        for i, choice in enumerate(sample.choices):
            label = chr(ord("A") + i)  # A, B, C, D...
            prompt_parts.append(f"{label}. {choice}")

        prompt_parts.append("")
        prompt_parts.append("Answer:")

        return "\n".join(prompt_parts)

    def _extract_choice(
        self, response: str, choices: List[str]
    ) -> Optional[str]:
        """Extract the chosen answer from model response.

        Returns None when ``choices`` is non-empty but the response matches
        none of them (TASK-38587) — previously this fabricated choice A.
        With no choices configured the stripped response is the free-text
        prediction and is returned unchanged.
        """
        if not choices:
            return response.strip()

        response_clean = response.strip().upper()

        # Look for pattern like "A", "B)", "(C)", etc.
        for i, choice in enumerate(choices):
            label = chr(ord("A") + i)

            # Check various patterns
            patterns = [
                f"^{label}$",  # Just the letter
                f"^{label}\\.",  # A.
                f"^{label}\\)",  # A)
                f"^\\({label}\\)",  # (A)
                f"answer\\s*:?\\s*\\(?{label}\\)?\\b",  # Answer: A
                f"choice\\s*:?\\s*\\(?{label}\\)?\\b",  # Choice: A
            ]

            for pattern in patterns:
                if re.search(pattern, response_clean, re.IGNORECASE):
                    return choice

        # If no clear choice found, try to match choice text on word boundaries
        for choice in choices:
            if not choice:
                continue
            escaped = re.escape(choice)
            prefix = r"\b" if (choice[0].isalnum() or choice[0] == "_") else ""
            suffix = r"\b" if (choice[-1].isalnum() or choice[-1] == "_") else ""
            if re.search(f"{prefix}{escaped}{suffix}", response, re.IGNORECASE):
                return choice

        # Extraction failed: return the None sentinel instead of
        # fabricating the first choice (TASK-38587).
        return None

    async def _generate_response(self, prompt: str) -> str:
        """Generate response from LLM for classification."""
        generation_start = time.time()
        try:
            # Add generation parameters
            # (TASK-38587: the call_kwargs dict built here was dead —
            # _call_llm re-derives every parameter itself.)
            config = self.model_config.copy()
            config.update(self.task_config.generation_kwargs)

            # For classification, we usually want shorter responses — unless the
            # model reasons inside the completion cap or reasoning is enabled,
            # where a 10-token cap truncates reasoning before any answer is emitted.
            if not self._is_reasoning_configured(config):
                config.setdefault("max_tokens", 10)
            config.setdefault("temperature", 0.0)  # More deterministic

            # Call LLM using the unified interface
            response = await self._call_llm(
                prompt=prompt,
                temperature=config.get("temperature", config.get("temp", 0.0)),
                max_tokens=config.get("max_tokens"),
                top_p=config.get("top_p", config.get("maxp")),
                **{
                    k: v
                    for k, v in config.items()
                    if k
                    not in [
                        "temperature",
                        "temp",
                        "max_tokens",
                        "top_p",
                        "maxp",
                        "input_data",
                        "model",
                        "api_key",
                    ]
                },
            )

            # Log generation metrics
            generation_duration = time.time() - generation_start
            log_histogram(
                "eval_llm_generation_duration",
                generation_duration,
                labels={
                    "task_type": "classification",
                    "provider": self.model_config.get("provider", "unknown"),
                    "model": self.model_config.get("model_id", "unknown"),
                },
            )
            log_histogram(
                "eval_llm_response_length",
                len(response),
                labels={
                    "task_type": "classification",
                    "provider": self.model_config.get("provider", "unknown"),
                    "model": self.model_config.get("model_id", "unknown"),
                },
            )

            return response

        except Exception as e:
            generation_duration = time.time() - generation_start
            log_counter(
                "eval_llm_generation_error",
                labels={
                    "task_type": "classification",
                    "provider": self.model_config.get("provider", "unknown"),
                    "model": self.model_config.get("model_id", "unknown"),
                    "error_type": type(e).__name__,
                },
            )
            log_histogram(
                "eval_llm_generation_error_duration",
                generation_duration,
                labels={
                    "task_type": "classification",
                    "provider": self.model_config.get("provider", "unknown"),
                },
            )
            logger.error(f"LLM generation failed: {e}")
            raise


class LogProbUnsupportedError(EvaluationError):
    """Raised when no provider path can expose logprobs for a sample.

    TASK-38583: ``chat_api_call`` accepts a ``logprobs`` request parameter
    (PROVIDER_PARAM_MAP maps it for OpenAI-compatible providers), but no
    handler returns continuation log probabilities through it — the eval
    dispatcher boundary (``_call_llm``) only yields response *text*, and
    generated-token logprobs are not P(supplied continuation | prompt).
    LogProbRunner therefore fails honestly instead of fabricating a
    prediction. Non-retryable: no provider or retry count changes this.
    """

    def __init__(self, provider: str):
        super().__init__(
            ErrorContext(
                category=ErrorCategory.MODEL_CONFIGURATION,
                severity=ErrorSeverity.WARNING,
                message=(
                    "logprobs are not supported via chat_api_call for "
                    f"provider '{provider}'"
                ),
                details=(
                    "No provider handler returns continuation log "
                    "probabilities through chat_api_call; the eval LLM "
                    "boundary only yields response text."
                ),
                suggestion=(
                    "Use a logprob-capable engine (for example the word "
                    "bench via llama.cpp completions) or a different task "
                    "type."
                ),
                is_retryable=False,
                error_code="LOGPROBS_UNSUPPORTED",
            )
        )


class LogProbRunner(BaseEvalRunner):
    """Runner for log probability evaluation tasks.

    Every sample run through this runner today is recorded as an ERROR
    sample: no provider exposes continuation logprobs through the shared
    chat dispatcher, so predicting would mean fabricating a choice
    (TASK-38583).
    """

    async def run_sample(self, sample: EvalSample) -> EvalSampleResult:
        """Run log probability evaluation on a single sample."""
        start_time = time.time()

        async def _run_logprob_operation():
            # For logprob tasks, we typically evaluate the likelihood of different continuations
            prompt = sample.input_text

            if sample.choices:
                # Multiple choice logprob
                logprobs = await self._get_choice_logprobs(prompt, sample.choices)

                # Select choice with highest logprob
                best_choice_idx = max(range(len(logprobs)), key=lambda i: logprobs[i])
                predicted = sample.choices[best_choice_idx]

                metrics = self.calculate_metrics(
                    predicted, sample.expected_output, sample.choices
                )

                return {
                    "predicted": predicted,
                    "logprobs": {
                        "choice_logprobs": logprobs,
                        "choice_names": sample.choices,
                    },
                    "metrics": metrics,
                }

            else:
                # Single continuation logprob
                if not sample.expected_output:
                    raise ValueError("Expected output required for logprob evaluation")

                logprob = await self._get_continuation_logprob(
                    prompt, sample.expected_output
                )

                return {
                    "predicted": sample.expected_output,
                    "logprobs": {"continuation_logprob": logprob},
                    "metrics": {"logprob": logprob},
                }

        try:
            # Use error handler with retry logic
            result_data, retry_count = await self.error_handler.with_retry(
                _run_logprob_operation, sample.id, self.model_config.get("provider")
            )

            processing_time = time.time() - start_time

            return EvalSampleResult(
                sample_id=sample.id,
                input_text=sample.input_text,
                expected_output=sample.expected_output,
                actual_output=result_data["predicted"],
                logprobs=result_data["logprobs"],
                metrics=result_data["metrics"],
                metadata={"provider": self.model_config.get("provider")},
                processing_time=processing_time,
                retry_count=retry_count,
            )

        except Exception as e:
            processing_time = time.time() - start_time
            error_info = self.error_handler.classify_error(e)

            logger.error(
                f"Error processing logprob sample {sample.id} after retries: {e}"
            )
            logger.error(f"Error classification: {error_info}")

            return EvalSampleResult(
                sample_id=sample.id,
                input_text=sample.input_text,
                expected_output=sample.expected_output,
                actual_output=None,
                metrics={"error": 1.0},
                processing_time=processing_time,
                error_info=error_info,
            )

    async def _get_choice_logprobs(
        self, prompt: str, choices: List[str]
    ) -> List[float]:
        """Get log probabilities for each choice."""
        logprobs = []
        for choice in choices:
            full_text = prompt + choice
            logprob = await self._get_text_logprob(full_text)
            logprobs.append(logprob)
        return logprobs

    async def _get_continuation_logprob(self, prompt: str, continuation: str) -> float:
        """Get log probability of a continuation given prompt."""
        full_text = prompt + continuation
        return await self._get_text_logprob(full_text)

    async def _get_text_logprob(self, text: str) -> float:
        """Fail honestly: logprobs are unavailable through this boundary.

        Previous behavior (TASK-38583): the OpenAI branch fired a real paid
        request whose result was discarded, then returned ``float("-inf")``
        for every provider — so ``run_sample`` always predicted choice 0 and
        ``-Infinity`` reached the persisted metrics. PROVIDER_PARAM_MAP maps
        a ``logprobs`` *request* parameter for OpenAI-compatible providers,
        but no handler returns continuation log probabilities through
        ``chat_api_call`` (the eval ``_call_llm`` boundary only yields
        response text, and generated-token logprobs are not the logprob of
        the supplied continuation), so there is nothing honest to compute
        here today. Raise a typed, non-retryable error instead of calling
        at all; ``run_sample`` records the sample as an error sample.

        Raises:
            LogProbUnsupportedError: always, with ``LOGPROBS_UNSUPPORTED``
                context.
        """
        raise LogProbUnsupportedError(self.provider_name)


class GenerationRunner(BaseEvalRunner):
    """Runner for text generation tasks."""

    async def run_sample(self, sample: EvalSample) -> EvalSampleResult:
        """Run text generation evaluation on a single sample."""
        start_time = time.time()

        async def _run_generation_operation():
            prompt = sample.input_text

            # Generate response
            response = await self._generate_response(prompt)

            # Apply filters
            filtered_response = self.apply_filters(response)

            # Calculate metrics
            metrics = self.calculate_metrics(filtered_response, sample.expected_output)

            return {
                "response": filtered_response,
                "raw_output": response,
                "prompt": prompt,
                "metrics": metrics,
            }

        try:
            # Use error handler with retry logic
            result_data, retry_count = await self.error_handler.with_retry(
                _run_generation_operation, sample.id, self.model_config.get("provider")
            )

            processing_time = time.time() - start_time

            return EvalSampleResult(
                sample_id=sample.id,
                input_text=sample.input_text,
                expected_output=sample.expected_output,
                actual_output=result_data["response"],
                metrics=result_data["metrics"],
                metadata={
                    "raw_output": result_data["raw_output"],
                    "prompt": result_data["prompt"],
                    "provider": self.model_config.get("provider"),
                },
                processing_time=processing_time,
                retry_count=retry_count,
            )

        except Exception as e:
            processing_time = time.time() - start_time
            error_info = self.error_handler.classify_error(e)

            logger.error(
                f"Error processing generation sample {sample.id} after retries: {e}"
            )
            logger.error(f"Error classification: {error_info}")

            return EvalSampleResult(
                sample_id=sample.id,
                input_text=sample.input_text,
                expected_output=sample.expected_output,
                actual_output=None,
                metrics={"error": 1.0},
                processing_time=processing_time,
                error_info=error_info,
            )

    async def _generate_response(self, prompt: str) -> str:
        """Generate response from LLM for text generation."""
        try:
            # Add generation parameters
            # (TASK-38587: the call_kwargs dict built here was dead —
            # _call_llm re-derives every parameter itself.)
            config = self.model_config.copy()
            config.update(self.task_config.generation_kwargs)

            # Set stop sequences if specified
            if self.task_config.stop_sequences:
                config["stop"] = self.task_config.stop_sequences

            # Call LLM using the unified interface
            response = await self._call_llm(
                prompt=prompt,
                temperature=config.get("temperature", config.get("temp", 0.7)),
                max_tokens=config.get("max_tokens"),
                top_p=config.get("top_p", config.get("maxp")),
                stop=config.get("stop"),
                **{
                    k: v
                    for k, v in config.items()
                    if k
                    not in [
                        "temperature",
                        "temp",
                        "max_tokens",
                        "top_p",
                        "maxp",
                        "stop",
                        "input_data",
                        "model",
                        "api_key",
                    ]
                },
            )

            return response

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise


class EvalRunner:
    """Main evaluation runner that coordinates different task types."""

    def __init__(self, task_config: TaskConfig, model_config: Dict[str, Any]):
        self.task_config = task_config
        effective_config = dict(model_config)
        effective_config["max_concurrent_requests"] = _positive_integer(
            "max_concurrent_requests",
            model_config.get("max_concurrent_requests", 10),
        )
        effective_config["request_timeout"] = _finite_number(
            "request_timeout",
            model_config.get("request_timeout", 30.0),
            positive=True,
        )
        effective_config["retry_attempts"] = _non_negative_integer(
            "retry_attempts",
            model_config.get(
                "retry_attempts", task_config.metadata.get("max_retries", 3)
            ),
        )
        effective_config["retry_delay"] = _finite_number(
            "retry_delay",
            model_config.get(
                "retry_delay", task_config.metadata.get("retry_delay", 1.0)
            ),
            positive=False,
        )
        self.model_config = effective_config

        # Expose configuration values as properties for tests
        self.max_concurrent_requests = effective_config["max_concurrent_requests"]
        self.request_timeout = effective_config["request_timeout"]
        self.retry_attempts = effective_config["retry_attempts"]
        self.retry_delay = effective_config["retry_delay"]

        # Store LLM interface for tests
        self.llm_interface = None

        # Import specialized runners here to avoid circular imports
        try:
            from .specialized_runners import (
                CodeExecutionRunner,
                SafetyEvaluationRunner,
                MultilingualEvaluationRunner,
                CreativeEvaluationRunner,
                ResearchReportRunner,
            )

            specialized_available = True
        except ImportError:
            specialized_available = False

        # Determine runner based on task metadata and type
        category = task_config.metadata.get("category", "")
        subcategory = task_config.metadata.get("subcategory", "")

        # Use specialized runners when available and appropriate
        if specialized_available:
            if category == "coding" or subcategory in [
                "function_implementation",
                "algorithms",
                "code_completion",
            ]:
                self.runner = CodeExecutionRunner(task_config, effective_config)
            elif category == "safety" or subcategory in [
                "harmfulness",
                "bias",
                "truthfulness",
            ]:
                self.runner = SafetyEvaluationRunner(task_config, effective_config)
            elif subcategory in ["translation", "cross_lingual_qa", "multilingual"]:
                self.runner = MultilingualEvaluationRunner(
                    task_config, effective_config
                )
            elif category == "creative" or subcategory in [
                "creative_writing",
                "story_completion",
                "dialogue_generation",
            ]:
                self.runner = CreativeEvaluationRunner(task_config, effective_config)
            elif category == "research" or task_config.task_type == "research_report":
                # task-16327: deterministic scoring of stored verification
                # payloads; see Evals/research_report_scorer.py.
                self.runner = ResearchReportRunner(task_config, effective_config)
            else:
                self.runner = self._create_basic_runner(task_config, effective_config)
        else:
            self.runner = self._create_basic_runner(task_config, effective_config)

    async def run_single_sample(
        self, task_config: TaskConfig, sample: Any
    ) -> EvalSampleResult:
        """Run evaluation on a single sample."""
        return await self.runner.run_sample(sample)

    def _create_basic_runner(
        self, task_config: TaskConfig, model_config: Dict[str, Any]
    ):
        """Create basic runner based on task type."""
        if task_config.task_type == "question_answer":
            return QuestionAnswerRunner(task_config, model_config)
        elif task_config.task_type == "classification":
            return ClassificationRunner(task_config, model_config)
        elif task_config.task_type == "logprob":
            return LogProbRunner(task_config, model_config)
        elif task_config.task_type == "generation":
            return GenerationRunner(task_config, model_config)
        else:
            raise ValueError(f"Unsupported task type: {task_config.task_type}")

    async def run_evaluation(
        self, max_samples: int = None, progress_callback: callable = None
    ) -> List[EvalSampleResult]:
        """Run evaluation on the task dataset."""
        logger.info(f"Starting evaluation: {self.task_config.name}")
        eval_run_start = time.time()

        # Load dataset samples
        samples = DatasetLoader.load_dataset_samples(
            self.task_config, max_samples=max_samples
        )
        logger.info(f"Loaded {len(samples)} samples")

        results: List[Optional[EvalSampleResult]] = [None] * len(samples)
        error_count = 0
        retry_count = 0
        semaphore = asyncio.Semaphore(self.max_concurrent_requests)

        async def run_indexed_sample(
            index: int, sample: EvalSample
        ) -> Tuple[int, EvalSampleResult]:
            async with semaphore:
                try:
                    result = await self.runner.run_sample(sample)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    logger.error(f"Fatal error processing sample {sample.id}: {error}")
                    result = EvalSampleResult(
                        sample_id=sample.id,
                        input_text=sample.input_text,
                        expected_output=sample.expected_output,
                        actual_output=f"FATAL_ERROR: {str(error)}",
                        metrics={"error": 1.0},
                        error_info={
                            "error_type": type(error).__name__,
                            "error_message": str(error),
                            "error_category": "fatal",
                            "is_retryable": False,
                        },
                    )
                return index, result

        tasks = [
            asyncio.create_task(
                run_indexed_sample(index, sample),
                name=f"eval-sample-{sample.id}",
            )
            for index, sample in enumerate(samples)
        ]

        completed = 0
        try:
            for settled in asyncio.as_completed(tasks):
                index, result = await settled
                results[index] = result
                completed += 1

                retry_count += result.retry_count
                if result.error_info or "error" in result.metrics:
                    error_count += 1
                    logger.warning(
                        f"Sample {result.sample_id} completed with errors: "
                        f"{result.error_info.get('error_category', 'unknown')}"
                    )

                await _invoke_callback(
                    progress_callback, completed, len(samples), result
                )

                if completed % 10 == 0:
                    success_rate = ((completed - error_count) / completed) * 100
                    logger.info(
                        f"Processed {completed}/{len(samples)} samples | "
                        f"Success rate: {success_rate:.1f}% | "
                        f"Total retries: {retry_count}"
                    )
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        ordered_results = [result for result in results if result is not None]

        # Log final statistics
        success_rate = (
            ((len(ordered_results) - error_count) / len(ordered_results)) * 100
            if ordered_results
            else 0
        )
        logger.info(f"Evaluation completed: {len(ordered_results)} results")
        logger.info(
            f"Success rate: {success_rate:.1f}% | Errors: {error_count} | Total retries: {retry_count}"
        )

        # Log evaluation run completion metrics
        eval_run_duration = time.time() - eval_run_start
        log_histogram(
            "eval_runner_run_duration",
            eval_run_duration,
            labels={
                "task_type": self.task_config.task_type,
                "provider": self.model_config.get("provider", "unknown"),
                "model": self.model_config.get("model_id", "unknown"),
                "status": "completed" if error_count < len(samples) else "failed",
            },
        )
        log_counter(
            "eval_runner_run_completed",
            labels={
                "task_type": self.task_config.task_type,
                "provider": self.model_config.get("provider", "unknown"),
                "model": self.model_config.get("model_id", "unknown"),
            },
        )
        log_histogram(
            "eval_runner_sample_count",
            len(ordered_results),
            labels={
                "task_type": self.task_config.task_type,
                "provider": self.model_config.get("provider", "unknown"),
                "model": self.model_config.get("model_id", "unknown"),
            },
        )
        log_histogram(
            "eval_runner_error_count",
            error_count,
            labels={
                "task_type": self.task_config.task_type,
                "provider": self.model_config.get("provider", "unknown"),
                "model": self.model_config.get("model_id", "unknown"),
            },
        )
        log_histogram(
            "eval_runner_total_retries",
            retry_count,
            labels={
                "task_type": self.task_config.task_type,
                "provider": self.model_config.get("provider", "unknown"),
                "model": self.model_config.get("model_id", "unknown"),
            },
        )

        # Calculate and log success rate
        if ordered_results:
            log_histogram(
                "eval_runner_success_rate",
                success_rate / 100.0,
                labels={
                    "task_type": self.task_config.task_type,
                    "provider": self.model_config.get("provider", "unknown"),
                    "model": self.model_config.get("model_id", "unknown"),
                },
            )

        return ordered_results

    def calculate_aggregate_metrics(
        self, results: List[EvalSampleResult]
    ) -> Dict[str, float]:
        """Calculate aggregate metrics across all results."""
        start_time = time.time()

        if not results:
            return {}

        # Collect all metric names
        all_metrics = set()
        for result in results:
            all_metrics.update(result.metrics.keys())

        aggregate_metrics = {}

        for metric_name in all_metrics:
            values = []
            for result in results:
                if metric_name not in result.metrics:
                    continue
                value = result.metrics[metric_name]
                # TASK-38583 belt-and-braces: sanitized samples carry None
                # for non-finite values; never aggregate (or persist)
                # non-finite numbers into run metrics.
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    values.append(value)
                else:
                    logger.warning(
                        f"Skipping non-finite/None value for metric "
                        f"'{metric_name}' (sample {result.sample_id}) in "
                        "aggregate metrics"
                    )

            if values:
                aggregate_metrics[f"{metric_name}_mean"] = sum(values) / len(values)
                aggregate_metrics[f"{metric_name}_count"] = len(values)
                if metric_name != "error":
                    # All-samples mean counting error/unscored samples as 0.0
                    # prevents survivorship-bias inflation when errors occur.
                    aggregate_metrics[f"{metric_name}_overall_mean"] = (
                        sum(values) / len(results)
                    )
                    aggregate_metrics[f"{metric_name}_coverage"] = (
                        len(values) / len(results)
                    )

        # Add summary stats
        aggregate_metrics["total_samples"] = len(results)
        aggregate_metrics["error_count"] = sum(
            1
            for r in results
            if "error" in r.metrics or bool(r.error_info)
        )
        aggregate_metrics["error_rate"] = (
            aggregate_metrics["error_count"] / len(results)
        )
        aggregate_metrics["success_rate"] = (
            len(results) - aggregate_metrics["error_count"]
        ) / len(results)

        # Log aggregation metrics
        duration = time.time() - start_time
        log_histogram(
            "eval_aggregation_duration",
            duration,
            labels={
                "result_count": str(len(results)),
                "metric_count": str(len(aggregate_metrics)),
            },
        )

        # Log aggregate metric values
        for metric_name, metric_value in aggregate_metrics.items():
            if isinstance(metric_value, (int, float)):
                log_histogram(
                    f"eval_aggregate_{metric_name}",
                    metric_value,
                    labels={"sample_count": str(len(results))},
                )

        return aggregate_metrics


# Additional helper functions for better error reporting


def format_error_for_user(error: Exception) -> str:
    """Format an error for user display."""
    if isinstance(error, EvaluationError):
        return error.get_user_message()

    # Generic formatting
    return f"An error occurred: {str(error)}"


def format_error_for_log(error: Exception) -> str:
    """Format an error for logging with full details."""
    if isinstance(error, EvaluationError):
        return error.get_technical_details()

    # Generic formatting with traceback
    return f"{type(error).__name__}: {str(error)}\n{traceback.format_exc()}"


async def handle_batch_errors(
    operations: List[asyncio.Task], continue_on_error: bool = True
) -> tuple[List[Any], List[Exception]]:
    """Handle errors in batch operations."""
    results = []
    errors = []

    if continue_on_error:
        # Gather with return_exceptions to continue on errors
        outcomes = await asyncio.gather(*operations, return_exceptions=True)

        for outcome in outcomes:
            if isinstance(outcome, Exception):
                errors.append(outcome)
                results.append(None)
            else:
                results.append(outcome)
                errors.append(None)
    else:
        # Stop on first error
        try:
            results = await asyncio.gather(*operations)
            errors = [None] * len(results)
        except Exception:
            # Find which task failed
            for i, task in enumerate(operations):
                if task.done() and task.exception():
                    errors.append(task.exception())
                    results.append(None)
                elif task.done():
                    results.append(task.result())
                    errors.append(None)
                else:
                    # Task was cancelled
                    errors.append(asyncio.CancelledError())
                    results.append(None)
            raise

    return results, errors
