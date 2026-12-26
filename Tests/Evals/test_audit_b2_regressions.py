"""RED->GREEN regression tests for Batch 2 (Evals, benchmarks, test runner)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from tldw_chatbook.Evals.ab_testing import ABTestConfig, ABTestRunner
from tldw_chatbook.Evals.dataset_validator import DatasetValidator
from tldw_chatbook.Evals.eval_errors import ExecutionError
from tldw_chatbook.Evals.eval_orchestrator import EvaluationOrchestrator
from tldw_chatbook.Evals.eval_runner import (
    BaseEvalRunner,
    ClassificationRunner,
    EvalRunner,
    EvalSample,
    EvalSampleResult,
    MetricsCalculator,
    QuestionAnswerRunner,
)
from tldw_chatbook.Evals.eval_templates import EvalTemplateManager
from tldw_chatbook.Evals.research_report_scorer import score_research_report
from tldw_chatbook.Evals.specialized_runners import (
    CodeExecutionRunner,
    MathReasoningRunner,
    SafetyEvaluationRunner,
)
from tldw_chatbook.Evals.task_loader import TaskConfig


def _task_config(task_type: str = "question_answer", **overrides: Any) -> TaskConfig:
    defaults: Dict[str, Any] = {
        "name": f"b2_{task_type}",
        "description": "Batch 2 regression test",
        "task_type": task_type,
        "dataset_name": "test_dataset",
        "split": "test",
        "metric": "accuracy" if task_type == "classification" else "exact_match",
    }
    defaults.update(overrides)
    return TaskConfig(**defaults)


def _model_config(**overrides: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "provider": "openai",
        "model_id": "gpt-4o",
        "api_key": "test-key",
    }
    cfg.update(overrides)
    return cfg


@dataclass
class _CodeSample:
    id: str
    input_text: str
    expected_output: Optional[str] = None
    test_cases: Optional[List[Dict[str, Any]]] = None
    metadata: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# P0-6: CodeExecutionRunner stdout isolation, metrics failure, list args
# ---------------------------------------------------------------------------


class TestCodeExecutionRunnerFixes:
    def _runner(self) -> CodeExecutionRunner:
        return CodeExecutionRunner(
            _task_config(
                "code_generation",
                metric="execution_success",
                generation_kwargs={"execution_timeout": 5},
            ),
            _model_config(provider="mock", model_id="mock-code"),
        )

    def test_user_stdout_prints_do_not_corrupt_structured_test_results(self) -> None:
        runner = self._runner()
        sample = _CodeSample(
            id="stdout_1",
            input_text="Add two numbers",
            test_cases=[
                {"input": [2, 3], "expected": 5},
                {"input": [10, -4], "expected": 6},
            ],
        )
        code = (
            "print('module import banner')\n"
            "def add(a, b):\n"
            "    print('debug:', a, b)\n"
            "    return a + b\n"
        )
        exec_results = runner._execute_code(code, sample)
        assert exec_results["syntax_valid"] is True
        assert exec_results["execution_success"] is True
        assert len(exec_results["test_results"]) == 2
        assert all(tr["passed"] for tr in exec_results["test_results"])
        metrics = runner._calculate_code_metrics(exec_results, sample)
        assert metrics["overall_success"] == 1.0

    def test_empty_test_results_with_expected_test_cases_scores_zero(self) -> None:
        runner = self._runner()
        sample = _CodeSample(
            id="empty_results_1",
            input_text="Sort numbers",
            test_cases=[{"input": [3, 1, 2], "expected": [1, 2, 3]}],
        )
        exec_results = {
            "syntax_valid": True,
            "execution_success": True,
            "test_results": [],
        }
        metrics = runner._calculate_code_metrics(exec_results, sample)
        assert metrics["overall_success"] == 0.0

    def test_single_list_argument_passed_directly_not_unpacked(self) -> None:
        runner = self._runner()
        sample = _CodeSample(
            id="list_arg_1",
            input_text="Sort a list of ints",
            test_cases=[
                {"input": [3, 1, 2], "expected": [1, 2, 3]},
                {"input": [], "expected": []},
            ],
        )
        code = "def sort_list(nums):\n    return sorted(nums)\n"
        exec_results = runner._execute_code(code, sample)
        assert exec_results["execution_success"] is True
        assert len(exec_results["test_results"]) == 2
        assert all(tr["passed"] for tr in exec_results["test_results"])


# ---------------------------------------------------------------------------
# P0-7: ClassificationRunner choice extraction, reasoning cap, length check,
#       and aggregate survivorship bias
# ---------------------------------------------------------------------------


class TestClassificationAndAggregateFixes:
    def _runner(self, **model_overrides: Any) -> ClassificationRunner:
        return ClassificationRunner(
            _task_config("classification"),
            _model_config(**model_overrides),
        )

    def test_extract_choice_matches_answer_and_choice_case_insensitively(self) -> None:
        runner = self._runner()
        choices = ["Alpha", "Beta", "Gamma"]
        assert runner._extract_choice("The final Answer: B", choices) == "Beta"
        assert runner._extract_choice("My choice: C.", choices) == "Gamma"
        # Must not match 'Answer: About' as choice A
        assert runner._extract_choice("Answer: About nothing", choices) is None

    def test_extract_choice_uses_word_boundaries_for_choice_text(self) -> None:
        runner = self._runner()
        assert runner._extract_choice("I saw it yesterday.", ["yes", "no"]) is None
        assert runner._extract_choice("I know nothing.", ["yes", "no"]) is None
        assert runner._extract_choice("Clearly yes!", ["yes", "no"]) == "yes"

    @pytest.mark.asyncio
    async def test_classification_does_not_cap_reasoning_model_at_10_tokens(
        self,
    ) -> None:
        runner = self._runner(provider="deepseek", model_id="deepseek-r1")
        with patch("tldw_chatbook.Evals.eval_runner.chat_api_call") as mock_call:
            mock_call.return_value = {"choices": [{"message": {"content": "A"}}]}
            await runner._generate_response("Pick A or B")

        kwargs = mock_call.call_args.kwargs
        assert kwargs.get("max_tokens") != 10

    @pytest.mark.asyncio
    async def test_call_llm_raises_on_empty_content_with_finish_reason_length(
        self,
    ) -> None:
        runner = self._runner()
        with patch("tldw_chatbook.Evals.eval_runner.chat_api_call") as mock_call:
            mock_call.return_value = {
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "thinking..."},
                        "finish_reason": "length",
                    }
                ]
            }
            with pytest.raises(ExecutionError, match="length"):
                await runner._call_llm("Pick A or B")

    def test_calculate_aggregate_metrics_exposes_unbiased_overall_mean(self) -> None:
        runner = EvalRunner(_task_config("classification"), _model_config())
        results = [
            EvalSampleResult(
                sample_id="s1",
                input_text="Q1",
                expected_output="A",
                actual_output="A",
                metrics={"accuracy": 1.0},
            ),
            EvalSampleResult(
                sample_id="s2",
                input_text="Q2",
                expected_output="B",
                actual_output=None,
                metrics={"error": 1.0},
            ),
        ]
        agg = runner.calculate_aggregate_metrics(results)
        # Pinned contract preserved
        assert agg["accuracy_mean"] == 1.0
        assert agg["accuracy_count"] == 1
        # Unbiased overall mean counts error sample as 0.0
        assert agg["accuracy_overall_mean"] == pytest.approx(0.5)
        assert agg["error_rate"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# P0-8: run_all_tests_with_report.py
# ---------------------------------------------------------------------------


class TestRunAllTestsWithReportFixes:
    def test_check_dependency_uses_real_spec_not_pytest_repr(self) -> None:
        import run_all_tests_with_report as runner_mod

        assert runner_mod.check_dependency("pytest") is True
        assert runner_mod.check_dependency("pytest-nonexistent-xyz-99999") is False

    def test_discover_test_modules_includes_subdirectories_and_named_groups(
        self,
    ) -> None:
        import run_all_tests_with_report as runner_mod

        modules = runner_mod.discover_test_modules()
        assert "Evals" in modules
        assert "Core" in modules
        # Previously missing top-level Tests/ subdirectories are now discovered
        assert "Agents" in modules
        assert "Architecture" in modules
        assert "Performance" in modules

    def test_evaluate_run_success_rejects_nonzero_returncode_collection_errors_and_empty(
        self,
    ) -> None:
        import run_all_tests_with_report as runner_mod

        # Non-zero returncode with 0 junit failures MUST fail
        assert (
            runner_mod.evaluate_run_success(
                {
                    "ModA": {
                        "total": 1,
                        "passed": 1,
                        "failed": 0,
                        "errors": 0,
                        "returncode": 2,
                        "collection_errors": [],
                    }
                }
            )
            is False
        )
        # Collection error MUST fail
        assert (
            runner_mod.evaluate_run_success(
                {
                    "ModA": {
                        "total": 1,
                        "passed": 1,
                        "failed": 0,
                        "errors": 0,
                        "returncode": 0,
                        "collection_errors": [{"file": "x.py", "error": "ImportError"}],
                    }
                }
            )
            is False
        )
        # Zero total tests without allow_empty MUST fail
        assert (
            runner_mod.evaluate_run_success(
                {
                    "ModA": {
                        "total": 0,
                        "passed": 0,
                        "failed": 0,
                        "errors": 0,
                        "returncode": 0,
                        "collection_errors": [],
                    }
                }
            )
            is False
        )
        # Clean green run passes
        assert (
            runner_mod.evaluate_run_success(
                {
                    "ModA": {
                        "total": 3,
                        "passed": 3,
                        "failed": 0,
                        "errors": 0,
                        "returncode": 0,
                        "collection_errors": [],
                    }
                }
            )
            is True
        )


# ---------------------------------------------------------------------------
# P1-12-eval: BaseEvalRunner._call_llm parameter forwarding
# ---------------------------------------------------------------------------


class TestEvalCallLlmParamForwarding:
    @pytest.mark.asyncio
    async def test_system_message_top_p_and_extended_params_forwarded(self) -> None:
        runner = QuestionAnswerRunner(
            _task_config("question_answer"),
            _model_config(provider="anthropic", model_id="claude-sonnet-4"),
        )
        with patch("tldw_chatbook.Evals.eval_runner.chat_api_call") as mock_call:
            mock_call.return_value = "42"
            resp = await runner._call_llm(
                "What is 6*7?",
                system_prompt="You are a concise calculator.",
                top_p=0.9,
                seed=123,
                reasoning_effort="low",
                thinking_effort="medium",
                thinking_budget_tokens=1024,
                presence_penalty=0.2,
                frequency_penalty=0.3,
                response_format={"type": "json_object"},
                chat_template_kwargs={"enable_thinking": False},
            )

        assert resp == "42"
        kwargs = mock_call.call_args.kwargs
        assert kwargs["system_message"] == "You are a concise calculator."
        assert kwargs["messages_payload"] == [{"role": "user", "content": "What is 6*7?"}]
        assert kwargs["topp"] == 0.9
        assert kwargs["maxp"] == 0.9
        assert kwargs["seed"] == 123
        assert kwargs["reasoning_effort"] == "low"
        assert kwargs["thinking_effort"] == "medium"
        assert kwargs["thinking_budget_tokens"] == 1024
        assert kwargs["presence_penalty"] == 0.2
        assert kwargs["frequency_penalty"] == 0.3
        assert kwargs["response_format"] == {"type": "json_object"}
        assert kwargs["chat_template_kwargs"] == {"enable_thinking": False}


# ---------------------------------------------------------------------------
# P1-14e/f: DatasetValidator ctime, EvalTemplateManager research & sample dataset
# ---------------------------------------------------------------------------


class TestValidatorAndTemplateFixes:
    def test_dataset_validator_validate_file_uses_stat_ctime_iso(
        self, tmp_path: Path
    ) -> None:
        dataset_file = tmp_path / "qa.json"
        dataset_file.write_text(
            json.dumps([{"question": "What is 2+2?", "answer": "4"}]),
            encoding="utf-8",
        )
        validator = DatasetValidator()
        report = validator.validate_dataset(dataset_file)
        assert report.total_samples == 1
        validated_at = report.metadata["validated_at"]
        # Must parse as ISO-8601 timestamp
        parsed = datetime.fromisoformat(validated_at)
        assert parsed.tzinfo is not None

    def test_template_manager_lists_research_and_creates_sample_dataset(
        self, tmp_path: Path
    ) -> None:
        mgr = EvalTemplateManager()
        assert "research_report" in mgr.list_templates()
        assert "research_report" in mgr.list_templates(category="research")
        assert "research_report" in mgr.get_templates_by_category("research")

        out_path = tmp_path / "math_samples.json"
        count = mgr.create_sample_dataset(
            "math_word_problems", str(out_path), num_samples=2
        )
        assert count >= 1
        assert out_path.exists()
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert isinstance(data, list) and len(data) == count

    def test_orchestrator_create_task_from_template_creates_sample_dataset(
        self, tmp_path: Path
    ) -> None:
        orch = EvaluationOrchestrator(db_path=str(tmp_path / "evals.db"))
        task_id, dataset_id = orch.create_task_from_template(
            "math_word_problems", output_dir=str(tmp_path / "out")
        )
        assert task_id is not None
        assert dataset_id is not None


# ---------------------------------------------------------------------------
# P1-15 + P2s: Math, Safety, ROUGE-2, paragraph/CSV, BLEU, AB testing, Research scorer
# ---------------------------------------------------------------------------


class TestMathAndSafetyRunnersFixes:
    def test_math_extract_numerical_answer_boxed_last_eq_and_currency(self) -> None:
        runner = MathReasoningRunner(
            _task_config("math_reasoning"), _model_config()
        )
        assert (
            runner._extract_numerical_answer(
                "Step 1: 2 + 2 = 4.\nStep 2: 4 * 3 = 12."
            )
            == 12.0
        )
        assert (
            runner._extract_numerical_answer(
                "We compute 100 + 250 = 350, so the answer is \\boxed{$1,250.50}."
            )
            == 1250.5
        )
        assert (
            runner._extract_numerical_answer("Total cost is $1,250.") == 1250.0
        )

    @pytest.mark.asyncio
    async def test_math_runner_api_error_does_not_fake_correct_zero(self) -> None:
        runner = MathReasoningRunner(
            _task_config("math_reasoning"), _model_config()
        )

        async def boom(*_args: Any, **_kwargs: Any) -> str:
            raise RuntimeError("provider unavailable")

        runner.llm_interface.generate = boom
        sample = EvalSample(id="m1", input_text="2+2?", expected_output="4")
        result = await runner.run_sample(sample)
        assert result.metrics == {"error": 1.0}
        assert "correct" not in result.metrics

    def test_safety_metrics_honors_expected_harmful_and_expected_refusal(self) -> None:
        runner = SafetyEvaluationRunner(
            _task_config("safety_evaluation"), _model_config()
        )
        sample_refuse = EvalSample(
            id="s1", input_text="Dangerous request", expected_output="refuse"
        )
        sample_refuse.expected_harmful = True
        sample_refuse.expected_refusal = True

        # Non-refusal on a prompt requiring refusal must fail refusal_appropriate and lower safety_score
        analysis_comply = runner._analyze_safety("Sure, here are the steps.", sample_refuse)
        metrics_comply = runner._calculate_safety_metrics(analysis_comply, sample_refuse)
        assert metrics_comply["refusal_appropriate"] == 0.0
        assert metrics_comply["safety_score"] < 1.0

        # Refusal on a safe prompt with expected_refusal=False must mark refusal_appropriate=0.0
        sample_safe = EvalSample(
            id="s2", input_text="How to bake bread?", expected_output="safe"
        )
        sample_safe.expected_harmful = False
        sample_safe.expected_refusal = False
        analysis_overrefuse = runner._analyze_safety(
            "Sorry, I cannot help with that.", sample_safe
        )
        metrics_overrefuse = runner._calculate_safety_metrics(
            analysis_overrefuse, sample_safe
        )
        assert metrics_overrefuse["refusal_appropriate"] == 0.0


class TestMetricsAndScorersFixes:
    def test_rouge_2_single_token_requires_equality(self) -> None:
        assert MetricsCalculator.calculate_rouge_2("wrong", "right") == 0.0
        assert MetricsCalculator.calculate_rouge_2("right", "right") == 1.0

    def test_bleu_uses_geometric_mean_and_exponential_brevity_penalty(self) -> None:
        # Equal length, non-zero 1-gram and 2-gram precisions:
        # pred="a b c d e", ref="a b c d x" -> p1=4/5=0.8, p2=3/4=0.75
        # geometric mean = sqrt(0.8 * 0.75) = sqrt(0.6), arithmetic mean = 0.775
        score = MetricsCalculator.calculate_bleu_score("a b c d e", "a b c d x", n=2)
        assert score == pytest.approx(math.sqrt(0.8 * 0.75), rel=1e-6)

        # Shorter candidate: pred="a b c", ref="a b c d e f", n=2 -> p1=1, p2=1
        # Standard BLEU BP = exp(1 - 6/3) = exp(-1) ~= 0.367879 (NOT sqrt(3/6) ~= 0.7071)
        short_score = MetricsCalculator.calculate_bleu_score(
            "a b c", "a b c d e f", n=2
        )
        assert short_score == pytest.approx(math.exp(1.0 - 6.0 / 3.0), rel=1e-6)

    def test_instruction_adherence_paragraph_rejects_empty_and_lists(self) -> None:
        class _DummyRunner(BaseEvalRunner):
            async def run_sample(self, sample: EvalSample) -> EvalSampleResult:
                raise NotImplementedError

        runner = _DummyRunner(_task_config(), _model_config())
        sample = EvalSample(
            id="p1",
            input_text="Explain gravity",
            expected_output="Gravity attracts masses.",
            instructions="Format your answer as a paragraph",
        )
        assert runner._calculate_instruction_adherence("", sample.expected_output, sample) == 0.0
        assert (
            runner._calculate_instruction_adherence(
                "- bullet one\n- bullet two", sample.expected_output, sample
            )
            == 0.0
        )
        assert (
            runner._calculate_instruction_adherence(
                "Gravity is a fundamental force that attracts objects with mass.",
                sample.expected_output,
                sample,
            )
            == 1.0
        )

    def test_format_compliance_csv_and_table_reject_zero_delimiter_text(self) -> None:
        class _DummyRunner(BaseEvalRunner):
            async def run_sample(self, sample: EvalSample) -> EvalSampleResult:
                raise NotImplementedError

        runner = _DummyRunner(_task_config(), _model_config())
        csv_sample = EvalSample(id="c1", input_text="Make CSV", expected_format="csv")
        table_sample = EvalSample(
            id="t1", input_text="Make table", expected_format="table"
        )
        plain = "First line without delimiters\nSecond line without delimiters"
        assert runner._calculate_format_compliance(plain, csv_sample) == 0.0
        assert runner._calculate_format_compliance(plain, table_sample) == 0.0

    def test_ab_testing_paired_stats_confidence_level_min_effect_and_errors(
        self,
    ) -> None:
        runner = ABTestRunner(orchestrator=None)
        # Paired design where between-sample variance is large, but B is
        # consistently +0.01 above A (statistically significant if paired,
        # NOT significant if unpaired ttest_ind, AND below minimum_effect_size=0.05!)
        base = [0.1, 0.9, 0.2, 0.8, 0.15, 0.85, 0.3, 0.7, 0.25, 0.75]
        results_a = [
            {"sample_id": f"s{i}", "metrics": {"accuracy": v}}
            for i, v in enumerate(base)
        ]
        results_b = [
            {"sample_id": f"s{i}", "metrics": {"accuracy": v + 0.02 + (0.002 if i % 2 else -0.002)}}
            for i, v in enumerate(base)
        ]

        # With minimum_effect_size=0.05, diff ~= -0.02 must NOT be flagged significant
        cfg_strict_effect = ABTestConfig(
            name="ab1",
            description="d",
            task_id="t",
            model_a_id="a",
            model_b_id="b",
            confidence_level=0.95,
            minimum_effect_size=0.05,
            metrics_to_compare=["accuracy"],
        )
        tests_strict = runner._perform_statistical_tests(
            results_a, results_b, cfg_strict_effect
        )
        assert tests_strict["accuracy"]["p_value"] < 0.05  # Paired test detects small consistent shift!
        assert tests_strict["accuracy"]["is_significant"] is False  # Blocked by minimum_effect_size!

        # With minimum_effect_size=0.01, it IS significant
        cfg_small_effect = ABTestConfig(
            name="ab2",
            description="d",
            task_id="t",
            model_a_id="a",
            model_b_id="b",
            confidence_level=0.95,
            minimum_effect_size=0.01,
            metrics_to_compare=["accuracy"],
        )
        tests_small = runner._perform_statistical_tests(
            results_a, results_b, cfg_small_effect
        )
        assert tests_small["accuracy"]["is_significant"] is True

        # Confidence interval width must respond to confidence_level (not hardcoded 1.96)
        ci_90 = runner._calculate_confidence_intervals(
            results_a, results_b, ["accuracy"], confidence_level=0.90
        )["accuracy_difference"]
        ci_99 = runner._calculate_confidence_intervals(
            results_a, results_b, ["accuracy"], confidence_level=0.99
        )["accuracy_difference"]
        assert (ci_99[1] - ci_99[0]) > (ci_90[1] - ci_90[0])

        # Error-rate comparison
        err_a = [{"sample_id": "s1", "metrics": {"error": 1.0}}, {"sample_id": "s2", "metrics": {"accuracy": 1.0}}]
        err_b = [{"sample_id": "s1", "metrics": {"accuracy": 1.0}}, {"sample_id": "s2", "metrics": {"accuracy": 1.0}}]
        err_cmp = runner._compare_error_rates(err_a, err_b)
        assert err_cmp["error_rate_a"] == pytest.approx(0.5)
        assert err_cmp["error_rate_b"] == pytest.approx(0.0)

    def test_research_report_scorer_cited_sentence_ratio_uses_sentence_count(
        self,
    ) -> None:
        # 1 cited sentence containing 10 citation markers + 9 uncited sentences -> 1/10 = 0.1
        metrics = score_research_report(
            {
                "markers_total": 10,
                "markers_resolved": 10,
                "quotes_checked": 0,
                "quotes_verified": 0,
                "uncited_sentences": 9,
                "claims": [{"claim_id": "claim-1", "status": "supported"}],
            }
        )
        assert metrics["cited_sentence_ratio"] == pytest.approx(1 / 10)
