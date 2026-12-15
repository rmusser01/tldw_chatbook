"""Render saved four-way evidence without interpreting prompt text as markup."""

from __future__ import annotations

import json
from math import ulp

from .studio_case_views import run_text

PROTOCOL = "studio_ablation_v1"
LABELS = {
    "original": "Original",
    "rewrite": "Rewrite",
    "original_examples": "Original + examples",
    "rewrite_examples": "Rewrite + examples",
}


def evidence_label(count: int) -> str:
    """Label the sample size independently of scores or the winner."""
    if count == 0:
        return "No complete cases"
    if count < 5:
        return "Very limited evidence"
    if count < 20:
        return "Limited evidence"
    return "Larger evaluation sample"


def _points(value: float) -> str:
    return f"{abs(value) * 100:.4g}"


def _display_interaction(value: float) -> float:
    """Ignore only roundoff from subtracting four means in the unit interval."""
    return 0.0 if abs(value) <= 4 * ulp(1.0) else value


def interaction_text(original: float, rewrite: float) -> str:
    """Explain the changes using the unrounded paired contrasts."""

    def effect(value: float, version: str) -> str:
        if not value:
            return f"left the {version} unchanged"
        verb = "improved" if value > 0 else "lowered"
        return f"{verb} the {version} by {_points(value)} percentage points"

    intro = f"Examples {effect(original, 'original')} and {effect(rewrite, 'rewrite')}."
    difference = _display_interaction(rewrite - original)
    if difference == 0:
        return intro + " The effect was the same on these cases."
    direction = "larger" if difference > 0 else "smaller"
    if original * rewrite < 0:
        return (
            intro
            + f" The direction reversed on these cases, a {_points(difference)} point swing."
        )
    if original <= 0 and rewrite <= 0:
        direction = "smaller" if difference > 0 else "larger"
        return (
            intro
            + f" The decrease was {_points(difference)} points {direction} with the rewrite on these cases."
        )
    return (
        intro
        + f" The change was {_points(difference)} points {direction} with the rewrite on these cases."
    )


def examples_text(preview: dict) -> str:
    """Display exactly what the two saved experimental versions will contain."""
    return "\n\n".join(
        f"Case #{item['source_case_id']} · Input\n{json.dumps(item['inputs'], ensure_ascii=False, indent=2)}\nAnswer\n{item['outputs']['response']}"
        for item in preview["examples"]
    )


def preview_summary(preview: dict) -> str:
    """Explain the split, exclusions and evaluation count before approval."""

    def ids(key: str) -> str:
        return ", ".join(f"#{i}" for i in preview[key]) or "none"

    model = preview["model_config"]
    lines = [
        f"Original #{preview['initial_prompt_id']} · Rewrite #{preview['rewrite_prompt_id']}",
        f"{model['provider']} / {model['model']} · aggregate score",
        f"{preview['eligible_count']} eligible groups from {preview['raw_count']} cases",
        f"Training · {ids('training_ids')}",
        f"Held out · {ids('held_out_ids')}",
        f"Examples · {ids('example_ids')}",
    ]
    for rep, aliases in preview["aliases"].items():
        lines.append(f"#{rep} also represents {', '.join(map(str, aliases))}")
    for key, label in (
        ("exclusions", "Excluded"),
        ("skipped_training", "Skipped for examples"),
    ):
        for item in preview[key]:
            reason = item["reason"].replace("_", " ")
            if variant := item.get("variant"):
                lines.append(
                    f"Blocked #{item['case_id']} · {LABELS[variant]} · {reason}"
                )
            else:
                lines.append(f"{label} #{item['case_id']} · {reason}")
    if not preview["ready"]:
        lines.append(
            f"Cannot run · {(preview.get('reason') or 'preview incomplete').replace('_', ' ')}"
        )
    else:
        lines.extend(
            [
                f"4 × {preview['held_out_count']} = {preview['evaluation_count']} evaluations before retries.",
                "Cost depends on tokens and retries. Two saved versions will share these examples with project members. Both versions may remain after cancellation. Studio checks recorded training history only. Review copied text for overlaps.",
            ]
        )
    return "\n".join(lines)


def _usage(entry: dict, measure: str) -> str:
    value = entry.get("mean")
    unit = {
        "input_tokens": "tokens",
        "latency_ms": "ms",
        "cost": entry.get("currency"),
    }[measure]
    text = f"{value:.4g} {unit}" if value is not None and unit else "Unavailable"
    return f"{text} ({entry['observed']})"


def ablation_report_text(
    record: dict, *, wide: bool = False
) -> tuple[str, list[tuple[str, int]]]:
    """Keep the historical decision separate from today's version availability."""
    held = record["final_metrics"]["held_out"]
    if held.get("protocol") != PROTOCOL:
        raise ValueError("Unsupported comparison")
    count, total = held["complete_count"], held["held_out_count"]
    status = record["status"]
    provisional = count < total or status != "completed"
    lines = [
        f"Optimization #{record['id']} · {status}",
        f"{count} of {total} complete · {evidence_label(count)}",
        f"Recommended #{held['recommended_prompt_id']} · {held['decision_reason'].replace('_', ' ')}",
    ]
    if provisional:
        lines.append("Provisional · incomplete comparisons retain the original.")
    lines.append("Sample size only. Repeated tuning on these cases may bias scores.")
    model = held["model_config"]
    lines.append(f"{model['provider']} / {model['model']} · aggregate score")
    lines.append(
        "Means on complete cases · change vs original in percentage points (pp) · observations in parentheses"
    )
    if wide:
        lines.append(
            f"{'Version':<29}{'Score':<10}{'Change':<13}{'Input tokens':<20}{'Latency':<20}Cost"
        )
    baseline = held["variants"]["original"]["mean"]
    for role, label in LABELS.items():
        item = held["variants"][role]
        name = f"{label} #{item['prompt_id']}" if item["prompt_id"] else label
        score = item["mean"]
        points = (
            f"{(score - baseline) * 100:+.3g} pp"
            if score is not None and baseline is not None
            else "—"
        )
        grade = f"{100 * score:.4g}%" if score is not None else "—"
        tokens, latency, cost = (
            _usage(item["usage"][m], m) for m in ("input_tokens", "latency_ms", "cost")
        )
        if wide:
            lines.append(
                f"{name:<29}{grade:<10}{points:<13}{tokens:<20}{latency:<20}{cost}"
            )
        else:
            input_label = (
                "Input tokens"
                if item["usage"]["input_tokens"]["mean"] is None
                else "Input"
            )
            lines.extend(
                [
                    f"\n{name} · {grade} ({points})",
                    f"{input_label} {tokens} · latency {latency} · cost {cost}",
                ]
            )
        lines.append(
            f"Gained {item['gained']} · regressed {item['regressed']} · unchanged {item['unchanged']} · failed {item['failed']} · not run {item['not_run']}"
        )
        if not item.get("available"):
            lines.append(
                f"Unavailable · {(item.get('unavailable_reason') or 'unknown').replace('_', ' ')}"
            )
    if count:
        contrasts = held["contrasts"]
        lines.append("\nPaired changes in percentage points (pp)")
        for key, label in (
            ("rewrite_without_examples", "Rewrite alone"),
            (
                "rewrite_with_examples",
                "Rewrite with examples vs original with examples",
            ),
            ("combined", "Both changes"),
            ("interaction", "Interaction"),
        ):
            change = contrasts[key]
            if key == "interaction":
                change = _display_interaction(change)
            lines.append(f"{label} · {100 * change:+.4g} pp")
        lines.append(
            interaction_text(
                contrasts["examples_on_original"], contrasts["examples_on_rewrite"]
            )
        )
    return "\n".join(lines), [
        (f"Case #{r['case_id']} · {r['grader']}", r["case_id"]) for r in held["rows"]
    ]


def cell_summary(role: str, cell: dict) -> str:
    """Preserve a real zero and bounded reasons for failed or unattempted cells."""
    parts = [LABELS[role], cell["outcome"].replace("_", " ")]
    if cell.get("score") is not None:
        parts.append(f"score {cell['score']:g}")
    if cell.get("reason"):
        parts.append(cell["reason"].replace("_", " "))
    if cell.get("run_id"):
        parts.append(f"run #{cell['run_id']}")
    return " · ".join(parts)


def answer_text(record: dict, row: dict, role: str, run: dict) -> str:
    """Display only the saved output bound to this exact experiment, role and grade."""
    held = record["final_metrics"]["held_out"]
    cell = row["cells"][role]
    prompt = held["variants"][role]["prompt_id"]
    expected = {
        "optimization_uuid": str(record["uuid"]),
        "protocol": PROTOCOL,
        "variant": role,
        "case_id": row["case_id"],
        "prompt_id": prompt,
        "preview_digest": held["digest"],
    }
    state = run.get("output_state")
    if (
        run.get("id") != cell["run_id"]
        or run.get("project_id") != record["project_id"]
        or run.get("prompt_id") != prompt
        or run.get("test_case_id") != row["case_id"]
        or run.get("ablation") != expected
        or (run.get("scores") or {}).get("aggregate_score") != cell.get("score")
        or state not in ("complete", "truncated")
        or not (run.get("outputs") or {}).get("response")
    ):
        return "Output unavailable"
    prefix = (
        f"Preview · first {run['output_limit']} characters. Score used the full answer.\n"
        if state == "truncated"
        else ""
    )
    return prefix + run_text({**run, "actual": None})
