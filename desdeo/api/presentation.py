"""Deterministic structured presentation blocks for DM-friendly chat UX (Pillar 3).

Enforces the Academic Design Council's 4-chunk cognitive-load ceiling:
- Each assistant message carries at most ONE primary structured visual block: either a
  ``DraftMove`` card (Pillar 2) OR one compact ``DataTableBlock`` (<= 4 columns).
- Every number in every table cell and calculation step comes directly from cited
  ``EvidenceFact`` objects—never invented by an LLM.
- Guards single-pair / single-solution homogeneity so multi-pair comparison dumps never
  corrupt table headers or directional arrows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.fact_text import names_from, num, pair, signed
from desdeo.api.nl_normalize import ObjectiveResolution
from desdeo.api.step_advisor import DraftMove


class DataTableColumn(BaseModel):
    """One column header of an inline DM mini-table (capped at 4 columns)."""

    key: str
    label: str
    align: Literal["left", "right"] = "left"


class DataTableBlock(BaseModel):
    """Compact inline mini-table for inputs, comparisons, or multi-objective values."""

    title: str
    columns: list[DataTableColumn]
    rows: list[dict[str, str]]
    footnote: str | None = None


class ChatPresentation(BaseModel):
    """Optional structured presentation payload attached to ``ChatOutcome`` and ``ChatResponse``."""

    draft_move: DraftMove | None = None
    data_table: DataTableBlock | None = None
    calculation_steps: list[str] = Field(default_factory=list)
    objective_resolutions: list[ObjectiveResolution] = Field(default_factory=list)
    is_local_estimate: bool = False
    needs_clarification: bool = False


def _variable_table(facts: Sequence[EvidenceFact], focus_solution_index: int | None = None) -> DataTableBlock | None:
    var_facts = [f for f in facts if f.kind == "variable_value"]
    if not var_facts:
        return None
    sol_indices = {f.source.get("solution_index") for f in var_facts}
    if len(sol_indices) > 1:
        if focus_solution_index is None:
            return None
        var_facts = [f for f in var_facts if f.source.get("solution_index") == focus_solution_index]
        if not var_facts:
            return None
    has_bounds = any("at_bound" in f.value for f in var_facts)
    columns = [
        DataTableColumn(key="input", label="Input"),
        DataTableColumn(key="value", label="Value", align="right"),
        DataTableColumn(key="range", label="Allowed range", align="right"),
    ]
    if has_bounds:
        columns.append(DataTableColumn(key="note", label="Note"))
    rows: list[dict[str, str]] = []
    for fact in var_facts:
        v = fact.value
        name = str(v.get("name") or v.get("symbol"))
        sym = str(v.get("symbol") or name)
        label = f"{name} ({sym})" if name != sym else name
        lo, hi = v.get("lowerbound"), v.get("upperbound")
        rng = f"{num(lo)} - {num(hi)}" if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) else "-"
        row = {"input": label, "value": num(v.get("value")), "range": rng}
        if has_bounds:
            bound = v.get("at_bound")
            row["note"] = f"At {bound} bound" if bound in {"lower", "upper"} else "-"
        rows.append(row)
    return DataTableBlock(title="Decision inputs", columns=columns, rows=rows)


def _comparison_table(
    facts: Sequence[EvidenceFact],
    all_facts: Sequence[EvidenceFact],
    focus_solution_index: int | None = None,
) -> DataTableBlock | None:
    cmp_facts = [f for f in facts if f.kind == "comparison"]
    if not cmp_facts:
        return None
    pairs = {
        (f.value.get("first_solution_index"), f.value.get("second_solution_index"))
        for f in cmp_facts
        if isinstance(f.value.get("first_solution_index"), int)
        and isinstance(f.value.get("second_solution_index"), int)
    }
    if not pairs:
        return None
    if len(pairs) > 1:
        # Never mix multiple pairs into one 2-solution table; filter to the first pair involving focus if unique.
        if focus_solution_index is not None:
            focused_pairs = sorted(p for p in pairs if focus_solution_index in p)
            if len(focused_pairs) == 1:
                chosen_pair = focused_pairs[0]
                cmp_facts = [
                    f
                    for f in cmp_facts
                    if (f.value.get("first_solution_index"), f.value.get("second_solution_index")) == chosen_pair
                ]
            else:
                return None
        else:
            return None

    names = names_from(all_facts)
    first_idx = cmp_facts[0].value.get("first_solution_index")
    second_idx = cmp_facts[0].value.get("second_solution_index")
    if not isinstance(first_idx, int) or not isinstance(second_idx, int):
        return None
    columns = [
        DataTableColumn(key="objective", label="Objective"),
        DataTableColumn(key="first", label=f"Sol {first_idx + 1}", align="right"),
        DataTableColumn(key="second", label=f"Sol {second_idx + 1}", align="right"),
        DataTableColumn(key="change", label="Change", align="right"),
    ]
    rows: list[dict[str, str]] = []
    min_names: list[str] = []
    for fact in cmp_facts:
        v = fact.value
        sym = str(v.get("symbol"))
        label = names.get(sym, sym)
        a, b = pair(v.get("first_value"), v.get("second_value"))
        delta = v.get("delta_second_minus_first")
        better = v.get("better_solution_index")
        arrow = "↑" if better == second_idx else ("↓" if better == first_idx else "=")
        rows.append({"objective": label, "first": a, "second": b, "change": f"{arrow} {signed(delta)}"})
        if not v.get("maximize", True):
            min_names.append(label)
    footnote = (
        f"Lower is better for {', '.join(min_names)}; higher is better for the others."
        if min_names
        else "Higher is better for all listed objectives."
    )
    return DataTableBlock(
        title=f"Solution {first_idx + 1} vs. Solution {second_idx + 1}",
        columns=columns,
        rows=rows,
        footnote=footnote,
    )


def _objective_table(
    facts: Sequence[EvidenceFact],
    all_facts: Sequence[EvidenceFact],
    focus_solution_index: int | None = None,
) -> DataTableBlock | None:
    obj_facts = [f for f in facts if f.kind == "objective_value"]
    sol_indices = {f.source.get("solution_index") for f in obj_facts}
    if len(sol_indices) > 1:
        if focus_solution_index is None:
            return None
        obj_facts = [f for f in obj_facts if f.source.get("solution_index") == focus_solution_index]
    if len(obj_facts) < 2:  # noqa: PLR2004 - single value needs no table
        return None
    prob = next((f for f in all_facts if f.kind == "problem_context"), None)
    bounds: dict[str, dict[str, Any]] = {}
    if prob is not None and isinstance(prob.value.get("objectives"), list):
        for o in prob.value["objectives"]:
            if isinstance(o, dict) and isinstance(o.get("symbol"), str):
                bounds[o["symbol"]] = o
    columns = [
        DataTableColumn(key="objective", label="Objective"),
        DataTableColumn(key="value", label="Value", align="right"),
        DataTableColumn(key="ideal", label="Ideal", align="right"),
        DataTableColumn(key="nadir", label="Nadir", align="right"),
    ]
    rows: list[dict[str, str]] = []
    for fact in obj_facts:
        v = fact.value
        sym = str(v.get("symbol"))
        meta = bounds.get(sym, {})
        rows.append(
            {
                "objective": str(v.get("name") or meta.get("name") or sym),
                "value": num(v.get("value")),
                "ideal": num(meta["ideal"]) if isinstance(meta.get("ideal"), (int, float)) else "-",
                "nadir": num(meta["nadir"]) if isinstance(meta.get("nadir"), (int, float)) else "-",
            }
        )
    return DataTableBlock(title="Objective values", columns=columns, rows=rows)


def _tradeoff_calc_steps(facts: Sequence[EvidenceFact], all_facts: Sequence[EvidenceFact]) -> list[str]:
    names = names_from(all_facts)
    steps: list[str] = []
    for fact in facts:
        if fact.kind == "tradeoff":
            v = fact.value
            row = names.get(str(v.get("row_symbol")), str(v.get("row_symbol")))
            col = names.get(str(v.get("column_symbol")), str(v.get("column_symbol")))
            val = v.get("value")
            scalarization = fact.source.get("scalarization")
            solver = fact.source.get("actual_solver")
            suffix = f" ({scalarization}, {solver})" if scalarization and solver else ""
            steps.append(f"Trade-off {row} -> {col}: -lambda_row / lambda_column = {num(val)}{suffix}.")
    return steps


def build_presentation(  # noqa: PLR0913 - keyword-only presentation builder
    *,
    cited_evidence_ids: Sequence[str],
    context: EvidenceContext,
    draft_move: DraftMove | None = None,
    data_table: DataTableBlock | None = None,
    objective_resolutions: Sequence[ObjectiveResolution] = (),
    focus_solution_index: int | None = None,
    needs_clarification: bool = False,
    is_local_estimate: bool | None = None,
) -> ChatPresentation | None:
    """Assemble the Pillar 3 structured presentation payload from cited evidence."""
    resolutions = list(objective_resolutions)
    if needs_clarification:
        return ChatPresentation(objective_resolutions=resolutions, needs_clarification=True)
    if draft_move is not None:
        return ChatPresentation(
            draft_move=draft_move,
            data_table=None,  # 4-chunk ceiling: Draft Move card replaces any separate table.
            calculation_steps=list(draft_move.calculation_steps),
            objective_resolutions=resolutions,
            is_local_estimate=draft_move.is_local_estimate,
        )

    cited_set = set(cited_evidence_ids)
    cited_facts = [fact for fact in context.facts if fact.evidence_id in cited_set]
    table = data_table or (
        _variable_table(cited_facts, focus_solution_index)
        or _comparison_table(cited_facts, context.facts, focus_solution_index)
        or _objective_table(cited_facts, context.facts, focus_solution_index)
    )
    calc_steps = _tradeoff_calc_steps(cited_facts, context.facts)
    has_tradeoff = any(f.kind == "tradeoff" for f in cited_facts)
    local_flag = has_tradeoff if is_local_estimate is None else is_local_estimate

    if table is None and not calc_steps and not resolutions and not local_flag:
        return None
    return ChatPresentation(
        draft_move=None,
        data_table=table,
        calculation_steps=calc_steps,
        objective_resolutions=resolutions,
        is_local_estimate=local_flag,
    )
