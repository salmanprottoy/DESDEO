r"""Pre-registered statistical analysis for the Study E5 2x2 crossover experiment.

Implements the exact analysis plan from ``docs/user-study-protocol.md`` and
Chapter 3 (``tab:meth-human-protocol``) using numpy, scipy, and pandas only:

- **HU1 (primary):** Crossover linear mixed model ``quiz_score ~ condition + period + card + (1|participant)``
  fitted via REML, paired Cohen's $d_z$, plus sign-flip permutation, bootstrap CI, and paired $t$-test.
- **HU2--HU3:** Statement-level logistic regression ``accepted ~ condition * truth + period + card``
  with participant-clustered sandwich covariance (Liang--Zeger), testing false-accept and true-reject contrasts.
- **HU4:** Crossover LMM one-sided non-inferiority test on Raw NASA-TLX ($B - A < 10$ margin).
- **HU5:** Crossover LMM on Hoffman Explanation Satisfaction Scale.
- **Multiplicity & sensitivity:** Holm--Bonferroni step-down across HU2--HU5, Period-1 carryover check,
  per-protocol subset (Condition B turns $\\ge 1$), and exploratory 95% CIs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

FAMILY_ALPHA = 0.05
PERM_REPS = 5000
BOOT_REPS = 2000
RNG_SEED = 42
PAIR_COUNT = 2
HIGH_THETA_BOUND = 1e4
LOG_CLIP = 1e-9


def holm_bonferroni(p_values: dict[str, float], *, alpha: float = FAMILY_ALPHA) -> dict[str, dict[str, Any]]:
    """Compute Holm--Bonferroni adjusted p-values and step-specific alpha thresholds."""
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    running_max = 0.0
    blocked = False
    results: dict[str, dict[str, Any]] = {}
    for rank_idx, (name, raw_p) in enumerate(ordered, start=1):
        scale = m - rank_idx + 1
        step_alpha = alpha / scale
        adj_p = min(1.0, max(running_max, raw_p * scale))
        running_max = adj_p
        if raw_p > step_alpha:
            blocked = True
        results[name] = {
            "raw_p": float(raw_p),
            "adjusted_p": float(adj_p),
            "step_alpha": float(step_alpha),
            "rank": rank_idx,
            "significant": bool(not blocked and raw_p <= step_alpha),
        }
    return results


def _complete_crossover_df(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.groupby("participant_id")["condition"].nunique()
    valid_ids = counts[counts == PAIR_COUNT].index
    filtered = df[df["participant_id"].isin(valid_ids)].copy()
    return filtered.sort_values(["participant_id", "period"]).reset_index(drop=True)


def _reml_objective(
    theta: float,
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    groups: np.ndarray,
) -> float:
    unique_groups = np.unique(groups)
    n_obs, p_dim = x_mat.shape
    xt_vinv_x = np.zeros((p_dim, p_dim))
    xt_vinv_y = np.zeros(p_dim)
    logdet_v = 0.0
    y_chunks: list[tuple[np.ndarray, np.ndarray, int]] = []

    for gid in unique_groups:
        mask = groups == gid
        xg = x_mat[mask]
        yg = y_vec[mask]
        ng = len(yg)
        denom = 1.0 + theta * ng
        logdet_v += float(np.log(denom))
        # Apply V_g^{-1} = I - (theta / denom) * 1 1^T via Sherman--Morrison.
        scale = theta / denom
        vinv_xg = xg - scale * xg.sum(axis=0, keepdims=True)
        vinv_yg = yg - scale * float(yg.sum())
        xt_vinv_x += xg.T @ vinv_xg
        xt_vinv_y += xg.T @ vinv_yg
        y_chunks.append((xg, yg, ng))

    beta = np.linalg.solve(xt_vinv_x, xt_vinv_y)
    quad = 0.0
    for xg, yg, ng in y_chunks:
        resid = yg - xg @ beta
        scale = theta / (1.0 + theta * ng)
        vinv_r = resid - scale * float(resid.sum())
        quad += float(resid @ vinv_r)

    sigma2_e = max(quad / max(n_obs - p_dim, 1), LOG_CLIP)
    sign, logdet_xvx = np.linalg.slogdet(xt_vinv_x)
    det_term = logdet_xvx if sign > 0 else 0.0
    return float((n_obs - p_dim) * np.log(sigma2_e) + logdet_v + det_term)


def _solve_gls(
    theta: float,
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    unique_groups = np.unique(groups)
    n_obs, p_dim = x_mat.shape
    xt_vinv_x = np.zeros((p_dim, p_dim))
    xt_vinv_y = np.zeros(p_dim)
    chunks: list[tuple[np.ndarray, np.ndarray, int]] = []
    for gid in unique_groups:
        mask = groups == gid
        xg = x_mat[mask]
        yg = y_vec[mask]
        ng = len(yg)
        scale = theta / (1.0 + theta * ng)
        vinv_xg = xg - scale * xg.sum(axis=0, keepdims=True)
        vinv_yg = yg - scale * float(yg.sum())
        xt_vinv_x += xg.T @ vinv_xg
        xt_vinv_y += xg.T @ vinv_yg
        chunks.append((xg, yg, ng))
    beta = np.linalg.solve(xt_vinv_x, xt_vinv_y)
    quad = 0.0
    for xg, yg, ng in chunks:
        resid = yg - xg @ beta
        scale = theta / (1.0 + theta * ng)
        quad += float(resid @ (resid - scale * float(resid.sum())))
    sigma2_e = quad / max(n_obs - p_dim, 1)
    cov_beta = sigma2_e * np.linalg.inv(xt_vinv_x)
    return beta, cov_beta, sigma2_e, theta * sigma2_e


def _paired_robustness(diffs: np.ndarray) -> dict[str, Any]:
    n_pairs = len(diffs)
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1)) if n_pairs > 1 else 0.0
    dz = mean_diff / sd_diff if sd_diff > 0 else 0.0
    t_res = stats.ttest_1samp(diffs, popmean=0.0)
    rng = np.random.default_rng(RNG_SEED)
    signs = rng.choice([-1.0, 1.0], size=(PERM_REPS, n_pairs))
    perm_means = (signs * diffs).mean(axis=1)
    perm_p = float((np.sum(np.abs(perm_means) >= abs(mean_diff)) + 1.0) / (PERM_REPS + 1.0))
    boot_idx = rng.integers(0, n_pairs, size=(BOOT_REPS, n_pairs))
    boot_means = diffs[boot_idx].mean(axis=1)
    boot_low, boot_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_participants": n_pairs,
        "paired_mean_diff": mean_diff,
        "cohens_dz": float(dz),
        "paired_t_p": float(t_res.pvalue),
        "permutation_p": perm_p,
        "bootstrap_ci_95": [float(boot_low), float(boot_high)],
    }


def fit_crossover_lmm(df: pd.DataFrame, outcome: str) -> dict[str, Any]:
    """Fit ``outcome ~ condition + period + card + (1 | participant)`` by REML."""
    clean = _complete_crossover_df(df[["participant_id", "condition", "period", "card", outcome]].dropna())
    cond_b = (clean["condition"] == "B").astype(float).to_numpy()
    period_2 = (clean["period"].astype(int) == PAIR_COUNT).astype(float).to_numpy()
    card_2 = (clean["card"].astype(int) == PAIR_COUNT).astype(float).to_numpy()
    x_mat = np.column_stack([np.ones(len(clean)), cond_b, period_2, card_2])
    y_vec = clean[outcome].astype(float).to_numpy()
    groups = clean["participant_id"].to_numpy()

    opt = optimize.minimize_scalar(
        _reml_objective,
        bounds=(0.0, HIGH_THETA_BOUND),
        args=(x_mat, y_vec, groups),
        method="bounded",
    )
    beta, cov_beta, sigma2_e, sigma2_u = _solve_gls(float(opt.x), x_mat, y_vec, groups)
    estimate = float(beta[1])
    se = float(np.sqrt(max(cov_beta[1, 1], LOG_CLIP)))
    n_participants = int(clean["participant_id"].nunique())
    dof = max(n_participants - PAIR_COUNT, 1)
    t_val = estimate / se
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=dof))
    crit = float(stats.t.ppf(0.975, df=dof))

    pivoted = clean.pivot(index="participant_id", columns="condition", values=outcome).dropna()
    diffs = (pivoted["B"] - pivoted["A"]).to_numpy(dtype=float)
    robust = _paired_robustness(diffs)

    return {
        "outcome": outcome,
        "mean_A": float(clean.loc[clean["condition"] == "A", outcome].mean()),
        "mean_B": float(clean.loc[clean["condition"] == "B", outcome].mean()),
        "estimate_B_minus_A": estimate,
        "se": se,
        "df": dof,
        "t_stat": float(t_val),
        "p_value": p_val,
        "ci_95": [estimate - crit * se, estimate + crit * se],
        "sigma2_participant": float(sigma2_u),
        "sigma2_residual": float(sigma2_e),
        **robust,
    }


def evaluate_non_inferiority_tlx(
    df: pd.DataFrame,
    *,
    margin: float = 10.0,
    alpha_step: float = FAMILY_ALPHA,
) -> dict[str, Any]:
    """Evaluate one-sided upper confidence bound for ``B - A < margin`` on Raw NASA-TLX."""
    lmm = fit_crossover_lmm(df, "nasa_tlx")
    crit = float(stats.t.ppf(1.0 - alpha_step, df=lmm["df"]))
    upper_bound = lmm["estimate_B_minus_A"] + crit * lmm["se"]
    t_ni = (lmm["estimate_B_minus_A"] - margin) / lmm["se"]
    p_ni = float(stats.t.cdf(t_ni, df=lmm["df"]))
    return {
        **lmm,
        "margin": float(margin),
        "alpha_step": float(alpha_step),
        "upper_confidence_bound": float(upper_bound),
        "non_inferiority_p": p_ni,
        "non_inferior": bool(upper_bound < margin),
    }


def fit_statement_logistic(df: pd.DataFrame) -> dict[str, Any]:
    """Fit clustered logistic model ``accepted ~ condition * truth + period + card``."""
    clean = df[["participant_id", "condition", "truth", "period", "card", "accepted"]].dropna().copy()
    cond_b = (clean["condition"] == "B").astype(float).to_numpy()
    truth = clean["truth"].astype(float).to_numpy()
    inter = cond_b * truth
    period_2 = (clean["period"].astype(int) == PAIR_COUNT).astype(float).to_numpy()
    card_2 = (clean["card"].astype(int) == PAIR_COUNT).astype(float).to_numpy()
    x_mat = np.column_stack([np.ones(len(clean)), cond_b, truth, inter, period_2, card_2])
    y_vec = clean["accepted"].astype(float).to_numpy()

    def neg_loglike(beta: np.ndarray) -> float:
        eta = np.clip(x_mat @ beta, -20.0, 20.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        ll = y_vec * np.log(np.clip(prob, LOG_CLIP, 1.0)) + (1.0 - y_vec) * np.log(np.clip(1.0 - prob, LOG_CLIP, 1.0))
        return float(-np.sum(ll))

    def grad_nll(beta: np.ndarray) -> np.ndarray:
        eta = np.clip(x_mat @ beta, -20.0, 20.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        return x_mat.T @ (prob - y_vec)

    res = optimize.minimize(neg_loglike, np.zeros(x_mat.shape[1]), jac=grad_nll, method="BFGS")
    beta = res.x
    eta = np.clip(x_mat @ beta, -20.0, 20.0)
    prob = 1.0 / (1.0 + np.exp(-eta))
    weights = np.clip(prob * (1.0 - prob), LOG_CLIP, 0.25)
    bread = np.linalg.inv((x_mat * weights[:, None]).T @ x_mat)
    scores = x_mat * (y_vec - prob)[:, None]

    meat = np.zeros((x_mat.shape[1], x_mat.shape[1]))
    groups = clean["participant_id"].to_numpy()
    unique_groups = np.unique(groups)
    for gid in unique_groups:
        g_score = scores[groups == gid].sum(axis=0, keepdims=True)
        meat += g_score.T @ g_score
    n_clusters = len(unique_groups)
    scale = n_clusters / max(n_clusters - 1, 1)
    cov = scale * bread @ meat @ bread

    # False-accept (HU2) is beta[1]; true-reject (HU3, inverted true-accept) is -(beta[1] + beta[3]).
    c_false = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    c_true = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    results: dict[str, Any] = {}
    for key, contrast, invert_label in (
        ("HU2_false_accept", c_false, False),
        ("HU3_true_reject", c_true, True),
    ):
        log_or = float(contrast @ beta)
        if invert_label:
            # Lower acceptance on true items = higher true-reject rate; report true-reject log-OR (-log_or).
            log_or = -log_or
        se = float(np.sqrt(max(float(contrast @ cov @ contrast), LOG_CLIP)))
        z_stat = log_or / se
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
        results[key] = {
            "log_odds_B_vs_A": log_or,
            "odds_ratio": float(np.exp(log_or)),
            "se": se,
            "z_stat": float(z_stat),
            "p_value": p_val,
            "ci_95_log_or": [log_or - 1.96 * se, log_or + 1.96 * se],
        }

    false_rows = clean[clean["truth"] == 0]
    true_rows = clean[clean["truth"] == 1]
    results["rates"] = {
        "false_accept_A": float(false_rows.loc[false_rows["condition"] == "A", "accepted"].mean()),
        "false_accept_B": float(false_rows.loc[false_rows["condition"] == "B", "accepted"].mean()),
        "true_reject_A": float(1.0 - true_rows.loc[true_rows["condition"] == "A", "accepted"].mean()),
        "true_reject_B": float(1.0 - true_rows.loc[true_rows["condition"] == "B", "accepted"].mean()),
    }
    return results


def _exploratory_paired_summary(df: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in columns:
        if col not in df.columns:
            continue
        sub = _complete_crossover_df(df[["participant_id", "condition", "period", col]].dropna())
        if sub.empty:
            continue
        pivoted = sub.pivot(index="participant_id", columns="condition", values=col).dropna()
        if len(pivoted) < PAIR_COUNT:
            continue
        diffs = (pivoted["B"] - pivoted["A"]).to_numpy(dtype=float)
        mean_diff = float(np.mean(diffs))
        se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
        crit = float(stats.t.ppf(0.975, df=len(diffs) - 1))
        out[col] = {
            "n": len(diffs),
            "mean_A": float(pivoted["A"].mean()),
            "mean_B": float(pivoted["B"].mean()),
            "mean_diff_B_minus_A": mean_diff,
            "ci_95": [mean_diff - crit * se, mean_diff + crit * se],
        }
    return out


def _period1_check(df: pd.DataFrame) -> dict[str, Any]:
    p1 = df[df["period"].astype(int) == 1]
    a_scores = p1.loc[p1["condition"] == "A", "quiz_score"].dropna().to_numpy(dtype=float)
    b_scores = p1.loc[p1["condition"] == "B", "quiz_score"].dropna().to_numpy(dtype=float)
    diff = float(np.mean(b_scores) - np.mean(a_scores)) if len(a_scores) and len(b_scores) else 0.0
    t_res = stats.ttest_ind(b_scores, a_scores, equal_var=False) if len(a_scores) > 1 and len(b_scores) > 1 else None
    return {
        "n_A": len(a_scores),
        "n_B": len(b_scores),
        "mean_A": float(np.mean(a_scores)) if len(a_scores) else None,
        "mean_B": float(np.mean(b_scores)) if len(b_scores) else None,
        "diff_B_minus_A": diff,
        "welch_p": float(t_res.pvalue) if t_res is not None else None,
    }


def analyze_study(
    session_df: pd.DataFrame,
    statement_df: pd.DataFrame,
    *,
    tlx_margin: float = 10.0,
) -> dict[str, Any]:
    """Run the pre-registered Study E5 primary, secondary (Holm), sensitivity, and exploratory analyses."""
    itt_sessions = _complete_crossover_df(session_df)
    itt_ids = set(itt_sessions["participant_id"].unique())
    itt_statements = statement_df[statement_df["participant_id"].isin(itt_ids)].copy()

    hu1 = fit_crossover_lmm(itt_sessions, "quiz_score")
    stmt_res = fit_statement_logistic(itt_statements)
    hu5 = fit_crossover_lmm(itt_sessions, "hoffman_ess")
    hu4_base = evaluate_non_inferiority_tlx(itt_sessions, margin=tlx_margin, alpha_step=FAMILY_ALPHA)

    holm = holm_bonferroni(
        {
            "HU2_false_accept": stmt_res["HU2_false_accept"]["p_value"],
            "HU3_true_reject": stmt_res["HU3_true_reject"]["p_value"],
            "HU4_tlx_non_inferiority": hu4_base["non_inferiority_p"],
            "HU5_hoffman_ess": hu5["p_value"],
        }
    )
    hu4 = evaluate_non_inferiority_tlx(
        itt_sessions, margin=tlx_margin, alpha_step=holm["HU4_tlx_non_inferiority"]["step_alpha"]
    )

    if "chat_questions" in itt_sessions.columns:
        asked_mask = (itt_sessions["condition"] == "B") & (itt_sessions["chat_questions"] >= 1)
        asked_ids = set(itt_sessions.loc[asked_mask, "participant_id"])
    else:
        asked_ids = itt_ids
    pp_sessions = itt_sessions[itt_sessions["participant_id"].isin(asked_ids)].copy()
    pp_hu1 = fit_crossover_lmm(pp_sessions, "quiz_score") if len(asked_ids) >= PAIR_COUNT else None

    exploratory_cols = [
        "jian_trust",
        "xnimbus_understanding",
        "xnimbus_usefulness",
        "xnimbus_trust",
        "xnimbus_performance",
        "iterations",
        "duration_sec",
    ]
    return {
        "n_itt_participants": len(itt_ids),
        "n_per_protocol_participants": len(asked_ids),
        "confirmatory": {
            "HU1_primary_quiz": hu1,
            "HU2_HU3_statements": stmt_res,
            "HU4_nasa_tlx": hu4,
            "HU5_hoffman_ess": hu5,
            "holm_bonferroni_secondary": holm,
        },
        "sensitivity": {
            "per_protocol_HU1": pp_hu1,
            "period1_carryover_check": _period1_check(itt_sessions),
        },
        "exploratory": _exploratory_paired_summary(itt_sessions, exploratory_cols),
    }


def render_markdown_summary(results: dict[str, Any]) -> str:
    """Format Study E5 statistical outputs as a thesis-ready Markdown summary table."""
    conf = results["confirmatory"]
    holm = conf["holm_bonferroni_secondary"]
    hu1 = conf["HU1_primary_quiz"]
    stmts = conf["HU2_HU3_statements"]
    rates = stmts["rates"]
    hu4 = conf["HU4_nasa_tlx"]
    hu5 = conf["HU5_hoffman_ess"]

    lines = [
        f"# Study E5 Crossover Analysis ($n = {results['n_itt_participants']}$ ITT, "
        f"$n = {results['n_per_protocol_participants']}$ PP)",
        "",
        "| Endpoint | Condition A | Condition B | Contrast / Effect | p / Decision |",
        "|---|---:|---:|---|---|",
        f"| **HU1** Quiz proportion | {hu1['mean_A']:.3f} | {hu1['mean_B']:.3f} | "
        f"{hu1['estimate_B_minus_A']:+.3f} (95% CI [{hu1['ci_95'][0]:+.3f}, {hu1['ci_95'][1]:+.3f}], "
        f"$d_z={hu1['cohens_dz']:.2f}$) | $p={hu1['p_value']:.4f}$ (perm $p={hu1['permutation_p']:.4f}$) |",
        f"| **HU2** False-accept rate | {rates['false_accept_A']:.3f} | {rates['false_accept_B']:.3f} | "
        f"OR={stmts['HU2_false_accept']['odds_ratio']:.2f} | "
        f"$p_{{\\text{{adj}}}}={holm['HU2_false_accept']['adjusted_p']:.4f}$ |",
        f"| **HU3** True-reject rate | {rates['true_reject_A']:.3f} | {rates['true_reject_B']:.3f} | "
        f"OR={stmts['HU3_true_reject']['odds_ratio']:.2f} | "
        f"$p_{{\\text{{adj}}}}={holm['HU3_true_reject']['adjusted_p']:.4f}$ |",
        f"| **HU4** Raw NASA-TLX | {hu4['mean_A']:.2f} | {hu4['mean_B']:.2f} | "
        f"{hu4['estimate_B_minus_A']:+.2f}, upper bound {hu4['upper_confidence_bound']:.2f} < {hu4['margin']:.1f} | "
        f"non-inferior={hu4['non_inferior']} "
        f"($p_{{\\text{{adj}}}}={holm['HU4_tlx_non_inferiority']['adjusted_p']:.4f}$) |",
        f"| **HU5** Hoffman ESS | {hu5['mean_A']:.2f} | {hu5['mean_B']:.2f} | "
        f"{hu5['estimate_B_minus_A']:+.2f} (95% CI [{hu5['ci_95'][0]:+.2f}, {hu5['ci_95'][1]:+.2f}]) | "
        f"$p_{{\\text{{adj}}}}={holm['HU5_hoffman_ess']['adjusted_p']:.4f}$ |",
    ]
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    """Run the Study E5 analysis script from CSV session and statement inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=Path, required=True, help="Session-level CSV file")
    parser.add_argument("--statements", type=Path, required=True, help="Statement-level CSV file")
    parser.add_argument("--tlx-margin", type=float, default=10.0)
    parser.add_argument("--out-json", type=Path, default=Path("logs/study_analysis.json"))
    parser.add_argument("--out-md", type=Path, default=Path("logs/study_analysis.md"))
    args = parser.parse_args()

    session_df = pd.read_csv(args.sessions)
    statement_df = pd.read_csv(args.statements)
    results = analyze_study(session_df, statement_df, tlx_margin=args.tlx_margin)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown_summary(results), encoding="utf-8")
    print(f"Wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
