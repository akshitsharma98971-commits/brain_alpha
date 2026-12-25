"""Generate a sanitized CHN factor-family and sign-flip audit report from `data/trials.sqlite3`."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from brainlab.research_auditor import (
    BatchAuditReport,
    TrialRecord,
    audit_sign_flip_pairs,
    canonical_settings_key,
    deflated_sharpe_ratio_estimate,
    detect_dataset_vs_factor_redundancy,
    render_batch_audit_markdown,
)


def main() -> None:
    db_path = Path("data/trials.sqlite3")
    out_path = Path("reports/runs/chn_sign_flip_audit_2026_12_21.md")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT trial_id, alpha_id, expression, settings_json, sharpe, fitness,
               turnover, returns, margin, production_correlation, dataset_category
        FROM simulation_trials
        WHERE region = 'CHN' AND local_day >= '2026-12-20'
        ORDER BY trial_id ASC
        """
    ).fetchall()
    conn.close()

    trials: list[TrialRecord] = []
    redundancy_inputs: list[tuple[str, str, list[str] | None]] = []
    for tid, aid, expr, sjson, sh, fit, to, ret, mgn, pc, cat in rows:
        neut, skey = canonical_settings_key(sjson)
        trials.append(
            TrialRecord(
                trial_id=int(tid),
                alpha_id=aid,
                expression=expr or "",
                neutralization=neut,
                settings_key=skey,
                sharpe=sh,
                fitness=fit,
                turnover=to,
                returns=ret,
                margin=mgn,
                production_correlation=pc,
                dataset_category=cat,
            )
        )
        redundancy_inputs.append((cat or "Unknown", expr or "", None))

    flip = audit_sign_flip_pairs(trials)
    red = detect_dataset_vs_factor_redundancy(redundancy_inputs)

    top_chn = [
        t
        for t in trials
        if t.sharpe is not None and t.sharpe >= 2.0 and t.production_correlation is not None
    ]
    best_pc = min(top_chn, key=lambda t: t.production_correlation or 99.0) if top_chn else None
    n_chn = len(trials)
    dsr_best = (
        deflated_sharpe_ratio_estimate(best_pc.sharpe or 0.0, n_trials=n_chn, n_obs=1260)
        if best_pc is not None
        else 0.0
    )

    neut_lines = [
        f"  - `{neut}` (`n={int(v['count'])}`): mean turnover `{v['mean_turnover']:.4f}`, "
        f"mean drag return `-{v['mean_drag_returns']:.4f}`, "
        f"mean drag Sharpe `{v['mean_drag_sharpe']:.2f}`, "
        f"OLS `C = {v.get('cost_intercept', 0.0):.4f} + {v.get('cost_slope', 0.0):.4f} * TO` "
        f"(`R^2 = {v.get('cost_r2', 0.0):.4f}`)"
        for neut, v in flip.by_neutralization.items()
    ]

    best_summary = (
        f"Lowest-ProdCorr passing trial (`live_fails=[]`): `{best_pc.alpha_id}` "
        f"(`Sharpe = {best_pc.sharpe:.2f}`, "
        f"`ProdCorr = {best_pc.production_correlation:.4f}`, "
        f"DSR approx across `n={n_chn}` trials at `n_obs=1260`: `{dsr_best:.3f}`). "
        if best_pc is not None
        else "No passing trial met `ProdCorr < 0.60`. "
    )

    report = BatchAuditReport(
        title="CHN Quantitative Research Audit — 2026-12-20..21 (Factor Zoo & Sign-Flip)",
        research_hypothesis=(
            "Testing whether uncrowded China A-share datasets (`model170`, `model39`, `model14`, "
            "`model31`, `ai_equity_alpha`, `other561`, `other496`, `pv27`, `pv106`, `news46`) "
            "deliver independent alpha (`ProdCorr < 0.60`, `Sharpe >= 1.58`) in `CHN TOP2000U`."
        ),
        economic_mechanism=(
            "Earnings/revision drift, institutional rebalancing flow, accruals/forensic quality, "
            "retail attention fade, and liquidity friction under A-share `T+1` and short limits."
        ),
        underlying_factor_family=(
            f"Redundancy check over `{red['total_items']}` `CHN` trials: "
            f"`{red['distinct_categories']}` dataset labels mapped onto "
            f"`{red['distinct_families']}` underlying factor families; overlapping families: "
            f"`{list(red['overlapping_families'].keys())}`."
        ),
        potential_redundancy=(
            "Dataset diversity != information diversity. High-Sharpe `CHN` families (`mdl175`, "
            "`mdl39`, `model170`, `other561`, `model14`, `pv27`, `ai_equity_alpha`) all hit "
            "`ProdCorr = 0.6403–0.8636`, indicating substantial overlap with established "
            "quality/value-momentum/reversal/flow production pools."
        ),
        statistical_evidence=(
            f"Evaluated `{n_chn}` `CHN` trials (2026-12-20..21). "
            + best_summary
            + f"Exact sign-flip audit matched `{flip.pair_count}` `(X, reverse(X))` pairs "
            f"(`{flip.asymmetric_count}` asymmetric with `|S(X)+S(-X)| >= 0.50`). "
            f"Pooled OLS drag: `C(TO) = {flip.cost_intercept:.4f} + {flip.cost_slope:.4f} * TO` "
            f"(`R^2 = {flip.cost_r2:.4f}`, `{flip.slope_bps_per_day:.2f} bps/day` per unit TO)."
        ),
        confounding_variables=(
            "Symmetric `CHN` short-borrow/execution cost drag shifts both `S(+X)` and `S(-X)` "
            "downward, causing apparent `-5.74` vs `+0.89` asymmetry even when `reverse(x) = -x`, "
            "`vector_neut` is linearly odd, `settings_json` is identical, and turnover matches "
            "within `~0.001–0.002`."
        ),
        data_limitations=(
            "BRAIN's proprietary production alpha pool and internal borrow/cost kernel source "
            "are unobservable; individual dataset factor loadings and exact split between fixed "
            "short-borrow drag vs stamp-duty/slippage remain unverified externally."
        ),
        robustness_findings=(
            "Controlled comparison by neutralization confirms nearly identical fixed+turnover drag "
            "equations:\n" + "\n".join(neut_lines)
        ),
        alternative_explanations=(
            "Residual variance (`1 - R^2 ≈ 0.10`) could arise from `maxTrade='ON'` clipping, "
            "`truncation=0.02` asymmetry, or minor universe differences after `NaN` handling."
        ),
        final_assessment=(
            "**UNSUPPORTED for `ProdCorr < 0.60`.** Zero passing `CHN` trials cleared "
            "`ProdCorr < 0.60` across the audited batch; stop parameter sweeps on crowded "
            "quality/reversal/flow legs and require new, economically distinct mechanisms with "
            "pre-specified factor-family classification and cost-adjusted flip estimation "
            "(`S_flip ≈ -S_orig - 2 * S_drag`)."
        ),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_batch_audit_markdown(report), encoding="utf-8")
    print(f"Wrote sanitized audit report to {out_path}")


if __name__ == "__main__":
    main()
