"""Local BRAIN Alpha Lab command line entry point."""

import json
from pathlib import Path
from typing import Annotated

import requests
import typer
from pydantic import ValidationError

from brainlab.agent_workflow import (
    build_agent_brief,
    check_agent_alphas,
    load_candidates_payload,
    run_agent_candidates,
    validate_agent_candidates,
)
from brainlab.analytics import generate_analytics_report
from brainlab.audit import (
    DEFAULT_AUDIT_DB,
    DEFAULT_AUDIT_REPORT,
    AuditError,
    audit_portfolio,
    load_audit_threshold,
)
from brainlab.auth import AuthenticationError
from brainlab.catalog import (
    DEFAULT_DB_PATH,
    CatalogError,
    CatalogStore,
    load_coverage_threshold,
    sync_catalog,
)
from brainlab.client import DEFAULT_COOKIE_PATH, BrainClient, export_cookies_base64
from brainlab.config import (
    load_checker_api_key,
    load_checker_model,
    load_checker_provider,
    load_deepseek_settings,
    load_gemini_settings,
    load_groq_settings,
    load_llm_provider,
    load_openai_settings,
    load_settings,
    load_validated_thresholds,
)
from brainlab.github_sync import GitHubSyncError, sync_results_to_github
from brainlab.ledger import DEFAULT_TRIAL_DB, TrialLedger
from brainlab.llm import (
    DeepSeekAdapter,
    DeepSeekAdapterError,
    GeminiAdapter,
    GeminiAdapterError,
    GroqAdapter,
    GroqAdapterError,
    OpenAIAdapter,
    OpenAIAdapterError,
    SanitizedResearchContext,
)
from brainlab.offline import OfflineIdeaGenerator
from brainlab.pyramid import find_pyramid_gaps
from brainlab.research import ResearchRunner
from brainlab.simulator import BrainSimulator
from brainlab.ui import serve_ui
from brainlab.validation import load_thresholds

app = typer.Typer(no_args_is_help=True, help="Local BRAIN Alpha Lab. No submission features.")
catalog_app = typer.Typer(
    no_args_is_help=True, help="Sync and search local BRAIN catalog metadata."
)
llm_app = typer.Typer(
    no_args_is_help=True, help="Generate one idea from sanitized research context."
)
agent_app = typer.Typer(
    no_args_is_help=True,
    help="Single-layer Antigravity agent commands (no external LLM API key required).",
)
analytics_app = typer.Typer(
    no_args_is_help=True,
    help="Offline research analytics over the SQLite Experiment Ledger.",
)
ledger_app = typer.Typer(
    no_args_is_help=True,
    help="Ledger maintenance and transactional pyramid reconciliation.",
)
app.add_typer(catalog_app, name="catalog")
app.add_typer(llm_app, name="llm")
app.add_typer(agent_app, name="agent")
app.add_typer(analytics_app, name="analytics")
app.add_typer(ledger_app, name="ledger")


def _idea_adapter() -> OpenAIAdapter | GeminiAdapter | GroqAdapter | DeepSeekAdapter:
    provider = load_llm_provider()
    if provider == "deepseek":
        return DeepSeekAdapter(load_deepseek_settings())
    if provider == "groq":
        return GroqAdapter(load_groq_settings())
    if provider == "gemini":
        return GeminiAdapter(load_gemini_settings())
    return OpenAIAdapter(load_openai_settings())


def _checker_adapter() -> OpenAIAdapter | GeminiAdapter | GroqAdapter | DeepSeekAdapter:
    provider = load_checker_provider()
    override_model = load_checker_model(provider)
    override_key = load_checker_api_key()
    if provider == "deepseek":
        if override_key is not None:
            from brainlab.config import DeepSeekSettings

            cfg_d = DeepSeekSettings(
                api_key=override_key, model=override_model or "deepseek-reasoner"
            )
        else:
            cfg_d = load_deepseek_settings()
            if override_model:
                cfg_d = cfg_d.model_copy(update={"model": override_model})
        return DeepSeekAdapter(cfg_d)
    if provider == "groq":
        if override_key is not None:
            from brainlab.config import GroqSettings

            cfg = GroqSettings(
                api_key=override_key, model=override_model or "llama-3.3-70b-versatile"
            )
        else:
            cfg = load_groq_settings()
            if override_model:
                cfg = cfg.model_copy(update={"model": override_model})
        return GroqAdapter(cfg)
    if provider == "gemini":
        if override_key is not None:
            from brainlab.config import GeminiSettings

            cfg_g = GeminiSettings(api_key=override_key, model=override_model or "gemini-3.5-flash")
        else:
            cfg_g = load_gemini_settings()
            if override_model:
                cfg_g = cfg_g.model_copy(update={"model": override_model})
        return GeminiAdapter(cfg_g)
    if override_key is not None:
        from brainlab.config import OpenAISettings

        cfg_o = OpenAISettings(api_key=override_key, model=override_model or "gpt-6.2-sol")
    else:
        cfg_o = load_openai_settings()
        if override_model:
            cfg_o = cfg_o.model_copy(update={"model": override_model})
    return OpenAIAdapter(cfg_o)


@app.command()
def auth() -> None:
    """Check local credentials by authenticating with BRAIN."""
    try:
        client = BrainClient(load_settings())
        client.login()
    except (ValueError, AuthenticationError, requests.RequestException) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo("Authentication succeeded. Credentials and session data were not displayed.")


@app.command("auth-export")
def auth_export(
    cookie_path: Annotated[Path, typer.Option("--cookie-path")] = DEFAULT_COOKIE_PATH,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional local file to write base64 cookie secret."),
    ] = None,
) -> None:
    """Export cached BRAIN session cookies as base64 for BRAIN_SESSION_COOKIES."""
    try:
        encoded = export_cookies_base64(cookie_path)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(encoded + "\n", encoding="utf-8")
        typer.echo(
            f"Wrote base64 cookie payload to {output_file}. Copy it into GitHub secret "
            "BRAIN_SESSION_COOKIES and delete the temporary file."
        )
        return
    typer.echo("Copy this value into GitHub repository secret BRAIN_SESSION_COOKIES:")
    typer.echo(encoded)


@app.command()
def audit(
    status: Annotated[str | None, typer.Option("--status")] = None,
    refresh: Annotated[bool, typer.Option("--refresh")] = False,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_AUDIT_DB,
    report: Annotated[Path, typer.Option("--report")] = DEFAULT_AUDIT_REPORT,
) -> None:
    """Audit your BRAIN alphas and write a private local report."""
    try:
        rows = audit_portfolio(
            BrainClient(load_settings()),
            database=database,
            report=report,
            correlation_threshold=load_audit_threshold(),
            status=status,
            refresh=refresh,
        )
    except (
        AuditError,
        AuthenticationError,
        ValueError,
        OSError,
        requests.RequestException,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Audited {len(rows)} alphas. Private report: {report}")


@catalog_app.command("sync")
def catalog_sync(
    region: Annotated[str, typer.Option("--region")] = "USA",
    delay: Annotated[int, typer.Option("--delay")] = 1,
    universe: Annotated[str, typer.Option("--universe")] = "TOP3000",
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
    min_dataset_coverage: Annotated[
        float,
        typer.Option(
            "--min-dataset-coverage",
            min=0.0,
            max=1.0,
            help="Skip fetching fields for datasets below this coverage fraction (0..1).",
        ),
    ] = 0.0,
    dataset: Annotated[
        list[str] | None,
        typer.Option("--dataset", help="Specific dataset ID(s) to sync (repeatable)."),
    ] = None,
    resume: Annotated[
        bool, typer.Option("--resume", help="Resume an interrupted sync for the same scope.")
    ] = False,
) -> None:
    """Download datasets, fields, and operators into the ignored local SQLite catalog."""
    supported_regions = {
        "USA",
        "GLB",
        "EUR",
        "ASI",
        "CHN",
        "KOR",
        "TWN",
        "AMR",
        "IND",
        "DEU",
        "GBR",
    }
    supported_universes = {
        "TOP3000",
        "TOP2000",
        "TOP1000",
        "TOP500",
        "TOP2500",
        "TOP1200",
        "TOP800",
        "TOP400",
        "TOPCS1600",
        "TOP2000U",
        "TOP600",
        "TOP700",
        "MINVOL1M",
        "MINVOL10M",
        "TOPDIV3000",
        "LARGE",
        "MEDIUM",
        "SMALL",
    }
    if region not in supported_regions or delay != 1 or universe not in supported_universes:
        raise typer.BadParameter("Use a supported region, delay 1, and valid BRAIN universe.")
    try:
        threshold = load_coverage_threshold()
        stats = sync_catalog(
            BrainClient(load_settings()),
            CatalogStore(database),
            region=region,
            delay=delay,
            universe=universe,
            min_coverage=threshold,
            min_dataset_coverage=min_dataset_coverage,
            dataset_ids=dataset,
            resume=resume,
            progress_fn=typer.echo,
        )
    except (
        CatalogError,
        ValueError,
        OSError,
        AuthenticationError,
        requests.RequestException,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"Synced {stats['datasets']} datasets, {stats['fields']} fields, "
        f"and {stats['operators']} operators into {database}."
    )


@catalog_app.command("search")
def catalog_search(
    query: Annotated[str, typer.Argument()],
    limit: Annotated[int, typer.Option("--limit", min=1, max=200)] = 25,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
) -> None:
    """Search local data-field IDs, categories, and descriptions."""
    rows = CatalogStore(database).search_fields(query, limit=limit)
    if not rows:
        typer.echo("No fields matched. Run 'brainlab catalog sync' first.")
        return
    for row in rows:
        coverage = "N/A" if row["coverage"] is None else f"{row['coverage']:.0%}"
        flags = ", ".join(
            label
            for enabled, label in (
                (row["low_coverage"], "LOW_COVERAGE"),
                (row["underused"], "UNDERUSED"),
            )
            if enabled
        )
        description = " ".join(str(row["description"]).split())
        typer.echo(f"{row['id']}\t{row['dataset_id']}\t{coverage}\t{flags or '-'}\t{description}")


@catalog_app.command("stats")
def catalog_stats(database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH) -> None:
    """Show local catalog counts and coverage flags."""
    stats = CatalogStore(database).stats()
    threshold = load_coverage_threshold()
    typer.echo(f"Database: {database}")
    typer.echo(f"Datasets: {stats['datasets']}")
    typer.echo(f"Fields: {stats['fields']}")
    typer.echo(f"Operators: {stats['operators']}")
    typer.echo(f"Fields below {threshold:.0%} coverage: {stats['low_coverage_fields']}")
    typer.echo(f"Underused fields (below reported usage median): {stats['underused_fields']}")


@catalog_app.command("operators")
def catalog_operators(
    query: Annotated[str, typer.Argument()] = "",
    limit: Annotated[int, typer.Option("--limit", min=1, max=300)] = 100,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
) -> None:
    """List operator names and descriptions from the local catalog."""
    rows = CatalogStore(database).search_operators(query, limit=limit)
    if not rows:
        typer.echo("No operators matched. Run 'brainlab catalog sync' first.")
        return
    for row in rows:
        description = " ".join(str(row["description"]).split())
        typer.echo(f"{row['name']}\t{row['category']}\t{description}")


@llm_app.command("generate")
def llm_generate(
    context_file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    output_file: Annotated[Path, typer.Option("--output", "-o")] = Path("queue/idea.json"),
) -> None:
    """Generate one candidate from a sanitized JSON context file."""
    try:
        context = SanitizedResearchContext.model_validate_json(
            context_file.read_text(encoding="utf-8")
        )
        idea = _idea_adapter().generate_idea(context)
    except (
        OSError,
        ValueError,
        ValidationError,
        OpenAIAdapterError,
        GeminiAdapterError,
        GroqAdapterError,
        DeepSeekAdapterError,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(idea.model_dump_json(indent=2, by_alias=True), encoding="utf-8")
    typer.echo(
        f"Generated one idea into {output_file}. It is a draft and is not simulated or submitted."
    )


@llm_app.command("context")
def llm_context(
    theme: Annotated[str, typer.Option("--theme")],
    fields: Annotated[
        list[str], typer.Option("--field", help="Repeat for each selected catalog field ID")
    ],
    used_field_ids: Annotated[
        list[str],
        typer.Option("--used-field", help="Repeat for each previously used signal field ID"),
    ] = None,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
    output_file: Annotated[Path, typer.Option("--output", "-o")] = Path("queue/context.json"),
) -> None:
    """Create adapter input from selected local catalog metadata."""
    used_field_ids = used_field_ids or []
    if not theme.strip() or len(theme) > 200:
        raise typer.BadParameter("Theme must contain 1 to 200 characters.")
    try:
        payload = CatalogStore(database).build_llm_context(
            theme, fields, used_field_ids=used_field_ids
        )
        context = SanitizedResearchContext.model_validate(payload)
    except (CatalogError, ValidationError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(context.model_dump_json(indent=2, by_alias=True), encoding="utf-8")
    typer.echo(
        f"Created sanitized context at {output_file}; "
        "audit metrics and journal summaries are empty."
    )


@app.command()
def pyramid(
    region: Annotated[str, typer.Option("--region")] = "USA",
    delay: Annotated[int, typer.Option("--delay")] = 1,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
) -> None:
    """Show ranked Pyramid Gaps across dataset categories (draft vs confirmed)."""
    thresholds = load_thresholds()
    min_cov = float(thresholds["catalog"]["min_field_coverage"])
    gaps = find_pyramid_gaps(
        CatalogStore(database),
        TrialLedger(trial_db),
        region=region,
        delay=delay,
        min_coverage=min_cov,
    )
    if not gaps:
        typer.echo("No usable catalog categories found. Run 'brainlab catalog sync' first.")
        return
    typer.echo(f"Pyramid Gaps for {region} (D{delay}, coverage >= {min_cov:.0%}):")
    typer.echo("Category\tUsable\tUnderused\tDraft\tConfirmed\tScore\tSuggested Theme")
    for g in gaps:
        typer.echo(
            f"{g.dataset_category}\t{g.usable_fields}\t{g.underused_usable_fields}\t"
            f"{g.draft_count}\t{g.confirmed_count}\t{g.priority_score:.1f}\t{g.suggested_theme}"
        )


@app.command()
def status(
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
    limit: Annotated[int, typer.Option("--limit", min=1, max=100)] = 15,
) -> None:
    """Show Experiment Ledger summary, recent trials, and hypothesis statuses."""
    ledger = TrialLedger(trial_db)
    trials = ledger.recent_trials(limit=limit)
    hyps = ledger.list_hypotheses(limit=limit)
    typer.echo(f"Hypotheses logged: {len(hyps)} | Recent trials shown: {len(trials)}")
    for row in trials:
        typer.echo(
            f"T{row['trial_id']:03d} | {row['status']} | alpha={row['alpha_id'] or '-'} | "
            f"Sharpe={row['sharpe'] if row['sharpe'] is not None else '-'} | "
            f"Decision={row['decision'] or '-'} | {str(row['expression'])[:60]}"
        )


@app.command()
def recover(
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
) -> None:
    """Recover interrupted IN_PROGRESS simulations from the Experiment Ledger."""
    try:
        client = BrainClient(load_settings())
        sim = BrainSimulator(client, ledger=TrialLedger(trial_db))
        recovered = sim.recover_pending()
    except (AuthenticationError, ValueError, OSError, requests.RequestException) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not recovered:
        typer.echo("No pending simulations with simulation IDs needed recovery.")
        return
    for item in recovered:
        typer.echo(f"Trial {item['trial_id']}: {item['status']} (alpha={item.get('alpha_id')})")


@app.command("github-sync")
def github_sync(
    message: Annotated[
        str, typer.Option("--message", "-m")
    ] = "Update sanitized BRAIN simulation ledger and run logs",
    push: Annotated[bool, typer.Option("--push/--no-push")] = True,
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
) -> None:
    """Export sanitized ledger & run summaries and commit/push to GitHub origin."""
    try:
        res = sync_results_to_github(
            ledger=TrialLedger(trial_db),
            commit_message=message,
            push=push,
        )
    except GitHubSyncError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"GitHub sync status: {res['status']} | Ledger: {res['summary_json']}")


@app.command()
def research(
    theme: Annotated[
        str, typer.Option("--theme", help="Economic effect to research (auto-picks gap if omitted)")
    ] = "",
    auto_gap: Annotated[
        bool,
        typer.Option(
            "--auto-gap/--no-auto-gap",
            help="Automatically target & rotate top Pyramid Gaps.",
        ),
    ] = True,
    category: Annotated[
        str,
        typer.Option(
            "--category", help="Target dataset category (e.g. Analyst, Fundamental, Option)"
        ),
    ] = "",
    region: Annotated[str, typer.Option("--region")] = "USA",
    budget: Annotated[
        int | None,
        typer.Option("--budget", min=1, max=400, help="Max simulations in this run (1..400)."),
    ] = None,
    target_alphas: Annotated[
        int,
        typer.Option(
            "--target-alphas",
            min=1,
            max=20,
            help="Target number of passing alphas before stopping (default 3).",
        ),
    ] = 3,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", min=1, max=10, help="Multi-simulation batch size (1..10)."),
    ] = 10,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", min=1, max=10, help="Concurrent simulation/eval workers."),
    ] = 6,
    multi_sim: Annotated[
        bool,
        typer.Option(
            "--multi-sim/--no-multi-sim",
            help="Use WorldQuant BRAIN multi-simulation batch API (up to 10 alphas/job).",
        ),
    ] = True,
    multi_region: Annotated[
        bool,
        typer.Option(
            "--multi-region/--no-multi-region",
            help="Run REGION_AGNOSTIC multi-simulation check on passing candidates.",
        ),
    ] = False,
    stop_on_first_pass: Annotated[
        bool,
        typer.Option("--stop-on-first-pass/--no-stop-on-first-pass"),
    ] = False,
    push_github: Annotated[
        bool,
        typer.Option("--push-github", help="Push sanitized ledger & run summary to GitHub origin."),
    ] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Use local heuristic drafts; make no network/API calls."),
    ] = False,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
) -> None:
    """Run the 6-step closed-loop alpha research workflow (supports up to 400 sims)."""
    effective_auto_gap = auto_gap or not theme.strip()
    try:
        thresholds = load_thresholds()
        search = thresholds["search"]
        benchmark = int(search.get("sims_per_alpha_benchmark", 60))
        daily_cap = int(search["daily_simulation_cap"])
        session_budget = budget or min(daily_cap, benchmark * target_alphas)
        brain_client = None if dry_run or offline else BrainClient(load_settings())
        ledger = TrialLedger(trial_db)
        if offline:
            offline_gen = OfflineIdeaGenerator()
            generator = offline_gen.generate_idea
            batch_generator = offline_gen.generate_ideas
            refiner = None
        else:
            adapter = _idea_adapter()
            checker = _checker_adapter()
            generator = adapter.generate_idea
            batch_generator = adapter.generate_ideas
            refiner = checker.refine_idea
            typer.echo(
                f"[Dual-AI Setup] Generator={adapter.settings.model} | "
                f"Checker={checker.settings.model} | Budget={session_budget} "
                f"(benchmark={benchmark}/alpha, target={target_alphas})"
            )

        runner = ResearchRunner(
            catalog=CatalogStore(database),
            generator=generator,
            batch_generator=batch_generator,
            refiner=refiner,
            simulator=BrainSimulator(brain_client, ledger=ledger)
            if brain_client is not None
            else None,
            brain_client=brain_client,
            thresholds=thresholds,
        )
        session_id = TrialLedger.new_session_id()
        candidates = runner.run(
            theme,
            session_id=session_id,
            session_budget=session_budget,
            daily_cap=int(search["daily_simulation_cap"]),
            dry_run=dry_run or offline,
            offline=offline,
            stop_on_first_pass=stop_on_first_pass and not (dry_run or offline),
            target_finalists=target_alphas,
            batch_size=batch_size,
            concurrency=concurrency,
            use_multi_sim=multi_sim,
            multi_region_check=multi_region,
            region=region,
            auto_gap=effective_auto_gap,
            auto_rotate=True,
            dataset_category=category,
            progress_fn=typer.echo,
        )
    except (
        AuditError,
        AuthenticationError,
        CatalogError,
        OpenAIAdapterError,
        GeminiAdapterError,
        GroqAdapterError,
        DeepSeekAdapterError,
        ValueError,
        OSError,
        requests.RequestException,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc

    report = Path("reports/candidates") / f"research-{session_id}.json"
    run_md = Path("reports/runs") / f"run-{session_id}.md"
    winners = [row for row in candidates if row["status"] == "PASSING_CANDIDATE"]
    sims_run = candidates[0]["session_trial_count"] if candidates else 0
    typer.echo(
        f"Examined {len(candidates)} ideas ({sims_run} simulated on BRAIN). "
        f"Log: {report} | Summary: {run_md}"
    )
    if offline:
        valid_count = sum(row["status"] == "OFFLINE_DRAFT" for row in candidates)
        typer.echo(
            f"Created {valid_count} locally generated draft(s). No network/API calls or "
            "simulations were made; static checks only. All remain UNSUBMITTED."
        )
        return
    if dry_run:
        valid_count = sum(row["status"] == "DRY_RUN_VALIDATED" for row in candidates)
        typer.echo(f"Validated {valid_count} dry-run draft(s). No simulations were made.")
        return
    if winners:
        for idx, winner in enumerate(winners, start=1):
            typer.echo(
                f"PASSING CANDIDATE {idx}: {winner.get('alpha_id')} | "
                f"Sharpe={winner['metrics'].get('sharpe')} | "
                f"Fitness={winner['metrics'].get('fitness')} | "
                f"Turnover={winner['metrics'].get('turnover')} | "
                f"Card: reports/candidates/candidate-{idx}-{session_id}.md | UNSUBMITTED"
            )
        if len(winners) < target_alphas:
            typer.echo(
                f"Note: {len(winners)}/{target_alphas} target passing alphas reached within "
                f"budget={session_budget}. Increase --budget (up to 400) to search more gaps."
            )
    else:
        typer.echo(
            f"0/{target_alphas} candidates passed every required gate within "
            f"budget={session_budget} (no candidate card was created). "
            "Increase --budget (up to 400) to continue."
        )

    if push_github:
        try:
            sync_res = sync_results_to_github(ledger=ledger, push=True)
            typer.echo(f"GitHub sync: {sync_res['status']}")
        except GitHubSyncError as exc:
            raise typer.BadParameter(str(exc)) from exc


@app.command("multi-region")
def multi_region_cmd(
    expression: Annotated[str, typer.Option("--expression", "-e", help="FastExpr alpha string")],
    universe: Annotated[str, typer.Option("--universe")] = "LARGE",
    neutralization: Annotated[str, typer.Option("--neutralization")] = "SUBINDUSTRY",
    truncation: Annotated[float, typer.Option("--truncation")] = 0.02,
    decay: Annotated[int, typer.Option("--decay", min=0, max=5)] = 3,
) -> None:
    """Run WorldQuant BRAIN REGION_AGNOSTIC multi-simulation across all regions."""
    from brainlab.llm import AlphaIdea

    idea = AlphaIdea.model_validate(
        {
            "hypothesis": "Cross-region multi-simulation robustness test.",
            "inefficiency": "Manual multi-region evaluation.",
            "counterparty": "Cross-market participants.",
            "horizon": "1M",
            "expected_sign": "Positive",
            "fields": ["close"],
            "expression": expression,
            "category_target": "Regular",
            "settings": {
                "instrumentType": "EQUITY",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "language": "FASTEXPR",
                "neutralization": neutralization,
                "truncation": truncation,
                "decay": decay,
                "pasteurization": "ON",
                "unitHandling": "VERIFY",
                "nanHandling": "ON",
            },
            "why_not_a_clone": "Cross-region multi-simulation check.",
            "known_risks": [],
        }
    )
    try:
        client = BrainClient(load_settings())
        res = BrainSimulator(client).simulate_region_agnostic(idea, universe=universe)
    except (AuthenticationError, ValueError, OSError, requests.RequestException) as exc:
        raise typer.BadParameter(str(exc)) from exc
    children = res.get("children", [])
    typer.echo(
        f"REGION_AGNOSTIC multi-sim complete (sim={res.get('simulation_id')}, "
        f"children={len(children)}):"
    )
    for child in children:
        if isinstance(child, dict):
            metrics = child.get("metrics", {})
            typer.echo(
                f"  Region={child.get('region')} Universe={child.get('universe')} "
                f"Alpha={child.get('alpha_id') or child.get('alpha')} "
                f"Sharpe={metrics.get('sharpe')} Fitness={metrics.get('fitness')}"
            )
        else:
            typer.echo(f"  Child: {child}")


@app.command("super-alpha")
def super_alpha_cmd(
    selection: Annotated[
        str, typer.Option("--selection", help="BRAIN selection filter, e.g. \"name == 'my_pool'\"")
    ],
    combo: Annotated[str, typer.Option("--combo", help="Combination weight expression")] = "1",
    region: Annotated[str, typer.Option("--region")] = "USA",
    universe: Annotated[str, typer.Option("--universe")] = "TOP3000",
    neutralization: Annotated[str, typer.Option("--neutralization")] = "SUBINDUSTRY",
    truncation: Annotated[float, typer.Option("--truncation")] = 0.02,
    decay: Annotated[int, typer.Option("--decay", min=0, max=5)] = 3,
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
) -> None:
    """Simulate a WorldQuant BRAIN SUPER multi-alpha combination (never submits)."""
    try:
        client = BrainClient(load_settings())
        sim = BrainSimulator(client, ledger=TrialLedger(trial_db))
        res = sim.simulate_super_alpha(
            selection=selection,
            combo=combo,
            region=region,
            universe=universe,
            neutralization=neutralization,
            truncation=truncation,
            decay=decay,
        )
    except (AuthenticationError, ValueError, OSError, requests.RequestException) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"SUPER multi-alpha simulation complete: Alpha={res.get('alpha_id')} "
        f"| Status={res.get('status')} | UNSUBMITTED"
    )


@agent_app.command("context")
def agent_context_cmd(
    category: Annotated[str, typer.Option("--category", help="Dataset category filter")] = "",
    theme: Annotated[str, typer.Option("--theme", help="Optional theme filter")] = "",
    region: Annotated[str, typer.Option("--region")] = "USA",
    field_limit: Annotated[int, typer.Option("--limit", min=5, max=100)] = 40,
    output_file: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write full JSON brief to file")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of summary")] = False,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
) -> None:
    """Export pyramid gaps, usable catalog fields, operators, and book rules for Antigravity."""
    try:
        brief = build_agent_brief(
            CatalogStore(database),
            TrialLedger(trial_db),
            region=region,
            category=category,
            theme=theme,
            field_limit=field_limit,
            thresholds=load_thresholds(),
        )
    except (CatalogError, ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(brief, indent=2, default=str), encoding="utf-8")
        typer.echo(f"Wrote Antigravity research brief to {output_file}")
    if as_json:
        typer.echo(json.dumps(brief, indent=2, default=str))
        return

    typer.echo(
        f"[Antigravity Brief] region={brief['region']} D{brief['delay']} | "
        f"category={brief['dataset_category'] or 'Auto'} | theme='{brief['theme']}'"
    )
    typer.echo("\nTop Pyramid Gaps:")
    for gap in brief["pyramid_gaps"][:6]:
        typer.echo(
            f"  - {gap['dataset_category']}: usable={gap['usable_fields']} "
            f"(underused={gap['underused_fields']}), draft={gap['draft_count']}, "
            f"confirmed={gap['confirmed_count']} | next='{gap['suggested_theme']}'"
        )
    typer.echo(f"\nUsable Fields ({len(brief['catalog_fields'])} shown, coverage >= 70%):")
    for field in brief["catalog_fields"]:
        cov = "N/A" if field.get("coverage") is None else f"{float(field['coverage']):.0%}"
        desc = " ".join(str(field.get("description", "")).split())[:95]
        typer.echo(
            f"  - {field['id']} [{field.get('type') or '?'} | cov={cov} | "
            f"ds={field.get('dataset')}] {desc}"
        )
    typer.echo(f"\nOperators available: {len(brief['operators'])}")
    if brief["recent_trials"]:
        typer.echo("\nRecent Ledger Trials:")
        for row in brief["recent_trials"][:8]:
            typer.echo(
                f"  - T{row['trial_id']} | {row.get('decision') or row.get('status')} | "
                f"Sharpe={row.get('sharpe')} | {str(row.get('expression', ''))[:70]}"
            )


@agent_app.command("validate")
def agent_validate_cmd(
    candidates_file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True)
    ],
    theme: Annotated[str, typer.Option("--theme")] = "Antigravity direct research",
    as_json: Annotated[bool, typer.Option("--json")] = False,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
) -> None:
    """Validate Antigravity-authored candidates locally without API calls."""
    try:
        payload = load_candidates_payload(candidates_file)
        results = validate_agent_candidates(
            payload,
            catalog=CatalogStore(database),
            ledger=TrialLedger(trial_db),
            thresholds=load_thresholds(),
            theme=theme,
        )
    except (CatalogError, ValidationError, ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(json.dumps(results, indent=2, default=str))
    else:
        for row in results:
            status = "PASS" if row["passed"] else "FAIL"
            typer.echo(
                f"[{row['index']}] {status} | {row['category_target']} | "
                f"ops={row['operator_count']} fields={row['field_count']} "
                f"depth={row['nesting_depth']} | {row['expression']}"
            )
            for issue in row["issues"]:
                typer.echo(f"      {issue['severity']} {issue['code']}: {issue['message']}")
    if any(not row["passed"] for row in results):
        raise typer.Exit(code=1)


@agent_app.command("simulate")
def agent_simulate_cmd(
    candidates_file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True)
    ],
    theme: Annotated[str, typer.Option("--theme")] = "",
    budget: Annotated[
        int | None,
        typer.Option("--budget", min=1, max=400, help="Max simulations in this run (1..400)."),
    ] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", min=1, max=10)] = 10,
    concurrency: Annotated[int, typer.Option("--concurrency", min=1, max=10)] = 6,
    multi_sim: Annotated[
        bool,
        typer.Option("--multi-sim/--no-multi-sim", help="Use BRAIN multi-simulation batches."),
    ] = True,
    multi_region: Annotated[bool, typer.Option("--multi-region/--no-multi-region")] = False,
    auto_refine: Annotated[
        bool,
        typer.Option("--auto-refine/--no-auto-refine", help="Auto-run one deterministic retry."),
    ] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    push_github: Annotated[bool, typer.Option("--push-github")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
) -> None:
    """Simulate and evaluate Antigravity-authored candidates on WorldQuant BRAIN."""
    try:
        payload = load_candidates_payload(candidates_file)
        ledger = TrialLedger(trial_db)
        brain_client = None if dry_run else BrainClient(load_settings())
        summary = run_agent_candidates(
            payload,
            catalog=CatalogStore(database),
            brain_client=brain_client,
            ledger=ledger,
            thresholds=load_thresholds(),
            budget=budget,
            batch_size=batch_size,
            concurrency=concurrency,
            use_multi_sim=multi_sim,
            multi_region_check=multi_region,
            dry_run=dry_run,
            auto_refine=auto_refine,
            theme=theme,
            progress_fn=None if as_json else typer.echo,
        )
    except (
        AuditError,
        AuthenticationError,
        CatalogError,
        ValidationError,
        ValueError,
        OSError,
        requests.RequestException,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(json.dumps(summary, indent=2, default=str))
    else:
        typer.echo(
            f"Session {summary['session_id']}: {summary['passing_count']}/"
            f"{summary['candidates_total']} passed all gates | "
            f"Report={summary['report_json']} | Summary={summary['run_summary']} | UNSUBMITTED"
        )

    if push_github and not dry_run:
        try:
            sync_res = sync_results_to_github(ledger=ledger, push=True)
            if not as_json:
                typer.echo(f"GitHub sync: {sync_res['status']}")
        except GitHubSyncError as exc:
            raise typer.BadParameter(str(exc)) from exc


@agent_app.command("check")
def agent_check_cmd(
    alpha_ids: Annotated[
        list[str],
        typer.Argument(help="One or more simulated BRAIN Alpha IDs to inspect."),
    ],
    category: Annotated[str, typer.Option("--category")] = "Regular",
    pace: Annotated[float, typer.Option("--pace", min=0.0, max=10.0)] = 1.5,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Fetch live BRAIN checks, Production/Self correlation, and local threshold status."""
    try:
        results = check_agent_alphas(
            alpha_ids,
            brain_client=BrainClient(load_settings()),
            category=category,
            thresholds=load_thresholds(),
            pace_seconds=pace,
        )
    except (
        AuthenticationError,
        ValidationError,
        ValueError,
        OSError,
        requests.RequestException,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(json.dumps(results, indent=2, default=str))
        return

    for row in results:
        m = row["metrics"]
        status = "PASS" if row["passed"] else "FAIL"
        issues = row["failed_gates"] + row["live_failures"]
        typer.echo(
            f"{row['alpha_id']} [{status}] | Sharpe={m.get('sharpe')} Fitness={m.get('fitness')} "
            f"Turnover={m.get('turnover')} Margin={m.get('margin')} "
            f"SelfCorr={m.get('self_correlation')} ProdCorr={m.get('production_correlation')} "
            f"YrShare={m.get('max_single_year_pnl_share')} SubUniv={m.get('sub_universe_sharpe')}"
            + (f" | Failed={','.join(issues)}" if issues else "")
        )


@agent_app.command("memory-brief")
def agent_memory_brief_cmd(
    topic: Annotated[str, typer.Option("--topic")] = "",
    family_id: Annotated[str, typer.Option("--family-id")] = "",
    category: Annotated[str, typer.Option("--category")] = "",
    region: Annotated[str, typer.Option("--region")] = "USA",
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
    as_json: Annotated[bool, typer.Option("--json")] = True,
) -> None:
    """Query persistent SQLite research memory & prior family outcomes before simulating."""
    ledger = TrialLedger(trial_db)
    brief = ledger.pre_investigation_brief(
        topic, family_id=family_id, dataset_category=category, region=region
    )
    if as_json:
        typer.echo(json.dumps(brief, indent=2, default=str))
        return
    typer.echo(
        f"AlreadyInvestigated={brief['already_investigated']} "
        f"PriorTrials={brief['prior_trial_count']} "
        f"Promoted={brief['prior_promoted_count']} "
        f"Rec={brief['recommendation']}"
    )


@analytics_app.command("report")
def analytics_report_cmd(
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
    region: Annotated[str | None, typer.Option("--region")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Generate an offline quantitative research analytics report from the trial ledger."""
    thresholds_cfg, _ = load_validated_thresholds()
    report = generate_analytics_report(
        TrialLedger(trial_db),
        thresholds_cfg=thresholds_cfg,
        region=region,
    )
    if as_json:
        typer.echo(json.dumps(report, indent=2, default=str))
        return
    reg_label = report["region_filter"] or "ALL"
    typer.echo(
        f"Research Analytics (config={report['config_hash']}, region={reg_label}):"
    )
    typer.echo(
        f"  Hypotheses={report['unique_hypotheses']} | "
        f"Expressions={report['unique_expressions']} | "
        f"LogicalTrials={report['unique_logical_trials']} | "
        f"Completed={report['completed_simulations']}"
    )
    typer.echo(
        f"  EvalCompletion={report['evaluation_completion_rate']} | "
        f"SharpePass={report['sharpe_pass_rate']} | FitnessPass={report['fitness_pass_rate']} | "
        f"JointPass={report['joint_sharpe_fitness_pass_rate']}"
    )
    typer.echo(
        f"  CorrRequested={report['correlation_checks_requested']} | "
        f"CorrCompleted={report['correlation_checks_completed']} | "
        f"CorrFailRate={report['correlation_failure_rate_among_checked']}"
    )
    typer.echo(
        f"  DupExprRate={report['duplicate_expression_rate']} | "
        f"MissingDataRate={report['missing_data_rate']} | "
        f"Incomplete={report['incomplete_and_failed_api_evaluations']['incomplete_evaluations']} | "
        f"ApiFailed={report['incomplete_and_failed_api_evaluations']['api_failed_evaluations']}"
    )
    typer.echo(f"  FailureDistribution={report['failure_distribution']}")
    typer.echo(f"  Budget={report['budget_consumption']}")


@ledger_app.command("reconcile")
def ledger_reconcile_cmd(
    trial_db: Annotated[Path, typer.Option("--trial-db")] = DEFAULT_TRIAL_DB,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    """Transactionally rebuild pyramid_coverage from trial records (creates .bak first)."""
    res = TrialLedger(trial_db).reconcile_pyramid_coverage(dry_run=dry_run)
    typer.echo(json.dumps(res, indent=2, default=str))


@app.command("ui")
def ui_cmd(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8501,
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
) -> None:
    """Launch the local BRAIN Alpha Lab Studio web UI."""
    url = f"http://{host}:{port}"
    typer.echo(f"Starting BRAIN Alpha Lab Studio at {url} (Ctrl+C to stop)")
    serve_ui(host=host, port=port, root_dir=Path.cwd(), open_browser=open_browser)


if __name__ == "__main__":
    app()
