"""Local BRAIN Alpha Lab command line entry point."""

from pathlib import Path
from typing import Annotated

import requests
import typer
from pydantic import ValidationError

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
from brainlab.client import BrainClient
from brainlab.config import (
    load_gemini_settings,
    load_llm_provider,
    load_openai_settings,
    load_settings,
)
from brainlab.llm import (
    GeminiAdapter,
    GeminiAdapterError,
    OpenAIAdapter,
    OpenAIAdapterError,
    SanitizedResearchContext,
)
from brainlab.offline import OfflineIdeaGenerator
from brainlab.research import ResearchRunner
from brainlab.simulator import BrainSimulator, TrialLedger
from brainlab.validation import load_thresholds

app = typer.Typer(no_args_is_help=True, help="Local BRAIN Alpha Lab. No submission features.")
catalog_app = typer.Typer(
    no_args_is_help=True, help="Sync and search local BRAIN catalog metadata."
)
llm_app = typer.Typer(
    no_args_is_help=True, help="Generate one idea from sanitized research context."
)
app.add_typer(catalog_app, name="catalog")
app.add_typer(llm_app, name="llm")


def _idea_adapter() -> OpenAIAdapter | GeminiAdapter:
    provider = load_llm_provider()
    if provider == "gemini":
        return GeminiAdapter(load_gemini_settings())
    return OpenAIAdapter(load_openai_settings())


@app.command()
def auth() -> None:
    """Check local credentials by authenticating with BRAIN."""
    try:
        client = BrainClient(load_settings())
        client.login()
    except (ValueError, AuthenticationError, requests.RequestException) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo("Authentication succeeded. Credentials and session data were not displayed.")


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
    if (
        region not in supported_regions
        or delay != 1
        or universe not in {"TOP3000", "TOP1000", "TOP500"}
    ):
        raise typer.BadParameter("Use a supported region, delay 1, and TOP3000/TOP1000/TOP500.")
    try:
        threshold = load_coverage_threshold()
        stats = sync_catalog(
            BrainClient(load_settings()),
            CatalogStore(database),
            region=region,
            delay=delay,
            universe=universe,
            min_coverage=threshold,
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
def research(
    theme: Annotated[str, typer.Option("--theme", help="Economic effect to research")],
    budget: Annotated[int | None, typer.Option("--budget", min=1, max=40)] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Use local heuristic drafts; make no network/API calls."),
    ] = False,
    database: Annotated[Path, typer.Option("--db")] = DEFAULT_DB_PATH,
) -> None:
    """Generate and validate candidates; optionally simulate them on BRAIN."""
    try:
        thresholds = load_thresholds()
        search = thresholds["search"]
        session_budget = budget or int(search["session_budget"])
        brain_client = None if dry_run or offline else BrainClient(load_settings())
        generator = (
            OfflineIdeaGenerator().generate_idea
            if offline
            else lambda context: _idea_adapter().generate_idea(context)
        )
        runner = ResearchRunner(
            catalog=CatalogStore(database),
            generator=generator,
            simulator=BrainSimulator(brain_client) if brain_client is not None else None,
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
            stop_on_first_pass=not (dry_run or offline),
            progress_fn=typer.echo,
        )
    except (
        AuditError,
        AuthenticationError,
        CatalogError,
        OpenAIAdapterError,
        GeminiAdapterError,
        ValueError,
        OSError,
        requests.RequestException,
    ) as exc:
        raise typer.BadParameter(str(exc)) from exc

    report = Path("reports/candidates") / f"research-{session_id}.json"
    winner = next(
        (row for row in candidates if row["status"] == "PASSING_CANDIDATE"),
        None,
    )
    typer.echo(f"Examined {len(candidates)} ideas. Log: {report}")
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
    if winner:
        typer.echo(
            f"PASSING CANDIDATE: {winner.get('alpha_id')} | "
            f"Sharpe={winner['metrics'].get('sharpe')} | "
            f"Fitness={winner['metrics'].get('fitness')} | "
            f"Turnover={winner['metrics'].get('turnover')} | "
            f"Card: reports/candidates/candidate-1-{session_id}.md | UNSUBMITTED"
        )
    else:
        typer.echo(
            "No candidate passed every required gate within the simulation budget "
            "(no candidate card was created)."
        )


if __name__ == "__main__":
    app()
