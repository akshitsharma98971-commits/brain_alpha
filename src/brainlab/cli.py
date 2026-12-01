"""Stage 1 command line entry point."""

import typer

from brainlab.auth import AuthenticationError
from brainlab.client import BrainClient
from brainlab.config import load_settings

app = typer.Typer(no_args_is_help=True, help="Local BRAIN Alpha Lab. No submission features.")


@app.command()
def auth() -> None:
    """Check local credentials by authenticating with BRAIN."""
    try:
        client = BrainClient(load_settings())
        client.login()
    except (ValueError, AuthenticationError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo("Authentication succeeded. Credentials and session data were not displayed.")


if __name__ == "__main__":
    app()

