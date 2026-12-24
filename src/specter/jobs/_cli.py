"""
The `specter jobs` command group: list, show and diff tracked job records.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import rich_click as click
from rich.table import Table

from specter.progress import console

from ._database import JobDatabase, _flatten


#: As `specter.cli._click_options.CONTEXT_SETTINGS`, restated so this module
#: stays importable without the rest of the CLI: flags are spelled with
#: underscores, and the hyphenated spelling is accepted too.
CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
    "token_normalize_func": lambda token: token.replace("-", "_"),
}

_BASE_DIR_OPTION = click.option(
    "--base_dir",
    default=None,
    help="Root of the job tree. Unset uses $SPECTER_JOBS_DIR, or without it the "
    "project root found by walking up from cwd for a .specter marker.",
)
_PROJECT_OPTION = click.option(
    "--project",
    default=None,
    help="Project the job belongs to. Omit for a job outside any project.",
)


def _open_database(base_dir: str | None) -> JobDatabase:
    """
    The job database under ``base_dir``, or a usage error naming the fix.

    Parameters
    ----------
    base_dir : str or None
        The ``--base_dir`` flag. Unset falls back to where a tracked run
        with no ``output_dir`` writes: ``$SPECTER_JOBS_DIR``, else the
        nearest directory at or above cwd holding a ``.specter`` marker.

    Returns
    -------
    JobDatabase
        The database rooted at the resolved directory.

    Raises
    ------
    click.UsageError
        When none of the three names a directory, or the named directory
        does not exist.
    """
    root = base_dir or os.environ.get("SPECTER_JOBS_DIR")
    if not root:
        from specter.config._paths import PROJECT_MARKER, find_specter_project_root

        project_root = find_specter_project_root()
        if (project_root / PROJECT_MARKER).is_file():
            return JobDatabase(base_dir=project_root)
        raise click.UsageError(
            "No job directory given. Pass --base_dir with the directory a run "
            "wrote its jobs to (for example --base_dir particles), set "
            "SPECTER_JOBS_DIR, or run inside a project with a .specter marker."
        )
    if not Path(root).is_dir():
        source = "--base_dir" if base_dir else "SPECTER_JOBS_DIR"
        raise click.UsageError(f"{source} names {root}, which is not a directory.")
    return JobDatabase(base_dir=root)


#: A gold-standard reconstruction's resolutions, best measure first, with the
#: label each is listed under.
_RESOLUTION_KEYS = (
    ("resolution_gold_standard_corrected", "corrected"),
    ("resolution_gold_standard_masked", "masked"),
    ("resolution_gold_standard", "unmasked"),
)

#: Entries of a reconstruction's ``results`` that log its progress. They differ
#: between any two runs, so `diff` leaves them out unless asked.
_LOG_KEYS = {"metrics", "resolutions", "epochs", "converged"}


def _resolution(params: dict[str, Any]) -> str:
    """The resolution to list for a job, labelled by how it was measured, or
    an empty string when it recorded none."""
    for key, label in _RESOLUTION_KEYS:
        if params.get(key) is not None:
            return f"{params[key]} ({label})"
    return ""


def _is_log(key: str) -> bool:
    """Whether a dotted `diff` key lies in a reconstruction's progress log."""
    head, *rest = key.split(".")
    return head == "results" and not _LOG_KEYS.isdisjoint(rest)


def _short_value(value: Any, max_length: int = 100) -> str:
    """``str(value)``, cut to ``max_length`` characters."""
    text = str(value)
    return text if len(text) <= max_length else text[: max_length - 1] + "…"


def _short_params(params: dict[str, Any], max_items: int = 4) -> str:
    """Return a compact one-line summary of the first scalar params.

    An absolute path is shortened to its file name.

    Parameters
    ----------
    params : dict
        Full params dict from a job record.
    max_items : int
        Maximum number of scalar items to include.

    Returns
    -------
    str
        A space-separated string of ``key=value`` pairs.
    """
    scalars = {
        k: Path(v).name if isinstance(v, str) and v.startswith("/") else v
        for k, v in params.items()
        if isinstance(v, (int, float, str, bool, type(None)))
    }
    items = list(scalars.items())[:max_items]
    return "  ".join(f"{k}={v}" for k, v in items)


def build_jobs_group(name: str = "jobs") -> click.RichGroup:
    """
    Build the `jobs` command group and its subcommands.

    Parameters
    ----------
    name : str
        Name to register the group under.

    Returns
    -------
    click.RichGroup
        The assembled `jobs` command group, ready to attach to a parent
        group via `add_command`.
    """

    @click.group(name=name, cls=click.RichGroup, context_settings=CONTEXT_SETTINGS)
    def jobs() -> None:
        """Inspect and compare tracked SPECTER jobs."""

    @jobs.command("list")
    @click.option("--project", default=None, help="List only the jobs of this project.")
    @click.option(
        "--show",
        default=None,
        help="Comma-separated parameter keys to display, one column each, e.g. "
        "lr,mask_check.too_tight; a dot reaches inside a nested value. Unset "
        "shows the resolution of any reconstruction and the first 4 scalar "
        "parameters, in the order they were logged.",
    )
    @_BASE_DIR_OPTION
    def list_cmd(project: str | None, show: str | None, base_dir: str | None) -> None:
        """List tracked jobs, with their status and a few parameters."""
        db = _open_database(base_dir)
        entries = db.list(project=project or None)
        if not entries:
            console.print("[yellow]No jobs found.[/yellow]")
            return
        show_keys = [key.strip() for key in show.split(",")] if show else None
        resolutions = [_resolution(entry.get("params", {})) for entry in entries]
        list_resolution = show_keys is None and any(resolutions)
        table = Table(show_header=True, header_style="bold")
        table.add_column("Project")
        table.add_column("ID", no_wrap=True)
        table.add_column("Type")
        table.add_column("Status")
        table.add_column("Created")
        # "fold" instead of the Table default "ellipsis", which in a narrow
        # terminal would cut off exactly the value someone asked --show for.
        if show_keys is not None:
            for key in show_keys:
                table.add_column(key, overflow="fold")
        else:
            if list_resolution:
                table.add_column("Resolution", overflow="fold")
            table.add_column("Params", overflow="fold")
        for entry, resolution in zip(entries, resolutions):
            created = entry.get("created_at", "")[:16].replace("T", " ")
            status = entry.get("status", "")
            color = {"complete": "green", "running": "yellow", "failed": "red"}.get(
                status, "white"
            )
            params = entry.get("params", {})
            if show_keys is not None:
                # A missing key prints as "-", so a mistyped or
                # job-type-specific name stays visible.
                flat = params | _flatten(params)
                cells = [str(flat.get(key, "-")) for key in show_keys]
            else:
                cells = [resolution] if list_resolution else []
                cells.append(_short_params(params))
            table.add_row(
                entry.get("project", ""),
                entry.get("id", ""),
                entry.get("type", ""),
                f"[{color}]{status}[/{color}]",
                created,
                *cells,
            )
        console.print(table)

    @jobs.command("show")
    @click.argument("job_id")
    @_PROJECT_OPTION
    @_BASE_DIR_OPTION
    def show_cmd(job_id: str, project: str | None, base_dir: str | None) -> None:
        """Print everything recorded for one job, as JSON."""
        db = _open_database(base_dir)
        try:
            entry = db.get(project, job_id)
        except FileNotFoundError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)
        console.print_json(json.dumps(entry, indent=2))

    @jobs.command("diff")
    @click.argument("job_id_a")
    @click.argument("job_id_b")
    @click.option(
        "--all",
        "show_all",
        is_flag=True,
        help="Include a reconstruction's progress log (per-epoch losses and "
        "resolutions, solver iterations), which differs between any two runs, "
        "and print long values in full.",
    )
    @_PROJECT_OPTION
    @_BASE_DIR_OPTION
    def diff_cmd(
        job_id_a: str,
        job_id_b: str,
        show_all: bool,
        project: str | None,
        base_dir: str | None,
    ) -> None:
        """Show the parameters that differ between two jobs."""
        db = _open_database(base_dir)
        try:
            diff = db.diff(project, job_id_a, job_id_b)
        except FileNotFoundError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)
        if not diff:
            console.print("[green]Jobs are identical.[/green]")
            return
        shown = {k: v for k, v in diff.items() if show_all or not _is_log(k)}
        if shown:
            text = str if show_all else _short_value
            table = Table(show_header=True, header_style="bold")
            table.add_column("Key", overflow="fold")
            table.add_column(job_id_a, overflow="fold")
            table.add_column(job_id_b, overflow="fold")
            for key, (val_a, val_b) in sorted(shown.items()):
                table.add_row(key, text(val_a), text(val_b))
            console.print(table)
        else:
            console.print("[green]No recorded setting differs.[/green]")
        if hidden := len(diff) - len(shown):
            console.print(f"{hidden} progress-log values also differ (--all).")

    return jobs


def main() -> None:
    """Entry point for `python -m specter.jobs._cli`."""
    build_jobs_group()(prog_name="specter jobs")


if __name__ == "__main__":
    main()
