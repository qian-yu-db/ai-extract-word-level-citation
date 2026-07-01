#!/usr/bin/env python3
"""Orchestrate the word-level-citation batch pipeline as a single step.

Wraps the four manual stages into one blocking, exit-code-returning call so an
external system (Airflow, a shell pipeline, another service) can run this
workflow as a stage:

    1. upload local PDFs      -> UC volume input subfolder
    2. deploy the bundle      -> scoped to that subfolder
    3. run the job + wait     -> blocks until the run finishes (fails loudly)
    4. download enriched JSON -> local output folder

Assumes runs are strictly sequential (the job is max_concurrent_runs=1). Each
run reprocesses only the uploaded batch: the input subfolder is wiped and
re-uploaded, and `reset_data=true` rebuilds all tables/artifacts.

The only dependency is the Databricks CLI on PATH. Authenticate with a named
profile (`--profile`) or the usual env vars (`DATABRICKS_HOST` / `DATABRICKS_TOKEN`
/ `DATABRICKS_CONFIG_PROFILE`).

Usage (CLI):
    python scripts/run_pipeline.py --pdf-dir ./pdf_files --out-dir ./output_json \
        --profile fevm-azure

Usage (import):
    from run_pipeline import run_batch
    run_batch("./pdf_files", "./output_json", profile="fevm-azure")
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

JOB_KEY = "ai_extract_word_level_citation"  # bundle resource key (target-independent)


def _cli(*args: str, profile: str | None = None, cwd: str | None = None, check: bool = True):
    """Run a `databricks ...` command, echoing it and streaming its output."""
    cmd = ["databricks", *args]
    if profile:
        cmd += ["-p", profile]
    print(f"\n+ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check)


def run_batch(
    pdf_dir: str,
    out_dir: str,
    *,
    bundle_dir: str | None = None,
    target: str = "dev",
    profile: str | None = None,
    catalog: str = "fins_genai",
    schema: str = "unstructured_documents",
    volume: str = "paystubs",
    table_prefix: str = "paystub_bbox_stream",
    scope: str = "pipeline_input",
    reset_data: bool = True,
) -> dict:
    """Run the full pipeline and return a summary dict.

    Raises CalledProcessError if any stage (including a failed job run) fails.
    """
    if not scope:
        raise ValueError("scope must be non-empty so the input folder can be isolated and cleaned")

    pdf_dir = Path(pdf_dir).resolve()
    if not pdf_dir.is_dir():
        raise NotADirectoryError(f"pdf_dir not found: {pdf_dir}")

    if bundle_dir is None:
        bundle_dir = str((Path(__file__).resolve().parent.parent / "bundle"))

    volume_root = f"dbfs:/Volumes/{catalog}/{schema}/{volume}"
    input_path = f"{volume_root}/{scope}"
    json_path = f"{volume_root}/_artifacts/{table_prefix}/enriched_json/{scope}"

    # 1. Upload: wipe the previous batch's inputs, then upload the new PDFs.
    #    (rm is best-effort — the folder won't exist on the first run.)
    _cli("fs", "rm", "-r", input_path, profile=profile, check=False)
    _cli("fs", "cp", "-r", "--overwrite", str(pdf_dir), input_path, profile=profile)

    # 2. Deploy, scoping the run to this input subfolder.
    _cli("bundle", "deploy", "-t", target, "--var", f"volume_subdir={scope}",
         profile=profile, cwd=bundle_dir)

    # 3. Run + wait. `bundle run` blocks until the run terminates and exits
    #    non-zero (raising CalledProcessError here) if the run fails.
    _cli("bundle", "run", JOB_KEY, "-t", target,
         "--params", f"reset_data={'true' if reset_data else 'false'}",
         profile=profile, cwd=bundle_dir)

    # 4. Download the enriched JSON for this scope.
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    _cli("fs", "cp", "-r", "--overwrite", json_path, str(out_path), profile=profile)

    json_files = sorted(out_path.rglob("*.json"))
    print(f"\nDone. Downloaded {len(json_files)} JSON file(s) to {out_path}", flush=True)
    return {
        "status": "success",
        "scope": scope,
        "input_path": input_path,
        "json_path": json_path,
        "output_dir": str(out_path),
        "json_count": len(json_files),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", required=True, help="Local folder of PDFs to process")
    parser.add_argument("--out-dir", required=True, help="Local folder to download enriched JSON into")
    parser.add_argument("--bundle-dir", default=None, help="Path to the bundle/ dir (default: repo bundle/)")
    parser.add_argument("--target", default="dev", help="Bundle target (default: dev)")
    parser.add_argument("--profile", default=None, help="Databricks CLI profile (else use env vars)")
    parser.add_argument("--catalog", default="fins_genai")
    parser.add_argument("--schema", default="unstructured_documents")
    parser.add_argument("--volume", default="paystubs")
    parser.add_argument("--table-prefix", default="paystub_bbox_stream")
    parser.add_argument("--scope", default="pipeline_input",
                        help="Volume subfolder used to isolate this batch (default: pipeline_input)")
    parser.add_argument("--no-reset", action="store_true", help="Skip the reset_data cleanup (not recommended)")
    args = parser.parse_args(argv)

    try:
        run_batch(
            args.pdf_dir,
            args.out_dir,
            bundle_dir=args.bundle_dir,
            target=args.target,
            profile=args.profile,
            catalog=args.catalog,
            schema=args.schema,
            volume=args.volume,
            table_prefix=args.table_prefix,
            scope=args.scope,
            reset_data=not args.no_reset,
        )
    except subprocess.CalledProcessError as exc:
        print(f"\nPipeline stage failed (exit {exc.returncode}): {' '.join(exc.cmd)}", file=sys.stderr)
        return exc.returncode or 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
