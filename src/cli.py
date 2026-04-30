"""synthetic-data-gen CLI."""

from __future__ import annotations

import json
from pathlib import Path

import click
import yaml

from .generate import generate_dataset


@click.group()
def cli() -> None:
    """Generate synthetic ML training data from a YAML spec."""


@cli.command()
@click.argument("spec_yaml", type=click.Path(exists=True, path_type=Path))
@click.option("--out", type=click.Path(path_type=Path), required=True)
def generate(spec_yaml: Path, out: Path) -> None:
    """Generate examples per spec; write JSONL."""
    spec = yaml.safe_load(spec_yaml.read_text(encoding="utf-8"))
    examples = generate_dataset(
        task=spec["task"],
        labels=spec["labels"],
        total_count=int(spec["count"]),
        diversity_seeds=spec.get("diversity_seeds") or ["generic example"],
        batch_size=int(spec.get("batch_size", 25)),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    click.echo(f"wrote {len(examples)} examples → {out}")


if __name__ == "__main__":
    cli()
