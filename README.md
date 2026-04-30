# synthetic-data-gen

Synthetic training-data generator. Spec (YAML) → 1k–1M labeled
examples via local Qwen. Round-robins across diversity seeds, dedupes
by input string.

## Pricing

- **Per-record** $0.005-0.05 depending on complexity
- **Custom dataset commission** $1,000-50,000 per project
- **Datarade marketplace listing** $99-2,999 per pre-built dataset
- **DIY** $0 — you generate locally

## Why this matters

ML teams need labeled data. Hiring labelers (Surge, Scale AI,
Labelbox) is expensive and slow. Public datasets are limited. Synthetic
data via local Qwen is unlimited and free at point of use.

For supervised classification + extraction tasks, synthetic data
combined with a small human-validated holdout set works well in
practice (research-supported in 2026).

## Run

```powershell
cd C:\openclaw-products\synthetic-data-gen
python -m venv .venv
.\.venv\Scripts\activate
pip install -e .

syndata generate examples/intent-classification.yaml --out data/intent-1k.jsonl
```

## Spec format

```yaml
task: <string describing the task>
labels: [<allowed label strings>]
count: <total examples>
batch_size: 25
diversity_seeds:
  - <persona/scenario 1>
  - <persona/scenario 2>
  ...
```

## Roadmap
- [ ] Schema-driven (Pydantic model in spec → enforced output shape)
- [ ] Active-diversity (semantic similarity check vs previous batch)
- [ ] Image-task support (Qwen-VL for visual classification)
- [ ] Auto-scoring against a small human-labeled holdout
- [ ] Datarade upload helper
