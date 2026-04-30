"""Generate synthetic labeled training examples via Qwen.

Spec format (YAML):
  task: "intent classification"
  labels: [purchase, support, cancel, ...]
  example_format: {input: str, label: str}
  count: 1000
  diversity_seeds: ["formal customer", "frustrated customer", ...]
"""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen3-30b"


PROMPT_TEMPLATE = """You generate synthetic training data for ML.

Output STRICT JSON: {{"examples": [{{"input": "...", "label": "..."}}]}}

Task: {task}
Labels: {labels}
Diversity seed for THIS batch: {seed}
Examples requested in this call: {batch_size}

Rules:
- Each example MUST have a label from the allowed list.
- Vary tone, length, and topic within the seed's persona.
- AVOID generating near-duplicates of the previously-shown examples.
- Realistic patterns; not formulaic.

Previous examples to NOT duplicate:
{prev_examples}
"""


@retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=4))
def generate_batch(*, task: str, labels: list[str], seed: str, batch_size: int,
                    prev_examples: list[dict],
                    client: OpenAI | None = None) -> list[dict[str, Any]]:
    c = client or OpenAI(base_url=DEFAULT_BASE_URL, api_key="lm-studio")
    prev_block = "\n".join(f"  - {e}" for e in prev_examples[-10:]) or "  (none yet)"

    resp = c.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": "Output JSON only. Generate diverse synthetic data."},
            {"role": "user", "content": PROMPT_TEMPLATE.format(
                task=task, labels=", ".join(labels), seed=seed,
                batch_size=batch_size, prev_examples=prev_block,
            )},
        ],
        max_tokens=4000, temperature=0.9,
        response_format={"type": "json_object"},
    )
    text = (resp.choices[0].message.content or "").strip()
    if text.startswith("```"):
        text = text.strip("`").lstrip("json").strip()
    data = json.loads(text)
    return list(data.get("examples", []))


def generate_dataset(*, task: str, labels: list[str], total_count: int,
                      diversity_seeds: list[str], batch_size: int = 25) -> list[dict[str, Any]]:
    """Round-robin across diversity seeds; deduplicate by input string."""
    all_examples: list[dict[str, Any]] = []
    seen_inputs: set[str] = set()
    seed_idx = 0
    while len(all_examples) < total_count:
        seed = diversity_seeds[seed_idx % len(diversity_seeds)]
        seed_idx += 1
        try:
            batch = generate_batch(
                task=task, labels=labels, seed=seed, batch_size=batch_size,
                prev_examples=all_examples[-25:],
            )
        except Exception:
            continue
        for ex in batch:
            key = (ex.get("input", "") or "")[:200]
            if not key or key in seen_inputs:
                continue
            seen_inputs.add(key)
            all_examples.append(ex)
            if len(all_examples) >= total_count:
                break
    return all_examples
