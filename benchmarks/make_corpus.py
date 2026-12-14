"""Generate the seeded example corpus in examples/docs and examples/evidence.jsonl.

The corpus imitates an internal knowledge base: product, API and policy
pages with headings, prose, tables, fenced code and lists. Each page also
gets gold evidence spans of the shapes RAG questions usually need:

* fact      - one sentence
* passage   - two or three consecutive sentences
* table_row - one row of a table
* code      - a whole fenced code block
* steps     - a numbered list (all items)

Usage: python benchmarks/make_corpus.py [n_docs] [seed]
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVICES = ["billing", "ledger", "dispatch", "inventory", "routing", "notifications", "payouts", "identity",
            "search", "catalog", "pricing", "returns", "warehouse", "fleet", "invoicing", "audit-log"]
TEAMS = ["Platform", "Payments", "Fulfilment", "Data", "Growth", "Trust & Safety", "Core API"]
REGIONS = ["eu-west-1", "us-east-1", "ap-south-1", "me-central-1", "ap-southeast-1"]
VERBS = ["retries", "queues", "batches", "rejects", "deduplicates", "throttles", "archives", "re-signs"]
NOUNS = ["webhook deliveries", "settlement files", "refund requests", "label jobs", "sync events",
         "export tasks", "token refreshes", "price updates"]
FILLER = [
    "This behaviour is intentional and is covered by the integration tests in the service repository.",
    "Most teams never need to change it, but it matters when you debug a production incident.",
    "The defaults were chosen after the capacity review and are revisited every quarter.",
    "If you are unsure whether this applies to your integration, ask in the owning team's channel first.",
    "Changes to these values go through the normal change-advisory process and need a rollback plan.",
    "Dashboards for this live in the shared observability folder, under the service's name.",
    "The same rule applies in staging, although staging data is reset every Sunday night.",
    "Older clients that predate version 3 of the SDK may see slightly different behaviour here.",
    "We document it here because the question comes up in almost every onboarding cohort.",
    "None of this changes the contractual terms, which are owned by the legal team.",
]


def sentence_fact(rng: random.Random, svc: str) -> str:
    n = rng.choice([3, 5, 7, 10, 12, 24, 48, 72, 90])
    unit = rng.choice(["minutes", "hours", "days"])
    verb, noun = rng.choice(VERBS), rng.choice(NOUNS)
    return f"The {svc} service {verb} failed {noun} for up to {n} {unit} before an engineer is paged."


def paragraph(rng: random.Random, k: int) -> str:
    return " ".join(rng.sample(FILLER, k))


def make_doc(rng: random.Random, i: int) -> tuple[str, str, list[dict]]:
    svc = SERVICES[i % len(SERVICES)]
    team = rng.choice(TEAMS)
    title = f"{svc.replace('-', ' ').title()} service: operations guide"
    doc_id = f"{i:02d}-{svc}.md"
    parts: list[str] = [f"# {title}", ""]
    ev: list[tuple[str, str]] = []

    parts += ["## Overview", ""]
    fact = sentence_fact(rng, svc)
    parts.append(f"{paragraph(rng, rng.randint(1, 3))} {fact} {paragraph(rng, rng.randint(1, 3))}")
    ev.append(("fact", fact))
    parts.append("")
    owner = f"The {svc} service is owned by the {team} team. Its on-call rotation changes every Monday at 09:00 local time. Escalations go to the team lead after 30 minutes without acknowledgement."
    parts.append(f"{paragraph(rng, rng.randint(2, 4))} {owner}")
    ev.append(("passage", owner))
    parts.append("")

    parts += ["## Limits", "", paragraph(rng, rng.randint(1, 3)), ""]
    header = "| Plan | Requests per minute | Burst | Region |\n|---|---|---|---|"
    rows = []
    for plan in rng.sample(["Free", "Starter", "Growth", "Business", "Enterprise", "Internal"], rng.randint(4, 6)):
        rows.append(f"| {plan} | {rng.choice([60, 120, 300, 600, 1200, 3000])} | {rng.choice([10, 20, 50, 100, 250])} | {rng.choice(REGIONS)} |")
    parts.append(header + "\n" + "\n".join(rows))
    pick = rng.choice(rows)
    ev.append(("table_row", pick))
    parts += ["", paragraph(rng, rng.randint(2, 5)), ""]

    parts += ["## Calling the API", "", paragraph(rng, rng.randint(1, 3)), ""]
    endpoint = f"/v2/{svc}/{rng.choice(['jobs', 'events', 'items', 'batches'])}"
    code = (
        "```python\n"
        "import requests\n\n"
        f"resp = requests.post(\n    \"https://api.example.internal{endpoint}\",\n"
        f"    headers={{\"Authorization\": f\"Bearer {{token}}\", \"Idempotency-Key\": key}},\n"
        f"    json={{\"region\": \"{rng.choice(REGIONS)}\", \"priority\": {rng.randint(1, 5)}}},\n"
        f"    timeout={rng.choice([5, 10, 30])},\n)\n"
        "resp.raise_for_status()\n"
        f"job_id = resp.json()[\"{rng.choice(['id', 'job_id', 'batch_id'])}\"]\n"
        "```"
    )
    parts.append(code)
    ev.append(("code", code))
    parts += ["", paragraph(rng, rng.randint(2, 4)), ""]

    parts += ["## Incident runbook", "", f"When {svc} alerts fire, follow these steps in order:", ""]
    steps = [
        f"1. Check the {svc} dashboard for error rate and queue depth in {rng.choice(REGIONS)}.",
        f"2. If the error rate is above {rng.choice([1, 2, 5])}%, pause the {rng.choice(NOUNS)} consumer with the feature flag.",
        f"3. Post a status update in #inc-{svc} within {rng.choice([10, 15, 20])} minutes.",
        "4. Roll back the most recent deploy if it went out in the last two hours.",
        "5. Resume the consumer and watch the dashboard for fifteen minutes before closing the incident.",
    ]
    parts.append("\n".join(steps))
    ev.append(("steps", "\n".join(steps)))
    parts += ["", paragraph(rng, rng.randint(2, 5)), ""]

    parts += ["## FAQ", ""]
    for _ in range(rng.randint(2, 4)):
        parts += [f"### {rng.choice(['Why', 'When', 'How often'])} does {svc} {rng.choice(['retry', 'page', 'reset', 'archive'])}?", "", paragraph(rng, rng.randint(2, 4)), ""]
    fact2 = sentence_fact(rng, svc)
    parts[-2] = parts[-2] + " " + fact2
    ev.append(("fact", fact2))

    text = "\n".join(parts).rstrip() + "\n"
    records = []
    for k, (kind, t) in enumerate(ev):
        records.append({"qid": f"{i:02d}-{svc}-{k}", "doc_id": doc_id, "kind": kind, "text": t})
    return doc_id, text, records


def write_corpus(root: Path, n: int = 32, seed: int = 7) -> tuple[Path, Path]:
    """Write ``root/docs/*.md`` and ``root/evidence.jsonl``; return both paths."""
    rng = random.Random(seed)
    out = Path(root) / "docs"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.md"):
        f.unlink()
    allrec = []
    for i in range(n):
        doc_id, text, recs = make_doc(rng, i)
        (out / doc_id).write_text(text, encoding="utf-8")
        allrec += recs
    ev = Path(root) / "evidence.jsonl"
    with open(ev, "w", encoding="utf-8") as f:
        for r in allrec:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out, ev


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    docs, ev = write_corpus(ROOT / "examples", n, seed)
    print(f"wrote {n} documents to {docs.relative_to(ROOT)} and their evidence to {ev.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
