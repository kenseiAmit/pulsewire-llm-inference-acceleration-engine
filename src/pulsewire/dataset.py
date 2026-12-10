"""News article summary cleaning and 3-shot deterministic prompt builder."""

from __future__ import annotations

import random
from typing import Any, Dict, List

PROMPT_TEMPLATE = """Generate a concise, engaging news headline for each article summary.

Article Summary: Health experts said it is too early to predict whether demand would match up with the 171 million doses of the new boosters the U.S. ordered for the fall.
Headline: Over 4 Million Americans Roll Up Sleeves For Omicron-Targeted COVID Boosters

Article Summary: Amy Cooper accused investment firm Franklin Templeton of unfairly firing her and branding her a racist after video of the Central Park encounter went viral.
Headline: Woman Who Called Cops On Black Bird-Watcher Loses Lawsuit Against Ex-Employer

Article Summary: More than half a million people remained without water service three days after the storm lashed the U.S. territory.
Headline: Puerto Ricans Desperate For Water After Hurricane Fiona's Rampage

Article Summary: {summary}
Headline:"""


def clean_news_records(
    records: List[Dict[str, Any]],
    min_summary_chars: int = 15,
    min_headline_chars: int = 5,
    exclude_head: int = 100,
    limit: int | None = 50,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Filter empty/short rows, shuffle deterministically, and skip exemplar indices."""
    valid = [
        {"short_description": r["short_description"].strip(), "headline": r["headline"].strip()}
        for r in records
        if isinstance(r.get("short_description"), str)
        and isinstance(r.get("headline"), str)
        and len(r["short_description"].strip()) >= min_summary_chars
        and len(r["headline"].strip()) >= min_headline_chars
    ]
    rng = random.Random(seed)
    rng.shuffle(valid)
    sliced = valid[exclude_head:] if len(valid) > exclude_head else valid
    return sliced[:limit] if limit is not None else sliced


def format_headline_prompt(summary: str) -> str:
    """Format a news summary into the deterministic 3-shot completion prompt."""
    return PROMPT_TEMPLATE.format(summary=summary.strip())
