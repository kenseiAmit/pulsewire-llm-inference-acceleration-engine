from pulsewire.dataset import clean_news_records, format_headline_prompt


def test_clean_news_records_filters_and_skips_exemplars():
    raw = [
        {"short_description": "short", "headline": "bad"},
        {"short_description": "", "headline": "empty"},
        *[
            {"short_description": f"Valid article summary number {i} with enough text.", "headline": f"Headline {i}"}
            for i in range(130)
        ],
    ]
    cleaned = clean_news_records(raw, exclude_head=100, limit=20, seed=42)
    assert len(cleaned) == 20
    assert all(len(r["short_description"]) >= 15 for r in cleaned)


def test_format_headline_prompt_contains_3shots():
    p = format_headline_prompt("Central bank holds interest rates steady.")
    assert p.count("Article Summary:") == 4
    assert p.endswith("Headline:")
