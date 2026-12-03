"""Run explicitly with WV_DUMP_SAMPLE set to an already fetched real-dump cache."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from wikivector.config import load_record
from wikivector.source.dump_sample import DumpSampleManifest, verify_dump_sample
from wikivector.source.inventory import inventory_files
from wikivector.source.xml_reader import XmlSource


@pytest.mark.integration
def test_cached_real_dump_samples_reconcile_every_revision_and_deliberate_exclusion() -> None:
    configured = os.environ.get("WV_DUMP_SAMPLE")
    if not configured:
        pytest.skip("set WV_DUMP_SAMPLE after the explicit make dump-fetch command")
    root = Path(configured)
    manifest = load_record(
        Path(__file__).resolve().parents[2] / "configs/phase6-dump-sample.json",
        DumpSampleManifest,
    )
    receipt = verify_dump_sample(root, expected_manifest=manifest)
    assert (receipt.candidates, receipt.pilot_pages, receipt.stress_pages) == (600, 64, 13)
    selected = json.loads((root / "selection.json").read_bytes())
    expected = {row["page_id"]: row for group in ("pilot", "stress") for row in selected[group]}
    assert len(expected) == 77
    inventory = inventory_files(
        root,
        ["pilot.xml", "stress.xml"],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name=manifest.name,
        expected_page_counts={"pilot.xml": 64, "stress.xml": 13},
    )
    source = XmlSource(root, wiki="enwiki", language="en", base_url="https://en.wikipedia.org")
    outcomes = [outcome for item in inventory.files for outcome in source.iter_outcomes(item)]
    assert {outcome.page_id for outcome in outcomes} == set(expected)
    assert len(outcomes) == len({outcome.occurrence_id for outcome in outcomes}) == 77
    assert Counter((outcome.status, outcome.reason) for outcome in outcomes) == {
        ("record", None): 24,
        ("excluded", "redirect_excluded"): 41,
        ("excluded", "namespace_excluded"): 12,
    }
    for outcome in outcomes:
        assert outcome.scope == "page" and not outcome.terminal
        pin = expected[outcome.page_id]
        assert (outcome.title, outcome.namespace) == (pin["title"], pin["namespace"])
        if outcome.record is not None:
            revision = outcome.record.revision
            assert revision.source_revision_id == pin["revision_id"]
            assert revision.content_sha256 == pin["wikitext_sha256"]
            assert revision.source_url == pin["source_url"]
