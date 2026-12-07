from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from wikivector.contracts import ParserSpec, SourceRevision
from wikivector.identity import document_id, revision_id, sha256_text
from wikivector.protocols import SourceItem
from wikivector.source.parse import default_parser_spec, parse_source
from wikivector.source.records import (
    CanonicalSpan,
    ParsedDocument,
    SourceSpan,
    validate_traceability,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"


def item(text: str, *, title: str = "Parser fixture", revision: int = 17) -> SourceItem:
    document = document_id("enwiki", 13)
    content_hash = sha256_text(text)
    source = SourceRevision(
        document_id=document,
        revision_id=revision_id(document, revision, content_hash),
        wiki="enwiki",
        page_id=13,
        source_revision_id=revision,
        content_sha256=content_hash,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        source_url=f"https://en.wikipedia.org/w/index.php?oldid={revision}",
        title=title,
        language="en",
        namespace=0,
    )
    return SourceItem(revision=source, text=text)


def texts(parsed: ParsedDocument) -> list[str]:
    return [block.span.text for block in parsed.blocks]


def test_existing_hand_authored_contract_expectations() -> None:
    expected = json.loads((FIXTURES / "hand_authored/expected.json").read_text())
    for case in expected["cases"]:
        raw = (FIXTURES / case["input"]).read_text()
        parsed = parse_source(item(raw, title=case["article_title"]))
        assert parsed.document is not None
        assert texts(parsed)[0] == case["lead_plain_text"]
        assert [
            {"level": section.level, "text": section.title} for section in parsed.sections[1:]
        ] == case["headings"]
        for excluded in case["excluded_from_prose"]:
            assert excluded not in parsed.document.text
            assert any(excluded in exclusion.source_span.text for exclusion in parsed.exclusions)
        for tex in case.get("math_tex", []):
            assert tex in parsed.document.text
        for label in case.get("link_labels", []):
            assert label in parsed.document.text
        for paragraph in case.get("paragraphs", []):
            assert paragraph in texts(parsed)
        for template in case.get("unsupported_templates", []):
            assert template in parsed.document.text
            assert any(
                flag.code == "unsupported-template" and flag.source_spans[0].text == template
                for flag in parsed.quality_flags
            )
        for span in case.get("source_spans", []):
            assert raw[span["start"] : span["end"]] == span["raw"]
            assert any(
                actual.start == span["start"]
                and actual.end == span["end"]
                and actual.text == span["raw"]
                for block in parsed.blocks
                for actual in block.source_spans
            )
        if "table" in case:
            table = [block for block in parsed.blocks if block.kind == "table-row"]
            assert [list(block.table_cells) for block in table] == case["table"]["rows"]
            assert all(list(block.table_headers) == case["table"]["headers"] for block in table)
        validate_traceability(parsed)


def test_exact_attention_canonical_text_and_structure() -> None:
    parsed = parse_source(item((FIXTURES / "hand_authored/attention.wiki").read_text()))
    assert texts(parsed) == [
        "Attention combines vectors with learned weights.",
        "Scaled dot-product attention",
        r"The score is \(s(q,k)=q^\top k\).",
        r"\[\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k})V\]",
        "Context and markup",
        "A language model uses context.\n{{FixtureUnsupported|value=keep this raw template}}\nA statement has a reference.",
        "Shapes",
        "Symbol: Q | Meaning: Queries",
        "Symbol: K | Meaning: Keys",
        "Symbol: V | Meaning: Values",
    ]
    assert parsed.blocks[-1].section_path == ("Context and markup", "Shapes")
    assert (
        parsed.blocks[3].math_tex
        == r"\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k})V"
    )
    assert parsed.document is not None
    assert parsed.document.categories == ("Machine learning",)
    assert parsed.source.source_url.endswith("oldid=17")
    assert all(block.eligible == (block.kind != "heading") for block in parsed.blocks)


@pytest.mark.parametrize(
    "raw",
    ["", " \n\r\n\t", "<!-- comment -->", "<ref>citation</ref>", "[[Category:X]]", "{{reflist}}"],
)
def test_empty_meaningful_material_has_no_canonical_document(raw: str) -> None:
    parsed = parse_source(item(raw))
    assert parsed.document is None
    assert parsed.blocks == ()
    if raw:
        assert parsed.exclusions
    validate_traceability(parsed)


def test_short_definition_is_not_discarded() -> None:
    parsed = parse_source(item("A tensor is an array."))
    assert texts(parsed) == ["A tensor is an array."]
    assert parsed.blocks[0].eligible


def test_unicode_normalization_uses_distinct_raw_coordinates() -> None:
    raw = "A cafe\u0301 🧠.\r\n\r\n== Δ ==\r\nβ 变量."
    parsed = parse_source(item(raw))
    assert texts(parsed) == ["A café 🧠.", "Δ", "β 变量."]
    assert parsed.blocks[0].source_spans[0].text == "A cafe\u0301 🧠."
    assert parsed.blocks[0].span.end == len("A café 🧠.")
    assert parsed.blocks[-1].source_spans[0].start != parsed.blocks[-1].span.start
    validate_traceability(parsed)
    verbatim = parse_source(
        item(raw), default_parser_spec().model_copy(update={"text_normalization": "verbatim"})
    )
    assert texts(verbatim)[0] == "A cafe\u0301 🧠."
    assert verbatim.document is not None and parsed.document is not None
    assert verbatim.document.canonical_document_id != parsed.document.canonical_document_id


def test_a_single_crlf_is_not_treated_as_a_blank_line() -> None:
    parsed = parse_source(item("First line.\r\nSecond line.\r\n\r\nNext paragraph."))
    assert texts(parsed) == ["First line.\nSecond line.", "Next paragraph."]
    assert parsed.blocks[0].source_spans[0].text == "First line.\r\nSecond line."


def test_lists_and_definition_lists_preserve_markers_and_content() -> None:
    parsed = parse_source(
        item("Intro.\n\n* first\n** nested\n# ordered\n;term:definition\n:continuation\n\nEnd.")
    )
    assert texts(parsed) == [
        "Intro.",
        "* first",
        "** nested",
        "# ordered",
        ";term:definition",
        ":continuation",
        "End.",
    ]
    assert [block.kind for block in parsed.blocks] == [
        "paragraph",
        "list-item",
        "list-item",
        "list-item",
        "definition",
        "definition",
        "paragraph",
    ]
    assert [block.list_marker for block in parsed.blocks[1:-1]] == ["*", "**", "#", ";", ":"]


def test_markers_and_blank_lines_inside_templates_are_not_split() -> None:
    raw = "Before {{unknown|value=first\n\n* internal list\nlast}} after."
    parsed = parse_source(item(raw))
    assert texts(parsed) == [raw]
    assert [flag.code for flag in parsed.quality_flags] == ["unsupported-template"]


def test_repeated_text_has_distinct_exact_source_spans() -> None:
    raw = "Same [[target|label]].\n\nSame [[target|label]]."
    parsed = parse_source(item(raw))
    assert texts(parsed) == ["Same label.", "Same label."]
    assert parsed.blocks[0].source_spans[0].start == 0
    assert parsed.blocks[1].source_spans[0].start == 24
    assert parsed.blocks[0].block_id != parsed.blocks[1].block_id
    validate_traceability(parsed)


def test_math_inline_display_and_superscripts_keep_explanatory_content() -> None:
    raw = "Score <math>q^\\top k</math> and x<sup>2</sup> + a<sub>i</sub>.\n\n<math>\\frac{a}{b}</math>"
    parsed = parse_source(item(raw))
    assert texts(parsed) == [r"Score \(q^\top k\) and x^{2} + a_{i}.", r"\[\frac{a}{b}\]"]
    assert parsed.blocks[1].kind == "math"
    assert parsed.blocks[1].math_tex == r"\frac{a}{b}"


def test_unknown_templates_and_arguments_retain_nested_source_literally() -> None:
    raw = "{{outer|v={{inner|a}}}} and {{{parameter|fallback}}}"
    parsed = parse_source(item(raw))
    assert texts(parsed) == [raw]
    assert {flag.code for flag in parsed.quality_flags} == {
        "unsupported-template",
        "unexpanded-argument",
    }
    assert parsed.quality_flags[0].source_spans[0].text == "{{outer|v={{inner|a}}}}"


@pytest.mark.parametrize(
    "raw", ["Before {{unterminated|value", "Before <math>x + y", "Before {| table"]
)
def test_unparsed_markup_is_retained_and_flagged(raw: str) -> None:
    parsed = parse_source(item(raw))
    assert texts(parsed) == [raw]
    assert any(flag.code == "unparsed-markup" for flag in parsed.quality_flags)


def test_reference_comment_and_categories_have_explicit_exclusions() -> None:
    raw = "Body<!-- private -->.<ref name='x'>citation</ref>\n{{reflist}}\n[[Category:Machine_learning|sort]]"
    parsed = parse_source(item(raw))
    assert texts(parsed) == ["Body."]
    assert {exclusion.reason for exclusion in parsed.exclusions} >= {
        "comment",
        "reference",
        "reference-template",
        "category-assignment",
    }
    assert parsed.document is not None and parsed.document.categories == ("Machine learning",)


def test_visible_namespace_links_external_links_entities_and_literal_code() -> None:
    raw = "[[:Category:Physics|the category]], [[A_B]], [https://example.org title], &amp; <nowiki>[[literal]]</nowiki> <code>a &lt; b</code>"
    parsed = parse_source(item(raw))
    assert texts(parsed) == ["the category, A B, title, & [[literal]] a &lt; b"]
    assert parsed.document is not None and parsed.document.categories == ()


def test_unsupported_media_and_tags_are_visible_and_audited() -> None:
    raw = "[[File:Diagram.svg|thumb|A caption]] <gallery>File:A.jpg</gallery>"
    parsed = parse_source(item(raw))
    assert texts(parsed) == [raw]
    assert {flag.code for flag in parsed.quality_flags} == {"media-not-rendered", "unsupported-tag"}


def test_html_table_and_wikitable_share_labeled_row_policy() -> None:
    html = "<table><caption>A caption</caption><tr><th>Name</th><th>Meaning</th></tr><tr><td>Q</td><td>Queries</td></tr></table>"
    wiki = '{| class="wikitable"\n|+ A caption\n! Name !! Meaning\n|-\n| Q || Queries\n|}'
    assert texts(parse_source(item(html))) == ["A caption", "Name: Q | Meaning: Queries"]
    assert texts(parse_source(item(wiki))) == ["A caption", "Name: Q | Meaning: Queries"]


def test_table_cell_markup_does_not_confuse_column_boundaries() -> None:
    raw = '{|\n! scope="col"|Name !! Meaning\n|-\n| [[Query|Q]] || {{unknown|a||b}} and <math>a|b</math>\n|}'
    parsed = parse_source(item(raw))
    assert texts(parsed) == [r"Name: Q | Meaning: {{unknown|a||b}} and \(a|b\)"]
    assert parsed.blocks[0].table_cells == ("Q", r"{{unknown|a||b}} and \(a|b\)")


def test_headerless_table_uses_explicit_numbered_labels() -> None:
    parsed = parse_source(item("{|\n| A || B\n|-\n| C || D\n|}"))
    assert texts(parsed) == ["Column 1: A | Column 2: B", "Column 1: C | Column 2: D"]
    assert parsed.quality_flags[0].code == "table-without-headers"


@pytest.mark.parametrize(
    "raw",
    [
        '{|\n! A !! B\n|-\n| colspan="2" | merged\n|}',
        "{|\n! A !! B\n|-\n| only one\n|}",
        "<table><tr><td><table><tr><td>nested</td></tr></table></td></tr></table>",
    ],
)
def test_complex_tables_are_retained_instead_of_guessing_cell_associations(raw: str) -> None:
    parsed = parse_source(item(raw))
    assert texts(parsed) == [raw]
    assert parsed.blocks[0].kind == "raw"
    assert parsed.quality_flags[0].code == "complex-table"


def test_heading_hierarchy_handles_skipped_levels_and_repeated_titles() -> None:
    parsed = parse_source(item("Lead\n== A ==\none\n==== B ====\ntwo\n== A ==\nthree"))
    assert [section.path for section in parsed.sections] == [(), ("A",), ("A", "B"), ("A",)]
    assert parsed.sections[1].section_id != parsed.sections[3].section_id
    assert parsed.sections[2].parent_section_id == parsed.sections[1].section_id
    assert all(not block.eligible for block in parsed.blocks if block.kind == "heading")


def test_long_paragraph_is_preserved_for_later_chunking() -> None:
    raw = "A long paragraph. " * 1000
    parsed = parse_source(item(raw))
    assert texts(parsed) == [raw.strip()]
    assert len(parsed.blocks) == 1


def test_ids_are_repeatable_and_depend_on_revision_and_parser_policy() -> None:
    source = item("A statement.")
    first = parse_source(source)
    second = parse_source(source)
    changed_revision = parse_source(item(source.text, revision=18))
    assert first == second
    assert first.blocks[0].block_id != changed_revision.blocks[0].block_id
    changed_policy = parse_source(
        source, default_parser_spec().model_copy(update={"text_normalization": "verbatim"})
    )
    assert first.blocks[0].block_id != changed_policy.blocks[0].block_id


@pytest.mark.parametrize(
    "changes",
    [
        {"implementation": "other"},
        {"implementation_version": "future"},
        {"preserve_math": False},
        {"strip_templates": True},
    ],
)
def test_unsupported_parser_flags_are_rejected(changes: dict[str, object]) -> None:
    spec = ParserSpec.model_validate({**default_parser_spec().model_dump(), **changes})
    with pytest.raises(ValueError, match="unsupported parser specification"):
        parse_source(item("text"), spec)


def test_legacy_abstract_parser_spec_is_not_silently_reinterpreted() -> None:
    with pytest.raises(ValueError, match="unsupported parser specification"):
        parse_source(item("text"), ParserSpec())


def test_json_round_trip_validates_all_traceability_constraints() -> None:
    parsed = parse_source(item("A café.\n\n== Math ==\n<math>x</math>"))
    assert ParsedDocument.model_validate_json(parsed.model_dump_json()) == parsed
    with pytest.raises(ValidationError, match="raw source text"):
        ParsedDocument.model_validate({**parsed.model_dump(), "raw_text": "different"})


def test_span_length_and_raw_offsets_reject_corruption() -> None:
    with pytest.raises(ValidationError, match="Unicode codepoints"):
        SourceSpan(start=0, end=4, text="🧠")
    with pytest.raises(ValidationError, match="Unicode codepoints"):
        CanonicalSpan(start=2, end=1, text="")
    parsed = parse_source(item("abcdef"))
    corrupt = parsed.blocks[0].model_copy(
        update={"source_spans": (SourceSpan(start=0, end=6, text="ABCDEF"),)}
    )
    with pytest.raises(ValueError, match="raw source span"):
        validate_traceability(parsed.model_copy(update={"blocks": (corrupt,)}))


def test_raw_provenance_must_account_for_separators() -> None:
    parsed = parse_source(item("first\n\nsecond"))
    with pytest.raises(ValueError, match="unaccounted-for"):
        validate_traceability(parsed.model_copy(update={"exclusions": ()}))


def test_section_membership_keeps_order_and_exact_exclusion_matching() -> None:
    parsed = parse_source(
        item("Intro.\n\n== First ==\nOne.\n\n=== Child ===\nTwo.\n\n== Last ==\nThree.")
    )
    validate_traceability(parsed)
    last = parsed.sections[-1]
    assert len(last.block_ids) > 1
    reordered = last.model_copy(update={"block_ids": tuple(reversed(last.block_ids))})
    with pytest.raises(ValueError, match="section block membership mismatch"):
        validate_traceability(
            parsed.model_copy(update={"sections": (*parsed.sections[:-1], reordered)})
        )

    # Repeated exclusions remain legal; every original source span is checked.
    validate_traceability(
        parsed.model_copy(update={"exclusions": (*parsed.exclusions, *parsed.exclusions)})
    )
    exclusion = next(row for row in parsed.exclusions if row.canonical_span is not None)
    assert exclusion.canonical_span is not None
    for changed in (
        exclusion.model_copy(update={"reason": "different reason"}),
        exclusion.model_copy(
            update={
                "canonical_span": exclusion.canonical_span.model_copy(
                    update={"text": exclusion.canonical_span.text.upper()}
                )
            }
        ),
    ):
        exclusions = tuple(changed if row is exclusion else row for row in parsed.exclusions)
        with pytest.raises(
            ValueError, match="ineligible canonical block needs an explicit exclusion"
        ):
            validate_traceability(parsed.model_copy(update={"exclusions": exclusions}))
