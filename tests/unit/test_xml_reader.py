from __future__ import annotations

import bz2
import hashlib
import tracemalloc
from pathlib import Path
from typing import BinaryIO
from xml.sax.saxutils import escape

import pytest

from wikivector.contracts import SourceSnapshot
from wikivector.protocols import Source
from wikivector.source import inventory, xml_reader
from wikivector.source.fixtures import SourceFormatError
from wikivector.source.inventory import DumpFile, inventory_files
from wikivector.source.xml_reader import XmlReadPolicy, XmlSource, XmlSourceOutcome

HEADER = (
    '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/" version="0.11" xml:lang="en">'
    "<siteinfo><dbname>enwiki</dbname><base>https://en.wikipedia.org/wiki/Main_Page</base>"
    "</siteinfo>"
)
FOOTER = "</mediawiki>"


def base36(number: int) -> str:
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    result = ""
    while number:
        number, digit = divmod(number, 36)
        result = alphabet[digit] + result
    return result or "0"


def page(
    page_id: int = 1,
    *,
    title: str = "Useful topic",
    text: str = "A short definition.",
    namespace: int = 0,
    revision_id: int = 100,
    redirect: bool = False,
    model: str = "wikitext",
    text_tag: str | None = None,
) -> str:
    text_xml = (
        text_tag
        if text_tag is not None
        else (
            f'<text bytes="{len(text.encode())}" xml:space="preserve">{escape(text)}</text>'
            f"<sha1>{base36(int(hashlib.sha1(text.encode()).hexdigest(), 16))}</sha1>"
        )
    )
    return (
        f"<page><title>{escape(title)}</title><ns>{namespace}</ns><id>{page_id}</id>"
        + ('<redirect title="Another page"/>' if redirect else "")
        + f"<revision><id>{revision_id}</id><timestamp>2026-01-01T00:00:00Z</timestamp>"
        f"<contributor><id>987</id><username>A contributor</username></contributor>"
        f"<model>{model}</model><format>text/x-wiki</format>{text_xml}</revision></page>"
    )


def pin(
    tmp_path: Path,
    xml: str | bytes,
    *,
    compressed: bool = False,
    count: int | None = None,
    name: str = "test",
) -> DumpFile:
    raw = xml.encode() if isinstance(xml, str) else xml
    path = tmp_path / ("source.xml.bz2" if compressed else "source.xml")
    path.write_bytes(bz2.compress(raw) if compressed else raw)
    return inventory_files(
        tmp_path,
        [path.name],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name=name,
        expected_page_counts={path.name: count} if count is not None else None,
    ).files[0]


def source(tmp_path: Path, policy: XmlReadPolicy | None = None) -> XmlSource:
    return XmlSource(
        tmp_path, wiki="enwiki", language="en", base_url="https://en.wikipedia.org", policy=policy
    )


def test_namespace_unicode_exact_source_identity_links_and_xml_spans(tmp_path: Path) -> None:
    text = "Café 東京 🧠 e\u0301 & <math>x²</math>\n* A list item."
    title = 'Café "東京"'
    first_page = page(title=title, text=text)
    xml = HEADER + first_page + FOOTER
    item = pin(tmp_path, xml, count=1)
    outcomes = list(source(tmp_path).iter_outcomes(item))
    assert len(outcomes) == 1
    first = outcomes[0]
    assert first.status == "record" and first.record is not None
    assert first.record.text == text
    assert first.record.revision.title == title
    assert first.record.revision.source_revision_id == 100
    assert first.record.revision.page_id == 1  # Contributor's <id> is not a page ID.
    assert first.record.revision.content_sha256 == hashlib.sha256(text.encode()).hexdigest()
    assert first.record.revision.source_url == "https://en.wikipedia.org/w/index.php?oldid=100"
    assert first.record.attribution is not None
    assert "%E6%9D%B1%E4%BA%AC" in str(first.record.attribution.history_url)
    ref = first.source_ref
    assert xml.encode()[ref.decompressed_start : ref.decompressed_end] == first_page.encode()
    assert XmlSourceOutcome.model_validate_json(first.model_dump_json()) == first
    protocol: Source = source(tmp_path)
    assert list(protocol.iter_revisions(item.snapshot)) == [first.record.to_source_item()]
    later = DumpFile(
        snapshot=SourceSnapshot.create(wiki="enwiki", name="later", dump=item.snapshot.dump),
        compression="none",
    )
    other = next(source(tmp_path).iter_outcomes(later))
    assert other.record == first.record
    assert other.occurrence_id != first.occurrence_id


@pytest.mark.parametrize("namespace", ["0.10", "0.11"])
def test_supported_export_versions(tmp_path: Path, namespace: str) -> None:
    xml = HEADER.replace("0.11", namespace) + page() + FOOTER
    assert next(source(tmp_path).iter_outcomes(pin(tmp_path, xml))).status == "record"


def test_page_outcomes_include_excluded_failed_empty_and_duplicates(tmp_path: Path) -> None:
    xml = (
        HEADER
        + "".join(
            [
                page(1),
                page(2, namespace=1),
                page(3, redirect=True),
                page(4, model="json"),
                page(5, text_tag='<text deleted="deleted"/>'),
                page(6, text_tag=""),
                page(7, text=""),
                page(1),
                page(8, title="Unrelated dessert", text="Custard uses eggs."),
            ]
        )
        + FOOTER
    )
    results = list(source(tmp_path).iter_outcomes(pin(tmp_path, xml, count=9)))
    assert [row.status for row in results] == [
        "record",
        "excluded",
        "excluded",
        "excluded",
        "excluded",
        "failed",
        "record",
        "record",
        "record",
    ]
    assert [row.reason for row in results[1:6]] == [
        "namespace_excluded",
        "redirect_excluded",
        "content_model_excluded",
        "deleted_text",
        "missing_text",
    ]
    assert [row.ordinal for row in results] == list(range(1, 10))
    assert results[6].record is not None and results[6].record.text == ""
    assert results[0].record == results[7].record
    assert results[0].occurrence_id != results[7].occurrence_id
    assert all(not row.terminal for row in results)


def test_explicit_structural_policy_changes_admission(tmp_path: Path) -> None:
    item = pin(tmp_path, HEADER + page(namespace=1, redirect=True) + FOOTER)
    policy = XmlReadPolicy(namespaces=(0, 1), include_redirects=True)
    row = next(source(tmp_path, policy).iter_outcomes(item))
    assert row.record is not None and row.record.revision.is_redirect
    assert row.record.revision.namespace == 1
    assert policy.policy_id != XmlReadPolicy().policy_id


@pytest.mark.parametrize(
    "text_tag,reason",
    [
        ('<text bytes="20"/>', "text_bytes_mismatch"),
        ('<text bytes="-1">x</text>', "text_bytes_mismatch"),
        ('<text bytes="1">東京</text>', "text_bytes_mismatch"),
        ("<text>x</text><sha1>0</sha1>", "text_sha1_mismatch"),
        ("<text>x</text><sha1>not valid!</sha1>", "text_sha1_mismatch"),
        ("<text>x</text><text>x</text>", "multiple_texts"),
    ],
)
def test_stubs_and_content_integrity_errors_are_explicit(
    tmp_path: Path,
    text_tag: str,
    reason: str,
) -> None:
    result = next(
        source(tmp_path).iter_outcomes(pin(tmp_path, HEADER + page(text_tag=text_tag) + FOOTER))
    )
    assert result.status == "failed" and result.reason == reason and not result.terminal


def test_history_dump_is_recorded_as_unsupported(tmp_path: Path) -> None:
    body = page().replace("</page>", "<revision><id>101</id></revision></page>")
    results = list(source(tmp_path).iter_outcomes(pin(tmp_path, HEADER + body + page(2) + FOOTER)))
    assert results[0].reason == "multiple_revisions"
    assert results[1].status == "record"


def test_main_slot_is_read_and_not_auxiliary_slot(tmp_path: Path) -> None:
    body = page(text_tag="").replace(
        "<model>wikitext</model><format>text/x-wiki</format>",
        '<slots><slot role="aux"><model>json</model><text>ignored</text></slot>'
        '<slot role="main"><model>wikitext</model><format>text/x-wiki</format>'
        '<text bytes="4">main</text></slot></slots>',
    )
    result = next(source(tmp_path).iter_outcomes(pin(tmp_path, HEADER + body + FOOTER)))
    assert result.record is not None and result.record.text == "main"


@pytest.mark.parametrize(
    "tail,scope,page_id",
    [
        ("<page><title>Broken</title><ns>0</ns><id>2</id><revision>", "page", 2),
        ("<unclosed", "stream", None),
        ("", "stream", None),
    ],
)
def test_malformed_xml_keeps_completed_pages_and_records_terminal_error(
    tmp_path: Path,
    tail: str,
    scope: str,
    page_id: int | None,
) -> None:
    item = pin(tmp_path, HEADER + page() + tail)
    rows = list(source(tmp_path).iter_outcomes(item))
    assert len(rows) == 2
    assert rows[0].status == "record"
    assert rows[1].status == "failed" and rows[1].terminal
    assert rows[1].reason == "malformed_xml"
    assert rows[1].ordinal == 2 and rows[1].scope == scope
    assert rows[1].page_id == page_id
    with pytest.raises(SourceFormatError, match="malformed_xml"):
        list(source(tmp_path).iter_revisions(item.snapshot))


@pytest.mark.parametrize(
    "header,reason",
    [
        (HEADER.replace("enwiki", "dewiki"), "wiki_mismatch"),
        (HEADER.replace('xml:lang="en"', 'xml:lang="de"'), "language_mismatch"),
        (HEADER.replace("https://en.wikipedia.org", "https://example.org"), "site_mismatch"),
        (HEADER.replace("export-0.11", "export-9.99"), "xml_namespace"),
        (HEADER.replace('version="0.11"', 'version="0.10"'), "xml_version"),
        (
            '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/" version="0.11" xml:lang="en">',
            "missing_siteinfo",
        ),
    ],
)
def test_header_identity_is_verified(tmp_path: Path, header: str, reason: str) -> None:
    result = next(source(tmp_path).iter_outcomes(pin(tmp_path, header + page() + FOOTER)))
    assert result.reason == reason and result.terminal and result.scope == "stream"


def test_non_namespaced_fixtures_require_explicit_opt_in(tmp_path: Path) -> None:
    xml = HEADER.replace(' xmlns="http://www.mediawiki.org/xml/export-0.11/"', "") + page() + FOOTER
    item = pin(tmp_path, xml)
    assert next(source(tmp_path).iter_outcomes(item)).reason == "xml_namespace"
    assert next(source(tmp_path, XmlReadPolicy(allow_no_namespace=True)).iter_outcomes(item)).record


@pytest.mark.parametrize(
    "xml,reason",
    [
        ('<!DOCTYPE mediawiki [<!ENTITY x "bomb">]>' + HEADER + FOOTER, "forbidden_dtd"),
        (
            '<!DOCTYPE mediawiki SYSTEM "http://example.invalid/dtd">' + HEADER + FOOTER,
            "forbidden_dtd",
        ),
        ((HEADER + FOOTER).encode("utf-16"), "xml_encoding"),
        (HEADER + page(text_tag="<text><nested>bad</nested></text>") + FOOTER, "nested_field"),
    ],
)
def test_no_entities_external_io_or_unsupported_encoding(
    tmp_path: Path,
    xml: str | bytes,
    reason: str,
) -> None:
    results = list(source(tmp_path).iter_outcomes(pin(tmp_path, xml)))
    assert results[-1].terminal and results[-1].reason == reason


def test_text_limit_fails_one_page_without_losing_next_page(tmp_path: Path) -> None:
    xml = HEADER + page(text="x" * 1024) + page(2, text="ok") + FOOTER
    policy = XmlReadPolicy(max_text_bytes=16, read_chunk_bytes=64)
    results = list(source(tmp_path, policy).iter_outcomes(pin(tmp_path, xml)))
    assert [row.reason for row in results] == ["text_too_large", None]
    assert results[1].record is not None and results[1].record.text == "ok"


def test_record_metadata_depth_and_unfinished_token_limits(tmp_path: Path) -> None:
    record_policy = XmlReadPolicy(max_record_bytes=512, max_text_bytes=256, read_chunk_bytes=64)
    body = page(text="x" * 256)
    row = next(source(tmp_path, record_policy).iter_outcomes(pin(tmp_path, HEADER + body + FOOTER)))
    assert row.reason == "record_too_large"
    metadata = page(title="x" * 256)
    row = next(
        source(tmp_path, XmlReadPolicy(max_metadata_bytes=128)).iter_outcomes(
            pin(tmp_path, HEADER + metadata + FOOTER)
        )
    )
    assert row.reason == "metadata_too_large"
    nesting = HEADER + "<page>" + "<unknown>" * 20 + "</unknown>" * 20 + "</page>" + FOOTER
    row = next(source(tmp_path, XmlReadPolicy(max_depth=8)).iter_outcomes(pin(tmp_path, nesting)))
    assert row.terminal and row.reason == "xml_depth_limit"
    unclosed = HEADER + '<page value="' + "x" * 1024
    row = next(
        source(tmp_path, XmlReadPolicy(max_xml_token_bytes=256, read_chunk_bytes=64)).iter_outcomes(
            pin(tmp_path, unclosed)
        )
    )
    assert row.terminal and row.reason == "xml_token_limit"


def test_concatenated_multistream_decodes_as_one_document(tmp_path: Path) -> None:
    bodies = [page(1), page(2, title="東京"), page(3)]
    pieces = [(HEADER + bodies[0] + bodies[1]).encode(), bodies[2].encode(), FOOTER.encode()]
    path = tmp_path / "source.xml.bz2"
    path.write_bytes(b"".join(bz2.compress(piece) for piece in pieces))
    item = inventory_files(
        tmp_path,
        [path.name],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name="multi",
    ).files[0]
    rows = list(source(tmp_path, XmlReadPolicy(read_chunk_bytes=64)).iter_outcomes(item))
    assert [row.page_id for row in rows] == [1, 2, 3]
    assert all(row.record is not None for row in rows)
    # The second stream contains a complete page but lacks the mediawiki wrapper.
    fragment = pin(tmp_path, pieces[1], compressed=True)
    failed = next(source(tmp_path).iter_outcomes(fragment))
    assert failed.terminal and failed.reason == "xml_root"


@pytest.mark.parametrize("suffix", [b"garbage", b"BZh9truncated"])
def test_corrupt_trailing_bzip2_stream_is_not_silently_ignored(
    tmp_path: Path, suffix: bytes
) -> None:
    path = tmp_path / "source.xml.bz2"
    path.write_bytes(bz2.compress((HEADER + page() + FOOTER).encode()) + suffix)
    item = inventory_files(
        tmp_path,
        [path.name],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name="corrupt",
    ).files[0]
    rows = list(source(tmp_path).iter_outcomes(item))
    assert rows[0].status == "record"
    assert rows[-1].terminal and rows[-1].reason == "compressed_stream_error"


def test_expected_count_and_total_decompressed_limit_cannot_claim_completion(
    tmp_path: Path,
) -> None:
    item = pin(tmp_path, HEADER + page() + FOOTER, count=2, compressed=True)
    rows = list(source(tmp_path).iter_outcomes(item))
    assert rows[-1].reason == "page_count_mismatch" and rows[-1].scope == "stream"
    limited = source(tmp_path, XmlReadPolicy(max_total_decompressed_bytes=512, read_chunk_bytes=64))
    rows = list(limited.iter_outcomes(item))
    assert rows[-1].terminal and rows[-1].reason == "decompressed_limit"


def test_initial_checksum_and_midstream_mutation_are_detected(tmp_path: Path) -> None:
    item = pin(tmp_path, HEADER + page() + page(2) + FOOTER)
    path = tmp_path / item.snapshot.dump.path
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"definition", b"DEFINITION"))
    with pytest.raises(SourceFormatError, match="checksum"):
        next(source(tmp_path).iter_outcomes(item))
    path.write_bytes(raw)
    stream = source(tmp_path, XmlReadPolicy(read_chunk_bytes=64)).iter_outcomes(item)
    assert next(stream).status == "record"
    path.write_bytes(raw.replace(b"definition", b"DEFINITION"))
    rest = list(stream)
    assert rest[-1].terminal and rest[-1].reason == "source_changed"


@pytest.mark.parametrize("compressed", [False, True], ids=["xml", "bzip2"])
@pytest.mark.parametrize("read_chunk_bytes", [64, 64 * 1024], ids=["small-feed", "queued-pages"])
@pytest.mark.parametrize("mutate", [False, True], ids=["unchanged", "consumed-bytes-changed"])
def test_completion_rechecks_consumed_bytes_without_timestamp_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compressed: bool,
    read_chunk_bytes: int,
    mutate: bool,
) -> None:
    item = pin(tmp_path, HEADER + page() + page(2) + FOOTER, compressed=compressed)
    path = tmp_path / item.snapshot.dump.path
    raw = path.read_bytes()
    initial_stat = path.stat()
    original_signature = inventory.file_signature

    def unchanged_timestamps(stream: BinaryIO) -> tuple[int, int, int, int, int]:
        device, inode, size, _, _ = original_signature(stream)
        return device, inode, size, initial_stat.st_mtime_ns, initial_stat.st_ctime_ns

    # Nanosecond units do not guarantee nanosecond timestamp resolution. Keep
    # real inode/size checks, but make this regression independent of the host's
    # clock, filesystem and how quickly the test rewrites the file.
    monkeypatch.setattr(inventory, "file_signature", unchanged_timestamps)
    monkeypatch.setattr(xml_reader, "file_signature", unchanged_timestamps)
    outcomes = source(tmp_path, XmlReadPolicy(read_chunk_bytes=read_chunk_bytes)).iter_outcomes(
        item
    )
    first = next(outcomes)
    assert first.status == "record" and first.page_id == 1
    if mutate:
        # These bytes have already reached the parser/decompressor. Disabling
        # Python buffering alone cannot detect a rewrite behind its read cursor.
        changed = b"X" + raw[1:] if compressed else raw.replace(b"definition", b"DEFINITION", 1)
        assert len(changed) == len(raw)
        assert hashlib.sha256(changed).hexdigest() != item.snapshot.dump.sha256
        path.write_bytes(changed)
    rest = list(outcomes)
    assert [row.page_id for row in rest if row.status == "record"] == [2]
    if mutate:
        assert len(rest) == 2
        assert rest[-1].status == "failed" and rest[-1].terminal
        assert rest[-1].scope == "stream" and rest[-1].reason == "source_changed"
    else:
        assert len(rest) == 1 and not rest[-1].terminal


def test_empty_valid_document_has_no_phantom_page(tmp_path: Path) -> None:
    assert list(source(tmp_path).iter_outcomes(pin(tmp_path, HEADER + FOOTER, count=0))) == []


def test_self_closing_invalid_page_reference_excludes_parent_closing_tag(tmp_path: Path) -> None:
    raw = (HEADER + "<page/>" + FOOTER).encode()
    row = next(source(tmp_path).iter_outcomes(pin(tmp_path, raw)))
    assert row.status == "failed" and row.reason == "invalid_page_identity"
    assert raw[row.source_ref.decompressed_start : row.source_ref.decompressed_end] == b"<page/>"


def test_page_attribute_limit_counts_the_known_partial_page(tmp_path: Path) -> None:
    body = page() + '<page attribute="' + "x" * 600 + '"/>'
    policy = XmlReadPolicy(max_attribute_bytes=512)
    rows = list(source(tmp_path, policy).iter_outcomes(pin(tmp_path, HEADER + body + FOOTER)))
    assert rows[0].status == "record"
    assert rows[1].terminal and rows[1].reason == "xml_attribute_limit"
    assert rows[1].scope == "page" and rows[1].ordinal == 2
    assert rows[1].source_ref.page_ordinal == 2


@pytest.mark.parametrize("body", ["<unknown/>", "unexpected text", "<page><page/></page>"])
def test_unsupported_structure_cannot_hide_uncounted_pages(tmp_path: Path, body: str) -> None:
    rows = list(source(tmp_path).iter_outcomes(pin(tmp_path, HEADER + body + FOOTER)))
    assert rows[-1].terminal and rows[-1].reason == "xml_structure"


def test_reader_memory_is_bounded_by_page_and_feed_not_page_count(tmp_path: Path) -> None:
    path = tmp_path / "source.xml"
    with path.open("w") as stream:
        stream.write(HEADER)
        for number in range(1, 5001):
            stream.write(page(number, text="bounded text " * 20))
        stream.write(FOOTER)
    item = inventory_files(
        tmp_path,
        [path.name],
        wiki="enwiki",
        language="en",
        base_url="https://en.wikipedia.org",
        name="memory",
    ).files[0]
    tracemalloc.start()
    try:
        count = sum(1 for row in source(tmp_path).iter_outcomes(item) if row.status == "record")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert count == 5000
    assert peak < 6 * 1024 * 1024  # No root tree, page list, or whole-file text retained.
