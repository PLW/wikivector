#!/usr/bin/env python3
"""Exercise the QA review UI in Chromium using synthetic, local-only source data.

Install experiments/lecture_qa/requirements-review-browser.txt and run
``python -m playwright install --with-deps chromium --only-shell`` first.
No teacher, model, credentials, production artifacts, or remote site is used.
"""

from __future__ import annotations

import argparse
import copy
import csv
import functools
import json
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
METRICS = ("correctness_0_2", "support_0_2", "clarity_0_2", "usefulness_0_2")
ATTACK_NOTE = '</script><img id="injected-note" src=x onerror="window.__reviewInjected=1">'


def fixture(directory: Path, *, custom_rubric: bool = False) -> dict:
    """Write a verified packet with no dependence on pytest or a generated corpus."""
    from experiments.lecture_qa import generation_review as review
    from experiments.lecture_qa.common import file_sha256, fingerprint, write_bytes, write_json

    rubric = review._load_rubric(review.RUBRIC)
    rubric["purpose"] = "Synthetic browser regression fixture, not training or evaluation data."
    if custom_rubric:
        rubric["source_suitability"] = ["suitable", "unusable"]
        rubric["dispositions"] = ["edit", "reject"]
    topics = [
        (
            "Neural network representations",
            "A neural network transforms an input through layers of learned weights. "
            "A hidden layer combines values from the preceding layer and applies an activation "
            "function. During training, gradients describe how a small change in a parameter "
            "would change the loss. An optimizer uses these gradients to update the parameters.\n\n"
            "This passage describes the distinction between using a trained network for "
            "inference and changing its parameters during training. At inference time, "
            "the existing weights are used to compute an output from an input.",
            "What is the difference between inference and training in this neural network?",
            "Inference uses the existing weights to compute an output. Training updates "
            "the weights using gradients and an optimizer to change the loss.",
            "At inference time, the existing weights are used to compute an output from an input.",
        ),
        (
            "Regularization and generalization",
            "Regularization changes the training objective or procedure to discourage "
            "particular solutions. A weight penalty adds a term to the objective that depends "
            "on the weights. The validation set can help compare settings, while a held-out "
            "test set is reserved for the final evaluation.",
            "Does regularization guarantee that the smallest validation error will generalize?",
            "The passage motivates regularization, but it does not establish such a guarantee.",
            "The validation set can help compare settings, while a held-out test set is reserved for the final evaluation.",
        ),
        (
            "Evidence and unsupported claims",
            "A source passage can support a definition while leaving other claims unresolved. "
            "A correct quotation alone does not establish that every statement in an answer "
            "follows from that quotation.",
            "Does including a quotation prove that every answer claim is supported?",
            "No. The claims still need to be checked against the actual evidence.",
            "A correct quotation alone does not establish that every statement in an answer follows from that quotation.",
        ),
    ]
    sources, proposals = [], []
    for index, (title, text, question, answer, quote) in enumerate(topics):
        source_id, proposal_id = f"synthetic-source-{index}", f"synthetic-qa-{index}"
        sources.append(
            {
                "source_id": source_id,
                "title": title,
                "text": text,
                "status": "completed",
                "proposal_count": 1,
                "proposal_ids": [proposal_id],
                "automatic_errors": [],
                "raw_output_text": "",
            }
        )
        proposals.append(
            {
                "proposal_id": proposal_id,
                "source_id": source_id,
                "ordinal": 1,
                "question": question,
                "answer": answer,
                "category": "explanation",
                "evidence_quotes": [quote],
                "automatic_valid": True,
                "automatic_errors": [],
            }
        )
    sources.append(
        {
            "source_id": "synthetic-source-zero",
            "title": "An incomplete source fragment",
            "text": "This fragment names a topic but provides no explanation or evidence.",
            "status": "zero_output",
            "proposal_count": 0,
            "proposal_ids": [],
            "automatic_errors": [],
            "raw_output_text": "",
        }
    )
    packet = {
        "version": "lecture-qa-browser-check.v1",
        "title": "Training QA review sample",
        "generation_identity": fingerprint({"synthetic": "generation"}),
        "generation_complete": False,
        "bank_identity": fingerprint({"synthetic": "bank"}),
        "rubric": rubric,
        "sources": sources,
        "proposals": proposals,
        "counts": {"sources_total": 4, "proposals_total": 3, "automatic_valid": 3},
        "usage": {},
        "latency": {},
        "scope": rubric["purpose"],
        "source_scope": "Synthetic passages created only for browser checks.",
    }
    packet["identity"] = fingerprint(packet)
    write_json(directory / "packet.json", packet)
    write_json(directory / "rubric.json", rubric)
    write_bytes(directory / "index.html", review._html(packet).encode())
    write_bytes(
        directory / "sources.csv",
        review._csv_bytes(sources, review.SOURCE_FIXED, review.SOURCE_EDITABLE),
    )
    write_bytes(
        directory / "qa.csv", review._csv_bytes(proposals, review.QA_FIXED, review.QA_EDITABLE)
    )
    write_json(
        directory / "manifest.json",
        {
            "identity": packet["identity"],
            "files": {
                name: file_sha256(directory / name)
                for name in ("packet.json", "rubric.json", "index.html")
            },
        },
    )
    return packet


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


@contextmanager
def serve(directory: Path):
    handler = functools.partial(QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def checked(report: dict, name: str, condition: bool) -> None:
    report["checks"].append({"name": name, "passed": bool(condition)})
    if not condition:
        raise AssertionError(name)
    print(f"PASS: {name}", flush=True)


def score(page, values: tuple[str, str, str, str]) -> None:
    for metric, value in zip(METRICS, values, strict=True):
        page.locator(f'label.score-choice:has(input[id="score-{metric}-{value}"])').click()


def download(page, path: Path) -> dict:
    with page.expect_download(timeout=10000) as event:
        page.locator("#download-review").click()
    event.value.save_as(path)
    return json.loads(path.read_text(encoding="utf-8"))


def no_overflow(page) -> bool:
    return page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")


def browser_checks(output: Path, packet: dict, origin: str, report: dict) -> None:
    from playwright.sync_api import expect, sync_playwright

    from experiments.lecture_qa.review_import import import_browser_review

    page_errors, external_requests = [], []

    def configure(context):
        def route(request):
            if request.request.url.startswith((origin + "/", "blob:" + origin + "/", "data:")):
                request.continue_()
            else:
                external_requests.append(request.request.url)
                request.abort()

        context.route("**/*", route)
        context.on(
            "page", lambda page: page.on("pageerror", lambda error: page_errors.append(str(error)))
        )

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        report["browser_version"] = browser.version
        context = browser.new_context(
            viewport={"width": 1440, "height": 1100}, accept_downloads=True
        )
        configure(context)
        page = context.new_page()
        page.set_default_timeout(5000)
        page.on("dialog", lambda dialog: dialog.accept())
        try:
            page.goto(origin + "/packet/index.html")
            expect(page.locator("#workspace")).to_be_visible()
            checked(
                report,
                "all four scores start unreviewed",
                all(
                    page.locator(f'input[name="{metric}"]:checked').input_value() == ""
                    for metric in METRICS
                ),
            )
            checked(
                report,
                "accept requires explicit judgments",
                page.locator("#accept-next").is_disabled(),
            )

            page.locator("#source-suitability").select_option("suitable")
            score(page, ("2", "2", "2", "1"))
            page.locator("#no-issues").click()
            expect(page.locator("#accept-next")).to_be_enabled()
            page.locator("#accept-next").click()
            checked(
                report,
                "accept and next advances to a fresh example",
                page.locator("#jump-item").input_value() == "1"
                and page.locator("#qa-disposition").input_value() == "",
            )

            page.locator("#source-suitability").select_option("needs_context")
            score(page, ("0", "1", "2", "1"))
            page.locator("#qa-disposition").select_option("edit")
            checked(
                report,
                "edit needs explanatory notes",
                page.locator("#download-review").is_disabled(),
            )
            page.locator("#qa-notes").fill(
                "Clarify the assumptions and the limits of the supplied evidence."
            )
            expect(page.locator("#download-review")).to_be_enabled()
            page.locator("#next-item").click()

            page.locator("#source-suitability").select_option("suitable")
            score(page, ("1", "0", "2", "0"))
            page.locator("#qa-disposition").select_option("reject")
            checked(
                report,
                "reject needs explanatory notes",
                page.locator("#download-review").is_disabled(),
            )
            page.locator("#qa-notes").fill(
                "Synthetic rejection used to check the recorded disposition."
            )
            page.locator("#next-item").click()
            checked(
                report,
                "zero-output source has no invented score controls",
                page.locator("#question-panel input[type=radio]").count() == 0
                and page.locator("#source-zero-output").is_visible(),
            )
            page.locator("#source-suitability").select_option("unusable")
            page.locator("#source-zero-output").select_option("appropriate")
            checked(
                report,
                "source-only judgment completes the packet",
                page.locator("#next-unreviewed").is_disabled(),
            )

            page.reload()
            expect(page.locator("#file-message")).to_contain_text("Restored your draft")
            page.locator("#jump-item").select_option("1")
            checked(
                report,
                "reload restores zero score and edit decision",
                page.locator("#score-correctness_0_2-0").is_checked()
                and page.locator("#qa-disposition").input_value() == "edit",
            )

            page.locator("#jump-item").select_option("0")
            page.evaluate("window.scrollTo(0, 0)")
            checked(report, "desktop layout has no horizontal overflow", no_overflow(page))
            page.screenshot(path=str(output / "desktop.png"), full_page=True)
            page.set_viewport_size({"width": 390, "height": 844})
            page.evaluate("window.scrollTo(0, 0)")
            checked(report, "mobile layout has no horizontal overflow", no_overflow(page))
            page.screenshot(path=str(output / "mobile.png"), full_page=True)
            page.set_viewport_size({"width": 1440, "height": 1100})

            exported = download(page, output / "browser-review.json")
            checked(
                report,
                "download binds all source and QA identifiers",
                exported["packet_identity"] == packet["identity"]
                and len(exported["sources"]) == 4
                and len(exported["qa"]) == 3,
            )
            wrong = copy.deepcopy(exported)
            wrong["packet_identity"] = "0" * 64
            wrong_path = output / "wrong-packet.json"
            wrong_path.write_text(json.dumps(wrong), encoding="utf-8")
            page.locator("#jump-item").select_option("1")
            original_notes = page.locator("#qa-notes").input_value()
            page.locator("#review-file").set_input_files(wrong_path)
            expect(page.locator("#file-message")).to_contain_text("different packet")
            preserved = download(page, output / "after-wrong-packet.json")
            checked(
                report,
                "wrong-packet load preserves current judgments",
                page.locator("#qa-notes").input_value() == original_notes
                and page.locator("#score-correctness_0_2-0").is_checked()
                and preserved == exported,
            )

            loaded = copy.deepcopy(exported)
            loaded["qa"][1]["notes"] = ATTACK_NOTE
            loaded_path = output / "notes-review.json"
            loaded_path.write_text(json.dumps(loaded), encoding="utf-8")
            page.locator("#review-file").set_input_files(loaded_path)
            expect(page.locator("#file-message")).to_contain_text("Loaded the review file")
            checked(
                report,
                "imported markup stays inert textarea text",
                page.locator("#qa-notes").input_value() == ATTACK_NOTE
                and page.locator("#injected-note").count() == 0
                and page.evaluate("window.__reviewInjected === undefined"),
            )
            final_path = output / "final-browser-review.json"
            final_export = download(page, final_path)
            imported = import_browser_review(
                output / "packet", final_path, output=output / "imported"
            )
            with Path(imported["qa_csv"]).open(encoding="utf-8", newline="") as stream:
                rows = {row["proposal_id"]: row for row in csv.DictReader(stream)}
            checked(
                report,
                "browser download round-trips through CSV import",
                imported["review_complete"]
                and imported["counts"]["accepted"]
                == imported["counts"]["edit"]
                == imported["counts"]["rejected"]
                == 1
                and rows["synthetic-qa-1"]["correctness_0_2"] == "0"
                and rows["synthetic-qa-1"]["notes"] == ATTACK_NOTE
                and final_export["qa"][1]["notes"] == ATTACK_NOTE,
            )

            custom_page = context.new_page()
            custom_page.set_default_timeout(5000)
            custom_page.goto(origin + "/custom-packet/index.html")
            expect(custom_page.locator("#workspace")).to_be_visible()
            source_choices = custom_page.locator("#source-suitability option").evaluate_all(
                "nodes => nodes.map(node => node.value)"
            )
            disposition_choices = custom_page.locator("#qa-disposition option").evaluate_all(
                "nodes => nodes.map(node => node.value)"
            )
            custom_page.locator("#source-suitability").select_option("suitable")
            score(custom_page, ("2", "2", "2", "2"))
            custom_page.locator("#no-issues").click()
            accept = custom_page.locator("#accept-next")
            checked(
                report,
                "custom rubric controls available decisions",
                "needs_context" not in source_choices
                and "accept" not in disposition_choices
                and (accept.count() == 0 or accept.is_disabled()),
            )
            custom_page.close()

            isolated = browser.new_context(
                viewport={"width": 1100, "height": 900}, accept_downloads=True
            )
            configure(isolated)
            isolated.add_init_script(
                "Object.defineProperty(window, 'localStorage', {get() { throw new DOMException('Storage denied for this test', 'SecurityError'); }});"
            )
            no_storage = isolated.new_page()
            no_storage.set_default_timeout(5000)
            no_storage.goto(origin + "/packet/index.html")
            expect(no_storage.locator("#storage-warning")).to_be_visible()
            score(no_storage, ("0", "1", "2", "1"))
            without_storage = download(no_storage, output / "without-storage.json")
            checked(
                report,
                "blocked localStorage still permits portable draft download",
                without_storage["qa"][0]["correctness_0_2"] == "0"
                and without_storage["qa"][0]["disposition"] == "",
            )
            isolated.close()
            checked(report, "no uncaught browser errors", not page_errors)
            checked(report, "no remote requests from review page", not external_requests)
            report["import_counts"] = imported["counts"]
        except Exception:
            try:
                page.screenshot(path=str(output / "failure.png"), full_page=True, timeout=5000)
            except Exception as error:
                report["failure_screenshot_error"] = str(error)
            raise
        finally:
            report["page_errors"] = page_errors
            report["external_requests"] = external_requests
            browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPOSITORY / "reports/qa-review-browser")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # The experiments package lives alongside src, and is intentionally not a
    # serving dependency. This script can run with only PYTHONPATH=src.
    sys.path.insert(0, str(REPOSITORY))
    report = {"operation": "check-qa-review-browser", "checks": [], "status": "running"}
    started = time.monotonic()
    try:
        packet = fixture(output / "packet")
        fixture(output / "custom-packet", custom_rubric=True)
        with serve(output) as origin:
            browser_checks(output, packet, origin, report)
        report["status"] = "passed"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        print(report["error"], file=sys.stderr)
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"QA review browser checks: {report['status']} ({len(report['checks'])} checks)")
    print(f"Report: {output / 'report.json'}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
