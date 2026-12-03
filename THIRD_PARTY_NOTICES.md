# Third-party content and dependencies

Original project code is licensed under the MIT license in `LICENSE`.
Original hand-authored fixture data is provided under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), as recorded in
`tests/fixtures/manifest.json`.
The additional synthetic Phase 2 wikitext and review examples in
`examples/phase2/` are project-authored MIT fixtures; their source JSONL records
preserve that attribution explicitly.

The four complete Wikipedia wikitext snapshots in `tests/fixtures/wikipedia/`
are attributed to Wikipedia contributors and retain their
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.
`tests/fixtures/README.md` and `tests/fixtures/manifest.json` identify each
article's exact revision, permanent source URL, contributor history, license,
retrieval timestamp and checksum. Those notices accompany redistribution of
the fixture data. Referenced images, templates and other external resources
are not bundled.

The Phase 5 smoke corpus is prepared by an explicit download rather than bundled
as additional article text. `configs/phase5-smoke-sources.json` pins all 24 page
IDs, revision IDs, permalinks, content checksums, contributor attribution, history
links and CC BY-SA 4.0 notices. The source JSONL and immutable workflow release
retain those notices alongside the complete unmodified main-slot wikitext.
The controlled Phase 5 definition examples are project-authored CC0 fixtures;
their JSONL attribution distinguishes them from Wikipedia content.

Python dependencies and container images retain their respective licenses.
The supplied source archive contains neither dependency wheels nor model
weights. `requirements.lock` identifies the Python dependencies and verified
distribution hashes; `deploy/images.lock.json` identifies the container bases.
The optional encoder download is the pinned `intfloat/e5-base-v2` snapshot
identified in `configs/base.yaml` and linked to its upstream model card in
the main README.
