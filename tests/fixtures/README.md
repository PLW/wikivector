# Phase 0 fixtures

All three groups are bundled and available offline. `manifest.json` is the
inventory: every fixture payload has a SHA-256 digest, byte size, group and
provenance. Normal tests verify these files without retrieving models or pages.

| Group | Files | Intended use |
|---|---|---|
| `hand_authored` | Two wikitext inputs and `expected.json` | Future exact parser assertions for headings, Unicode, displayed links, math, a table, references, a comment and an unsupported template |
| `wikipedia` | Four complete revision-pinned main-slot wikitext files | Future parser and source-provenance integration, with both related material and a harbor control |
| `vector_oracle` | `vectors/oracle.json` | Arithmetic selection cases with independent expected union membership, inclusive boundaries, per-query thresholds and an empty result |

The Phase 0 tests check fixture integrity and oracle self-consistency. They do
not implement or qualify the future parser, production encoder or selector.
`hand_authored/expected.json` states the intended parser behavior for later
implementation; in particular, an unknown template must remain visible in a
diagnostic rather than disappear silently.

`tests/fakes.py` contains a hash-based deterministic encoder. It demonstrates
array shape, stable IDs/order and plumbing. Its vectors do **not** model semantic
similarity and cannot measure recall or relevance.

## Verify or restore

From the repository root:

```bash
python scripts/fetch_wikipedia_fixtures.py --verify-only
```

If a Wikipedia file is missing, the following explicit online command restores
it using the revision IDs already recorded in the manifest:

```bash
python scripts/fetch_wikipedia_fixtures.py
```

Use `--repair` to replace a corrupt Wikipedia file with its verified pinned
source. Authored fixtures are never overwritten by this script. Downloaded bytes
must match the existing manifest digest before publication. The script never
updates a snapshot to the latest revision. A new snapshot is a separately
reviewed fixture change, including provenance and checksum updates.

## Attribution and license

The original project-authored fixtures are provided under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The four files below contain unmodified English Wikipedia main-slot wikitext,
encoded as UTF-8 exactly as returned by the MediaWiki revisions API, with no
extra trailing newline. Wikipedia contributors authored this material. It is
redistributed under the
[Creative Commons Attribution-ShareAlike 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/).
The main-slot files refer to media and templates; those external resources are
not bundled or rendered here. Referenced media have their own licenses.

| Article and attribution | Exact source revision | Contributor history |
|---|---|---|
| Wikipedia contributors, *Transformer (deep learning)* | [1386435542](https://en.wikipedia.org/w/index.php?oldid=1386435542) | [History](https://en.wikipedia.org/w/index.php?title=Transformer_%28deep_learning%29&action=history) |
| Wikipedia contributors, *Large language model* | [1388418533](https://en.wikipedia.org/w/index.php?oldid=1388418533) | [History](https://en.wikipedia.org/w/index.php?title=Large_language_model&action=history) |
| Wikipedia contributors, *Vector space* | [1386235292](https://en.wikipedia.org/w/index.php?oldid=1386235292) | [History](https://en.wikipedia.org/w/index.php?title=Vector_space&action=history) |
| Wikipedia contributors, *Harbor* | [1387817309](https://en.wikipedia.org/w/index.php?oldid=1387817309) | [History](https://en.wikipedia.org/w/index.php?title=Harbor&action=history) |

The manifest also retains exact page IDs, revision timestamps, retrieval time,
source URLs, license links and modification statements. Preserve this
attribution when redistributing the snapshots or derived fixtures.
