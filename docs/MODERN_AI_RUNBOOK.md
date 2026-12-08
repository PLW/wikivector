# Run the 19-shard modern AI extraction campaign

This is the operator sequence for the existing A10 deployment. It uses the
checked-in `wikivector campaign` coordinator and the host wrapper
[`scripts/modern_ai_runbook.sh`](../scripts/modern_ai_runbook.sh). Run one explicit
step at a time until the first-shard measurements are satisfactory, then resume
the same campaign across the remaining archives.

The campaign prepares **40 independent query vectors in seven reporting groups**.
The [query specification](MODERN_AI_QUERY_SPEC.md) and
[CSV query bank](modern-ai-query-bank-v1.csv) preserve the agreed text and order.
No production cutoff is embedded in the plan or wrapper. Inventory, query
preparation, scoring, and ingestion can run before a threshold is chosen.

The coordinator provides two retention modes over the same pinned source and
passage definitions. Both process bounded batches with one GPU encoder and an
ordered publication writer. PostgreSQL, Qdrant, HTTP services, migrations, and
API activation are not required for this campaign.

| Command | When selection runs | Durable passage payload |
|---|---|---|
| `run --threshold 0.82` | After each archive batch commits | All candidates, plus the selected export |
| `run-stream --threshold 0.82` | Immediately after each encoder microbatch, before publication | Selected text, traceability, vectors and scores only |
| `select-committed --shard first --threshold 0.82` | On already saved archive vectors | A frozen partial selection; existing archive remains intact |

**The recommended new pipeline first runs a standalone title/lead regex screen,
then runs passage extraction and selection on its reduced article corpus.**
This is the user's requested source-admission change; the 40 query vectors stay
unchanged. Existing `select-committed` exports remain useful as a separate corpus
and a comparison source. The numbered full-archive workflow later in this
document remains available when retaining all candidates for future threshold
experiments is the priority. Do not interleave ingestion modes on the same shard.

## Recommended: screen articles before starting the GPU stage

The [screening specification](MODERN_AI_SCREENING.md) explains the 45-rule
policy, configurable article-quality minimums, provenance and recall audit.
The recommended v2 policy requires an actual regex match, at least 150 words of
article prose, a nonempty lead and no observed article stub tag. Byte and
sentence minimums are configurable but initially disabled. This prepass reads
the 19 compressed archives on CPU and writes admitted articles' full wikitext
and original source identities to a separate reduced corpus. It does not load
the encoder or require prepared query vectors.

Stop the old foreground run with Ctrl-C once and wait for it to exit, keeping all
mounted artifacts. Then update and rebuild on the A10 host:

```bash
cd ~/dev/wikivector
git status --short --branch
git fetch origin
git switch main
git pull --ff-only origin main
make WV_TARGET=a10 dev-build
```

Preserve local edits if Git reports a conflict. Keep the existing pinned plan;
the screen policy is a separate, versioned input. With the original inventory
already present, start a bounded **CPU-only** pilot:

```bash
export WV_CAMPAIGN_SCREENING_POLICY="$PWD/configs/modern-ai-screening-v2.json"
WV_CAMPAIGN_SCREEN_PILOT="$HOME/modern-ai-screen-pilot-$(date -u +%Y%m%dT%H%M%SZ).json"
bash scripts/modern_ai_runbook.sh screen \
  --screening-policy "$WV_CAMPAIGN_SCREENING_POLICY" \
  --cpu-workers auto --shard first --max-batches 2 \
  >"$WV_CAMPAIGN_SCREEN_PILOT"
python3 -m json.tool "$WV_CAMPAIGN_SCREEN_PILOT"
```

This deliberately pauses after at most two **new screening batches**. It is not
the GPU pipeline's 64-record batch bound: screen batches target 4,096 source
outcomes and 16 MiB of admitted article payload, with a single reader-bounded
article preserved intact if it exceeds the target part size. A one-shard screen
uses one process because the bzip2/XML stream is sequential. The all-shard pass
can process independent compressed files concurrently, using at most the smaller
of the resolved CPU count and the number of requested shards.

Inspect `admission_fraction`, `counts.eligible_records`,
`counts.candidate_articles`, `counts.rejected_articles`, `counts.unknown_leads`
and `counts.failed_outcomes`, together with `regex_admitted_articles` and
`decision_counts`. The admission fraction uses **eligible articles** as its
denominator. The new v2 campaign policy rejects uncertainty without a match;
the original v1 policy retained it. A quality failure can also reject an article
that matched the title/lead rules. Every enabled quality minimum is required.
The pilot's ratio describes only its examined prefix; it is not a whole-Wikipedia
retention forecast or a topical-recall measurement.

Inspect saved evidence before starting the full pass:

```bash
WV_CAMPAIGN_PILOT_CORPUS="$(python3 - "$WV_CAMPAIGN_SCREEN_PILOT" <<'PY'
import json
import sys

with open(sys.argv[1], encoding='utf-8') as source:
    print(json.load(source)['output'])
PY
)"
bash scripts/modern_ai_runbook.sh screen-diagnostics \
  --screened-corpus "$WV_CAMPAIGN_PILOT_CORPUS" \
  --shard first --max-batches 2 --examples-per-reason 3
```

This reads the first two committed screening batches and verifies their saved
payloads. It works on a partial pilot and does not rescan compressed XML or load
an encoder. It reports unknown-lead reasons, regex-admission examples and
rejection examples. Primary decision counts are exact for the inspected batches;
rejected article examples come from the retained audit sample. To inspect the
old pilot, pass its original `output` path to `--screened-corpus` instead. The
command defaults to 16 batches when the bound is omitted.

The original v1 files and decisions remain readable. A v2 policy produces a
separate corpus identity; it does not reinterpret the 522 unknown-only admissions
in the original pilot. Copy the v2 JSON to a new policy file when experimenting
with thresholds. A word floor of zero disables the word test; a byte floor of
1,024 and a word floor of 150 requires both. The sentence floor is approximate
and is disabled initially to avoid making prose style an unnecessary gate.

After reviewing the new pilot, complete the screen across the pinned inventory
with the same policy. Accepted
screening batches are reused:

```bash
WV_CAMPAIGN_SCREEN_REPORT="$HOME/modern-ai-screen-$(date -u +%Y%m%dT%H%M%SZ).json"
bash scripts/modern_ai_runbook.sh screen \
  --screening-policy "$WV_CAMPAIGN_SCREENING_POLICY" --cpu-workers auto \
  >"$WV_CAMPAIGN_SCREEN_REPORT"
python3 -m json.tool "$WV_CAMPAIGN_SCREEN_REPORT"
WV_CAMPAIGN_SCREENED_CORPUS="$(python3 - "$WV_CAMPAIGN_SCREEN_REPORT" <<'PY'
import json
import sys

with open(sys.argv[1], encoding='utf-8') as source:
    result = json.load(source)
if not result['screening_complete_for_requested_shards']:
    raise SystemExit('Screening is paused; finish the requested shards before embedding.')
print(result['output'])
PY
)"
```

Actual command echoes and progress go to stderr; the redirected stdout is the
CLI result JSON. `output` is a **container path** under the mounted artifact
root, such as `/data/artifacts/.../screened/<identity>`; pass it unchanged to the
next command. No manual digest transcription or host-path translation is needed.
Keep the host report so the same path can be recovered in a later shell.

Each completed screen shard has `shards/<id>/manifest.json`, with immutable
candidate-parts references, full source counts, overlapping `rule_counts` and a
`rejected_sample` artifact reference. The default sample retains the 64
lowest-hash rejections per shard, with source identity, inspected lead
and decision evidence. It does not copy rejected article bodies; use the source
reference to inspect body content when auditing missed passages. The sample
count per shard and total rejected counts support a stratified audit. Completion
of the read pass does not erase `failed_outcomes` or `incomplete_files`; check
the manifests' `source_complete` field before claiming complete source coverage.
For a linked, offline article browser, use [Inspect screened articles as HTML](#inspect-screened-articles-as-html)
below before starting the GPU stage.

Prepare or reuse the unchanged 40-query bank, then run a bounded GPU extraction
from the reduced corpus:

```bash
: "${WV_CAMPAIGN_SCREENED_CORPUS:?Use the completed screening output path}"
bash scripts/modern_ai_runbook.sh prepare-query
bash scripts/modern_ai_runbook.sh run-stream \
  --screened-corpus "$WV_CAMPAIGN_SCREENED_CORPUS" \
  --shard first --max-batches 16 --cpu-workers auto --threshold 0.82
```

This path uses only admitted articles, preserving their original identities,
and selects passages immediately after encoding. **Do not add
`--after-committed`**: the reduced corpus is a new source-admission version, not
a continuation from the old archive's all-article cursor. The GPU stage will
encode admitted articles even if some also occur in the earlier archive; it
does not automatically reuse the old 865,616 candidate vectors. Previously
rejected articles do not reach this encoder pass. Retain any earlier
`select-committed` corpus as a separately scoped result.

After inspecting the bounded GPU run, continue across the screened inventory:

```bash
bash scripts/modern_ai_runbook.sh run-stream \
  --screened-corpus "$WV_CAMPAIGN_SCREENED_CORPUS" \
  --cpu-workers auto --threshold 0.82
```

The selected stream pins the screened source and still records selection and
failure counts. Its `counts_scope: screened-candidates` and
`cursor_kind: screened-candidate-index` distinguish candidate processing from
the original XML ordinal, which is preserved separately. Check
`screening_counts`, `screening_source_complete` and
`selection_complete_for_configured_scope` in the output manifests.
`selection_complete_for_original_shard` remains false for screened input;
completion of the screened campaign is not a claim of unscreened topical recall.
A finished prepass with source failures can still supply its admitted articles,
but inherited failures prevent a clean completion claim. A prepass admitting
zero candidates produces an accounted empty result without loading the model.
Run `performance` from another host
shell while the CPU or GPU stage is active and compare full elapsed times before
claiming a speedup. Changing the regex policy requires a new versioned screen
and downstream run; changing worker counts is an execution control.

## Inspect screened articles as HTML

[`scripts/export_screened_html.py`](../scripts/export_screened_html.py) reads a
screened corpus and writes an index plus one HTML file per admitted article.
Its default destination is **`$HOME/web/<screening-directory-ID>/index.html`**.
It runs on the host with Python 3.10+ and the standard library; no image rebuild,
GPU, model weights, database, or extraction rerun is needed.

### Distinguish the two screening directories

The directory name is the SHA-256 of the campaign plan digest, complete screening
policy, screening options and implementation ID. It is a configuration identity:
resuming the same configuration reuses it. A changed plan, policy or screening
option produces a different directory. Timestamps do not identify the policy.

The reported `3b5d60e3...` directory is the earlier permissive pilot: 522 of its
524 admissions were unknown leads. The later `a530d11c...` directory is consistent
with the stricter v2 rerun, but inspect its saved policy to establish that. V2's
recommended settings are `unknown_lead_action: reject`, at least 150 article
words, rejection of empty leads and stub templates; byte and sentence minima
are initially zero. Historical v1 JSON omits `unknown_lead_action` and `quality`;
its behavior was to keep unknown leads without those quality gates.

On this A10 deployment, `/data/artifacts` in Docker maps to
`/home/ubuntu/wikivector-data/a10/artifacts` on the host. Use the host path for the
host Python command:

```bash
cd ~/dev/wikivector
git fetch origin
git switch main
git pull --ff-only origin main

WV_SCREENED_BASE="$HOME/wikivector-data/a10/artifacts/modern-ai/modern-ai-20261101-v1/screened"
WV_SCREEN_OLD=3b5d60e3842f8bb2e1cdca69f023801c84a6806c8622f13bf854e8fc60bfbea1
WV_SCREEN_ID=a530d11c710f6eb95ccf9530dfe8fe330b84ca4b8474bc1b5ee9bd74ccdf8017

python3 scripts/export_screened_html.py \
  --screened-root "$WV_SCREENED_BASE/$WV_SCREEN_ID" --describe

diff -u "$WV_SCREENED_BASE/$WV_SCREEN_OLD/screening-policy.json" \
        "$WV_SCREENED_BASE/$WV_SCREEN_ID/screening-policy.json"
diff -u "$WV_SCREENED_BASE/$WV_SCREEN_OLD/screening-options.json" \
        "$WV_SCREENED_BASE/$WV_SCREEN_ID/screening-options.json"
```

`--describe` writes no files. It reports the saved policy/options, plan digest,
computed directory identity, counts from final manifests, discovered directories
without final manifests, and source failures. It also works on a partial pilot.
The normal `diff` exit status of 1 means differences were found.

### Export the articles on the host

```bash
python3 scripts/export_screened_html.py \
  --screened-root "$WV_SCREENED_BASE/$WV_SCREEN_ID"
```

This creates `$HOME/web/$WV_SCREEN_ID/index.html`, `articles/<digest>.html`, and
`archive.json`. Index pages contain 500 articles by default, with previous/next
links. Article pages include the title, cleaned lead used for screening, full
article text, admission reason, matched rules, source revision link, quality
evidence and saved attribution. The index includes the archive's saved policy.

`--render auto` uses the installed WikiVector CPU parser when available. Without
that optional installation, it displays the full **original wikitext**, escaped
and with whitespace preserved, alongside the saved cleaned lead. The output
labels which renderer was used. `--render wikitext` forces this dependency-free
view. Neither renderer expands Wikipedia templates or fetches images. The local
parser gives paragraphs, headings, lists and tables and retains the complete
original wikitext in an expandable section.

For a small prefix preview, choose a different output directory so it remains
distinct from the full export:

```bash
python3 scripts/export_screened_html.py \
  --screened-root "$WV_SCREENED_BASE/$WV_SCREEN_ID" \
  --shard first --limit 100 --output "$HOME/web/${WV_SCREEN_ID}-preview"
```

`--shard shard01 --shard shard02` selects named shards; omission selects all
discovered final manifests. `--limit` selects the first N records in shard/part
order, **not a representative sample**. `--page-size` changes index pagination.
The destination must be absent or empty; existing sites are not overwritten.

The exporter follows only `shards/<id>/manifest.json` → `candidate_parts[]`.
Each part path is relative to the screening root, and points to an extensionless
JSONL object. It verifies referenced object sizes/checksums and article text
hashes, and reads article bodies one at a time. It does not scan all objects or
include rejected audit records. Final-manifest counts are reconciled for fully
exported shards. A bounded preview verifies the parts it visits, not the unread
tail. Directories without final manifests are disclosed and skipped; if none
have a final manifest, use `--describe` or `screen-diagnostics` until screening
finishes. Final manifests reporting source failures are also disclosed. Missing
campaign shard directories are not inferred from this archive alone.

### Use the existing image for a cleaned local rendering

If WikiVector is installed only in Docker, run the same new script in the
existing CPU `tool` service. Bind-mounting the script avoids an image rebuild.
This alternative creates a separate `-parsed` site to allow comparison with the
host's original-wikitext view:

```bash
mkdir -p "$HOME/web"
bash scripts/compose.sh a10 run --rm --no-deps -T \
  --volume "$PWD/scripts/export_screened_html.py:/tmp/export_screened_html.py:ro" \
  --volume "$WV_SCREENED_BASE:/screened:ro" \
  --volume "$HOME/web:/web" \
  tool python /tmp/export_screened_html.py \
    --screened-root "/screened/$WV_SCREEN_ID" \
    --output "/web/${WV_SCREEN_ID}-parsed" --render parsed
```

The resulting host file is
`$HOME/web/${WV_SCREEN_ID}-parsed/index.html`. Parser/import errors fail the
explicit `parsed` mode; they do not silently replace it with a different view.

### Open the site from your laptop

Serve the generated directory on the A10 loopback interface:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory "$HOME/web"
```

In a separate terminal **on the laptop**, use your existing A10 SSH destination:

```bash
ssh -N -L 8000:127.0.0.1:8000 ubuntu@YOUR_A10_HOST
```

Open <http://localhost:8000/> and select the directory to inspect. All links are
relative, so copying a complete generated directory to the laptop and opening
its `index.html` also works without a server. These are article-screen outputs;
the embedding-selected passage corpus remains a separate inspection target.

## Salvage already encoded work or resume the original unscreened tail

**Use the already encoded passages before restarting bulk work.** At the reported
sequence 617, 851,770 passage rows had been accepted and checkpointed; a later
report reached 865,616. Use the stopped run's actual checkpoint counts. The three
failed page outcomes need diagnosis, but they do not erase valid vectors from
other pages in the same batches. A `batch_committed` message follows publication
of its durable receipt and checkpoint.

For a foreground run, press **Ctrl-C once** in its terminal and wait for the
command to exit. For a background run, identify the campaign container with
`docker ps` and stop that specific container with `docker stop --time 60 ID`.
Keep the source files, immutable store, recovery state, and logs. Removing an
ephemeral `--rm` container does not remove its mounted artifacts. Uncommitted
in-flight work may need to repeat; the accepted prefix remains available.

After this patch is merged, update the existing A10 checkout and rebuild:

```bash
cd ~/dev/wikivector
git status --short --branch
git fetch origin
git switch main
git pull --ff-only origin main
make WV_TARGET=a10 dev-build
bash scripts/modern_ai_runbook.sh status
bash scripts/modern_ai_runbook.sh failures --shard first --limit 100
bash scripts/modern_ai_runbook.sh select-committed --shard first \
  --threshold 0.82 --max-releases 16
```

Keep local edits if Git reports a conflict. **Do not edit the pinned campaign
JSON**, rerun source extraction, or delete artifacts to perform these steps.
There is no model download or passage encoding in `failures` or
`select-committed`.

The cutoff **0.82 is the user's requested operating setting**. Review the actual
selected passages and count at that cutoff; the number is not a relevance
probability. The preview command above selects only the first 16 committed vector
releases, not the entire accepted prefix. It checks the releases it uses
without requiring a successful full-shard audit. Remove `--max-releases` to
select from the available committed prefix after the preview is useful:

```bash
bash scripts/modern_ai_runbook.sh select-committed --shard first --threshold 0.82
```

Use the output paths printed by the command. These outputs are an explicitly
**partial research corpus**, with source scope, accepted receipt information,
and failed-outcome counts preserved. They are not a completed first shard or a
completed 19-shard campaign. Freeze a useful selected snapshot for the RAG/QLoRA
comparison rather than waiting for the entire inventory solely to begin that
experiment.

`failures` reads the accepted outcome journal and lists the recorded titles,
page/revision identifiers, reasons, and messages. It does not run a full vector
audit. Inspect those records before deciding how to repair source processing.
Increasing a cutoff or worker count does not repair already recorded failures,
and ordinary full-corpus completion continues to require their resolution.

### Continue with immediate selection and measure a bounded run

The new `performance` wrapper mode is a read-only host snapshot. It starts no
container, opens no monitoring session, and works without loading the campaign
plan or inventory:

```bash
bash scripts/modern_ai_runbook.sh performance
```

It prints GPU utilization/memory, filesystem space, high-CPU host processes, and
running GPU containers' `docker stats`/`docker top` output. Run it from another
shell while ingestion is active; a snapshot after stopping the job mostly shows
idle resources. Capture several snapshots before inferring the bottleneck.

Continue after the old archive checkpoint, using parallel CPU preparation and
retaining only matches at the explicitly requested 0.82 cutoff:

```bash
bash scripts/modern_ai_runbook.sh run-stream --shard first --after-committed \
  --cpu-workers auto --max-batches 16 --threshold 0.82
```

`--after-committed` pins the old archive checkpoint and skips that prefix while
reading the compressed XML. It does not re-encode those accepted passages and
does not include their selection in the new stream export. Keep the separate
`select-committed` prefix export. The XML reader still has to traverse compressed
input to reach the cursor; this flag does not provide random access into bzip2.
Keep the old archive writer stopped after making this transition.

`--cpu-workers auto` uses the available CPU affinity, capped by a readable Linux
cgroup quota, minus two, with at least one worker. Without this flag there is one CPU
preparation worker. `--cpu-prefetch N` limits outstanding page-preparation tasks;
its default is twice the resolved worker count. A smaller value can leave
workers idle. An explicit alternative that fixes both limits is:

```bash
bash scripts/modern_ai_runbook.sh run-stream --shard first --after-committed \
  --cpu-workers 8 --cpu-prefetch 16 --max-batches 16 --threshold 0.82
```

These are execution controls outside the pinned plan and can be used when
resuming the same campaign. They parallelize CPU page preparation while retaining
ordered admission and one publication writer. Worker thread controls prevent
each process from independently creating a full pool of compute threads. The
plan's existing `cpu_threads: 4` controls encoder execution; changing it does not
create parser workers and would change the pinned plan.

Streaming progress records report cumulative `candidates`, `selected`,
`rejected`, `pages`, and `failed` counts. Their stage timings distinguish
preparation, encoding, selection, and publication/acceptance; use the batch
candidate count and `batch_seconds` together when comparing intervals. The
archive `run` mode reports cumulative `stage_seconds` fields: `preparing`,
`encoding`, `publication`, `acceptance`, and `recovery`, together with cumulative
`prepared_cpu_seconds`. Its report's `worker_count: 1` describes the ordered
writer; `preparation_workers` reports the actual CPU preparation pool size.
Preparing wall time includes parent waiting and serial work. Summed worker CPU
time and overlapping wall intervals are not interchangeable. Compare elapsed
wall time over similar passage/token volumes alongside GPU utilization. There
is no measured tenfold-speedup claim before this A10 comparison.

The stream applies the exact dense-vector test immediately after encoding and
before publishing passage artifacts. Rejected passage text and vectors are
released without entering the durable all-candidate archive. This avoids their
publication and retention costs. The exact gate still needs every candidate's
embedding: raising its cutoff reduces selected volume, **not the preceding
passage-embedding work**. Earlier semantic rejection would require a different
candidate-admission policy with its own recall tradeoff.

Once the bounded run's counts, timings and disk use are satisfactory, resume the
same first-shard stream without the batch bound:

```bash
bash scripts/modern_ai_runbook.sh run-stream --shard first --after-committed \
  --cpu-workers auto --threshold 0.82
```

Then process the remaining shards in the same selected-only mode:

```bash
bash scripts/modern_ai_runbook.sh run-stream --cpu-workers auto --threshold 0.82
```

Omitting `--shard` visits the pinned inventory; there is no `--all` flag. Without
`--after-committed`, the command skips shards that already have archive work and
reports them in `skipped_archived_shards`. Explicitly naming such a shard without
`--after-committed` fails. This prevents the bulk command from re-encoding the
old first-shard archive. For a bounded start on the remaining shards, also supply
`--max-shards 1 --max-batches 16`, then resume without those bounds.

### Read the selected-stream outputs and scope correctly

Each invocation prints its `output` root beneath
`selected-streams/<configuration-identity>`. Each shard contains immutable batch
receipts and `snapshots/<snapshot-identity>/manifest.json` plus
`selected-passages.jsonl`. Use the returned artifact references, not a guessed
latest directory. Each corpus row retains selected passage text and source
traceability, all query scores in phrase order, matching phrase IDs, and the
artifact reference and row number of its retained float32 vector. The root also
retains the bound query and prepared-query artifacts.

For the existing first shard, the output is deliberately the **tail after the
pinned archive checkpoint**. Its manifest reports `base_archive_counts`,
`base_archive_checkpoint`, and `base_selection_included: false`; pair it with
the earlier `select-committed` export when defining the research corpus. The
remaining unarchived shards live under the stream identity without
`--after-committed`. Preserve all these manifests in the experiment's source
inventory. The commands do not silently merge the archived prefix and streamed
tail into a globally completed corpus.

`source_exhausted` means the cursor reached the source end. It does not erase
failed page outcomes. Check `source_complete_without_failures`,
`selection_complete_for_original_shard`, the failure counts, and the pinned base
scope before describing coverage. A mixed archive-prefix/stream-tail campaign
can correctly report `campaign_complete: false` even after the tail reaches EOF.
The existing `status`, `failures`, and `verify` commands inspect archive stores;
inspect stream manifests and command results for selected-stream accounting.
Resuming a stream validates its accepted receipts and selected payloads before
continuing.

Keep the cutoff, query bank and `--after-committed` setting unchanged when
resuming a particular stream. Different settings create a separate immutable
stream identity. Because rejected text and vectors are not retained, lowering a
cutoff or broadening the queries cannot recover newly eligible passages from
that stream alone: it requires reprocessing the retained source. No existing
archive is deleted by choosing selected-only retention.

## Full-archive workflow

The remaining steps describe `run`, which retains every admitted passage and
vector. Use the recovery sequence above for selected-only continuation of the
current interrupted campaign.

## 1. Review the fixed plan and rebuild the shared image

After the campaign change has been merged into `main`, run these commands **on
the A10 host** to update the existing checkout and rebuild its image:

```bash
cd ~/dev/wikivector
git status --short --branch
git fetch origin
git switch main
git pull --ff-only origin main
python3 -m json.tool configs/modern-ai-campaign.json
bash scripts/modern_ai_runbook.sh help
make WV_TARGET=a10 config-check
make WV_TARGET=a10 dev-build
```

Keep the existing private `deploy/a10.env`, model cache, source archives, and
artifact directories. The image rebuild installs the campaign command and
packages the query CSV and this runbook. The wrapper does not edit
`configs/resource-limits.yaml` or any private deployment configuration.
If Git refuses a switch or pull because of local edits, preserve and reconcile
those edits before continuing. This runbook does not stash, reset, or overwrite
them automatically.

The [default plan](../configs/modern-ai-campaign.json) contains:

| Setting | Value |
|---|---|
| Campaign name | `modern-ai-20261101-v1` |
| Host dump directory used by the wrapper | `/home/ubuntu/wikipedia` |
| Read-only container dump directory | `/data/dumps` |
| Source filename glob | `enwiki-2026-11-01-p*p*.xml.bz2` |
| Required source-file count | 19 |
| Checksum manifest | `/data/dumps/SHA256SUMS` |
| Query bank in the built image | `/app/docs/modern-ai-query-bank-v1.csv` |
| Cached model/tokenizer directory | `/data/cache/huggingface/hub` |
| Artifact root | `/data/artifacts/modern-ai/modern-ai-20261101-v1` |
| Recovery-state root | `/data/state/modern-ai/modern-ai-20261101-v1` |
| Report root | `/data/reports/modern-ai/modern-ai-20261101-v1` |
| Namespace | `prod` |
| Private temporary directory | `/data/state/campaign-tmp` |
| Free-disk reserve | 150 GiB |

The inventory includes, for example, the supplied local files
`enwiki-2026-11-01-p10p1108870.xml.bz2` and
`enwiki-2026-11-01-p1108872p3856167.xml.bz2`. It pins exactly the files admitted by
the dated glob and verifies their official checksums. An unrelated `.bz2` file
does not become part of the campaign merely because it shares the directory.

To use a different **host** dump directory, set the wrapper override. Keep
`source_root` in the plan as `/data/dumps`; the wrapper provides that mount:

```bash
export WV_CAMPAIGN_HOST_DUMPS=/absolute/host/path/to/wikipedia
```

An alternative plan can be selected with an absolute host path:

```bash
export WV_CAMPAIGN_PLAN="$PWD/configs/modern-ai-campaign.json"
```

All wrapper-specific environment overrides begin with `WV_CAMPAIGN_`. It mounts
the selected host plan read-only at `/campaign/plan.json`. The complete resolved
plan is pinned at inventory time, including the artifact/state/report roots,
free-disk reserve, source inventory, chunking, model, and batch configuration.
Do not change those fields in place after inventory. Relocating the campaign to
different container paths or changing its reserve requires a new campaign name
and new artifact/state/report roots; it is not a same-run resume. Keep the old
artifacts intact. Changing selection thresholds is a separate, versioned
operation that does not change the plan.

### Preview commands without running them

Every mode prints its exact shell-escaped command before execution. `--dry-run`
prints those commands without starting Docker, downloading, or writing files:

```bash
bash scripts/modern_ai_runbook.sh --dry-run preflight
bash scripts/modern_ai_runbook.sh --dry-run inventory
bash scripts/modern_ai_runbook.sh --dry-run probe
```

Dry-run still reads the small local plan. A host threshold JSON supplied through
`--thresholds` must also exist so that the displayed bind mount is concrete.

## 2. Check the host, storage, and cached encoder

```bash
bash scripts/modern_ai_runbook.sh preflight
```

This checks the host Docker/Compose/NVIDIA environment, displays the 19 matching
archive names and sizes, resolves the artifact/state/report mounts from the
existing deployment configuration, and checks their current free space against
the campaign reserve. It runs the CPU and CUDA doctors and verifies the existing
model/tokenizer cache receipts with:

```text
python scripts/fetch_model.py --verify-only --cache-dir /data/cache/huggingface/hub
```

The checks do not download model weights, start services, or encode Wikipedia.
`prepare-query` later exercises the actual CPU query encoder; the GPU probe
exercises passage encoding. If cached weights are absent, the existing explicit
`make WV_TARGET=a10 model-fetch` operation is the recovery step. A normal campaign
must not silently fetch a different model.

The repository hardware profile is A10 24 GiB VRAM, 200 GiB host RAM, and 1.4 TiB
SSD. These are planning capacities; preflight reports the actual host. The last
operator report was 1,126.6 GiB free on the root filesystem. If that is still the
filesystem backing all outputs, a 150 GiB reserve leaves 976.6 GiB above the
reserve, before new outputs and concurrent scratch consume it. Use current
measurements, particularly if different mounts back artifacts and state.

Nineteen archives at 2.3–2.8 GiB each represent 43.7–53.2 GiB of compressed input.
That does not predict extracted article count, passage count, output storage, or
runtime. Keep the existing resource YAML caps: the coordinator uses bounded
releases instead of treating the whole corpus as one admitted reader object.

## 3. Fetch the official checksum manifest, then pin the inventory

The manifest belongs to the **mediawiki_content_current** source family used by
these filenames:

```text
https://dumps.wikimedia.org/other/mediawiki_content_current/enwiki/2026-11-01/xml/bzip2/SHA256SUMS
```

Download it explicitly on the host, then inventory the archives:

```bash
bash scripts/modern_ai_runbook.sh fetch-checksums
bash scripts/modern_ai_runbook.sh inventory
bash scripts/modern_ai_runbook.sh status
```

`fetch-checksums` uses `curl --fail --location` over HTTPS, writes a private
temporary file, and publishes it as `SHA256SUMS` only after a successful nonempty
download. An existing identical manifest is reused. An existing different file
is left untouched and the command fails. If the dated upstream directory has
rotated out, retain and use the already downloaded official manifest; do not
substitute checksums generated from the local archives as publisher evidence.

The fetch step alone is not archive verification. `inventory` validates the
manifest entries, requires exactly 19 matching local source files, checks every
archive's SHA-256 against the published entry, and pins the source inventory.
This reads the compressed archives and can take time. It does not decompress
them into a permanent expanded-XML copy or load the encoder.

Shard IDs are `shard01` through `shard19`, ordered by the numeric starting page ID
in the filename. `--shard first` selects the first pinned shard. Use the printed
inventory mapping for later explicit shard commands; do not infer ordering from
lexical filename sorting.

Keep all source archives immutable during ingestion. Inventory and ingestion
integrity checks bind their actual bytes. Filename ranges and local file counts
alone do not establish complete coverage of Wikipedia or of modern-AI topics.

## 4. Prepare the 40 query vectors on CPU

```bash
bash scripts/modern_ai_runbook.sh prepare-query
```

Preparation preserves the CSV order and independently encodes each row with the
saved E5 query renderer. The result is a normalized float32 `(40, 768)` matrix,
ordered phrase IDs, the query-bank sidecar, and a manifest binding their hashes,
rendered inputs, tokenizer, and embedding specification. The command prints the
artifact paths and identities.

Group labels are reporting metadata. They do not create additional vectors or
become part of the query text. Preparation requires no selection cutoff and does
not rerun passage extraction or passage encoding. Compatible completed query
artifacts are reused; conflicting immutable output is not overwritten.

## 5. Score the saved 1,500-article pilot before choosing cutoffs

The default wrapper input is the completed workflow reported in this session:

```bash
bash scripts/modern_ai_runbook.sh score
```

This expands to the campaign scorer using:

```text
--workflow-root /data/artifacts/phase5/shard-pilot-1500-main-20261206T023608Z
```

If that workflow lives at another **container** path, supply it explicitly:

```bash
bash scripts/modern_ai_runbook.sh score \
  --workflow-root /data/artifacts/phase5/AN_EXISTING_COMPLETED_RUN
```

The scorer reads compatible saved passage vectors, computes all 40 scores using
the existing numerical policy, and writes diagnostics and review material. No
production threshold is needed, and no Wikipedia passages are re-encoded.
Output defaults beneath the plan's report root at `scores/<request-hash>`; use
the paths printed by the command. The directory contains `request.json`,
`summary.json`, paired `part-NNNN.npy` / `part-NNNN.rows.jsonl` score parts, and
`review.jsonl`. The review defaults to each query's top ten rows plus a uniform
200-row sample from the scored population; top-query rows can overlap and are
not an unbiased quality sample. The summary includes per-query quantiles and
common-cutoff union counts. `--output /data/reports/.../NEW_REVIEW_NAME` chooses
an explicit output location on an existing mounted filesystem. The default
diagnostic bound is 200,000 rows; `--max-rows` is an explicit bound, not a sampler.

The prior five-query score table does not calibrate these 40 queries. Review the
new score distributions and approximately 100 passages covering strong matches,
near-boundary cases, phrase-specific contributions, and rejected material.
Check electrical/film uses of “transformer,” unrelated meanings of “foundation,”
incidental mentions, and broken extraction. Keep useful prerequisites distinct
from direct modern-AI content.

This small review is an operating-point check, not a measured corpus-recall
benchmark. It need not delay the bounded GPU probe. A common cutoff is the
simplest initial policy; introduce group or phrase overrides only when the
review supports them. No percentile or selected-count target automatically
becomes a relevance threshold.

## 6. Run the real first-shard probe and inspect it

```bash
bash scripts/modern_ai_runbook.sh probe
bash scripts/modern_ai_runbook.sh status
bash scripts/modern_ai_runbook.sh score --shard first --max-releases 16
```

The probe is exactly:

```text
wikivector campaign run --plan /campaign/plan.json --shard first --max-batches 16
```

It accepts at most 16 **new** batches from the first source shard and deliberately
pauses. This is useful campaign work with durable checkpoints, not a fresh
sampled dataset. Repeating `probe` accepts up to another 16 new batches; it is
not a command for showing the first probe again. Use `status` for inspection.

The checked-in bounded settings are:

| Work bound | Value |
|---|---:|
| Source outcomes per batch | 64 |
| Raw source JSONL per batch | 16 MiB |
| Canonical/prepared artifact budget per batch | 64 MiB |
| Passages per batch | 8,192 |
| Encoder microbatch | 32 passages |
| Vector partition | 4,096 rows |
| Encoder CPU threads | 4 |

Source outcomes include excluded pages, so 16 batches do not guarantee 1,024
admitted articles. Long records can trigger a byte or passage bound before the
source-outcome bound. Exceeding a limit records a failure; it does not silently
truncate the article or its passages.

The runner holds one E5 passage model per campaign invocation and processes
shards sequentially, with one publication writer. CPU page preparation defaults
to one worker; the operational `run --cpu-workers` and `--cpu-prefetch` controls
enable a bounded preparation process pool without changing the pinned plan.
They do not create independent writers or GPU models for the 19 shards. The
fixed `probe` command retains its original defaults; use `run --shard first
--max-batches 16 --cpu-workers auto` for an explicit parallel-preparation probe.
`TMPDIR` is on the mounted state filesystem; the wrapper sets `umask 077` for
newly created scratch and outputs.

### What to inspect before completing the first shard

The command reports source accounting, accepted batches, and existing ingestion
timings: elapsed, recovery, parse/chunk, encoding, and publication time; encoded
rows; and staged source/artifact/record/passage high-water marks. Check:

- The expected archive is being read and the pause is reported as incomplete
  work, with accepted outputs preserved.
- Failed outcomes are zero, or each failure has an understood, recorded reason.
- The new scores and readable passages are sensible for the intended subject.
- Actual process/container RAM, GPU memory, free disk, and output growth fit the
  planned bounds with headroom.
- Selection can process the real bounded releases before committing the bulk
  run to its selected-output volume.

The ingestion `elapsed_seconds` starts inside the pipeline, after some CLI
startup work. The encoding interval includes file handling and vector
publication around the encoder. Record full command wall time as well; neither
field by itself is a pure GPU-throughput measurement.

## 7. Supply an explicit threshold and complete the first shard

Set `WV_CAMPAIGN_THRESHOLD` in the host shell to the numeric common cosine cutoff
chosen from review. The following guard intentionally fails if no value has
been supplied; this runbook does not insert a guessed number:

```bash
: "${WV_CAMPAIGN_THRESHOLD:?Set the reviewed common cutoff before selecting}"
bash scripts/modern_ai_runbook.sh run --shard first \
  --threshold "$WV_CAMPAIGN_THRESHOLD"
bash scripts/modern_ai_runbook.sh status
bash scripts/modern_ai_runbook.sh verify --shard first
```

This resumes the paused first shard with the same ingestion configuration and
selects its committed bounded releases incrementally. Completed-shard and final
global selection still require all declared source outcomes to be accounted for
and no failed page outcomes. A successful deliberate pause is not a finished
shard. Use `select-committed` for an explicitly partial corpus when the source
has not finished or contains recorded failures.

If a completed shard was ingested without a cutoff, select it later on CPU:

```bash
bash scripts/modern_ai_runbook.sh select --shard first \
  --threshold "$WV_CAMPAIGN_THRESHOLD"
```

Selection uses the inclusive union: a passage is selected when at least one of
the 40 scores is at least that query's resolved threshold. It preserves phrase
evidence and provenance. Multiple matching phrases do not create multiple copies
of a selected passage. Group counts can overlap.

### Optional group or phrase thresholds

`--thresholds` accepts a **host JSON file**. The wrapper mounts it read-only at
`/campaign/thresholds.json` and passes that container path to the coordinator.
Resolution order is **phrase override, group override, default**. Unknown IDs,
missing coverage for a phrase, nonfinite scores, and out-of-range scores are
errors. Supply exactly one of `--threshold` and `--thresholds`.

Create a valid policy from the already chosen common cutoff, without overwriting
an existing policy file:

```bash
: "${WV_CAMPAIGN_THRESHOLD:?Set the reviewed common cutoff first}"
export WV_CAMPAIGN_THRESHOLDS="$HOME/modern-ai-thresholds-v1.json"
python3 - "$WV_CAMPAIGN_THRESHOLD" "$WV_CAMPAIGN_THRESHOLDS" <<'PY'
import json
import math
import pathlib
import sys

cutoff = float(sys.argv[1])
if not math.isfinite(cutoff) or not -1 <= cutoff <= 1:
    raise SystemExit('The cutoff must be a finite cosine score in [-1, 1].')
policy = {'default': cutoff, 'groups': {}, 'phrases': {}}
with pathlib.Path(sys.argv[2]).open('x', encoding='utf-8') as target:
    json.dump(policy, target, indent=2, allow_nan=False)
    target.write('\n')
PY
bash scripts/modern_ai_runbook.sh select --shard first \
  --thresholds "$WV_CAMPAIGN_THRESHOLDS"
```

Add reviewed numeric overrides under `groups` or `phrases` in a new policy
version. For example, `statistical-mathematical-foundations` is a group ID and
`arch-transformer` is a phrase ID; use the CSV for the complete spelling. A policy
without `default` must cover every phrase through group or phrase entries.

The selection identity is derived from the full bound query, prepared query-bank
identity, and implementation version. Different cutoffs publish a separate
immutable selection version beneath `selections/<selection-identity>`, with
per-shard completion manifests under `shards/<shard-id>/manifest.json` and
references to bounded release exports. They do not alter or re-encode the saved
passage corpus. Keep the report's resolved threshold values and identities with
the experiment. The aggregate `selected-passages.jsonl` and final `manifest.json`
are published only after all 19 shards have completed selection; a first-shard
selection alone must not be described as the completed corpus.

## 8. Continue across all 19 shards

After reviewing the first complete shard's counts, disk growth, and timing:

```bash
: "${WV_CAMPAIGN_THRESHOLD:?Set the reviewed common cutoff before selecting}"
bash scripts/modern_ai_runbook.sh run --threshold "$WV_CAMPAIGN_THRESHOLD"
```

For a JSON policy instead:

```bash
bash scripts/modern_ai_runbook.sh run --thresholds "$WV_CAMPAIGN_THRESHOLDS"
```

Choose one threshold source and one invocation. The coordinator resumes pinned
work and processes the declared shard inventory sequentially. A completed
ingestion can be reused for selection without re-encoding it. The production
command with `--threshold` or `--thresholds` selects committed batches as they
become available, then finishes the shard/global manifests when their source
requirements are met. Plain `run` is intentionally ingestion-only. Use the
operational worker flags from the quick recovery section to enable bounded CPU
preparation in a measured rollout; they are not changes to the pinned plan.

For a long unattended invocation, start the same command once with a persistent
host log instead of leaving it attached to an SSH terminal:

```bash
: "${WV_CAMPAIGN_THRESHOLD:?Set the reviewed common cutoff before selecting}"
WV_CAMPAIGN_LOG="$HOME/modern-ai-campaign-$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash scripts/modern_ai_runbook.sh run \
  --threshold "$WV_CAMPAIGN_THRESHOLD" \
  >"$WV_CAMPAIGN_LOG" 2>&1 </dev/null &
WV_CAMPAIGN_PID=$!
printf 'Host process: %s\nLog: %s\n' "$WV_CAMPAIGN_PID" "$WV_CAMPAIGN_LOG"
```

Do not start this and the foreground command simultaneously for the same
campaign. Use a single writer. `--shard shard02` selects a specific pinned source
for an explicit staged rollout. `--max-shards N` bounds the shards visited in one
invocation; `--max-batches N` bounds newly accepted ingestion batches. These are
pause controls, not changes to which source pages are eligible.

### Monitor from another host shell

```bash
cd ~/dev/wikivector
bash scripts/modern_ai_runbook.sh status
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw \
  --format=csv -l 5
```

Stop the monitor with Ctrl-C without touching the ingestion shell. Find the
current GPU container if container memory/process inspection is needed:

```bash
docker ps --filter label=com.docker.compose.service=gpu \
  --format 'table {{.ID}}\t{{.Names}}\t{{.Status}}'
```

Then use its printed ID with `docker stats --no-stream CONTAINER_ID` and
`docker top CONTAINER_ID -eo pid,etime,time,pcpu,stat,args`. Sampled observations
are useful but are not exact peak-RAM measurements. Inspect current disk usage
on the mounts reported by preflight, not only the source archive directory.

For host path mapping, print only the relevant deployment settings:

```bash
rg '^(WV_ARTIFACT_HOST_PATH|WV_STATE_HOST_PATH|WV_REPORT_HOST_PATH)=' deploy/a10.env
```

Do not source or print the complete private environment file. Existing host
mounts, rather than the ephemeral container filesystem, retain campaign outputs.

## 9. Verify and use the selected corpus

Once the intended campaign work has completed:

```bash
bash scripts/modern_ai_runbook.sh status
bash scripts/modern_ai_runbook.sh verify
```

Inspect the structured report and its printed manifest/export paths. Completion
must account for the full pinned source inventory, not merely a shell exit code
from an intentionally paused run. `verify` independently reconciles source
outcomes, accepted ingestion receipts/releases, and cross-shard source identities.
`verify --shard first` reports one verified shard and `campaign_complete: false`
while the other shards remain pending; that is expected during the staged ramp.
A reported failed or incomplete shard is not part of a successfully completed
19-shard campaign.

Ingestion verification does not by itself assert that all selection versions
exist. The `run`/`select` aggregation validates selected export references and
identities before publishing its final global manifest and deduplicated
`selected-passages.jsonl`. Check that final manifest for the chosen threshold
version as well as the ingestion audit. The `status` command reports ingestion
completion and checkpoints; it is not an independent verification of every
selection artifact.

Keep the selected text, source and revision attribution, matching phrase scores,
resolved thresholds, query-bank identity, and corpus identities together. The
exports are inputs to the later RAG/training experiment. Producing them does not
activate a Qdrant collection or a service release, and a dump campaign is not a
Phase 5 `workflow.json` accepted by the older HTTP bootstrap wrapper.

## Recovery and capacity decisions

An interrupted run is resumed with the same plan and command. Committed outputs
are reused. The underlying sequential XML reader may reread a committed source
prefix on restart; recovery does not promise direct seeking inside bzip2. Avoid
repeated tiny pauses once the bounded path is qualified.

If disk capacity pauses work, the command reports `state: paused`,
`reason: disk_reserve`, and exit code 75. Make space by an explicit
retention/archive decision, then resume. A deliberate `--max-batches` pause
returns exit code 0 with its structured paused state; actual campaign failures
return nonzero. Do not delete content-addressed objects referenced by accepted
receipts or manifests. The configured reserve is checked before further batch
work; it is a continuation floor, not proof that every remaining shard will fit.
Failure diagnostics and existing receipts remain evidence; do not create a new
empty directory and describe it as the completion of the old run.

The vector payload is exactly 3,072 bytes per passage for float32 × 768, or about
2.861 GiB per million passages. In the measured 1,500-article pilot, document and
traceable-passage JSONL were much larger than the vectors. Whole-corpus storage
must also include raw sources, Parquet, retained releases, selected exports,
publication scratch, caches, and logs. See [capacity planning](CAPACITY_PLANNING.md)
for the existing receipt-based estimator and its exclusions.

Retain all passage vectors while query scope and thresholds remain exploratory.
Changing thresholds needs no passage encoding; changing query text needs new
query vectors when the full archive exists. The `run-stream` alternative above
retains only matches to its pinned query and cutoff policy. Discarding rejected
vectors/text prevents later recovery of newly selected passages unless the
retained source is processed again. It does not garbage-collect existing
archive artifacts; any later archive retention decision remains separate.

A full all-query binary64 score cache would add 320 bytes per passage, about
0.298 GiB per million, before IDs and metadata. The initial diagnostic score
command is deliberately bounded; it is not a request to materialize a global
40-column score table or the whole corpus's metadata in RAM.

Finally, record measured passages, token lengths, retained bytes, scratch peaks,
and full wall time for the first complete shard. Use those observations to
forecast the remaining work. The compressed archive sizes, GPU model name, and
earlier short pilot's elapsed time do not justify a fixed runtime promise.
