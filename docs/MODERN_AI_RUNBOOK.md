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

The coordinator uses the existing resumable XML ingestion path and applies
selection to bounded immutable releases. It does not place the full corpus in
one Phase 5 workflow or one in-memory selection dataset. PostgreSQL, Qdrant,
HTTP services, migrations, and API activation are not required for this campaign.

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
shards sequentially. There is no claim of concurrent CPU/GPU pipelines or one
worker per shard. `TMPDIR` is on the mounted state filesystem; the wrapper sets
`umask 077` for newly created scratch and outputs.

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
selects its bounded releases once ingestion completes. The final selection
requires all declared source outcomes to be accounted for and no failed page
outcomes. A successful deliberate pause is not a finished shard.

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
command with `--threshold` or `--thresholds` includes the per-finished-shard
selection stage; plain `run` is intentionally ingestion-only.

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
query vectors. Discarding rejected vectors/text prevents later recovery of newly
selected passages unless the retained source is processed again. This runbook
does not add a selected-only retention or garbage-collection policy.

A full all-query binary64 score cache would add 320 bytes per passage, about
0.298 GiB per million, before IDs and metadata. The initial diagnostic score
command is deliberately bounded; it is not a request to materialize a global
40-column score table or the whole corpus's metadata in RAM.

Finally, record measured passages, token lengths, retained bytes, scratch peaks,
and full wall time for the first complete shard. Use those observations to
forecast the remaining work. The compressed archive sizes, GPU model name, and
earlier short pilot's elapsed time do not justify a fixed runtime promise.
