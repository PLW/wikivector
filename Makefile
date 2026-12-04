SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
WV_TARGET ?= a10
ARTIFACT_ROOT ?=
STATE_ROOT ?=
SCRATCH_ROOT ?=
STORAGE_MODE ?= lambda-nfs
RUN_NAME ?= phase2-fixtures
SELECTION_RUN_NAME ?= phase4-review1
PASSAGE_BLOCK_SIZE ?= 256
PHRASE_BATCH_SIZE ?= 32
EXPORT_PART_ROWS ?= 1000
SMOKE_SOURCE_NAME ?= smoke-v1
SMOKE_RUN_NAME ?= phase5-review1
SMOKE_PASSAGE_DEVICE ?= cuda
EMBEDDING_BATCH_SIZE ?= 32
QUERY_BATCH_SIZE ?= 8
SHARD_ROWS ?= 65536
REPLAY_PASSAGE_BLOCK_SIZE ?= 127
REPLAY_PHRASE_BATCH_SIZE ?= 2
REPLAY_EXPORT_PART_ROWS ?= 500
DUMP_SOURCE_NAME ?= sample-v1
DUMP_RUN_NAME ?= phase6-review1
DUMP_PASSAGE_DEVICE ?= cuda
DUMP_BATCH_RECORDS ?= 8
DUMP_BATCH_SOURCE_BYTES ?= 8388608
DUMP_BATCH_ARTIFACT_BYTES ?= 67108864
DUMP_BATCH_PASSAGES ?= 4096
DUMP_PARTITION_ROWS ?= 2048
DUMP_CPU_THREADS ?= 4
DUMP_MAX_BATCHES ?=
CATALOG_SCHEMA ?= wikivector
JOBS_RUN_NAME ?= phase7-review1
JOBS_RECOVERY_RUN_NAME ?= phase7-recovery1
JOBS_DEMO_SCHEMA ?=
JOBS_RECOVERY_SCHEMA ?=
JOBS_WORKFLOW_RUN_NAME ?= $(SMOKE_RUN_NAME)
JOBS_SOURCE_STORE ?= /data/artifacts/catalog/corpus
JOBS_RESULT_STORE ?= /data/artifacts/catalog/jobs
JOBS_NAMESPACE ?= $(if $(filter h100,$(WV_TARGET)),prod,dev)
JOBS_WORKER_ID ?=
JOBS_LEASE_SECONDS ?= 30
JOBS_HEARTBEAT_SECONDS ?= 5
JOBS_MAXIMUM_ROWS ?= 100000
HTTP_RUN_NAME ?= phase8-review1
HTTP_WORKFLOW_ROOT ?= /data/artifacts/phase5/$(SMOKE_RUN_NAME)
HTTP_DEMO_SCHEMA ?=
HTTP_RELEASE_LABEL ?= default
HTTP_CPU_THREADS ?= 4
HTTP_QUERY_BATCH_SIZE ?= 32
HTTP_BIND_HOST ?= 127.0.0.1
HTTP_PORT ?= 8000
ANN_RUN_NAME ?= phase8-ann1
ANN_POINTS ?= 10000
ANN_DIMENSION ?= 768
ANN_QUERIES ?= 32
ANN_LIMIT ?= 10
ANN_HNSW_EF ?= 1024
ANN_MINIMUM_RECALL ?= 0.9

.PHONY: help init init-scratch host-check host-check-cpu dev-build config-check lint typecheck test-unit check contracts-check doctor gpu-doctor services-up services-down service-doctor model-fetch fixtures-verify lock image-info
.PHONY: tokenizer-fetch tokenizer-check passages-demo passage-examples-check
.PHONY: storage-check storage-check-local storage-demo storage-inventory storage-examples-check
.PHONY: selection-examples-check selection-demo
.PHONY: workflow-examples-check model-runtime-check model-check model-gpu-check smoke-fetch smoke-cli smoke-replay
.PHONY: dump-examples-check dump-fetch dump-sample-verify dump-pilot dump-verify dump-recovery-check
.PHONY: catalog-examples-check catalog-up catalog-down catalog-migrate catalog-check catalog-test jobs-demo-schema jobs-recovery-schema jobs-demo jobs-recovery-check jobs-worker-once workers-up workers-down
.PHONY: http-services-up http-test http-bootstrap http-up http-down http-status smoke-http smoke-http-demo smoke-http-demo-schema http-examples-check
.PHONY: ann-benchmark

help:
	@printf '%s\n' 'WikiVector commands (WV_TARGET=a10 or h100):' '  make init ARTIFACT_ROOT=/lambda/nfs/NAME/wikivector/a10 [STATE_ROOT=/ssd/work]' '  make init STORAGE_MODE=external-copy ARTIFACT_ROOT=/absolute/local/path  external copy remains unverified' '  make host-check         inspect host Docker/Compose/NVIDIA' '  make dev-build          build the one shared application image' '  make check              Ruff, format, mypy, fixtures, contracts, offline tests, CPU doctor' '  make contracts-check    verify frozen schemas, example links and checksums' '  make gpu-doctor         host/container GPU qualification; no model downloads' '  make image-info         record local image ID and available registry digest' '  make services-up        optional PostgreSQL/Qdrant startup and readiness' '  make services-down      stop optional services; retain data' '  make service-doctor     optional service checks' '  make tokenizer-fetch    explicit download of five pinned tokenizer files; no weights' '  make tokenizer-check    cached real-tokenizer integration, network disabled' '  make passages-demo RUN_NAME=review1  build the four attributed article fixtures' '  make storage-check      qualify the actual NFS mount with process interruption tests' '  make storage-check-local  run the same checks locally; no NFS qualification claim' '  make storage-demo       publish six manually specified vectors in dev' '  make storage-inventory  reconcile committed and unreferenced files without deleting' '  make model-fetch        explicit network-enabled model download' '  make lock               regenerate the dependency lock (explicit network operation)' '  make init-scratch SCRATCH_ROOT=/absolute/path  CPU CI only; not persistent'

	@printf '%s\n' '  make selection-examples-check  verify exact selection schemas and handwritten oracle' '  make selection-demo SELECTION_RUN_NAME=phase4-review1  run and export all seven arithmetic cases'
	@printf '%s\n' '  make workflow-examples-check  verify workflow schemas and offline application examples' '  make model-runtime-check  verify CPU encoder-library imports; no model weights needed' '  make model-check        run cached real E5 integration on CPU; no downloads' '  make model-gpu-check    run cached E5 CUDA/CPU comparison tests; no downloads' '  make smoke-fetch        explicitly download and verify 24 pinned Wikipedia revisions' '  make smoke-cli          encode on GPU, publish, select on CPU, export, and replay saved vectors' '  make smoke-replay       verify and replay an existing smoke result without a model'
	@printf '%s\n' '  make dump-examples-check  verify offline dump/recovery schemas and examples' '  make dump-fetch         explicitly fetch pinned real-dump ranges, indexes and provenance (about 14 MiB)' '  make dump-sample-verify  regenerate and verify cached pilot/stress XML without network' '  make dump-pilot         ingest the disjoint pilot and stress sources with durable recovery' '  make dump-verify        independently reconcile source counts, receipts and vector rows' '  make dump-recovery-check  qualify process interruption and local-state reconstruction using cached E5'
	@printf '%s\n' '  make catalog-examples-check  verify catalog/job schemas offline' '  make catalog-up        start only PostgreSQL and await readiness; no migrations' '  make catalog-migrate   explicitly apply catalog migrations' '  make catalog-check     check schema compatibility without migration' '  make catalog-test      run live PostgreSQL locking, fencing and recovery tests' '  make -s jobs-demo-schema  print the isolated demo schema to migrate explicitly' '  make -s jobs-recovery-schema  print the isolated recovery schema to migrate explicitly' '  make jobs-demo         select controlled vectors after migrating its separate demo schema' '  make jobs-recovery-check  qualify forced interruption after migrating its separate recovery schema' '  make jobs-worker-once  claim and run at most one job using saved vectors' '  make workers-up        start the durable CPU worker after explicit migration' '  make workers-down      stop workers; retain catalog and artifacts' '  make catalog-down      stop PostgreSQL; retain its persistent data'

	@printf '%s\n' '  make http-services-up  start and probe PostgreSQL/Qdrant without the API' '  make http-bootstrap    explicitly migrate, import, validate and activate a saved workflow' '  make http-test         real Qdrant and HTTP integration; no weights or skipped tests' '  make http-up           start one CPU API process after bootstrap' '  make http-status       report liveness and release readiness separately' '  make smoke-http        verify search, exhaustive selection, pagination and export with cached E5' '  make -s smoke-http-demo-schema  print isolated CI schema for explicit migration' '  make smoke-http-demo   real HTTP/PG/Qdrant plumbing with controlled query vectors' '  make http-down         stop only the API; retain releases, jobs and databases' '  make ann-benchmark     larger indexed collection with measured HNSW recall; separate from tiny correctness tests'

init:
	bash scripts/01_init_environment.sh --target "$(WV_TARGET)" --storage-mode "$(STORAGE_MODE)" --artifact-root "$(ARTIFACT_ROOT)" $(if $(STATE_ROOT),--state-root "$(STATE_ROOT)",)

init-scratch:
	bash scripts/01_init_environment.sh --target "$(WV_TARGET)" --scratch "$(SCRATCH_ROOT)"

host-check:
	bash scripts/00_host_preflight.sh --target "$(WV_TARGET)"

host-check-cpu:
	bash scripts/00_host_preflight.sh --target "$(WV_TARGET)" --cpu-only

dev-build:
	bash scripts/02_build.sh "$(WV_TARGET)"

config-check:
	bash scripts/compose.sh "$(WV_TARGET)" config --quiet

lint:
	bash scripts/03_check.sh "$(WV_TARGET)" lint

typecheck:
	bash scripts/03_check.sh "$(WV_TARGET)" typecheck

test-unit:
	bash scripts/03_check.sh "$(WV_TARGET)" unit

check:
	bash scripts/03_check.sh "$(WV_TARGET)" all

contracts-check:
	bash scripts/03_check.sh "$(WV_TARGET)" contracts

passage-examples-check:
	bash scripts/03_check.sh "$(WV_TARGET)" passages

storage-examples-check:
	bash scripts/03_check.sh "$(WV_TARGET)" storage

selection-examples-check:
	bash scripts/03_check.sh "$(WV_TARGET)" selection

workflow-examples-check:
	bash scripts/03_check.sh "$(WV_TARGET)" workflow

dump-examples-check:
	bash scripts/03_check.sh "$(WV_TARGET)" dump

ann-benchmark:
	bash scripts/24_http.sh "$(WV_TARGET)" benchmark "$(ANN_RUN_NAME)" "$(ANN_POINTS)" "$(ANN_DIMENSION)" "$(ANN_QUERIES)" "$(ANN_LIMIT)" "$(ANN_HNSW_EF)" "$(ANN_MINIMUM_RECALL)"

http-services-up:
	bash scripts/24_http.sh "$(WV_TARGET)" services-up

http-test:
	bash scripts/24_http.sh "$(WV_TARGET)" test

http-examples-check:
	bash scripts/03_check.sh "$(WV_TARGET)" http-records

http-bootstrap:
	bash scripts/24_http.sh "$(WV_TARGET)" bootstrap "$(CATALOG_SCHEMA)" "$(JOBS_SOURCE_STORE)" "$(JOBS_RESULT_STORE)" "$(JOBS_NAMESPACE)" "$(HTTP_RELEASE_LABEL)" "$(HTTP_CPU_THREADS)" "$(HTTP_QUERY_BATCH_SIZE)" "$(JOBS_MAXIMUM_ROWS)" "$(HTTP_WORKFLOW_ROOT)"

http-up:
	bash scripts/24_http.sh "$(WV_TARGET)" up "$(CATALOG_SCHEMA)" "$(JOBS_SOURCE_STORE)" "$(JOBS_RESULT_STORE)" "$(JOBS_NAMESPACE)" "$(HTTP_RELEASE_LABEL)" "$(HTTP_CPU_THREADS)" "$(HTTP_QUERY_BATCH_SIZE)" "$(JOBS_MAXIMUM_ROWS)" "$(HTTP_BIND_HOST)" "$(HTTP_PORT)"

http-down:
	bash scripts/24_http.sh "$(WV_TARGET)" down

http-status:
	bash scripts/24_http.sh "$(WV_TARGET)" status

smoke-http:
	bash scripts/24_http.sh "$(WV_TARGET)" smoke "$(CATALOG_SCHEMA)" "$(JOBS_SOURCE_STORE)" "$(JOBS_RESULT_STORE)" "$(JOBS_NAMESPACE)" "$(HTTP_RELEASE_LABEL)" "$(HTTP_CPU_THREADS)" "$(HTTP_QUERY_BATCH_SIZE)" "$(JOBS_MAXIMUM_ROWS)" "$(HTTP_WORKFLOW_ROOT)" "$(HTTP_RUN_NAME)"

smoke-http-demo-schema:
	@bash scripts/24_http.sh "$(WV_TARGET)" demo-schema "$(HTTP_RUN_NAME)" "$(HTTP_DEMO_SCHEMA)"

smoke-http-demo:
	bash scripts/24_http.sh "$(WV_TARGET)" demo "$(HTTP_RUN_NAME)" "$(HTTP_DEMO_SCHEMA)"

catalog-examples-check:
	bash scripts/03_check.sh "$(WV_TARGET)" catalog-records

catalog-up:
	bash scripts/22_catalog.sh "$(WV_TARGET)" up "$(CATALOG_SCHEMA)"

catalog-down:
	bash scripts/22_catalog.sh "$(WV_TARGET)" down "$(CATALOG_SCHEMA)"

catalog-migrate:
	bash scripts/22_catalog.sh "$(WV_TARGET)" migrate "$(CATALOG_SCHEMA)"

catalog-check:
	bash scripts/22_catalog.sh "$(WV_TARGET)" check "$(CATALOG_SCHEMA)"

catalog-test:
	bash scripts/22_catalog.sh "$(WV_TARGET)" test "$(CATALOG_SCHEMA)"

jobs-demo-schema:
	@bash scripts/23_jobs.sh "$(WV_TARGET)" schema-demo "$(JOBS_RUN_NAME)" "$(JOBS_DEMO_SCHEMA)"

jobs-recovery-schema:
	@bash scripts/23_jobs.sh "$(WV_TARGET)" schema-recovery "$(JOBS_RECOVERY_RUN_NAME)" "$(JOBS_RECOVERY_SCHEMA)"

jobs-demo:
	bash scripts/23_jobs.sh "$(WV_TARGET)" demo "$(JOBS_RUN_NAME)" "$(JOBS_DEMO_SCHEMA)"

jobs-recovery-check:
	bash scripts/23_jobs.sh "$(WV_TARGET)" recovery "$(JOBS_RECOVERY_RUN_NAME)" "$(JOBS_RECOVERY_SCHEMA)" "$(JOBS_WORKFLOW_RUN_NAME)"

jobs-worker-once:
	bash scripts/23_jobs.sh "$(WV_TARGET)" worker-once "$(CATALOG_SCHEMA)" "$(JOBS_SOURCE_STORE)" "$(JOBS_RESULT_STORE)" "$(JOBS_NAMESPACE)" "$(JOBS_WORKER_ID)" "$(JOBS_LEASE_SECONDS)" "$(JOBS_HEARTBEAT_SECONDS)" "$(JOBS_MAXIMUM_ROWS)"

workers-up:
	bash scripts/23_jobs.sh "$(WV_TARGET)" workers-up "$(CATALOG_SCHEMA)" "$(JOBS_SOURCE_STORE)" "$(JOBS_RESULT_STORE)" "$(JOBS_NAMESPACE)" "$(JOBS_WORKER_ID)" "$(JOBS_LEASE_SECONDS)" "$(JOBS_HEARTBEAT_SECONDS)" "$(JOBS_MAXIMUM_ROWS)"

workers-down:
	bash scripts/23_jobs.sh "$(WV_TARGET)" workers-down

dump-fetch:
	bash scripts/18_dump_fetch.sh "$(WV_TARGET)" "$(DUMP_SOURCE_NAME)" fetch

dump-sample-verify:
	bash scripts/18_dump_fetch.sh "$(WV_TARGET)" "$(DUMP_SOURCE_NAME)" verify

dump-pilot:
	bash scripts/19_dump_pilot.sh "$(WV_TARGET)" "$(DUMP_RUN_NAME)" "$(DUMP_SOURCE_NAME)" "$(DUMP_PASSAGE_DEVICE)" "$(DUMP_BATCH_RECORDS)" "$(EMBEDDING_BATCH_SIZE)" "$(DUMP_PARTITION_ROWS)" "$(DUMP_CPU_THREADS)" "$(DUMP_BATCH_SOURCE_BYTES)" "$(DUMP_BATCH_ARTIFACT_BYTES)" "$(DUMP_BATCH_PASSAGES)" "$(DUMP_MAX_BATCHES)"

dump-verify:
	bash scripts/20_dump_verify.sh "$(WV_TARGET)" "$(DUMP_RUN_NAME)"

dump-recovery-check:
	bash scripts/21_dump_recovery_check.sh "$(WV_TARGET)" "$(DUMP_RUN_NAME)" "$(DUMP_SOURCE_NAME)" "$(DUMP_PASSAGE_DEVICE)" "$(DUMP_BATCH_RECORDS)" "$(EMBEDDING_BATCH_SIZE)" "$(DUMP_CPU_THREADS)"

selection-demo:
	bash scripts/13_selection_demo.sh "$(WV_TARGET)" "$(SELECTION_RUN_NAME)" "$(PASSAGE_BLOCK_SIZE)" "$(PHRASE_BATCH_SIZE)" "$(EXPORT_PART_ROWS)"

storage-check:
	bash scripts/10_storage_check.sh "$(WV_TARGET)" network

storage-check-local:
	bash scripts/10_storage_check.sh "$(WV_TARGET)" local

storage-demo:
	bash scripts/11_storage_demo.sh "$(WV_TARGET)"

storage-inventory:
	bash scripts/12_storage_inventory.sh "$(WV_TARGET)"

doctor:
	bash scripts/03_check.sh "$(WV_TARGET)" doctor

gpu-doctor:
	bash scripts/04_gpu_check.sh "$(WV_TARGET)"

services-up:
	bash scripts/05_services.sh "$(WV_TARGET)" up

services-down:
	bash scripts/05_services.sh "$(WV_TARGET)" down

service-doctor:
	bash scripts/05_services.sh "$(WV_TARGET)" doctor

model-fetch:
	bash scripts/06_model_fetch.sh "$(WV_TARGET)"

model-runtime-check:
	bash scripts/03_check.sh "$(WV_TARGET)" runtime

model-check:
	bash scripts/14_model_check.sh "$(WV_TARGET)" cpu

model-gpu-check:
	bash scripts/14_model_check.sh "$(WV_TARGET)" cuda

smoke-fetch:
	bash scripts/15_smoke_fetch.sh "$(WV_TARGET)" "$(SMOKE_SOURCE_NAME)"

smoke-cli:
	bash scripts/16_smoke_cli.sh "$(WV_TARGET)" "$(SMOKE_RUN_NAME)" "$(SMOKE_SOURCE_NAME)" "$(SMOKE_PASSAGE_DEVICE)" "$(EMBEDDING_BATCH_SIZE)" "$(QUERY_BATCH_SIZE)" "$(SHARD_ROWS)" "$(PASSAGE_BLOCK_SIZE)" "$(PHRASE_BATCH_SIZE)" "$(EXPORT_PART_ROWS)"

smoke-replay:
	bash scripts/17_smoke_replay.sh "$(WV_TARGET)" "$(SMOKE_RUN_NAME)" "$(REPLAY_PASSAGE_BLOCK_SIZE)" "$(REPLAY_PHRASE_BATCH_SIZE)" "$(REPLAY_EXPORT_PART_ROWS)"

tokenizer-fetch:
	bash scripts/07_tokenizer_fetch.sh "$(WV_TARGET)"

tokenizer-check:
	bash scripts/08_tokenizer_check.sh "$(WV_TARGET)"

passages-demo:
	bash scripts/09_passages_demo.sh "$(WV_TARGET)" "$(RUN_NAME)"

fixtures-verify:
	bash scripts/03_check.sh "$(WV_TARGET)" fixtures

lock:
	bash scripts/lock.sh

image-info:
	bash scripts/image_info.sh "$(WV_TARGET)"
