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

.PHONY: help init init-scratch host-check host-check-cpu dev-build config-check lint typecheck test-unit check contracts-check doctor gpu-doctor services-up services-down service-doctor model-fetch fixtures-verify lock image-info
.PHONY: tokenizer-fetch tokenizer-check passages-demo passage-examples-check
.PHONY: storage-check storage-check-local storage-demo storage-inventory storage-examples-check
.PHONY: selection-examples-check selection-demo

help:
	@printf '%s\n' 'WikiVector commands (WV_TARGET=a10 or h100):' '  make init ARTIFACT_ROOT=/lambda/nfs/NAME/wikivector/a10 [STATE_ROOT=/ssd/work]' '  make init STORAGE_MODE=external-copy ARTIFACT_ROOT=/absolute/local/path  external copy remains unverified' '  make host-check         inspect host Docker/Compose/NVIDIA' '  make dev-build          build the one shared application image' '  make check              Ruff, format, mypy, fixtures, contracts, offline tests, CPU doctor' '  make contracts-check    verify frozen schemas, example links and checksums' '  make gpu-doctor         host/container GPU qualification; no model downloads' '  make image-info         record local image ID and available registry digest' '  make services-up        optional PostgreSQL/Qdrant startup and readiness' '  make services-down      stop optional services; retain data' '  make service-doctor     optional service checks' '  make tokenizer-fetch    explicit download of five pinned tokenizer files; no weights' '  make tokenizer-check    cached real-tokenizer integration, network disabled' '  make passages-demo RUN_NAME=review1  build the four attributed article fixtures' '  make storage-check      qualify the actual NFS mount with process interruption tests' '  make storage-check-local  run the same checks locally; no NFS qualification claim' '  make storage-demo       publish six manually specified vectors in dev' '  make storage-inventory  reconcile committed and unreferenced files without deleting' '  make model-fetch        explicit network-enabled model download' '  make lock               regenerate the dependency lock (explicit network operation)' '  make init-scratch SCRATCH_ROOT=/absolute/path  CPU CI only; not persistent'

	@printf '%s\n' '  make selection-examples-check  verify exact selection schemas and handwritten oracle' '  make selection-demo SELECTION_RUN_NAME=phase4-review1  run and export all seven arithmetic cases'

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
