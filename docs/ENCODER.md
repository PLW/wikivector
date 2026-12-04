# Pinned E5 encoder contract

## Model and compatible space

The Phase 5 baseline is `intfloat/e5-base-v2`, with **both model and tokenizer**
pinned to `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`. It produces 768-dimensional
float32 vectors using attention-masked average pooling and L2 normalization. The
complete input capacity is 512 tokens. These choices follow the
[model card](https://huggingface.co/intfloat/e5-base-v2) and
[immutable model files](https://huggingface.co/intfloat/e5-base-v2/tree/f52bf8ec8c7124536f0efb74aca902b2995e5bcd).

`e5_specification(policy)` describes this space without loading a model. Its
implementation version is
`wikivector.e5.v1:float32-eager-masked-mean-l2-no-tf32`. CPU and CUDA share the
same embedding-space identity. Device, batch size, thread count, actual resolved
package versions and runtime hardware belong in execution reports.

The dependency lock pins Torch 2.11.0+cu128, Transformers 4.57.6 and tokenizers
0.22.2. The same CUDA-capable installation can execute CPU inference without
exposing a GPU.

## Cache boundary

`E5Encoder.from_cache(...)` verifies the six-file model receipt, the matching
five-file tokenizer receipt, file lengths and SHA-256 values before loading.
The local model load uses `local_files_only=True`, `trust_remote_code=False`,
`use_safetensors=True`, float32 and explicit eager attention. It validates the
BERT architecture's hidden size, positional capacity, vocabulary and padding ID.
Weights are loaded once per encoder instance and reused across calls/batches.

Neither module import, model loading nor encoding has a download path. Fetching
is confined to the explicit `model-fetch` operation. Receipts copied from another
machine can be verified offline. `--record-cached` records existing bytes and is
not an independent origin attestation.

### Runtime cache and numeric users

The image and every Compose application service set
`TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor`. This is a disposable runtime cache
on the container's writable temporary filesystem. The pinned model/tokenizer
files continue to use the separately mounted Hugging Face cache.

Pinned Torch 2.11 initializes its Dynamo cache while Transformers imports the
model classes, including for eager E5 inference. Its default cache path calls
`getpass.getuser()`, which can fail for an arbitrary numeric container UID that
has neither a passwd entry nor username environment variables. An explicit
runtime cache path avoids that username lookup. No account creation or change
to the process UID is required.

`make model-runtime-check` verifies cache writability, imports both `AutoModel`
and `BertModel`, checks the effective Torch cache, and performs a basic CPU
operation. It loads no weights and runs without a GPU or services. Ordinary
`make check` includes this gate; the CPU doctor retains its independent checks.

## Exact input construction

`EmbeddingInputBuilder` remains the single owner of role prefixes, metadata,
separators, special tokens and token accounting. E5 requires the literal
`query: ` and `passage: ` prefixes. Default passage metadata retains the Phase 2
policy: title and section path, at most 96 tokenizer tokens, with complete
metadata separately preserved. Default chunks target 384 content tokens with
about 48 tokens of overlap, subject to the complete limit.

Application code uses `encode_prepared(...)`. Every `RenderedInput` is rebuilt
and compared against the shared builder, then its exact stored input IDs are
consumed. The encoder adds padding within its batch; it does not add another
prefix or special token, and never truncates content.

The existing protocol-compatible `encode(rendered_strings)` entry point accepts
already rendered inputs, checks the role prefix, tokenizes without truncation,
and enforces the complete limit. Callers wanting full title/section audit should
use the prepared-input entry point.

Queries exceeding their complete limit fail with an instruction to split the
phrases explicitly. Overlong passages must be rechunked. Validation occurs for
the complete submitted input sequence before any backend batch executes.

## Batching, pooling and normalization

Rows are sorted by `(token_count, original_index)`, then grouped into batches.
Shorter rows receive the configured pad token and a zero attention mask at padded
positions. A single-sequence BERT input uses its default zero token-type IDs.
Outputs are scattered back into original row order before returning a contiguous
`(rows, 768)` NumPy float32 matrix.

For hidden states `h` and attention mask `m`, each row is the sum of unmasked
hidden states divided by the count of unmasked tokens, followed by L2
normalization. Real special tokens participate in pooling; only padding is
excluded. Masked positions are zero-filled before the sum, so even a nonfinite
value at an excluded position cannot contaminate it. An empty mask, nonfinite
unmasked state, zero norm, wrong shape or wrong dtype is an error.

Inference runs in evaluation mode and `torch.inference_mode()`, with autocast
disabled. The adapter scopes IEEE float32 precision for the current Torch global,
CUDA matmul, cuDNN and MKLDNN operation settings, restoring caller settings on
success and failure. This avoids mixing the deprecated TF32 switches with the
new precision APIs. Encoder scopes are serialized within the process; unrelated
code must not concurrently mutate process-global Torch precision/thread settings.

The output boundary checks finiteness, dimension, dtype and nonzero normalized
vectors. Norm tolerance is **1e-5**, evaluated using float64 norms of the stored
float32 coordinates. This is a representation check.

## Two different numerical checks

Independent model executions may differ across hardware or batch shapes.
Integration tests compare coordinates using **absolute tolerance 2e-5** and
**relative tolerance 2e-4**, via `abs(a-b) <= atol + rtol*abs(b)`. Tests cover CPU
and CUDA execution, batch versus single-row calls, permutations, pooling, exact
token IDs, and a complete 512-token input followed by 513-token rejection.

Selection retains Phase 4's operational rule:
`f32-dot-f64-ordered-clamp-gte-v1`. That rule computes ordered binary64 products
and additions from the stored float32 vectors, clamps to the declared cosine
range, and uses inclusive `score >= threshold`. Model test tolerances do not
modify selection membership or excuse a near-threshold difference.

Regenerating embeddings is a new inference execution. Replaying a selection uses
the original saved passage/query vector bytes, and requires exact member and
phrase-evidence equality under the named selector policy.

## Execution and completion evidence

Each encoder reports its pinned embedding-space ID, actual device, package
versions, precision/inference settings, batch size, model load count and lifetime
row/batch counters. The workflow additionally records per-role counters for the
current run, so an already loaded encoder can safely serve another workflow.

The workflow checks actual execution settings against its declared configuration,
publishes an immutable source release, saves query vectors and ordered phrase
IDs, selects and verifies the export, and performs an independent batching replay
before publishing its final completion manifest. Replay verifies artifact and
configuration links without importing Torch, Transformers or tokenizers.

The fake encoders in `tests/fakes.py` remain explicit plumbing doubles. Manually
assigned vectors establish exact workflow expectations. Their behavior is never
reported as E5 inference or semantic retrieval quality.
