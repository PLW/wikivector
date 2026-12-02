# Reviewed Phase 3 storage examples

`storage_oracle.json` contains six **handwritten** three-dimensional vectors in
the exact order of the reviewed Phase 2 attention/harbor passages. The vectors
are signed coordinate axes. They test serialization and row identity, with no
claim about semantic similarity or retrieval quality. The explicit passage IDs
prevent a silently changed fixture order from passing.

The generated records include a document descriptor, passage descriptor, vector
descriptor with aligned mapping reference, accepted stage receipt, complete
release, publication result and clean inventory. There are 17 exported schemas
in `schemas/phase3/`; old Phase 1 and Phase 2 schemas remain unchanged.

Run from the repository (inside the configured tool container when using Docker):

```bash
python scripts/phase3_examples.py
```

The default gate recreates a temporary store, publishes and independently reads
every oracle row, compares the records/schemas with these reviewed examples and
checks the catalog. It does not modify this directory, fetch a tokenizer, load
weights or contact a database. `--write` deliberately refreshes generated JSON
and schemas after a reviewed code change; it never rewrites the handwritten
oracle or the Phase 2 source examples.

Expected oracle results: **2 source revisions, 2 canonical documents, 6 passages,
1 document shard, 3 passage shards, 3 embedding shards, 1 accepted stage, 1 release,
26 reachable files, no unreferenced files, no temporary files**. These example
passages are synthetic MIT-licensed fixtures inherited from Phase 2.
