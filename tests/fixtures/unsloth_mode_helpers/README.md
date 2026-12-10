# Pinned Unsloth mode helpers

`methods.json` contains three native static method bodies from Unsloth commit
`29edef68a8815979bafbc864ac94372de4650c05`, matching the training recipe:

- `FastBaseModel.for_training` and `FastBaseModel.for_inference` from
  [vision.py](https://github.com/unslothai/unsloth/blob/29edef68a8815979bafbc864ac94372de4650c05/unsloth/models/vision.py).
- `FastLlamaModel.for_training` from
  [llama.py](https://github.com/unslothai/unsloth/blob/29edef68a8815979bafbc864ac94372de4650c05/unsloth/models/llama.py).

Extraction changes: the methods are dedented and stored as JSON strings; their
bodies are otherwise unchanged. Tests strip the `staticmethod` decorator in the
AST before compiling each method with an isolated environment dictionary and
without importing Unsloth, Torch, or CUDA. This fixture reproduces the delegated
attribute deletion failure and verifies the corrected native mode lifecycle.
It is test evidence, not a runtime patch. Refresh it when the pinned commit changes.

Both source files carry the following notice, retained verbatim:

```text
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
```

The full upstream [Apache 2.0 license](LICENSE) is copied from the same pinned
commit (upstream Git blob `8894f17a3bc6c0b55fa3d18846f1f24dfdd5598b`).

