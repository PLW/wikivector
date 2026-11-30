"""Default tests consume bundled fixtures and never fetch model weights."""

import os

# These are set before test imports. Network-level isolation is additionally
# enforced by pytest-socket in the unit target and Docker network_mode: none.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
