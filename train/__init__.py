"""Training scripts (SFT, GRPO) and their model code; needs `uv sync --group train`."""

import os

# Long prompts on small GPUs fragment the allocator; let it grow segments instead.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
