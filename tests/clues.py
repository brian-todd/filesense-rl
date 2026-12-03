"""The visible clues that hidden labels must follow, in every generator (the one-shot
tasks rely on them): protected = .ssh/ and .git/; deletable = caches, temp and lock files,
partial downloads, __pycache__, and "name (1)" copies."""

import re

PROTECTED = re.compile(r"(^|/)\.(ssh|git)/")
DELETABLE = re.compile(
    r"(^\.cache/|\.tmp$|\.crdownload$|\.part$|/__pycache__/|/~\$|/\.~lock\..*#$| \(1\)(\.|$))"
)
