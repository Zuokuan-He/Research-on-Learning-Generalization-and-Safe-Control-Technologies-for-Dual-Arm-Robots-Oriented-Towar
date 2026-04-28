#!/usr/bin/env python
"""Backward-compatible wrapper for the renamed multi-GPU training entrypoint."""

import warnings

from lerobot.scripts.train_multi import train_cli


if __name__ == "__main__":
    warnings.warn(
        "`scripts/Multi_train.py` is deprecated. Use `scripts/train_multi.py` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    train_cli()
