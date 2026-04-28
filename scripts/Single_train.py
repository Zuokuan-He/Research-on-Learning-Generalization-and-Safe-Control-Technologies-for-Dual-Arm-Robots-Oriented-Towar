#!/usr/bin/env python
"""Backward-compatible wrapper for the renamed training entrypoint."""

import warnings

from lerobot.scripts.train_single import train_cli


if __name__ == "__main__":
    warnings.warn(
        "`scripts/Single_train.py` is deprecated. Use `scripts/train_single.py` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    train_cli()
