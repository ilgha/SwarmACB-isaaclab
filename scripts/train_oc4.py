#!/usr/bin/env python3
"""OC4: train a reusable recurrent option library or adapt a frozen one."""

import multiprocessing as mp

from train_oc3 import main


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main(oc4=True))
