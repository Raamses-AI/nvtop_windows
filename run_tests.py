#!/usr/bin/env python3
"""The whole test suite, stdlib only: python run_tests.py [-v] [-k pattern].

Works from the repo root with no install step, no pip and no GPU: the suite
talks to a fake nvidia-smi written into a temp dir.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))


def load():
    return unittest.TestLoader().discover(os.path.join(ROOT, "tests"), top_level_dir=ROOT)


def main():
    argv = sys.argv[1:]
    verbosity = 2 if ("-v" in argv or "--verbose" in argv) else 1
    suite = load()
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    print("tests: %d   failures: %d   errors: %d   skipped: %d"
          % (result.testsRun, len(result.failures), len(result.errors),
             len(result.skipped)))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
