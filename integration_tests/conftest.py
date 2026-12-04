"""Test suites build with strict lowering: an internal error of a table-read recogniser fails the build.

Markers: ``fuzz_full`` (the full shape fuzz, a seed from MX_CY_FUZZ_SEED or random, printed) and ``stress``
(free-threaded race tests) are left out of the default run. Select them with ``-m fuzz_full`` or ``-m stress``.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MX_CY_STRICT_LOWERING", "1")

# The suites run with --import-mode=importlib from any directory (CI: a temporary one), which puts no test directory
# on sys.path: the helper modules beside the tests (forms_probe, test_table_probe, _c_refcounts, table_matrix_*) are
# found through these two entries.
for _path in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / "table_matrix"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

OPT_IN = ("fuzz_full", "stress")


def pytest_configure(config):
    config.addinivalue_line("markers", "fuzz_full: the full table-read shape fuzz (scheduled job; seed printed)")
    config.addinivalue_line("markers", "stress: free-threaded race tests of the table holds (scheduled job)")


def pytest_collection_modifyitems(config, items):
    chosen = config.getoption("-m") or ""
    left = [m for m in OPT_IN if m not in chosen]
    if not left:
        return
    kept, dropped = [], []
    for item in items:
        (dropped if any(item.get_closest_marker(m) for m in left) else kept).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept
