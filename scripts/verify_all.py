"""Run every verification stage and print a pass/fail table.

Usage (project root):  python scripts/verify_all.py
Exit code is 0 only if every stage passes. Stages that cannot run (for example no database) show SKIP.
"""
from __future__ import annotations

import subprocess
import sys
import time

from smartlend.config import PROJECT_ROOT

STAGES = [
    ("unit tests", [sys.executable, "-m", "pytest", "-q", "-m", "unit", "-p", "no:cacheprovider"]),
    ("integration tests", [sys.executable, "-m", "pytest", "-q", "-m", "integration", "-p", "no:cacheprovider"]),
    ("api imports cleanly", [sys.executable, "-c", "import api.main"]),
    ("dashboard modules import", [sys.executable, "-c",
                                  "from smartlend.dashboard_support import constants, fmt, api_client, queries"]),
]


def main() -> None:
    rows, failed = [], False
    for name, cmd in STAGES:
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
        tail = [ln for ln in (proc.stdout + proc.stderr).strip().splitlines() if ln.strip()]
        summary = tail[-1] if tail else ""
        if proc.returncode == 0:
            status = "SKIP" if ("skipped" in summary and "passed" not in summary) else "PASS"
        elif proc.returncode == 5:                      # pytest: no tests collected for the marker
            status = "SKIP"
        else:
            status, failed = "FAIL", True
        rows.append((name, status, f"{time.time() - t0:.0f}s", summary[:90]))
        if status == "FAIL":
            print(proc.stdout[-2500:], proc.stderr[-1500:])
    print()
    width = max(len(r[0]) for r in rows)
    for name, status, secs, summary in rows:
        print(f"{name:<{width}}  {status:<5} {secs:>5}  {summary}")
    print()
    print("ALL STAGES PASSED" if not failed else "VERIFICATION FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()