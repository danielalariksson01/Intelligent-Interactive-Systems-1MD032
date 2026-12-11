"""Build the end-of-interview report from a session log.

    python scripts/make_report.py                       # the newest session
    python scripts/make_report.py artifacts/sessions/interview-20261211-120000.json

Writes the .html next to the .json and opens it in the browser.
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affect_chat.report import write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", nargs="?", help="Session log (.json); default: the newest one")
    parser.add_argument("--no-open", action="store_true", help="Do not open the report")
    args = parser.parse_args()
    if args.session:
        path = Path(args.session)
    else:
        logs = sorted((ROOT / "artifacts" / "sessions").glob("interview-*.json"))
        if not logs:
            raise SystemExit("No session logs in artifacts/sessions yet: run scripts/run_interview.py first.")
        path = logs[-1]
    report = write_report(path)
    print(f"Report: {report}")
    if not args.no_open:
        webbrowser.open(report.resolve().as_uri())


if __name__ == "__main__":
    main()
