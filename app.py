"""Convenient root entry point for HireMatch AI.

Usage:
    python app.py                      # Start local Web UI at http://127.0.0.1:8000
    python app.py --port 8080          # Start Web UI on custom port
    python app.py --cli --sample       # Run CLI demo on bundled sample files
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hirematch.cli import main as cli_main
from hirematch.web import serve


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        return cli_main(sys.argv[2:])

    parser = argparse.ArgumentParser(description="Launch the HireMatch AI local web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000).")
    args = parser.parse_args()
    serve(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
