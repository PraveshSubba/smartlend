"""Start the API using configs/api.yaml.

Usage (from the project root):  python scripts/run_api.py
"""
import sys

import uvicorn

from smartlend.config import PROJECT_ROOT
from smartlend.serving.registry import load_api_config

# `api/` lives at the project root, which is not on sys.path when this script runs from scripts/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    cfg = load_api_config()
    uvicorn.run("api.main:app", host=cfg["host"], port=int(cfg["port"]), reload=False)