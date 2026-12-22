"""Streamlit Community Cloud entry point (frontend only).

Community Cloud installs the requirements.txt next to this file (just Streamlit and
requests, no torch), then this script runs the normal app.py from the repository root.
The backend runs elsewhere (e.g. Render); configure it in the app's Secrets:

    API_BASE_URL = "https://<your-service>.onrender.com"
    APP_API_KEY = "<APP_API_KEY from Render>"

Root-level secrets are exposed to the app as environment variables, which is where
frontend/api_client.py reads them.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
