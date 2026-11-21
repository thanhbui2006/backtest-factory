import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.join(HERE, ".venv", "bin", "python")
# `python3 run.py` from any Python: switch to this folder's .venv when it exists, so its packages are used.
if os.path.exists(VENV_PY) and os.path.realpath(sys.prefix) != os.path.realpath(os.path.join(HERE, ".venv")):
    os.execv(VENV_PY, [VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])

import uvicorn  # noqa: E402


def main():
    os.chdir(HERE)  # works from any folder: data and code paths are relative to this file
    port = int(os.environ.get("PORT", "8000"))
    print(f"Backtest Factory: http://localhost:{port}")
    # Only the code folders are watched: the data and reference folders are gigabytes of files.
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=port, reload=True,
                reload_dirs=["backend", "atas_orderflow"])


if __name__ == "__main__":
    main()
