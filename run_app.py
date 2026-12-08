"""
One-command launcher for the web app.

    python run_app.py          (or double-click run_app.bat on Windows)

First run: creates a virtual environment in .venv, installs requirements.txt
and downloads the NLTK / spaCy resources (needs internet, a few minutes).
Every run: starts the Streamlit app with the virtual environment's Python and
opens http://localhost:8501 in the browser. Press Ctrl+C to stop it.

Running the virtual environment's own python executable is the same as
"activating" the environment, so no activate command is needed.
"""
import os
import subprocess
import sys
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
VENV_DIR = PROJECT_DIR / ".venv"
SETUP_MARKER = VENV_DIR / "setup_complete.txt"
PORT = 8501
URL = f"http://localhost:{PORT}"


def venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def run(command) -> None:
    command = [str(part) for part in command]
    print("\n>", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_DIR, check=True)


def setup_environment() -> None:
    """Create .venv and install everything, unless a previous run already did."""
    if not venv_python().exists():
        print("Creating the virtual environment in .venv ...")
        venv.create(VENV_DIR, with_pip=True)
    if SETUP_MARKER.exists():
        return
    print("First run: installing libraries. This needs internet and takes a few minutes.")
    python = venv_python()
    run([python, "-m", "pip", "install", "--upgrade", "pip"])
    run([python, "-m", "pip", "install", "-r", "requirements.txt"])
    run([python, "setup_resources.py"])
    SETUP_MARKER.write_text("Setup finished. Delete this file to reinstall the libraries.\n")


def server_is_up() -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # localhost: never use a proxy
    try:
        with opener.open(f"{URL}/_stcore/health", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def start_app() -> int:
    if server_is_up():
        print(f"The app is already running. Opening {URL}")
        webbrowser.open(URL)
        return 0

    command = [str(venv_python()), "-m", "streamlit", "run", "app.py",
               "--server.headless", "true", "--server.port", str(PORT),
               "--browser.gatherUsageStats", "false"]
    print("\nStarting the app (the first start also trains the models if they are missing)...")
    server = subprocess.Popen(command, cwd=PROJECT_DIR)
    try:
        for _ in range(120):
            if server.poll() is not None:
                print("\nThe app stopped while starting. Read the error above.")
                return server.returncode or 1
            if server_is_up():
                print(f"\n  The app is running at {URL}")
                print("  Keep this window open while you use it. Press Ctrl+C to stop.\n", flush=True)
                webbrowser.open(URL)
                break
            time.sleep(1)
        return server.wait()
    except KeyboardInterrupt:
        print("\nStopping the app...")
        server.terminate()
        server.wait()
        return 0


def main() -> int:
    if sys.version_info < (3, 9):
        print("Python 3.9 or newer is required. You have", sys.version.split()[0])
        return 1
    try:
        setup_environment()
    except subprocess.CalledProcessError as error:
        print(f"\nSetup failed (exit code {error.returncode}). Check your internet connection and the error above.")
        return 1
    return start_app()


if __name__ == "__main__":
    sys.exit(main())
