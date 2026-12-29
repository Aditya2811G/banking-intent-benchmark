"""Menu for this project. On Windows, double-click START.bat.

Everything is installed inside .venv in this folder, never in your main Python.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
ENV_FILE = ROOT / ".env"

MENU = """
========== BANKING INTENT ROOTMARK ==========
 1  Set up everything and run the tests   (do this first)
 2  Run the baseline
 3  Add my API keys
 4  Run Gemini
 5  Run Groq
 6  Show the results table and chart
 0  Exit
DistilBERT and LoRA need a GPU: use the Colab notebook.
"""


def python(*args) -> bool:
    """Run the .venv Python. True if it finished without an error."""
    return subprocess.call([str(PY), *args], cwd=ROOT) == 0


def venv_works() -> bool:
    if not PY.exists():
        return False
    check = "import sys, pip; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))"
    try:
        return subprocess.call([str(PY), "-c", check], stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def setup() -> bool:
    if not venv_works():
        if VENV.exists():
            old = ROOT / f".venv_old_{int(time.time())}"
            VENV.rename(old)
            print(f"The existing .venv does not work here. It was renamed to {old.name}.")
        print("Creating .venv ...")
        if subprocess.call([sys.executable, "-m", "venv", str(VENV)]) != 0:
            return False
    print("Installing packages inside .venv. This can take several minutes ...")
    if not python("-m", "pip", "install", "-r", "requirements.txt"):
        return False
    print("\n--- Tests", flush=True)
    return python("run.py", "test")


def add_keys() -> bool:
    if not ENV_FILE.exists():
        shutil.copy(ROOT / ".env.example", ENV_FILE)
    print(f"Put your keys in this file, then save and close it:\n  {ENV_FILE}")
    if os.name == "nt":
        subprocess.call(["notepad", str(ENV_FILE)])
    return True


def has_key(name: str) -> bool:
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith(name + "="):
                value = line.split("=", 1)[1].strip()
                return bool(value) and value != "paste_your_key_here"
    return False


def llm(provider: str) -> bool:
    name = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}[provider]
    if not has_key(name):
        print(f"{name} is missing. Choose 3 first.")
        return False
    return (python("run.py", "llm", provider, "zero")
            and python("run.py", "llm", provider, "few"))


def results() -> bool:
    ok = python("run.py", "report")
    if ok and os.name == "nt":
        os.startfile(ROOT / "reports" / "accuracy_vs_latency.png")
    return ok


ACTIONS = {
    "1": setup,
    "2": lambda: python("run.py", "baseline"),
    "3": add_keys,
    "4": lambda: llm("gemini"),
    "5": lambda: llm("groq"),
    "6": results,
}


def main() -> None:
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        print(f"This needs Python 3.10 to 3.13, but this is {sys.version.split()[0]}.")
        return
    while True:
        print(MENU, flush=True)
        try:
            choice = input("Type a number and press Enter: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if choice == "0":
            return
        if choice not in ACTIONS:
            print("Please type a number from the menu.")
            continue
        if choice not in ("1", "3") and not venv_works():
            print("Not set up yet. Choose 1 first.")
            continue
        try:
            ok = ACTIONS[choice]()
        except KeyboardInterrupt:
            print("\nStopped.")
            continue
        print("\n===== DONE =====" if ok else
              "\n===== THIS STEP DID NOT FINISH. Take a screenshot of this window. =====", flush=True)


if __name__ == "__main__":
    main()
