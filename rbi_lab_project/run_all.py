"""Runs every module, one after another."""
import subprocess, sys
from pathlib import Path

folder = Path(__file__).parent / "modules"
for script in sorted(folder.glob("co*_*.py")):
    if script.name == "common.py":
        continue
    print("\nRunning", script.name)
    subprocess.run([sys.executable, script.name], cwd=folder, check=True)
