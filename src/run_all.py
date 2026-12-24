"""Executa o fluxo completo do Spaceship Titanic em ordem."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

for script in [
    "explore.py",
    "cross_validate.py",
    "tune_model.py",
    "benchmark_catboost.py",
    "train_model.py",
    "make_submission.py",
]:
    print(f"\n=== Executando {script} ===", flush=True)
    subprocess.run([sys.executable, str(HERE / script)], check=True)
