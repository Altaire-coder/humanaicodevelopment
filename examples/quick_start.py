"""Small reproducible run from the repository root."""
import subprocess
import sys
subprocess.run([sys.executable,"-m","scripts.run_experiment","--config","config/experiments/default.yaml",
                "--run-count","2","--workers","2","--output-dir","outputs/example"],check=True)
