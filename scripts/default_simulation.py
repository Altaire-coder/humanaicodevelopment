"""Default 100 matched-seed analysis of the four original policies."""
from pathlib import Path
import sys
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_experiment import main
if __name__=='__main__':main()
