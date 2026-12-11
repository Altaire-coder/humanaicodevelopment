from pathlib import Path
import argparse
import sys
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.verify import verify
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input-dir',required=True)
    verify(parser.parse_args().input_dir)
