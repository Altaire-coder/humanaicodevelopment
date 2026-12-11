"""Run a configured simulation, then analyze, plot, and verify its results."""
from pathlib import Path
import argparse
import sys
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.runner import load_config,execute


def main(default='config/experiments/default.yaml'):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=default)
    parser.add_argument('--output-dir')
    parser.add_argument('--run-count',type=int)
    parser.add_argument('--settings-limit',type=int)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--save-raw',action='store_true')
    parser.add_argument('--simulation-only',action='store_true')
    args=parser.parse_args()
    path=Path(args.config)
    if not path.exists():path=Path(__file__).resolve().parents[1]/args.config
    if not path.exists():path=Path(__file__).resolve().parents[1]/'src/experiments/configs'/Path(args.config).name
    cfg=load_config(path,args.run_count,args.settings_limit)
    if args.save_raw:cfg['save_raw']=True
    target=Path(args.output_dir or 'outputs/'+cfg['study_id'])
    execute(cfg,target,workers=args.workers,resume=args.resume)
    if not args.simulation_only:
        from src.analysis.results import analyze
        from src.visualization.results import plot
        from src.experiments.verify import verify
        analyze(target);plot(target);verify(target)


if __name__=='__main__':main()
