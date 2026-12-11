"""Replay selected frozen outcomes independently of private project files."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import numpy as np
from src.experiments.trials import run_trial


def check_case(case):
    arguments={k:v for k,v in case.items() if k not in ['expected','source']}
    actual=run_trial(**arguments)[0]
    errors={key:abs(actual[key]-value) for key,value in case['expected'].items()}
    for key,value in case['expected'].items():
        np.testing.assert_allclose(actual[key],value,atol=1e-12,rtol=0,
            err_msg=f"{case['source']} / {case['regime']} / {case['structure']} / {case['arm']} / {key}")
    return max(errors.values(),default=0.)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    fixture=Path(__file__).resolve().parents[1]/'examples/reference_cases.json'
    if not fixture.exists():fixture=Path(__file__).resolve().parents[1]/'src/experiments/reference_cases.json'
    cases=json.loads(fixture.read_bytes())['cases']
    if args.workers==1:errors=list(map(check_case,cases))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:errors=list(pool.map(check_case,cases))
    result=dict(status='passed',cases=len(cases),maximum_absolute_difference=max(errors),absolute_tolerance=1e-12)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
