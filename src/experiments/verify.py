"""Output integrity, state accounting, and root-inclusive ancestry checks."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from src.analysis.components import classify_edges,development_from_components,DEVELOPMENT
from src.experiments.runner import source_hashes


def verify(directory):
    directory=Path(directory);complete=json.loads((directory/'complete.json').read_bytes())
    protocol=json.loads((directory/'protocol.json').read_bytes());steps=int(protocol['configuration']['steps'])
    assert source_hashes()==protocol['source_hashes'],'Current code differs from the recorded run; use its versioned source archive'
    assert sha256((directory/'protocol.json').read_bytes()).hexdigest()==complete['protocol_sha256']
    for name,value in complete['artifacts'].items():assert sha256((directory/'simulation'/name).read_bytes()).hexdigest()==value,name
    data=pd.read_parquet(directory/'simulation/outcomes.parquet')
    states=pd.read_parquet(directory/'simulation/steps.parquet')
    ideas=pd.read_parquet(directory/'simulation/ideas.parquet')
    keys=['setting','regime','structure','family','arm','seed']
    assert len(data)==complete['runs'] and len(states)==len(data)*steps
    assert not data.duplicated(keys).any() and not states.duplicated(keys+['time']).any()
    np.testing.assert_allclose(data.mean_error_severity,.65*(1-data.mean_validity)+.35*data.mean_distortion,atol=1e-12)
    np.testing.assert_allclose(data.co_development_score,development_from_components(data[['dev_'+m for m in DEVELOPMENT]].to_numpy()),atol=1e-12)
    for prefix,variable in [('K','knowledge'),('P','independent_performance')]:
        np.testing.assert_allclose(states[variable+'_post']-states[variable+'_pre'],
            states[prefix+'_gain']-states[prefix+'_loss']+states[prefix+'_clip'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(data[variable+'_change'],data[prefix+'_gain_sum']-data[prefix+'_loss_sum']+data[prefix+'_clip_sum'],atol=1e-12)
        g=states.sort_values(keys+['time']);previous=g.groupby(keys)[variable+'_post'].shift();mask=g.time.gt(0)
        np.testing.assert_allclose(g.loc[mask,variable+'_pre'],previous[mask],atol=1e-12)
    roots=edges=0
    lookup=data.set_index(keys)
    for key,group in ideas.groupby(keys,sort=False):
        assert len(group)==steps+1 and group.parent_idea_id.isna().sum()==1
        count=classify_edges(group,.6,.4);assert count['den_VE']+count['den_EE']==steps
        for name in ['n_VE','den_VE','n_EE','den_EE']:assert count[name]==lookup.loc[key,name]
        roots+=1;edges+=steps
    report=dict(status='passed',runs=len(data),cycles=len(states),initial_roots=roots,ancestry_edges=edges,
        source_manifest_recorded=True,severity_and_development_formula=True,state_accounting=True,
        independent_human_review='not assessed by automated checks')
    (directory/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return report
