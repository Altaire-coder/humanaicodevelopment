"""Configuration-driven, checkpointed simulation execution."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import platform
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from src.experiments.design import BASE,FACTORS,REGIMES,morris_design
from src.experiments.learning_rules import STRUCTURES
from src.experiments.trials import run_trial


def source_hashes():
    root=Path(__file__).resolve().parents[1]
    paths=list(root.rglob('*.py'))+list((root.parent/'scripts').rglob('*.py'))
    return {p.relative_to(root.parent).as_posix():sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if '__pycache__' not in p.parts}


def load_config(path,run_count=None,settings_limit=None):
    cfg=yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    allowed={'study_id','kind','steps','seed_start','run_count','parameters','regimes','structures','arms',
             'families','analysis','threshold_grid','save_raw','morris','scenario_directory'}
    unknown=set(cfg)-allowed
    if unknown:raise ValueError('Unsupported configuration keys: '+', '.join(sorted(unknown)))
    original_count=int(cfg['run_count']);cfg['run_count']=int(run_count) if run_count is not None else original_count
    if cfg['run_count']<1 or int(cfg['steps'])<1:raise ValueError('Positive steps and run_count required')
    cfg['smoke_run']=cfg['run_count']!=original_count or settings_limit is not None
    cfg['settings_limit']=settings_limit
    if settings_limit is not None and settings_limit<1:raise ValueError('settings-limit must be positive')
    if cfg['kind'] not in ['policy','scheduled','confirmation','morris']:raise ValueError('Unknown experiment kind')
    if settings_limit is not None and cfg['kind']!='morris':raise ValueError('settings-limit is only defined for Morris designs')
    if cfg['kind']=='morris' and (cfg.get('parameters') or cfg.get('regimes')):
        raise ValueError('Morris controls come from its design; remove parameters/regimes overrides')
    if cfg['kind']!='morris' and cfg.get('morris'):raise ValueError('Morris settings require kind: morris')
    if cfg['kind']!='confirmation' and cfg.get('families'):raise ValueError('Families require kind: confirmation')
    cfg.setdefault('structures',['G0H0C0'])
    if not set(cfg['structures']).issubset(STRUCTURES):raise ValueError('Unknown learning structure')
    cfg.setdefault('parameters',{});cfg.setdefault('analysis',{})
    unknown=set(cfg['analysis'])-{'status','bootstrap_seed','bootstrap_draws','bootstrap_method'}
    if unknown:raise ValueError('Unsupported analysis settings: '+', '.join(sorted(unknown)))
    if cfg['analysis'].get('bootstrap_method','multinomial') not in ['multinomial','indices']:
        raise ValueError('Unknown bootstrap method')
    if int(cfg['analysis'].get('bootstrap_draws',10000))<1:raise ValueError('Positive bootstrap draw count required')
    unknown=set(cfg.get('morris',{}))-{'trajectories','design_seed'}
    if unknown:raise ValueError('Unsupported Morris settings: '+', '.join(sorted(unknown)))
    if cfg['kind']=='confirmation':
        if set(cfg.get('families',{}))!={'policy','scheduled'}:raise ValueError('Confirmation requires policy and scheduled families')
        if cfg.get('arms'):raise ValueError('Confirmation arms are specified through families')
        required={'policy':{'S0_no_treatment','S1_human_data_injection','S2_critic_feedback','S3_context_reset'},
                  'scheduled':{'F00','F10','F01','F11','N10','N11'}}
        if any(set(cfg['families'][k])!=v for k,v in required.items()) or set(cfg.get('regimes',REGIMES))!=set(REGIMES):
            raise ValueError('Confirmation retains its original regimes and test families; use scheduled/policy for extensions')
        arms=cfg['families']
    else:arms={cfg['kind']:cfg['arms']}
    policies={'S0_no_treatment','S1_human_data_injection','S2_critic_feedback','S3_context_reset'}
    scheduled={'F00','F10','F01','F11','N10','N11','D10','I10'}
    for family,names in arms.items():
        supported=policies if family=='policy' else (policies|scheduled if family=='morris' else scheduled)
        if not names or len(set(names))!=len(names) or not set(names).issubset(supported):
            raise ValueError('Unknown or repeated intervention arms')
    if set(cfg['parameters'])-set(FACTORS):raise ValueError('Unsupported parameters')
    cfg.setdefault('regimes',REGIMES)
    for controls in cfg['regimes'].values():
        if set(controls)-set(FACTORS):raise ValueError('Unsupported regime controls')
    if cfg.get('scenario_directory'):
        cfg['scenario_directory']=str((Path(path).resolve().parent/cfg['scenario_directory']).resolve())
    return cfg


def worker(task):
    cfg,target,setting,parameters,regime,structure,families,seeds,stem=task
    records=[];states=[];ideas=[];classifications=[];legacy=[]
    for family,arms in families.items():
        for seed in seeds:
            for arm in arms:
                row,state,idea,classification,historical,frames=run_trial(regime=regime,parameters=parameters,
                    arm=arm,seed=seed,structure=structure,kind=family,steps=cfg['steps'],setting=setting,
                    threshold_grid=cfg.get('threshold_grid',False),scenario_directory=cfg.get('scenario_directory'))
                records.append(row);states.append(state);ideas.append(idea);classifications.append(classification);legacy.append(historical)
                if cfg.get('save_raw',False):
                    folder=Path(target)/'raw'/f'{setting}_{structure}_{regime}_{family}_{arm}_{seed}'
                    folder.mkdir(parents=True,exist_ok=True)
                    for name,frame in frames.items():frame.to_parquet(folder/(name+'.parquet'),index=False)
    folder=Path(target)/'checkpoints'
    for kind,frame in [('outcomes',pd.DataFrame(records)),('steps',pd.concat(states,ignore_index=True)),
        ('ideas',pd.concat(ideas,ignore_index=True)),('classifications',pd.concat(classifications,ignore_index=True)),
        ('legacy_trace_only',pd.DataFrame(legacy))]:
        frame.reindex(sorted(frame.columns),axis=1).to_parquet(folder/(stem+'_'+kind+'.parquet'),index=False)
    (folder/(stem+'.complete.json')).write_text(json.dumps(dict(runs=len(records))))
    return stem


def execute(cfg,target,workers=4,resume=False):
    target=Path(target);protocol=target/'protocol.json'
    scientific={k:v for k,v in cfg.items() if k!='scenario_directory'}
    scenario_root=Path(cfg.get('scenario_directory') or Path(__file__).parent/'scenarios')
    payload=dict(configuration=scientific,source_hashes=source_hashes(),
        scenario_hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(scenario_root.glob('*.yaml'))},python=platform.python_version(),
        package_version='0.4.0',default_engine_version='0.2.0',
        analysis_status='Exploratory smoke' if cfg['smoke_run'] else cfg['analysis'].get('status','Exploratory'))
    if protocol.exists():
        if not resume:raise FileExistsError('Output exists; select a new output directory or use --resume')
        prior=json.loads(protocol.read_bytes())
        if prior!=payload:raise ValueError('Resume configuration/source differs from the recorded protocol')
    else:
        target.mkdir(parents=True,exist_ok=True);protocol.write_text(json.dumps(payload,indent=2))
    (target/'checkpoints').mkdir(exist_ok=True);tasks=[]
    if cfg['kind']=='morris':
        design=morris_design(trajectories=cfg.get('morris',{}).get('trajectories',16),seed=cfg.get('morris',{}).get('design_seed',2026112401))
        if cfg['settings_limit'] is not None:design=design.iloc[:cfg['settings_limit']]
        design.to_csv(target/'design.csv',index=False)
        settings=[(int(r.setting),{k:float(r[k]) for k in FACTORS},'screen') for _,r in design.iterrows()]
    else:settings=[(-1,dict(BASE,**cfg['parameters'],**controls),regime) for regime,controls in cfg['regimes'].items()]
    for setting,parameters,regime in settings:
        if cfg['kind']=='confirmation':families=cfg['families']
        elif cfg['kind']=='morris':
            families={'scheduled':[a for a in cfg['arms'] if not a.startswith('S')],
                      'policy':[a for a in cfg['arms'] if a.startswith('S')]}
            families={k:v for k,v in families.items() if v}
        else:families={cfg['kind']:cfg['arms']}
        for structure in cfg['structures']:
            for start in range(cfg['seed_start'],cfg['seed_start']+cfg['run_count'],10):
                seeds=list(range(start,min(start+10,cfg['seed_start']+cfg['run_count'])))
                stem=f's{setting}_{regime}_{structure}_{start}'
                if not (target/'checkpoints'/(stem+'.complete.json')).exists():
                    tasks.append((cfg,str(target),setting,parameters,regime,structure,families,seeds,stem))
    if workers==1:
        for i,task in enumerate(tasks,1):print(f'{i}/{len(tasks)} batches: '+worker(task),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,stem in enumerate(pool.map(worker,tasks),1):print(f'{i}/{len(tasks)} batches: {stem}',flush=True)
    simulation=target/'simulation';simulation.mkdir(exist_ok=True)
    for kind in ['outcomes','steps','ideas','classifications','legacy_trace_only']:
        paths=sorted((target/'checkpoints').glob('*_'+kind+'.parquet'))
        # Shared column order makes mixed intervention families portable.
        tables=[pd.read_parquet(path) for path in paths]
        pd.concat(tables,ignore_index=True).to_parquet(simulation/(kind+'.parquet'),index=False)
    data=pd.read_parquet(simulation/'outcomes.parquet')
    keys=['setting','regime','structure','family','arm','seed']
    if data.duplicated(keys).any():raise ValueError('Duplicate trials in assembled output')
    expected=len(settings)*len(cfg['structures'])*cfg['run_count']*sum(len(v) for v in families.values())
    if len(data)!=expected:raise ValueError('Incomplete experiment')
    report=dict(complete=True,runs=len(data),cycles=len(data)*cfg['steps'],
        protocol_sha256=sha256(protocol.read_bytes()).hexdigest(),
        artifacts={p.name:sha256(p.read_bytes()).hexdigest() for p in simulation.glob('*.parquet')})
    (target/'complete.json').write_text(json.dumps(report,indent=2))
    print(f'Completed {len(data)} trials: {target}',flush=True)
