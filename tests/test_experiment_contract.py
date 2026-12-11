"""Output definitions and configuration failures with scientific consequences."""
import json
from pathlib import Path
import numpy as np
import pytest
import yaml
from src.experiments.runner import load_config
from src.experiments.trials import run_trial
from src.analysis.components import classify_edges
from src.analysis.results import interval,transition_interval


def test_unknown_control_is_rejected(tmp_path):
    cfg=yaml.safe_load((Path(__file__).parents[1]/'config/experiments/default.yaml').read_text())
    cfg['parameters']['unimplemented_control']=1
    path=tmp_path/'invalid.yaml';path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='Unsupported parameters'):load_config(path)


def test_ignored_design_overrides_are_rejected(tmp_path):
    root=Path(__file__).parents[1]
    with pytest.raises(ValueError,match='only defined for Morris'):load_config(root/'config/experiments/default.yaml',settings_limit=2)
    cfg=yaml.safe_load((root/'config/experiments/morris.yaml').read_text());cfg['parameters']={'verification':.2}
    path=tmp_path/'invalid.yaml';path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='come from its design'):load_config(path)


def test_root_inclusive_transitions_and_temporal_windows():
    row,states,ideas,classification,legacy,_=run_trial(regime='stable',parameters={},arm='F10',seed=30000,threshold_grid=True)
    assert len(ideas)==101 and ideas.parent_idea_id.isna().sum()==1
    assert len(classification)==9
    assert (classification.den_VE+classification.den_EE).eq(100).all()
    assert json.loads(row['critic_event_steps'])==list(range(10,100,5))
    expected=states.loc[states.time.between(80,99),'error_severity'].mean()-states.loc[states.time.between(20,39),'error_severity'].mean()
    assert abs(row['post_burden_change']-expected)<1e-12
    missing=classify_edges(ideas,0.,1.)
    assert missing['den_EE']==0 and np.isnan(missing['P_EE'])
    assert interval(np.nan,[np.nan])['finite_bootstrap']==0
    boundary=transition_interval(0.,np.zeros(10),boundary=True)
    assert boundary['interval_status']=='boundary_degenerate' and np.isnan(boundary['ci_low'])


def test_short_runs_keep_unavailable_windows_missing():
    row=run_trial(regime='stable',parameters={},arm='F00',seed=7,steps=12)[0]
    assert np.isnan(row['post_burden_change']) and np.isnan(row['reference_burden_change'])


def test_no_treatment_and_scheduled_control_are_equal():
    common=dict(regime='screen',parameters={'verification':.15,'sycophancy':.65},seed=40000)
    policy=run_trial(**common,arm='S0_no_treatment',kind='policy')[0]
    scheduled=run_trial(**common,arm='F00')[0]
    for key in ['co_development_score','mean_error_severity','mean_validity','mean_distortion','n_VE','n_EE']:
        assert abs(policy[key]-scheduled[key])<1e-12
