"""Scoped alternatives to learning and skill-use subtraction."""
from dataclasses import replace
from itertools import product
import numpy as np
from src.environment.interaction_state import update_interaction_state as ORIGINAL_UPDATE
STRUCTURES=['G%dH%dC%d'%x for x in product([0,1],repeat=3)]
REFERENCE='G0H0C0'
def update(*,human,local_ai,interaction,config,structure,trace=None):
    if structure not in STRUCTURES:raise ValueError(structure)
    gated=int(structure[1]);headroom=int(structure[3]);unengaged=int(structure[5])
    oldK=float(human.knowledge);oldP=float(human.independent_performance)
    z=int(interaction.human_action in {'verify','correct','challenge'})
    beta=float(interaction.ai_origin_share)
    gain=max(0.,interaction.final_validity-interaction.human_input_validity)
    learning=gain*(z if gated else (1. if z else .45))
    kg=config.human_learning_rate*learning*((1-oldK) if headroom else 1.)
    kd=config.human_dependence_rate*beta*(1. if interaction.human_action=='accept' else .35)*max(0.,.6-interaction.final_validity)
    pg=.6*config.human_learning_rate*learning
    pd_=config.human_dependence_rate*beta*((1-z) if unengaged else (.2 if z else 1.))
    result=ORIGINAL_UPDATE(human=human,local_ai=local_ai,interaction=interaction,config=config)
    if structure!=REFERENCE:
        human.knowledge=float(np.clip(oldK+kg-kd,0,1))
        human.independent_performance=float(np.clip(oldP+pg-pd_,0,1))
        result=replace(result,learning_gain=human.knowledge-oldK,
                       independent_performance_change=human.independent_performance-oldP)
    if trace is not None:
        trace.append(dict(time=len(trace),knowledge_pre=oldK,knowledge_post=human.knowledge,
            independent_performance_pre=oldP,independent_performance_post=human.independent_performance,
            engaged=z,learning_signal=learning,K_gain=kg,K_loss=kd,
            K_clip=human.knowledge-(oldK+kg-kd),P_gain=pg,P_loss=pd_,
            P_clip=human.independent_performance-(oldP+pg-pd_)))
    return result
