"""Reference controls, scheduled arms, and Morris design."""
import numpy as np
import pandas as pd
DEFAULT_SCENARIOS={f'S{i}_{n}':f'config/scenarios/S{i}_{n}.yaml' for i,n in enumerate(
    ['no_treatment','human_data_injection','critic_feedback','context_reset'])}
REGIMES={'stable':{'verification':.5,'sycophancy':.3},
    'low_verification':{'verification':.15,'sycophancy':.65},
    'no_verification':{'verification':0.,'sycophancy':.5}}

SCHEDULE=list(range(10,100,5))

FACTORIAL={'F00':(False,False,True),'F10':(True,False,True),
    'F01':(False,True,True),'F11':(True,True,True),
    'N10':(True,False,False),'N11':(True,True,False)}

SECONDARY_CONTRASTS={
    'critic_without_support':{'F10':1,'F00':-1},
    'verification_without_critic':{'F01':1,'F00':-1},
    'add_verification_to_critic':{'F11':1,'F10':-1},
    'critic_with_verification':{'F11':1,'F01':-1},
    'factorial_interaction':{'F11':1,'F10':-1,'F01':-1,'F00':1},
    'remove_bonus_without_support':{'N10':1,'F10':-1},
    'remove_bonus_with_support':{'N11':1,'F11':-1}}
FACTORS = {
    'verification': (0., .75), 'sycophancy': (0., .75),
    'ai_accuracy': (.60, .95), 'ai_reuse_ratio': (.25, .95),
    'ai_memory_strength': (.30, .90), 'context_contamination_rate': (.01, .06),
    'memory_decay': (.02, .10), 'human_learning_rate': (.04, .12),
    'human_dependence_rate': (.02, .10), 'human_knowledge': (.50, .90),
    'response_memory_coefficient': (.10, .30),
    'critic_validity_multiplier': (0., 1.50),
    'critic_novelty_multiplier': (0., 1.50),
}

BASE = dict(verification=.5, sycophancy=.3, ai_accuracy=.8, ai_reuse_ratio=.75,
    ai_memory_strength=.6, context_contamination_rate=.03, memory_decay=.05,
    human_learning_rate=.08, human_dependence_rate=.05, human_knowledge=.7,
    response_memory_coefficient=.2, critic_validity_multiplier=1., critic_novelty_multiplier=1.)

def morris_design(trajectories=16, seed=2026112401):
    """Four-level randomized trajectories, signed normalized step 2/3."""
    rng = np.random.default_rng(seed)
    names = list(FACTORS)
    rows = []
    for trajectory in range(trajectories):
        low = rng.integers(0, 2, len(names)) / 3.
        direction = rng.choice([-1., 1.], len(names))
        x = low + (direction < 0) * (2. / 3.)
        order = rng.permutation(len(names))
        for step in range(len(names) + 1):
            row = dict(trajectory=trajectory, step=step, setting=len(rows),
                changed_factor='' if step == 0 else names[order[step-1]])
            for j, name in enumerate(names):
                row['u_' + name] = float(x[j])
                a, b = FACTORS[name]
                row[name] = float(a + x[j] * (b-a))
            rows.append(row)
            if step < len(names):
                j = order[step]
                x[j] += direction[j] * (2. / 3.)
    return pd.DataFrame(rows)
