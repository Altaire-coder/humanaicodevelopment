# Human-AI Codevelopment Simulation

Version: **v0.4.0 research package**. Baseline numerical engine: **v0.2.0**.

This package studies repeated collaboration between a simulated human and a parameterized AI response generator. It follows revised ideas, human learning and independent performance, reliance, local context, and intervention policies. The associated study is:

> From Co-Development to Recursive Degradation: A Lineage-Aware Simulation of Error Trajectories in Human-AI Feedback Loops

Project repository: [Altaire-coder/humanaicodevelopment](https://github.com/Altaire-coder/humanaicodevelopment).

## Repository layout

```text
config/                 Editable scenario and experiment YAML files
examples/               Small demonstrations and numerical reference cases
scripts/                Run, analyze, plot, and verify commands
src/                    Numerical engine, experiments, metrics, and analysis
tests/                  Engine, intervention, and numerical regression checks
```

Manuscripts, internal notes, generated outputs, environments, and caches are excluded. Each run creates its own `outputs/<study>/` directory.

## Installation

Python 3.12 is recommended and used for numerical checks. The source requires Python 3.10 or later; cross-version numerical identity has not been established.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

On macOS/Linux activate with `source .venv/bin/activate`. For the recorded numerical dependency versions, install `requirements-analysis.txt` before `pip install -e .`.

## Default analysis

Run commands from the repository root:

```bash
python scripts/default_simulation.py
```

The default compares S0-S3 at 100 matched seeds and 100 steps in the stable reference condition (400 simulated runs). It writes simulation tables, matched analysis tables, figures, and verification results to `outputs/default/`.

A small check uses two matched seeds:

```bash
python -m scripts.run_experiment --config config/experiments/default.yaml --run-count 2 --workers 2 --output-dir outputs/quick_check
```

## Additional experiments

```bash
python -m scripts.run_experiment --config config/experiments/confirmation.yaml
python -m scripts.run_experiment --config config/experiments/factorial.yaml
python -m scripts.run_experiment --config config/experiments/novelty.yaml
python -m scripts.run_experiment --config config/experiments/validity.yaml
python -m scripts.run_experiment --config config/experiments/structural.yaml
python -m scripts.run_experiment --config config/experiments/morris.yaml
python -m scripts.run_experiment --config config/experiments/stress.yaml
```

| Configuration | Design | Reference seeds | Runs |
| --- | --- | --- | ---: |
| confirmation | Three regimes; original four policies plus six scheduled arms | 30000-30099 | 3000 |
| factorial | Neither, critic, verification, both | 30000-30099 | 1200 |
| novelty | Factorial plus removal of direct novelty increments | 30000-30099 | 1800 |
| validity | No critic, full critic, no direct validity increment, validity increment only | 30000-30099 | 1200 |
| structural | Eight learning/headroom/use-cost rules, four scheduled arms, three regimes | 60000-60099 | 9600 |
| morris | 224 design settings; six scheduled arms and original S0/S2 policies | 40000-40007 | 14336 |

Use `--workers 4` to select process workers. `--run-count` and `--settings-limit` create explicitly labeled smoke/exploratory runs. Use a separate output directory for changed configurations. `--resume` checks that the recorded configuration, source hashes, and scenario hashes still match. `--save-raw` additionally retains all numerical-engine frame tables.

For a small Morris check:

```bash
python -m scripts.run_experiment --config config/experiments/morris.yaml --settings-limit 2 --run-count 2 --output-dir outputs/morris_check
```

The full confirmation configuration retains the original six primary tests and a separate 42-test secondary family, with Holm-adjusted p values and Bonferroni simultaneous intervals. Other intervals are descriptive whole matched-seed bootstrap intervals. Replaying a supplied configuration does not create a new preregistration. Numerical reference fixtures identify selected previously generated outcomes; they do not establish empirical model validity.

## Policies and structural choices

- S0: no treatment.
- S1: one-shot independent human-origin information injection.
- S2: repetition-triggered critic feedback.
- S3: contamination-triggered context reset.
- F00/F10/F01/F11: neither/critic/verification/both at the same scheduled opportunities.
- N10/N11: remove only the direct novelty increment.
- D10/I10: remove only the direct validity increment / apply only that increment.

The structural configurations preserve the baseline and vary three choices:

| Bit | Zero | One |
| --- | --- | --- |
| G | Positive revision gain with the reference engagement multiplier | Gains gated to verify/correct/challenge actions |
| H | Additive knowledge gain | Gain proportional to remaining knowledge headroom |
| C | Reference use subtraction, including a reduced engaged-use term | Subtraction on unengaged use only |

`G0H0C0` is the baseline; `G1H1C1` combines all alternatives. The same learning signal enters knowledge and performance gain, while headroom modifies knowledge gain only. Exempting engaged use changes both the allocation and total amount of skill-use subtraction. These are explicit modeling alternatives, not empirically fitted learning laws. The global AI capabilities remain fixed during these experiments; human states and local response context evolve.

## Outputs and stepwise analysis

```text
outputs/<study>/
  protocol.json                 Effective configuration and source/scenario hashes
  simulation/outcomes.parquet   Run-level outcomes and update components
  simulation/steps.parquet      Behavior, human states, context, and time-step outcomes
  simulation/ideas.parquet      Birth states and parent identifiers, including the root
  simulation/classifications.parquet
  simulation/legacy_trace_only.parquet
  analysis/                     Levels, paired effects, transitions, windows, and diagnostics
  figures/                      PDF and PNG figures
  verification.json             Automated integrity checks
```

```bash
python -m scripts.analyze_results --input-dir outputs/structural
python -m scripts.plot_results --input-dir outputs/structural
python -m scripts.verify_results --input-dir outputs/structural
```

Co-development and all-step mean error severity are the two operational outcome axes. Severity is `0.65*(1-validity) + 0.35*distortion`; its components are reported as related quantities. Transitions report counts and eligible-parent denominators, retaining NA when the parent state is absent. Temporal summaries distinguish mean burden, within-arm change, and differences in change. Knowledge, independent performance, reliance, and AI-origin share are separate modeled quantities. The legacy risk/activity/NER indices are retained in their own table for comparison.

## Tests and extension

```bash
pytest
python -m scripts.check_reference_cases --workers 4
```

Edit a YAML configuration or add a new one to study additional conditions. Unsupported controls fail explicitly. The low-level entry point `src.experiments.trials.run_trial` exposes the engine and scoped alternatives. Use process workers for parallel trials, as the supplied runner does.

The packaged `confirmation` profile retains the specified reference cohorts and testing families. New hypotheses or changed designs should use a separate configuration and output directory. The descriptive bootstrap profile is recorded in every output protocol; reproducing an older publication interval also requires its original resampling convention. Selected frozen outcomes and the structural whole-run summaries are covered by regression checks.

The package is a stylized theoretical model. Its literature-informed mechanisms and numerical outcomes support conditional analysis of recursive collaboration; actual learning, overreliance, and independent capability require task-specific observations.

## Citation and license

See `CITATION.cff` for software metadata and cite the associated study. The source is distributed under the MIT License; see `LICENSE`.
