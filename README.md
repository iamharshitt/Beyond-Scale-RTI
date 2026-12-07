# Beyond Scale · Revision Theory of Intelligence

A toy gridworld experiment that shows how a contradiction detector can trigger a switch between two known movement rules.

## Run the experiment

Requires Python 3.10 or later. The command prints one CSV row per trial.

```sh
python simulation.py --experiment
```

Both policies predict from the same interior cell on each trial and see the same observed transition. Four warm-up trials follow the normal rule. The next eight reverse it. The fixed baseline keeps its original rule. The adaptive policy flags the first contradictory observation, checks whether the alternate rule explains it, then switches for subsequent predictions.

| Trials | Fixed rule correct | Adaptive rule correct |
| --- | --- | --- |
| Normal movement | 4/4 | 4/4 |
| Inverted movement | 0/8 | 7/8 |

The first inverted trial counts as a miss for both policies. The trial outcome is available only after they predict. The detector uses hand-set confidence scores, and the adaptive policy already knows the two candidate rules. The experiment tests the override mechanism in this controlled setting. It does not evaluate neural models, learned rules, or general out-of-distribution performance.

## Test the override under observation noise

```sh
python robustness.py
python robustness.py --csv > runs.csv
```

The [default results](robustness-results.md) use 32 seeds across four schedules: no shift, one axis reversing, both axes reversing together, and staggered reversals. Each policy receives the same actions and observations for each run. After a clean 16-trial warm-up, the noisy setting independently flips 15% of observations in expectation. Scoring uses the hidden clean transition.

The comparison includes a fixed rule, a switch after any error, a switch after three errors among the last five observations on that axis, and the same confirmation rule fed by the contradiction detector. Incorrect overrides count switches away from the true rule. Recovery accuracy uses the 12 trials starting at each shift. Mean delay counts trials from a rule change to the first correct prediction on its axis, averaged over recovered shifts.

Confirmation reduced incorrect overrides in noisy runs, but it also slowed recovery. On stable rules with 15% noise, the confirmed detector averaged 0.97 incorrect overrides versus 10.88 for switch-on-error, while scoring lower overall accuracy (82.1% versus 86.7%). Direct error confirmation scored higher overall accuracy than the detector in all four noisy scenarios. For stable rules it scored 96.1% versus 82.1%, with 1.16 versus 0.97 incorrect overrides per run. The detector initializes from the first observation after each reset, which can itself be noisy. These results do not support preferring the detector over direct confirmation for this setup.

## Illustrative recovery curves

This separate figure uses fixed example log-likelihood values to illustrate a hypothesized comparison. The gridworld experiment above does not generate these values.

![Illustrative RTI and gradient descent recovery curves](RTI_vs_Gradient_Recovery_Velocity.png)

```sh
python -m pip install matplotlib
MPLBACKEND=Agg python simulation.py
```
