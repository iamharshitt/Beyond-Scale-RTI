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

## Illustrative recovery curves

This separate figure uses fixed example log-likelihood values to illustrate a hypothesized comparison. The gridworld experiment above does not generate these values.

![Illustrative RTI and gradient descent recovery curves](RTI_vs_Gradient_Recovery_Velocity.png)

```sh
python -m pip install matplotlib
MPLBACKEND=Agg python simulation.py
```
