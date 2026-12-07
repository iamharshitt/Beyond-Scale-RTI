# Beyond Scale: A Revision Theory of Intelligence (RTI)

A prototype exploring the **Revision Theory of Intelligence (RTI)**, which proposes using structural overrides to adapt to changes in an environment.

## 🚀 Key Framework Pillars

* **Contradiction-Driven Activation:** Bypasses passive autoregressive next-token prediction by wrapping the world model core in a dynamic statistical confidence filter.
* **Dual-Route Architecture:** Splits memory into a static *Parametric Route* (frozen macro weight layouts) and a highly reactive *Non-Parametric Route* (fast key-value structural override patches).
* **World-Model Information Recovery (WMIR):** Uses the rate of log-likelihood recovery after a distribution shift as a proposed comparison metric.

## Illustrative recovery curves

The figure uses hardcoded log-likelihood values to illustrate a hypothesized recovery pattern after the gridworld reverses its movement rules. Running the script reproduces the figure from those fixed values. It does not train or evaluate either model.

![Illustrative RTI and gradient descent recovery curves](RTI_vs_Gradient_Recovery_Velocity.png)

## Reproduce the figure

```bash
python -m pip install numpy matplotlib
MPLBACKEND=Agg python simulation.py
```

The script also defines a toy gridworld and a contradiction detector separately from the plotting code.
