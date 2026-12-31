# Guided sightline lab: AI-assisted teaching prototype

This folder supports the research question in *Finding Blind Spots in Fusion Plasma Tomography with One Extra Sightline*. It is a fictional, synthetic learning example. It is separate from the proposed 60 development and 120 held-out map study; those experiments have not been run here. It is not a fusion diagnostic or a claim of physical validation.

## Open and run

- Open `Sightline_Guided_Lab_v2.html` in a current browser. It is self-contained and works offline. Begin with **2 × 2 lesson** and **Reveal bounds**, then try **8 × 8 lab**.
- Run `python sightline_reference_v2.py` to print the independent numerical examples. Python needs NumPy and SciPy. It also asserts duplicate-view, infeasible, unbounded, and zero-width cases.
- The earlier `Sightline_Learning_Lab.html`, `sightline_reference.py`, and `SIGHTLINE_README.md` remain as the baseline.

## What the two models mean

**Model 1: one map.** When readings cannot determine every cell, a reconstruction rule must choose one map. The 2 × 2 lesson chooses the exact-fit map with the smallest sum of squared cell values. Four row and column readings of 6 produce 3 in every cell, although the painted target cell is 6. That point error is 3 for this fictional example; it depends on the rule. The 8 × 8 browser lab does not implement Model 1.

**Model 2: a feasible range.** Each working row or column is a row of a measurement matrix `A`, and the synthetic readings are `y = A x`. A failed sensor is omitted from `A` and `y`; it is never recorded as zero. Candidate maps obey `x >= 0` and `|A x - y| <= epsilon`. For a target indicator `c`, the target emission is `q = c^T x`. Separate linear programs minimize and maximize `q`, giving width `W = q_max - q_min`. An added line can shrink this width or leave it unchanged. A repeated view is a control. Width is ambiguity under the stated assumptions, not reconstruction error or a statistical confidence interval.

Use the browser's **Predict the extra view** control before revealing the comparison. Paint cells, turn sensors on and off, change the line and tolerance, and inspect the measurement table and viewing schematic. In the initial 2 × 2 illustration, row and column totals allow the top-left target anywhere from 0 to 6. The main diagonal reading makes it exactly 6; repeating a row adds no information. These are teaching values, not study results.

## Verification and limits

The browser linear-program solver was compared with SciPy HiGHS on eight synthetic 2 × 2 and 8 × 8 cases, including nonzero tolerances. The displayed 2 × 2 reveal, duplicate control, 8 × 8 switch, inconsistent-reading preset, and a narrow viewport were checked in Chromium without page errors. These checks are limited to the tested cases. The inconsistent-reading button is a worked contradiction preset, while ordinary painted maps generate feasible readings. The Python reference handles infeasible and unbounded cases directly.

Physical optical measurements would need actual path geometry, weighting, collimation, calibration, and justified error bounds. A narrower synthetic feasible interval alone does not show better real-device accuracy. Conduct and understand any student research independently and acknowledge AI assistance.
