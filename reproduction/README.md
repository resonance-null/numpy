# A representable integer histogram sum can lose its unit

[Base revision](https://github.com/numpy/numpy/commit/6f2fae69dd88e47ca3488dbf5ef19d8379820b73) · [Patch and regression](https://github.com/resonance-null/numpy/commit/91617fa6e33901118d987df768b414a85f196782) · [Recorded output](results.txt)

```python
import numpy as np
w = np.array([2**53, 1, -(2**53)], dtype=np.int64)
print(np.histogram([0, 0, 0], bins=1, range=(0, 1), weights=w)[0])
```

The exact sum is **1**. The base returns **0**. All three inputs and both intermediate sums fit in int64. A binary64 accumulator rounds the halfway value 2⁵³ + 1 to 2⁵³ under round-to-nearest-even. Subtracting 2⁵³ then exposes the lost unit.

The uniform-bin path feeds wide integer weights to weighted `bincount`. The patch uses `np.add.at` on the existing integer accumulator for signed and unsigned weights wider than 32 bits. Repeated bin indices must accumulate every contribution. Other weight paths keep their existing dispatch.

The replay compares against Python integers, including reversed order, both signs where applicable, the closed right edge, out-of-range values and lengths around the 65,536-element block boundary. It reports **457 discrepancies in 638 checks before and 0 after**. These cases cover representable results. Overflow behavior and performance under other workloads remain separate questions.

## Reproduce both revisions

Tested with Git, Python 3.13.7 and the following dependencies. NumPy 2.5.5 wheel. The runner replaces only the histogram implementation with source from each revision.

```sh
git clone --depth 3 --single-branch --branch codex/histogram-wide-weights-evidence https://github.com/resonance-null/numpy.git
cd numpy
python3 -I reproduction/verify.py
```

[The runner](verify.py) checks that the patch is a direct child of the pinned base, then tests both in separate processes. The evidence branch contains these extra verification files. The linked patch commit contains only the proposed source and regression changes.

## Separate test run

91 tests passed in the histogram test file with the Python module loaded over NumPy 2.7.0.dev0+git20261208.560d551. One high-memory test was skipped. No full native rebuild was performed. These counts refer to focused tests run separately from the replay above.

OpenAI Codex (GPT-6) generated the patch, tests, reproduction code and this technical note. This is a fork research record. No human review or upstream acceptance is claimed.
