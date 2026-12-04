## Softmax with Temperature

Regular softmax turns a list of scores into probabilities:

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

**Temperature** $T$ adds one extra step: divide every score by $T$ first.

$$\text{softmax}(x, T)_i = \frac{e^{x_i / T}}{\sum_j e^{x_j / T}}$$

### What temperature does

Softmax only cares about the **gaps** between scores. Dividing by $T$ changes those gaps:

- $T < 1$ stretches the gaps, so the output gets **sharper**. As $T \to 0$, it picks the max with probability 1.
- $T = 1$ is plain softmax.
- $T > 1$ shrinks the gaps, so the output gets **flatter**. As $T \to \infty$, every option gets the same probability.

### Where it is used

This is exactly the **temperature** setting in language models. When a model picks its next word, it samples from a softmax over every word. A low temperature gives safe, predictable text, and a high temperature gives more creative, surprising text. Temperature also shows up in knowledge distillation and contrastive learning.

### Numerical stability

A power level of 9000 with $T = 1$ means computing $e^{9000}$, which overflows. The fix is to subtract the largest scaled score $m$ before exponentiating:

$$\frac{e^{x_i/T - m}}{\sum_j e^{x_j/T - m}} = \frac{e^{x_i/T}}{\sum_j e^{x_j/T}}$$

The $e^{-m}$ cancels out on top and bottom, so the answer is unchanged, but now the largest exponent is $e^0 = 1$ and nothing can blow up.
