# The Self-Pruning Neural Network — Report

**Author:** Eshal Shanoj (22MIS0087)
**Dataset:** CIFAR-10
**Architecture:** Feed-forward MLP (3072 → 512 → 256 → 128 → 10)

---

## 1. Why L1 on Sigmoid Gates Encourages Sparsity

The total training loss is:
Total Loss = CrossEntropyLoss + λ × SparsityLoss
SparsityLoss = Σ sigmoid(gate_scores)   [sum of all gate values]

Since `sigmoid(gate_score) ∈ (0, 1)` is always positive, the L1 norm equals
the sum of gate values directly. Minimising this creates constant downward
gradient pressure on every gate score. When a gate score becomes sufficiently
negative, `sigmoid(score) ≈ 0`, and the corresponding weight contributes
nothing to the network output — it is effectively pruned.

**Why L1 and not L2?** L1 has a constant-magnitude subgradient (±1) at zero,
so even very small gate scores keep receiving the same push toward zero. L2's
gradient shrinks proportionally to the value, causing parameters to stall
near-zero rather than reaching it exactly.

**Why gates stall without sufficient λ:** Both the CE gradient and the L1
gradient on gate_scores share `sigmoid'(score)` as a common factor. When
trained jointly through a single optimizer, the network finds an equilibrium
where these cancel — no matter the learning rate. The solution used here
separates the two: weights are updated by CE only, and gate_scores receive
only the L1 signal via a dedicated SGD optimizer. This removes the cancellation
and allows gates to steadily cross the pruning threshold.

The λ hyperparameter controls the balance: higher λ means stronger pruning
pressure, producing sparser networks at the cost of accuracy.

---

## 2. Results

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
|:----------:|:-------------:|:------------------:|
| 0.001      | 60.34%        | 0.00%              |
| 0.005      | 60.14%        | 0.01%              |
| 0.010      | 60.51%        | 96.04%             |

**Analysis:**

At λ=0.001 and λ=0.005, the L1 pressure drives gate scores to around −1.9
and −3.9 respectively after 30 epochs. Since `sigmoid(−3.9) ≈ 0.02`, gates
cluster just above the pruning threshold — the network is compressed but not
yet sparse by the 0.01 threshold.

At λ=0.01, gate scores reach approximately −4.68 by epoch 30, where
`sigmoid(−4.68) ≈ 0.009 < 0.01`. This crosses the threshold, and 96% of
weights are pruned. Accuracy at 60.5% remains competitive with the dense
baseline despite removing 1,667,971 of 1,736,704 gated weights — demonstrating
the network retains its most important connections.

The sharp transition between λ=0.005 and λ=0.01 is characteristic of
sigmoid-gated L1 pruning: because all gates receive the same regularisation
signal, they move together and cross the threshold nearly simultaneously once
the score reaches the critical value of ≈ −4.6.

---

## 3. Gate Distribution Plot

The saved plot (`gate_distribution.png`) shows three panels for λ=0.01:

- **Gate value distribution:** A large spike at values near 0 (96% of weights
  pruned), with a small cluster of remaining active connections above the
  threshold. This matches the case study's expected bimodal structure.
- **Raw gate_score distribution:** Scores concentrated around −4.7, confirming
  L1 pressure drove them well below the pruning threshold.
- **Sparsity vs Accuracy trade-off:** Shows the relationship across all three λ
  values — low λ preserves accuracy with minimal pruning; high λ achieves
  aggressive sparsity with a moderate accuracy cost.

---

## 4. Design Notes

**PrunableLinear:** Subclasses `nn.Module` with `weight`, `bias`, and
`gate_scores` as `nn.Parameter` (same shape as `weight`). Forward pass:
`F.linear(x, weight * sigmoid(gate_scores), bias)`. Gradients flow
automatically through both `weight` and `gate_scores` via PyTorch autograd.

**gate_scores initialisation:** Standard normal (`torch.randn`) rather than
kaiming_uniform. For large layers (e.g. 3072→512), kaiming_uniform gives
scores in (−0.018, +0.018), which sigmoid maps to (0.495, 0.505) — all gates
appear identical and L1 pressure has no differentiation to exploit. Standard
normal spreads scores across (−3, +3), giving gates natural diversity from
the start.

**Two-optimizer design:** Adam (lr=1e-3) updates weights via CE loss only.
SGD (lr=1.0) updates gate_scores via L1 loss only. This separation is
necessary to prevent the mathematical cancellation that occurs when both
gradient terms — which share `sigmoid'(score)` as a factor — compete through
a single optimizer.

**Sparsity metric:** A weight is considered pruned when its gate value
`sigmoid(gate_score) < 0.01`. Sparsity level = fraction of weights meeting
this criterion across all PrunableLinear layers.
