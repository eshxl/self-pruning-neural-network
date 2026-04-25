# Self-Pruning Neural Network

Tredence AI Engineering Case Study — Eshal Shanoj (22MIS0087)

## What this does
Trains a feed-forward MLP on CIFAR-10 where each weight has a learnable sigmoid gate.
An L1 penalty on gate values pushes gates toward zero during training, effectively 
pruning unnecessary weights without a separate post-training step.

## Results
| Lambda | Test Accuracy | Sparsity |
|--------|--------------|----------|
| 0.001  | 60.34%       | 0.00%    |
| 0.005  | 60.14%       | 0.01%    |
| 0.010  | 60.51%       | 96.04%   |

## Files
- `selfPruning_neural_network.ipynb` — full implementation and training
- `report.md` — analysis and explanation
- `gate_distribution.png` — gate value distribution plot

## Run
Open the notebook in Google Colab and run all cells top to bottom.
Requires: torch, torchvision, matplotlib, numpy
