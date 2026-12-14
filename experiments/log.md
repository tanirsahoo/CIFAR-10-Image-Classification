# Experiment log

Each entry: what I changed, what I predicted, what happened, what I learned.

## 01 · MLP baseline
- **Setup:** MLP 3072-512-256-10 (1,707,274 parameters), SGD lr=0.05, batch 128, 20 epochs, normalized inputs, seed 42, 45k/5k train/val split
- **Prediction:** not recorded (first run, so this entry was written afterwards)
- **Result:** at epoch 20 train acc 82.5%, val acc 49.8%. Best val loss 1.3454 (val acc 53.4%) at epoch 8
- **What I learned:** How we can use mini-batch gradient descent algorithm to find the optimal value for the weights. Training and Validation accuracies can change and even flicker(go up and down), we need to select the most optimal case where both training and validation accuracies are good with minimum loss.
- **Next:** fix overfitting and compare with a CNN


## 02 · CNN baseline
- Changed: MLP -> SimpleCNN (545,098 parameters), everything else identical (SGD lr=0.05, batch 128, 20 epochs, seed 42)
- Predicted: not recorded (written afterwards)
- Result: lowest val loss 0.8629 at epoch 8 (val acc 69.98%, train acc 75.57%). Epoch 20: train acc 98.95%, val acc 69.86%. Best-ever val acc 71.86% (epoch 19). About 4.0 s per epoch. Compared with the MLP at its best-loss epoch: val acc 70.0% vs 53.4% (+16.6 pts) with 3.1x fewer parameters (545,098 vs 1,707,274). Train-val gap at epoch 20: 29.1 pts (MLP: 32.7 pts).
- Learned: The CNN is much better with far fewer parameters (weight sharing, local patterns), but it still overfits badly: val loss rises after epoch 8 while train accuracy heads to ~99%.

## 03 · Augmentation (RandomCrop pad 4 + HorizontalFlip)
- Changed: augment=False -> True. Stopping rules epochs=40, patience=7. Everything else identical.
- Predicted: not recorded (written afterwards)
- Result: best epoch 34 (baseline: 8). Val loss 0.6260 (0.8629), val acc 78.04% (69.98%, +8.1 pts). Train acc at best epoch 78.76% (75.57%). Train-val gap 0.7 pts at the best epoch (baseline 5.6 pts at its best epoch, 29 pts at epoch 20). About 4.6 s per epoch (4.0 s, +14%). Early stopping never fired in 40 epochs; best-ever val acc 78.36% (epoch 38).
- Learned: Augmentation was the largest single gain of Day 3. The model went from overfitting to slightly under-trained. It is applied on the fly to the training set only (val and test stay clean), so the printed train accuracy is measured on harder, augmented images and can sit below val accuracy.

## 04 · BatchNorm (on top of augmentation)
- Changed: use_bn=False -> True (BatchNorm2d after each conv). Everything else identical to experiment 03.
- Predicted: not recorded (written afterwards)
- Result: 545,290 parameters (+192 = 2 x (32+64) for gamma and beta). Best epoch 40 (the last one, so the run was limited by the epoch budget). Val loss 0.6055 (0.6260), val acc 79.20% (+1.2 pts vs 78.04%). Train acc at best 80.69%, gap 1.5 pts. About 5.3 s per epoch (+15%). Val loss was jumpy from epoch to epoch (e.g. 0.6087 at epoch 37, 0.6909 at epoch 38) while train loss was smooth.
- Learned: BatchNorm normalizes each channel of the hidden activations using batch statistics, and uses running averages in eval mode. Gain of about 1 pt, probably real (about 4x the seed noise measured in entry 08) but measured on a single seed. It costs about 15% more time per epoch.

## 05 · Cosine learning-rate schedule (on top of aug + BN)
- Changed: added CosineAnnealingLR(T_max=40), stepped once per epoch. lr goes from 0.05 to 7.7e-05. Everything else identical to experiment 04.
- Predicted: not recorded (written afterwards)
- Result: best epoch 38. Val loss 0.5910 (0.6055), val acc 79.22% (79.20%, no change). Train acc at best 80.25%, gap 1.0 pt. Over epochs 31-40 the val loss stayed within 0.591-0.619, versus 0.6055-0.6909 in experiment 04. Epoch 1 was identical to experiment 04 (same seed, same lr at the first step).
- Learned: The schedule did not change accuracy but made training stable and slightly lowered val loss. Curves are flat at the end, so the model has converged for this setup. The 80% train accuracy shows it is limited by capacity, not by overfitting.

## 06 · Weight decay (on top of aug + BN + cosine)
- Changed: SGD weight_decay=5e-4 (L2 regularization). Everything else identical to experiment 05.
- Predicted: not recorded (written afterwards)
- Result: best epoch 38. Val loss 0.5843 (0.5910), val acc 79.76% (79.22%, +0.5 pts). Train acc at best 80.32% (80.25%), gap 0.6 pts. About 5.2 s per epoch.
- Learned: The +0.5 pts is smaller than the seed-to-seed spread (entry 08), so I cannot claim an effect. This is expected: with a train-val gap of about 1 pt there is little overfitting for an L2 penalty to remove.

## 07 · Dropout 0.5 (on top of aug + BN + cosine + wd)
- Changed: nn.Dropout(0.5) after the 128-unit ReLU in the classifier head (0 extra parameters, 545,290 in total). Everything else identical to experiment 06.
- Predicted: not recorded (written afterwards)
- Result: best epoch 37. Val loss 0.6689 (0.5843), val acc 77.14% (79.76%, -2.6 pts vs the same seed). Train acc at best epoch 71.49%, measured with dropout active. About 5.3 s per epoch.
- Learned: Dropout hurt. The model was not overfitting, so there was nothing for it to fix, and it removed capacity from a model that was already capacity-limited. Train accuracy is below val accuracy because dropout is active during training and switched off during validation. Not part of the final recipe.

## 08 · Seed noise (experiment 06 configuration, seeds 42, 1, 2)
- Changed: only set_seed(SEED), which changes the weight initialization and the augmentation randomness. The train/val split and the shuffle order stay fixed (seed 42 inside get_dataloaders).
- Predicted: not recorded (written afterwards). Run between entries 06 and 07.
- Result: val acc 79.76% / 80.36% / 80.18% (mean 80.1%, std 0.3 pts, range 0.6 pts). Val loss 0.5843 / 0.5740 / 0.5728 (mean 0.577, std 0.006). Best epochs 38 / 39 / 39. Seed 42 happened to be the lowest of the three.
- Learned: Differences smaller than about 0.5 pts between single runs cannot be claimed. Quote the config as 80.1 +/- 0.3% over 3 seeds. The earlier single-seed conclusions on cosine (0.0) and weight decay (+0.5) are within noise; BatchNorm's +1.2 is probably real and should be confirmed with multiple seeds in the final table.

## Day 3 decision
- Final recipe: augmentation + BatchNorm + cosine schedule + weight decay 5e-4 (weight decay kept because it is harmless, not because it was shown to help). Dropout is not used.
