# Experiment log

Each entry: what I changed, what I predicted, what happened, what I learned.

## 01 · MLP baseline
- **Setup:** MLP 3072-512-256-10 (1,707,274 parameters), SGD lr=0.05, batch 128, 20 epochs, normalized inputs, seed 42, 45k/5k train/val split
- **Prediction:** not recorded (first run, so this entry was written afterwards)
- **Result:** at epoch 20 train acc 82.5%, val acc 49.8%. Best val loss 1.3454 (val acc 53.4%) at epoch 8
- **What I learned:** How we can use mini-batch gradient descent algorithm to find the optimal value for the weights. Training and Validation accuracies can change and even flicker(go up and down), we need to select the most optimal case where both training and validation accuracies are good with minimum loss.
- **Next:** fix overfitting and compare with a CNN


## 02 · CNN baseline
- Changed: MLP -> SimpleCNN, everything else identical (SGD lr=0.05, batch 128, 20 epochs, seed 42)
- Predicted:
  1. Epoch-1 val accuracy compared with the MLP's epoch 1: ...
  2. Best val accuracy after 20 epochs (a range): ...
  3. Epoch where val loss is lowest (MLP: epoch 8): earlier / same / later, because ...
  4. Time per epoch compared with the MLP: ..., because ...
- Result: best validation accuracy and its epoch, final train and validation accuracy, the epoch of lowest validation loss, time per epoch, and the parameter count against the MLP's.

## 03 · Augmentation (RandomCrop pad 4 + HorizontalFlip)
- Changed: augment=False -> True. Stopping rules epochs=40, patience=7. Everything else identical.
- Predicted:
  1. Train accuracy at the best epoch vs baseline (0.7557): higher / lower, because ...
  2. Best val-loss epoch vs baseline (8): earlier / later, because ...
  3. Train-val accuracy gap at the best epoch: smaller / larger, because ...
  4. Time per epoch vs baseline (about 3.9 s): up / down, because ...
- Result: (fill in after)
- Learned: (fill in after)