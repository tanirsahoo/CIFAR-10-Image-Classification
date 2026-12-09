# Experiment log

Each entry: what I changed, what I predicted, what happened, what I learned.

## 01 · MLP baseline
- **Setup:** MLP 3072-512-256-10 (1,707,274 parameters), SGD lr=0.05, batch 128, 20 epochs, normalized inputs, seed 42, 45k/5k train/val split
- **Prediction:** not recorded (first run, so this entry was written afterwards)
- **Result:** at epoch 20 train acc 82.5%, val acc 49.8%. Best val loss 1.3454 (val acc 53.4%) at epoch 8
- **What I learned:** How we can use mini-batch gradient descent algorithm to find the optimal value for the weights. Training and Validation accuracies can change and even flicker(go up and down), we need to select the most optimal case where both training and validation accuracies are good with minimum loss.
- **Next:** fix overfitting and compare with a CNN