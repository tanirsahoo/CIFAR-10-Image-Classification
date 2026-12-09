import torch

w = torch.tensor(3.0, requires_grad=True)
x = torch.tensor(2.0)
y_true = torch.tensor(10.0)
lr = 0.1                                  # learning rate

for step in range(5):
    y_pred = w * x
    loss = (y_pred - y_true) ** 2

    loss.backward()                       # fills in w.grad

    with torch.no_grad():                 # the update itself must not be recorded by autograd
        w -= lr * w.grad

    w.grad.zero_()                        # reset the gradient to 0

    print(step, "loss:", loss.item(), "w:", w.item())