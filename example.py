import torch


# A tiny PyTorch example: learn a linear function y = 2x + 1.
x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
y = 2 * x + 1

model = torch.nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_function = torch.nn.MSELoss()

for epoch in range(500):
    predictions = model(x)
    loss = loss_function(predictions, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: loss={loss.item():.6f}")

print("Learned weight:", model.weight.item())
print("Learned bias:", model.bias.item())

for value in (0.0, 4.0, 10.0):
    prediction = model(torch.tensor([[value]]))
    print(f"x={value:.1f}, predicted y={prediction.item():.2f}")
