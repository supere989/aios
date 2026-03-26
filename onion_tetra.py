import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class OnionTetra(nn.Module):
    def __init__(self):
        super().__init__()
        self.shell_verts = []       # numpy arrays for visualization only
        self.weights = nn.ModuleList()  # registered so optimizer tracks them
        self.add_shell()            # start with core

    def add_shell(self):
        scale = 1.5 * len(self.shell_verts) if self.shell_verts else 1.0
        verts = np.array([
            [1,  1,  1],
            [1, -1, -1],
            [-1,  1, -1],
            [-1, -1,  1]
        ]) * scale + np.random.randn(4, 3) * 0.1
        self.shell_verts.append(verts)
        self.weights.append(nn.Linear(3, 3))

    def forward(self, path):  # path: torch.Tensor (batch, 3)
        for weight in self.weights:
            path = weight(path)     # apply bend through each shell
        return path


# Setup
model = OnionTetra()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

for epoch in range(50):
    inputs = torch.randn(32, 3)
    targets = inputs + torch.randn_like(inputs) * 0.05  # noisy copy task
    out = model(inputs)
    loss = loss_fn(out, targets) + 0.01 * torch.mean(torch.norm(out - inputs, dim=1) ** 2)
    loss.backward()
    opt.step()
    opt.zero_grad()

    if loss.item() > 0.15:
        model.add_shell()
        opt = torch.optim.Adam(model.parameters(), lr=0.01)  # re-register new params
        print(f"Expanded! Now {len(model.shell_verts)} shells, loss={loss.item():.3f}")

# Viz
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
for i, verts in enumerate(model.shell_verts):
    ax.scatter(verts[:, 0], verts[:, 1], verts[:, 2],
               c=f'C{i}', alpha=0.6, s=80, label=f"Shell {i}")

# Fake sample path for demo
path_pts = np.cumsum(np.random.randn(10, 3), axis=0) / 5.0
ax.plot(path_pts[:, 0], path_pts[:, 1], path_pts[:, 2], 'r-', lw=4, label='Sample path')
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
plt.title("Onion Tetra Growth + Path")
plt.legend()
plt.show()
