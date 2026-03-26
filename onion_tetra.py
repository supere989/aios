import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize


class OnionTetra(nn.Module):
    def __init__(self):
        super().__init__()
        self.shell_verts = []       # numpy arrays for visualization only
        self.weights = nn.ModuleList()
        self.residuals = []         # EMA trail per shell: np.array (3,)
        self.trail_log = []         # [(epoch, shell_idx, mean_activation_norm)]
        self.add_shell()

    def add_shell(self, seed_residual=None):
        scale = 1.5 * len(self.shell_verts) if self.shell_verts else 1.0
        verts = np.array([
            [1,  1,  1],
            [1, -1, -1],
            [-1,  1, -1],
            [-1, -1,  1]
        ]) * scale + np.random.randn(4, 3) * 0.1
        self.shell_verts.append(verts)

        layer = nn.Linear(3, 3)
        if seed_residual is not None:
            # New shell starts neutral (identity) but bias seeded from trail —
            # so it "remembers" where the signal has been rather than resetting
            with torch.no_grad():
                layer.weight.data = torch.eye(3) + torch.randn(3, 3) * 0.01
                layer.bias.data   = torch.tensor(seed_residual, dtype=torch.float32) * 0.1
        self.weights.append(layer)
        self.residuals.append(np.zeros(3))

    def forward(self, path, epoch=None):
        for i, weight in enumerate(self.weights):
            path = weight(path)
            # Update EMA residual trail (detached — just bookkeeping)
            with torch.no_grad():
                mean_act = path.mean(dim=0).cpu().numpy()
                self.residuals[i] = 0.9 * self.residuals[i] + 0.1 * mean_act
                if epoch is not None:
                    self.trail_log.append((epoch, i, float(np.linalg.norm(self.residuals[i]))))
        return path

    def last_residual(self):
        return self.residuals[-1].copy() if self.residuals else None


# ── Training ──────────────────────────────────────────────────────────────────
COOLDOWN = 5          # epochs to wait before expanding again
MAX_SHELLS = 12

model = OnionTetra()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()
last_expansion = -COOLDOWN

for epoch in range(100):
    inputs  = torch.randn(32, 3)
    targets = inputs + torch.randn_like(inputs) * 0.05
    out  = model(inputs, epoch=epoch)
    loss = loss_fn(out, targets) + 0.01 * torch.mean(torch.norm(out - inputs, dim=1) ** 2)
    loss.backward()
    opt.step()
    opt.zero_grad()

    can_expand = (epoch - last_expansion >= COOLDOWN) and (len(model.shell_verts) < MAX_SHELLS)
    if loss.item() > 0.15 and can_expand:
        model.add_shell(seed_residual=model.last_residual())
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        last_expansion = epoch
        print(f"[epoch {epoch:3d}] Expanded → {len(model.shell_verts)} shells, loss={loss.item():.3f}")

print(f"\nFinal shells: {len(model.shell_verts)}")

# ── Visualization ─────────────────────────────────────────────────────────────
n_shells = len(model.shell_verts)
cmap     = plt.get_cmap('plasma')
norm     = Normalize(vmin=0, vmax=n_shells - 1)

fig = plt.figure(figsize=(12, 9))
ax  = fig.add_subplot(111, projection='3d')

for i, verts in enumerate(model.shell_verts):
    age_color = cmap(norm(i))           # blue=old core, yellow=newest shell
    # Residual trail: draw a line from origin toward each shell's mean residual
    r = model.residuals[i]
    trail_pts = np.linspace([0, 0, 0], r * (i + 1), 20)
    trail_alpha = np.linspace(0.1, 0.8, 20)
    for j in range(len(trail_pts) - 1):
        ax.plot(trail_pts[j:j+2, 0], trail_pts[j:j+2, 1], trail_pts[j:j+2, 2],
                color=cmap(norm(i)), alpha=float(trail_alpha[j]), lw=1.5)

    ax.scatter(verts[:, 0], verts[:, 1], verts[:, 2],
               color=age_color, alpha=0.7, s=90, label=f"Shell {i}")

# Sample path traced through the trained model
with torch.no_grad():
    raw = torch.linspace(-1, 1, 10).unsqueeze(1).expand(-1, 3)
    traced = model(raw).cpu().numpy()

# Color the path by position (gradient shows traversal order)
for k in range(len(traced) - 1):
    t = k / (len(traced) - 2)
    ax.plot(traced[k:k+2, 0], traced[k:k+2, 1], traced[k:k+2, 2],
            color=plt.get_cmap('cool')(t), lw=3)

# Colorbar for shell age
sm = ScalarMappable(cmap='plasma', norm=norm)
sm.set_array([])
fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.1, label='Shell index (old → new)')

ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
plt.title("Onion Tetra — Residual Trail (gradient = recency)")
plt.tight_layout()
plt.savefig('onion_tetra.png', dpi=150)
plt.show()
print("Saved onion_tetra.png")
