import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
import os

# Set device
device = torch.device('cpu')
print(f"Using device: {device}", flush=True)

# Ensure artifacts directory exists in Colab's standard path
os.makedirs('/content/artifacts', exist_ok=True)

# Domain
L = 1.0
T = 2.0

# Analytical particular solution
def u_particular(x):
    return np.cos(x) + x * (1 - np.cos(1)) - 1

# Compute Fourier coefficients A_n
print("Computing Fourier coefficients...", flush=True)
N_terms = 80
A_n = np.zeros(N_terms)
for n in range(1, N_terms + 1):
    integrand = lambda x: u_particular(x) * np.sin(n * np.pi * x)
    integral, _ = quad(integrand, 0, 1, epsabs=1e-9)
    A_n[n-1] = -2 * integral
print("Fourier coefficients ready.", flush=True)

def analytical_solution(x, t, A_n=A_n, N_terms=N_terms):
    x = np.asarray(x)
    t = np.asarray(t)
    u = u_particular(x)
    for n in range(1, N_terms + 1):
        u = u + A_n[n-1] * np.cos(n * np.pi * t) * np.sin(n * np.pi * x)
    return u

# PINN with hard IC + BC enforcement
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t):
        # Raw network output
        N = self.net(torch.cat([x, t], dim=1))
        # Hard enforcement: u = x*(1-x)*t^2 * N
        # Satisfies u(0,t)=u(1,t)=0, u(x,0)=0, u_t(x,0)=0
        u = x * (1.0 - x) * (t ** 2) * N
        return u

model = PINN().to(device)

# PDE residual only (IC and BC are hard-enforced)
def pde_residual(model, x, t):
    x = x.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)
    u = model(x, t)
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_tt = torch.autograd.grad(u_t, t, grad_outputs=torch.ones_like(u_t), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    residual = u_tt - u_xx - torch.cos(x)
    return residual

# Sampling points (interior only)
N_interior = 5000

torch.manual_seed(42)
np.random.seed(42)

x_int = torch.rand(N_interior, 1, device=device) * L
t_int = torch.rand(N_interior, 1, device=device) * T

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1500, gamma=0.5)

# Training
n_epochs = 6000
loss_history = []

print("Starting training with hard IC/BC...", flush=True)
for epoch in range(n_epochs):
    optimizer.zero_grad()

    residual = pde_residual(model, x_int, t_int)
    loss = torch.mean(residual**2)

    loss.backward()
    optimizer.step()
    scheduler.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 500 == 0:
        print(f"Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.6e}", flush=True)

print("Training completed.", flush=True)

# Evaluation and comparison
print("Generating plots...", flush=True)
x_plot = np.linspace(0, L, 200)
t_plot_times = [0.0, 0.5, 1.0, 1.5, 2.0]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()

for idx, t_val in enumerate(t_plot_times):
    t_tensor = torch.full((200, 1), t_val, device=device, dtype=torch.float32)
    x_tensor = torch.tensor(x_plot, dtype=torch.float32, device=device).unsqueeze(1)

    with torch.no_grad():
        u_pinn = model(x_tensor, t_tensor).cpu().numpy().flatten()

    u_anal = analytical_solution(x_plot, t_val)

    ax = axes[idx]
    ax.plot(x_plot, u_anal, 'b-', label='Analytical', linewidth=2)
    ax.plot(x_plot, u_pinn, 'r--', label='PINN (hard IC/BC)', linewidth=2)
    ax.set_xlabel('x')
    ax.set_ylabel('u(x,t)')
    ax.set_title(f't = {t_val:.1f}')
    ax.legend()
    ax.grid(True)
    ax.set_xlim(0, 1)

# Loss history
axes[-1].semilogy(loss_history)
axes[-1].set_xlabel('Epoch')
axes[-1].set_ylabel('PDE Loss')
axes[-1].set_title('Training Loss (hard IC/BC)')
axes[-1].grid(True)

plt.tight_layout()
plt.savefig('/content/artifacts/pinn_hard_comparison.png', dpi=150)
print("Plot saved to /content/artifacts/pinn_hard_comparison.png", flush=True)

# Space-time heatmap
x_grid = np.linspace(0, L, 80)
t_grid = np.linspace(0, T, 80)
X, Tgrid = np.meshgrid(x_grid, t_grid)

u_anal_grid = np.zeros_like(X)
for i in range(len(t_grid)):
    u_anal_grid[i, :] = analytical_solution(x_grid, t_grid[i])

x_flat = torch.tensor(X.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
t_flat = torch.tensor(Tgrid.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
with torch.no_grad():
    u_pinn_flat = model(x_flat, t_flat).cpu().numpy().flatten()
u_pinn_grid = u_pinn_flat.reshape(X.shape)

fig2, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
im1 = ax1.contourf(X, Tgrid, u_anal_grid, levels=50, cmap='RdBu_r')
ax1.set_title('Analytical')
ax1.set_xlabel('x')
ax1.set_ylabel('t')
plt.colorbar(im1, ax=ax1)

im2 = ax2.contourf(X, Tgrid, u_pinn_grid, levels=50, cmap='RdBu_r')
ax2.set_title('PINN (hard IC/BC)')
ax2.set_xlabel('x')
ax2.set_ylabel('t')
plt.colorbar(im2, ax=ax2)

error = np.abs(u_anal_grid - u_pinn_grid)
im3 = ax3.contourf(X, Tgrid, error, levels=50, cmap='viridis')
ax3.set_title('Absolute Error')
ax3.set_xlabel('x')
ax3.set_ylabel('t')
plt.colorbar(im3, ax=ax3)

plt.tight_layout()
plt.savefig('/content/artifacts/pinn_hard_spacetime.png', dpi=150)
print("Space-time comparison saved to /content/artifacts/pinn_hard_spacetime.png", flush=True)

print(f"Max absolute error: {np.max(error):.6e}", flush=True)
print(f"Mean absolute error: {np.mean(error):.6e}", flush=True)
print(f"L2 error: {np.sqrt(np.mean(error**2)):.6e}", flush=True)

torch.save(model.state_dict(), '/content/artifacts/pinn_hard_model.pth')
print("Model saved to /content/artifacts/pinn_hard_model.pth", flush=True)