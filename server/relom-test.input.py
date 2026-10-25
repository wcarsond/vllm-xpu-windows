# relom-test.input.py - first-signal toy test of Carson's order-of-magnitude ReLU ("RELOM") vs ReLU.
#   run:  ..\.venv312\Scripts\python.exe relom-test.input.py
# HONEST SCOPE: tiny MLP fitting a synthetic nonlinear target on CPU. Answers "does RELOM train, and how does it
# compare here" - NOT "RELOM beats ReLU in an LLM" (that needs scale). Same init seed + same data for every
# activation, so the only variable is the activation. Lower val-MSE = better fit.
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0)
DEV = "cpu"
N, DIN = 6000, 8

# synthetic target: a fixed random "teacher" MLP (a genuinely nonlinear function to fit)
Xtr = torch.randn(N, DIN); Xva = torch.randn(2000, DIN)
with torch.no_grad():
    tw1 = torch.randn(DIN, 32); tw2 = torch.randn(32, 1)
    teacher = lambda X: (torch.tanh(X @ tw1) @ tw2)
    Ytr, Yva = teacher(Xtr), teacher(Xva)
    ys = Ytr.std(); Ytr, Yva = Ytr / ys, Yva / ys   # normalize target


def relom_deadzone(x, t=0.3):
    return torch.where(x.abs() > t, x, torch.zeros_like(x))


def relom_signedlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


ACTS = {
    "relu":            F.relu,
    "gelu":            F.gelu,
    "silu":            F.silu,
    "RELOM-deadzone":  relom_deadzone,
    "RELOM-signedlog": relom_signedlog,
}


class MLP(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(DIN, 64), nn.Linear(64, 64), nn.Linear(64, 1)
        self.act = act
    def forward(self, x):
        return self.l3(self.act(self.l2(self.act(self.l1(x)))))


print("toy synthetic regression | tiny MLP | same seed/data per activation | lower val-MSE = better")
print("(first signal only - not an LLM-scale claim)\n")
for name, act in ACTS.items():
    torch.manual_seed(0)                       # identical init every time
    net = MLP(act).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for epoch in range(600):
        opt.zero_grad()
        loss = F.mse_loss(net(Xtr), Ytr)
        loss.backward(); opt.step()
    with torch.no_grad():
        vtr = F.mse_loss(net(Xtr), Ytr).item()
        vva = F.mse_loss(net(Xva), Yva).item()
        dead = (net.act(net.l1(Xva)).abs() < 1e-6).float().mean().item()
    print("%-16s  train-MSE=%.4f  val-MSE=%.4f  layer1-zeros=%4.1f%%" % (name, vtr, vva, dead * 100))
