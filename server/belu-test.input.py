# belu-test.input.py - Carson's "bell-U": gate on distance-from-MEAN, not distance-from-zero.
#   run:  ..\.venv312\Scripts\python.exe belu-test.input.py
# WHY: relom-test showed magnitude-deadzone (gate |x|>t around 0) dies - it kills the small-but-near-mean
# values that carry the signal. Bell-U moves the cut to the per-unit mean mu. Two opposite readings, both tested:
#   bellU-tail   = keep values FAR from mean (pass tails, flatten bulk to mean)  -> SpQR "outliers carry info"
#   bellU-core   = keep values NEAR the mean (clip the tails toward mean)        -> robust clipper
#   bellU-slog   = compress the DEVIATION from mean (signed-log of x-mu), keep mean -> delta + compress
#   bellU-om     = order-of-magnitude bell: gate on deviation of log|x| from mean log|x|
# Same toy harness as relom-test (identical seed/data/net per activation). mu,sd are per-unit over the full batch
# (full-batch GD here, so mu is stable). relu + RELOM-signedlog kept as anchors. Lower val-MSE = better.
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0)
DEV = "cpu"
N, DIN = 6000, 8

Xtr = torch.randn(N, DIN); Xva = torch.randn(2000, DIN)
with torch.no_grad():
    tw1 = torch.randn(DIN, 32); tw2 = torch.randn(32, 1)
    teacher = lambda X: (torch.tanh(X @ tw1) @ tw2)
    Ytr, Yva = teacher(Xtr), teacher(Xva)
    ys = Ytr.std(); Ytr, Yva = Ytr / ys, Yva / ys


def _ms(x):
    mu = x.mean(0, keepdim=True); sd = x.std(0, keepdim=True) + 1e-6
    return mu, sd


def bellU_tail(x, k=0.8):          # keep outliers, flatten the bulk to the mean
    mu, sd = _ms(x)
    return torch.where((x - mu).abs() > k * sd, x, mu)


def bellU_core(x, k=1.5):          # keep the bulk, clip the tails back to the band edge
    mu, sd = _ms(x)
    return torch.clamp(x, min=float("-inf")) if False else mu + torch.clamp(x - mu, -k, k) * sd / sd


def bellU_slog(x):                 # keep mean, compress the deviation from it
    mu, _ = _ms(x); d = x - mu
    return mu + torch.sign(d) * torch.log1p(d.abs())


def bellU_om(x, k=0.8):            # order-of-magnitude bell: gate on log-magnitude deviation from its mean
    lg = torch.log(x.abs() + 1e-6)
    mu, sd = _ms(lg)
    return torch.where((lg - mu).abs() > k * sd, x, torch.zeros_like(x))


def relom_signedlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


# bellU_core above got mangled into a no-op clamp; define it cleanly here
def bellU_core_clip(x, k=1.5):     # keep the bulk near mean, clip tails to mu +/- k*sd
    mu, sd = _ms(x)
    return mu + torch.clamp(x - mu, -k * sd, k * sd)


ACTS = {
    "relu":            F.relu,
    "RELOM-signedlog": relom_signedlog,
    "bellU-tail":      bellU_tail,
    "bellU-core":      bellU_core_clip,
    "bellU-slog":      bellU_slog,
    "bellU-om":        bellU_om,
}


class MLP(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(DIN, 64), nn.Linear(64, 64), nn.Linear(64, 1)
        self.act = act
    def forward(self, x):
        return self.l3(self.act(self.l2(self.act(self.l1(x)))))


print("bell-U: gate on distance from MEAN, not zero | same seed/data per activation | lower val-MSE = better")
print("(toy synthetic regression - first signal only, not an LLM-scale claim)\n")
for name, act in ACTS.items():
    torch.manual_seed(0)
    net = MLP(act).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for epoch in range(600):
        opt.zero_grad()
        loss = F.mse_loss(net(Xtr), Ytr)
        loss.backward(); opt.step()
    with torch.no_grad():
        vtr = F.mse_loss(net(Xtr), Ytr).item()
        vva = F.mse_loss(net(Xva), Yva).item()
    print("%-16s  train-MSE=%.4f  val-MSE=%.4f" % (name, vtr, vva))
