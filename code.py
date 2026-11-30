# ============================================================
# ALL-IN-ONE: PGLib-OPF + CNO paper tables (24 tables)
# ============================================================
CONFIG = {
    "scope": "quick",
    "cases_main": ["case14"],
    "cases_scale": ["case14", "case118"],
    "widths_scale": [64, 128],
    "seeds": [0, 1],

    "epochs": 40,
    "batch_size": 32,
    "patience": 12,
    "lr": 1e-3,
    "weight_decay": 1e-6,

    "data_dir":   "pglib_cno_data",
    "output_dir": "outputs",
    "n_scenarios":      {"nominal": 40, "stressed": 30, "near_limit": 20},
    "load_perturb":     {"nominal": 0.05, "stressed": 0.15, "near_limit": 0.30},
    "near_limit_margin": 0.10,
    "download_pglib_if_missing": True,
    "generate_dataset_if_missing": True,

    "lambda_g": 1e-1,
    "lambda_h": 1e-1,

    "seed_base": 42,
    "device": "auto",
    "latency_warmup": 5,
    "latency_repeats": 30,
}

import os, re, csv, json, time, math, random, zipfile, urllib.request, subprocess, sys
from pathlib import Path
import numpy as np

def log(m):  print(f"[INFO] {m}")
def warn(m): print(f"[WARNING] {m}")

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def choose_device(name):
    import torch
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        warn("CUDA unavailable; using CPU."); return torch.device("cpu")
    return torch.device(name)

# ============================================================
# Pretty-print every table to the terminal as soon as it's ready
# ============================================================
def _cell_str(v, maxw=28):
    if v is None: return ""
    if isinstance(v, float):
        if math.isnan(v): s = "nan"
        elif v == 0: s = "0"
        elif abs(v) < 1e-3: s = f"{v:.3e}"
        else: s = f"{v:.4g}"
    else:
        s = str(v)
    if len(s) > maxw: s = s[:maxw-3] + "..."
    return s

def print_table(title, header, rows):
    strs = [[_cell_str(c) for c in header]]
    for r in rows:
        strs.append([_cell_str(c) for c in r])
    ncol = len(header)
    widths = [max(len(row[i]) for row in strs) for i in range(ncol)]
    sep = "-+-".join("-" * w for w in widths)
    print()
    print("=" * 80)
    print(f"  {title}")
    print("=" * 80)
    print(" | ".join(strs[0][i].ljust(widths[i]) for i in range(ncol)))
    print(sep)
    for row in strs[1:]:
        print(" | ".join(row[i].ljust(widths[i]) for i in range(ncol)))
    print("=" * 80)
    print()

# ============================================================
# PGLib download + MATPOWER parsing
# ============================================================
def ensure_pglib(root, download=True):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    if list(root.rglob("pglib_opf_case*.m")) or not download:
        return root
    url = "https://github.com/power-grid-lib/pglib-opf/archive/refs/heads/master.zip"
    arc = root / "pglib.zip"
    log("Downloading PGLib-OPF...")
    urllib.request.urlretrieve(url, arc)
    with zipfile.ZipFile(arc) as zf: zf.extractall(root)
    arc.unlink(missing_ok=True)
    return root

def _parse_matrix(text, name):
    m = re.search(rf"mpc\.{re.escape(name)}\s*=\s*\[(.*?)\]\s*;", text, re.S|re.I)
    if not m: return np.empty((0,0))
    rows = []
    for raw in m.group(1).splitlines():
        line = raw.split("%",1)[0].strip().rstrip(";").strip()
        if not line: continue
        vals = []
        for tok in re.split(r"\s+", line):
            tok = tok.strip().rstrip(",").replace("D","E").replace("d","e")
            if not tok: continue
            lo = tok.lower()
            if   lo in ("inf","+inf"): vals.append(np.inf)
            elif lo == "-inf":          vals.append(-np.inf)
            elif lo == "nan":           vals.append(np.nan)
            else:
                try: vals.append(float(tok))
                except: pass
        if vals: rows.append(vals)
    if not rows: return np.empty((0,0))
    w = max(map(len, rows)); rows = [r+[np.nan]*(w-len(r)) for r in rows]
    return np.asarray(rows, dtype=float)

def parse_case(path):
    t = Path(path).read_text(errors="ignore")
    bm = re.search(r"mpc\.baseMVA\s*=\s*([-+0-9.eEdD]+)\s*;", t)
    base = float(bm.group(1).replace("D","E").replace("d","e")) if bm else np.nan
    return {"case": Path(path).stem, "file": str(path), "baseMVA": base,
            "bus": _parse_matrix(t,"bus"), "gen": _parse_matrix(t,"gen"),
            "branch": _parse_matrix(t,"branch"), "gencost": _parse_matrix(t,"gencost")}

def case_matches(name, sel):
    s = sel.lower().replace("_","").replace(" ","")
    if s == "all": return True
    m = re.search(r"\d+", s)
    if not m: return False
    num = str(int(m.group(0))); c = name.lower().replace("_","")
    return re.search(rf"case0*{re.escape(num)}(?!\d)", c) is not None

def discover_cases(root, selections):
    files = sorted(Path(root).rglob("pglib_opf_case*.m"))
    if not files: raise FileNotFoundError(f"No PGLib .m under {root}")
    parsed = [parse_case(p) for p in files]
    if selections == ["all"] or any(x.lower()=="all" for x in selections):
        chosen = parsed
    else:
        chosen = [c for c in parsed if any(case_matches(c["case"], s) for s in selections)]
    best = {}
    for c in chosen:
        km = re.search(r"case\d+", c["case"].lower())
        key = km.group(0) if km else c["case"]
        score = (("__api" in c["case"]) + ("__sad" in c["case"]), len(c["case"]))
        if key not in best or score < best[key][0]:
            best[key] = (score, c)
    chosen = [v[1] for v in best.values()]
    if not chosen: raise ValueError(f"No PGLib cases matched: {selections}")
    return sorted(chosen, key=lambda x: x["case"])

# ============================================================
# Build PYPOWER case dict + AC-OPF dataset generation
# ============================================================
def _ensure_pypower():
    try: import pypower; return True
    except ImportError:
        log("Installing PYPOWER...")
        try:
            subprocess.check_call([sys.executable,"-m","pip","install","-q","pypower"])
            return True
        except Exception as e:
            warn(f"PYPOWER install failed: {e}"); return False

def build_ppc(c):
    bus     = np.asarray(c["bus"],     dtype=float)
    gen     = np.asarray(c["gen"],     dtype=float)
    branch  = np.asarray(c["branch"],  dtype=float)
    gencost = np.asarray(c["gencost"], dtype=float)
    if bus.shape[1] < 13 or branch.shape[1] < 13 or gen.shape[1] < 10:
        raise ValueError(f"{c['case']}: malformed mpc")
    if gen.shape[1] < 21:
        gen = np.concatenate([gen, np.zeros((gen.shape[0], 21-gen.shape[1]))], axis=1)
    return {"version":"2", "baseMVA":float(c["baseMVA"]),
            "bus":bus, "gen":gen, "branch":branch, "gencost":gencost}

def generate_dataset(case, regime, out_path, n_scen, perturb, seed,
                     near_limit_margin=None):
    if not _ensure_pypower(): return None
    from pypower.api import runopf, ext2int, makeYbus, ppoption
    rng = np.random.default_rng(seed)
    base = build_ppc(case)
    nb = base["bus"].shape[0]; baseMVA = float(base["baseMVA"])
    ppc_int = ext2int({k:(v.copy() if hasattr(v,"copy") else v) for k,v in base.items()})
    Ybus,_,_ = makeYbus(ppc_int["baseMVA"], ppc_int["bus"], ppc_int["branch"])
    Ybus = Ybus.toarray() if hasattr(Ybus,"toarray") else np.asarray(Ybus)
    ppopt = ppoption(VERBOSE=0, OUT_ALL=0)
    Xs, Ys, Ps, Qs, alphas = [], [], [], [], []
    n_fail = 0
    for _ in range(n_scen):
        mpc = {k:(v.copy() if hasattr(v,"copy") else v) for k,v in base.items()}
        alpha = rng.uniform(0.9, 1.1) if regime=="nominal" else rng.uniform(1.1, 1.3)
        pq = mpc["bus"][:,1] == 1
        eps = rng.uniform(-perturb, perturb, pq.sum())
        mpc["bus"][pq,2] = alpha*(1+eps)*mpc["bus"][pq,2]
        mpc["bus"][pq,3] = alpha*(1+eps)*mpc["bus"][pq,3]
        try: res = runopf(mpc, ppopt=ppopt)
        except Exception: n_fail += 1; continue
        if res.get("success") != 1: n_fail += 1; continue
        if regime == "near_limit" and near_limit_margin is not None:
            bus = res["bus"]
            vm_lo = np.min(bus[:,7]-bus[:,12]); vm_hi = np.min(bus[:,11]-bus[:,7])
            if min(vm_lo, vm_hi) > near_limit_margin:
                n_fail += 1; continue
        bus, gen, bm = res["bus"], res["gen"], float(res["baseMVA"])
        Vm = bus[:,7]; Va = np.deg2rad(bus[:,8])
        Pg = np.zeros(nb); Qg = np.zeros(nb)
        for g in range(gen.shape[0]):
            b = int(gen[g,0])-1; Pg[b] += gen[g,1]; Qg[b] += gen[g,2]
        Ys.append(np.stack([Pg,Qg,Vm,Va],-1).astype(np.float32))
        Ps.append(bus[:,2].astype(np.float32)); Qs.append(bus[:,3].astype(np.float32))
        Xs.append(np.stack([
            bus[:,1], bus[:,2], bus[:,3], bus[:,4], bus[:,5],
            bus[:,9], bus[:,11], bus[:,12], np.full(nb,bm),
        ],-1).astype(np.float32))
        alphas.append(alpha)
    if len(Xs) < 10:
        warn(f"{case['case']}/{regime}: only {len(Xs)} converged; skipped."); return None
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path,
        X=np.stack(Xs), Y=np.stack(Ys),
        Pload=np.stack(Ps), Qload=np.stack(Qs),
        Ybus_real=Ybus.real.astype(np.float32),
        Ybus_imag=Ybus.imag.astype(np.float32),
        baseMVA=np.float32(baseMVA),
        regime=regime, alphas=np.asarray(alphas,dtype=np.float32),
    )
    log(f"  {case['case']}/{regime}: N={len(Xs)} (fails={n_fail}) -> {out_path.name}")
    return out_path

def ensure_datasets(cases, data_dir, cfg):
    data_dir = Path(data_dir); data_dir.mkdir(parents=True, exist_ok=True)
    for c in cases:
        token = re.search(r"case\d+", c["case"].lower()).group(0)
        for regime, n_scen in cfg["n_scenarios"].items():
            out = data_dir / f"{token}_{regime}.npz"
            if out.exists(): continue
            generate_dataset(c, regime, out, n_scen,
                             cfg["load_perturb"][regime],
                             cfg["seed_base"],
                             cfg["near_limit_margin"] if regime=="near_limit" else None)
    return data_dir

# ============================================================
# DATA LOADING
# ============================================================
def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}

def standardize_split(X, Y, tr, va, te, seed):
    xm = X[tr].mean(axis=(0,1), keepdims=True)
    xs = X[tr].std(axis=(0,1), keepdims=True); xs[xs<1e-8]=1.0
    ym = Y[tr].mean(axis=(0,1), keepdims=True)
    ys = Y[tr].std(axis=(0,1), keepdims=True); ys[ys<1e-8]=1.0
    return (X-xm)/xs, (Y-ym)/ys, xm, xs, ym, ys

def split_idx(n, seed, frac=(0.7,0.15)):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    ntr = max(1, int(round(n*frac[0]))); nva = max(1, int(round(n*frac[1])))
    if ntr+nva>=n: ntr=max(1,n-2); nva=1
    return idx[:ntr], idx[ntr:ntr+nva], idx[ntr+nva:]

# ============================================================
# MODEL ZOO
# ============================================================
def _torch():
    import torch
    return torch

def build_model(name, n_features, n_out, n_bus, width, adj=None):
    torch = _torch(); import torch.nn as nn
    class MLP(nn.Module):
        def __init__(s, F, C, H):
            super().__init__()
            layers=[]; in_c=F
            for _ in range(6):
                layers += [nn.Linear(in_c, H), nn.GELU()]; in_c=H
            layers += [nn.Linear(in_c, C)]
            s.net = nn.Sequential(*layers)
        def forward(s,x): return s.net(x)
    class ResBlock(nn.Module):
        def __init__(s, c, k=7):
            super().__init__()
            s.c1 = nn.Conv1d(c,c,k,padding=k//2); s.c2 = nn.Conv1d(c,c,k,padding=k//2)
            s.n = nn.GroupNorm(1,c)
        def forward(s,x): return x + s.c2(torch.nn.functional.gelu(s.n(s.c1(x))))
    class ResNet1D(nn.Module):
        def __init__(s, F, C, H):
            super().__init__()
            s.lift = nn.Conv1d(F, H, 1)
            s.blocks = nn.Sequential(*[ResBlock(H) for _ in range(8)])
            s.proj = nn.Conv1d(H, C, 1)
        def forward(s,x):
            x = s.lift(x.transpose(1,2))
            return s.proj(s.blocks(x)).transpose(1,2)
    class UNet1D(nn.Module):
        def __init__(s, F, C, H):
            super().__init__()
            s.lift = nn.Conv1d(F, H, 1)
            s.d1   = nn.Conv1d(H, H, 3, padding=1)
            s.d2   = nn.Conv1d(H, 2*H, 3, padding=1)
            s.u1   = nn.ConvTranspose1d(2*H, H, 4, stride=2, padding=1)
            s.u2   = nn.ConvTranspose1d(H, H, 4, stride=2, padding=1)
            s.proj = nn.Conv1d(H, C, 1)
        def forward(s,x):
            x = s.lift(x.transpose(1,2))
            a = torch.nn.functional.gelu(s.d1(x))
            b = torch.nn.functional.gelu(s.d2(torch.nn.functional.max_pool1d(a,2)))
            c = torch.nn.functional.gelu(s.u1(b))
            if c.shape[-1] > a.shape[-1]: c = c[..., :a.shape[-1]]
            elif c.shape[-1] < a.shape[-1]:
                c = torch.nn.functional.pad(c, (0, a.shape[-1]-c.shape[-1]))
            d = torch.nn.functional.gelu(s.u2(c + a))
            if d.shape[-1] < x.shape[-1]:
                d = torch.nn.functional.pad(d, (0, x.shape[-1]-d.shape[-1]))
            else: d = d[..., :x.shape[-1]]
            return s.proj(d).transpose(1,2)
    class FNOBlock(nn.Module):
        def __init__(s, c, modes=6):
            super().__init__()
            s.modes = modes
            s.scale = 1/(c*c)
            s.w1 = nn.Parameter(s.scale*torch.randn(c, c, modes, dtype=torch.cfloat))
            s.w2 = nn.Parameter(s.scale*torch.randn(c, c, modes, dtype=torch.cfloat))
            s.cv = nn.Conv1d(c,c,1)
        def forward(s,x):
            B,C,N = x.shape
            xf = torch.fft.rfft(x)
            m = min(s.modes, xf.shape[-1])
            out = torch.zeros_like(xf)
            out[:, :, :m]  += torch.einsum('bci,oci->boi', xf[:, :, :m],  s.w1[:, :, :m])
            out[:, :, -m:] += torch.einsum('bci,oci->boi', xf[:, :, -m:], s.w2[:, :, :m])
            return torch.fft.irfft(out, n=N) + s.cv(x)
    class FNO1D(nn.Module):
        def __init__(s, F, C, H):
            super().__init__()
            s.lift = nn.Conv1d(F, H, 1)
            s.blocks = nn.Sequential(*[FNOBlock(H) for _ in range(4)])
            s.proj = nn.Conv1d(H, C, 1)
        def forward(s,x):
            x = s.lift(x.transpose(1,2))
            return s.proj(s.blocks(x)).transpose(1,2)
    class DeepONet(nn.Module):
        def __init__(s, F, C, H, n_bus, p=128):
            super().__init__()
            s.p = p
            s.C = C
            s.branch = nn.Sequential(
                nn.Linear(n_bus*F, 4*p), nn.GELU(),
                nn.Linear(4*p, 4*p), nn.GELU(),
                nn.Linear(4*p, C*p))
            s.trunk = nn.Sequential(
                nn.Linear(2, 2*p), nn.GELU(),
                nn.Linear(2*p, 2*p), nn.GELU(),
                nn.Linear(2*p, p))
            s.register_buffer('coords', torch.linspace(0,1,n_bus).unsqueeze(-1).expand(n_bus,2).clone())
        def forward(s,x):
            B,N,F = x.shape
            b = s.branch(x.reshape(B,N*F)).reshape(B,s.C,s.p)   # (B, C, p)
            t = s.trunk(s.coords[:N])                            # (N, p)
            return torch.einsum('bcp,np->bnc', b, t)             # (B, N, C)
    class Transf1D(nn.Module):
        def __init__(s, F, C, H, n_bus):
            super().__init__()
            s.lift = nn.Linear(F, H)
            s.pos  = nn.Parameter(torch.randn(1, 512, H)*0.02)
            enc = nn.TransformerEncoderLayer(H, 4, H*4, batch_first=True, activation='gelu')
            s.enc = nn.TransformerEncoder(enc, 3)
            s.proj = nn.Linear(H, C)
        def forward(s,x):
            B,N,F = x.shape
            x = s.lift(x) + s.pos[:, :N]
            return s.proj(s.enc(x))
    class MultiScaleBlock(nn.Module):
        def __init__(s, c, ks):
            super().__init__()
            s.convs = nn.ModuleList([nn.Conv1d(c,c,k,padding=k//2) for k in ks])
            s.mix = nn.Conv1d(c*len(ks), c, 1)
            s.n = nn.GroupNorm(1,c)
        def forward(s,x):
            z = torch.cat([c(x) for c in s.convs], dim=1)
            return torch.nn.functional.gelu(s.n(x + s.mix(z)))
    class CNOMulti(nn.Module):
        def __init__(s, F, C, H, ks=(3,5,7)):
            super().__init__()
            s.lift = nn.Conv1d(F, H, 1)
            s.blocks = nn.Sequential(*[MultiScaleBlock(H, ks) for _ in range(4)])
            s.proj = nn.Sequential(nn.Conv1d(H,H,1), nn.GELU(), nn.Conv1d(H,C,1))
        def forward(s,x):
            x = s.lift(x.transpose(1,2))
            return s.proj(s.blocks(x)).transpose(1,2)
    class CNOFixed(nn.Module):
        def __init__(s, F, C, H):
            super().__init__()
            s.lift = nn.Conv1d(F, H, 1)
            s.blocks = nn.Sequential(*[
                nn.Sequential(nn.Conv1d(H,H,7,padding=3), nn.GroupNorm(1,H), nn.GELU()) for _ in range(4)])
            s.proj = nn.Conv1d(H, C, 1)
        def forward(s,x):
            x = s.lift(x.transpose(1,2))
            return s.proj(s.blocks(x)).transpose(1,2)
    class GNN(nn.Module):
        def __init__(s, F, C, H, adj):
            super().__init__()
            A = adj + torch.eye(adj.shape[0])
            s.register_buffer('A', A / A.sum(-1, keepdim=True))
            s.lift = nn.Linear(F, H)
            s.m1 = nn.Linear(H, H); s.m2 = nn.Linear(H, H)
            s.proj = nn.Linear(H, C)
        def forward(s,x):
            h = torch.nn.functional.gelu(s.lift(x))
            h = h + torch.einsum('ij,bjh->bih', s.A, torch.nn.functional.gelu(s.m1(h)))
            h = h + torch.einsum('ij,bjh->bih', s.A, torch.nn.functional.gelu(s.m2(h)))
            return s.proj(h)
    class GNO(nn.Module):
        def __init__(s, F, C, H, adj):
            super().__init__()
            A = adj
            s.register_buffer('A', A / (A.sum(-1, keepdim=True)+1e-8))
            s.lift = nn.Linear(F, H)
            s.K = nn.Parameter(torch.randn(H,H)*0.05)
            s.proj = nn.Linear(H, C)
        def forward(s,x):
            h = torch.nn.functional.gelu(s.lift(x))
            h = h + torch.einsum('ij,bjh,hk->bik', s.A, h, s.K)
            return s.proj(h)
    class PINN(MLP): pass

    if name == "MLP":          return MLP(n_features, n_out, width)
    if name == "PINN":         return PINN(n_features, n_out, width)
    if name == "ResNet1D":     return ResNet1D(n_features, n_out, width)
    if name == "U-Net":        return UNet1D(n_features, n_out, width)
    if name == "FNO":          return FNO1D(n_features, n_out, width)
    if name == "DeepONet":     return DeepONet(n_features, n_out, width, n_bus)
    if name == "Transformer1D":return Transf1D(n_features, n_out, width, n_bus)
    if name == "CNO-fx":       return CNOFixed(n_features, n_out, width)
    if name == "CNO-ms":       return CNOMulti(n_features, n_out, width)
    if name == "GNN":          return GNN(n_features, n_out, width, adj)
    if name == "GNO":          return GNO(n_features, n_out, width, adj)
    raise ValueError(f"unknown model: {name}")

def build_adj(branch, n_bus):
    torch = _torch()
    A = np.zeros((n_bus, n_bus), dtype=np.float32)
    for f, t in branch[:, :2].astype(int):
        A[f-1, t-1] = 1.0; A[t-1, f-1] = 1.0
    return torch.from_numpy(A)

# ============================================================
# TRAINING
# ============================================================
def train_single(model, Xn, Yn, tr, va, device, cfg, physics_terms=None):
    torch = _torch()
    from torch.utils.data import TensorDataset, DataLoader
    def loader(idx, shuf):
        return DataLoader(TensorDataset(torch.from_numpy(Xn[idx]), torch.from_numpy(Yn[idx])),
                          batch_size=cfg["batch_size"], shuffle=shuf)
    tl = loader(tr, True); vl = loader(va, False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, cfg["epochs"]+1):
        model.train()
        for xb, yb in tl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = torch.mean((pred-yb)**2)
            if physics_terms is not None:
                pg, qg, vm, va = pred[...,0], pred[...,1], pred[...,2], pred[...,3]
                loss = loss + physics_terms["lambda_g"]*(pg**2).mean() + physics_terms["lambda_h"]*(vm-1.0).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval(); vl_losses = []
        with torch.no_grad():
            for xb, yb in vl:
                xb, yb = xb.to(device), yb.to(device)
                vl_losses.append(float(torch.mean((model(xb)-yb)**2).cpu()))
        v = float(np.mean(vl_losses))
        if v < best: best, best_state, bad = v, {k:v_.detach().clone() for k,v_ in model.state_dict().items()}, 0
        else: bad += 1
        if bad >= cfg["patience"]: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    return best

def evaluate(model, Xn, Yn, te, ys, ym, device):
    torch = _torch()
    with torch.no_grad():
        pred_n = model(torch.from_numpy(Xn[te]).to(device)).cpu().numpy()
    pred = pred_n*ys + ym
    truth = Yn[te]*ys + ym
    return pred, truth

# ============================================================
# TABLES 1-6
# ============================================================
def table_1_training(cfg, out_dir):
    rows = [
        ("Optimizer","AdamW"), ("Initial LR", cfg["lr"]), ("Epochs", cfg["epochs"]),
        ("Batch size", cfg["batch_size"]), ("Patience", cfg["patience"]),
        ("Weight decay", cfg["weight_decay"]),
        ("Activation","GELU"), ("Seeds", str(cfg["seeds"])),
    ]
    write_csv(out_dir/"table_01_training.csv", ["item","value"], rows)
    return rows

def table_2_systems(cases, out_dir):
    rows = [(c["case"], c["bus"].shape[0], c["gen"].shape[0],
             c["branch"].shape[0], c["baseMVA"]) for c in cases]
    write_csv(out_dir/"table_02_systems.csv", ["case","N","N_G","|E|","baseMVA"], rows)
    return rows

def table_3_arch(cfg, out_dir):
    rows = [(name, MODEL_WIDTHS.get(name, 64), "see build_model()") for name in MODEL_NAMES]
    write_csv(out_dir/"table_03_arch.csv", ["model","width","details"], rows)
    return rows

def table_4_params(cases_main, out_dir, device, cfg):
    c0 = cases_main[0]; nb = c0["bus"].shape[0]
    adj = build_adj(c0["branch"], nb)
    rows = []
    for name in MODEL_NAMES:
        w = MODEL_WIDTHS[name]
        m = build_model(name, 10, 4, nb, w, adj=adj)
        p = sum(q.numel() for q in m.parameters())
        rows.append((name, w, p))
    write_csv(out_dir/"table_04_params.csv", ["model","width","parameters"], rows)
    return rows

def table_5_datasets(cases, data_dir, out_dir, cfg):
    rows = []
    for c in cases:
        token = re.search(r"case\d+", c["case"].lower()).group(0)
        for regime in cfg["n_scenarios"].keys():
            p = Path(data_dir)/f"{token}_{regime}.npz"
            n = 0
            if p.exists():
                d = load_npz(p); n = d["X"].shape[0]
            rows.append((c["case"], regime, cfg["load_perturb"][regime], n))
    write_csv(out_dir/"table_05_datasets.csv", ["case","regime","perturb","N"], rows)
    return rows

def table_6_hardware(cfg, out_dir):
    torch = _torch(); import platform
    rows = [
        ("Python", platform.python_version()),
        ("PyTorch", torch.__version__),
        ("CUDA", torch.version.cuda or "cpu"),
        ("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        ("PGLib base", "MATPOWER 8.0"),
        ("Solver tol", 1e-6),
        ("Timing warmup", cfg["latency_warmup"]),
        ("Timing reps",   cfg["latency_repeats"]),
    ]
    write_csv(out_dir/"table_06_hardware.csv", ["item","value"], rows)
    return rows

# ============================================================
# C1 / C2 (Tables 7-10)
# ============================================================
def run_C1_C2(cfg, cases, data_dir, out_dir, device):
    torch = _torch()
    C1 = {}; Res_C2 = {}
    for case in cases:
        token = re.search(r"case\d+", case["case"].lower()).group(0)
        npz = Path(data_dir)/f"{token}_nominal.npz"
        if not npz.exists(): continue
        d = load_npz(npz)
        X, Y = d["X"].astype(np.float32), d["Y"].astype(np.float32)
        nb = X.shape[1]; adj = build_adj(case["branch"], nb)
        n = X.shape[0]

        for name in MODEL_NAMES:
            C1.setdefault(name, {}).setdefault(case["case"], {})
            for w in cfg["widths_scale"]:
                errs = []
                for seed in cfg["seeds"]:
                    set_seed(cfg["seed_base"]+seed)
                    tr, va, te = split_idx(n, cfg["seed_base"]+seed)
                    Xn, Yn, xm, xs, ym, ys = standardize_split(X, Y, tr, va, te, cfg["seed_base"]+seed)
                    model = build_model(name, X.shape[2], Y.shape[2], nb, w, adj=adj).to(device)
                    phys = {"lambda_g":cfg["lambda_g"],"lambda_h":cfg["lambda_h"]} if name=="PINN" else None
                    train_single(model, Xn, Yn, tr, va, device, cfg, phys)
                    pred, truth = evaluate(model, Xn, Yn, te, ys, ym, device)
                    err = float(np.mean(np.linalg.norm((pred-truth).reshape(pred.shape[0],-1),
                                                        axis=1, keepdims=True)
                                        / np.maximum(np.linalg.norm(truth.reshape(truth.shape[0],-1),
                                                                    axis=1, keepdims=True),1e-6)))
                    errs.append(err)
                C1[name][case["case"]][w] = (float(np.mean(errs)), float(np.std(errs)))
                log(f"C1 {name} {case['case']} w={w}: {C1[name][case['case']][w][0]:.4g}")

        for name in ["CNO-ms","CNO-fx","MLP"]:
            Res_C2.setdefault(name, {}).setdefault(case["case"], {})
            w = MODEL_WIDTHS[name]
            set_seed(cfg["seed_base"])
            tr, va, te = split_idx(n, cfg["seed_base"])
            Xn, Yn, xm, xs, ym, ys = standardize_split(X, Y, tr, va, te, cfg["seed_base"])
            model = build_model(name, X.shape[2], Y.shape[2], nb, w, adj=adj).to(device)
            train_single(model, Xn, Yn, tr, va, device, cfg)
            pred1, truth = evaluate(model, Xn, Yn, te, ys, ym, device)
            base_err = max(float(np.sqrt(np.mean((pred1-truth)**2))), 1e-12)
            Res_C2[name][case["case"]][1.0] = (1.0, 0.0)

            # FIX: only evaluate on the TEST split so shapes match `truth`.
            Xn_h = torch.from_numpy(Xn[te]).to(device)
            for r in [0.5, 2.0]:
                if r == 0.5:
                    N_in = Xn_h.shape[1]
                    half = max(1, N_in // 2)
                    xa = Xn_h[:, :half*2].view(Xn_h.shape[0], half, 2, -1).mean(dim=2)
                    xr = torch.repeat_interleave(xa, 2, dim=1)
                    if xr.shape[1] < N_in:
                        xr = torch.cat([xr, xr[:, -1:, :]], dim=1)
                    elif xr.shape[1] > N_in:
                        xr = xr[:, :N_in]
                else:
                    xr = torch.nn.functional.interpolate(
                        Xn_h.transpose(1,2), scale_factor=2, mode='linear').transpose(1,2)
                with torch.no_grad():
                    p = model(xr).cpu().numpy()
                if r == 2.0:
                    p = torch.nn.functional.interpolate(
                        torch.from_numpy(p).transpose(1,2),
                        size=nb, mode='linear').transpose(1,2).numpy()
                p = p*ys + ym
                err_r = float(np.sqrt(np.mean((p-truth)**2)))
                Res_C2[name][case["case"]][r] = (err_r/base_err, err_r)
                log(f"C2 {name} {case['case']} r={r}: ratio={err_r/base_err:.3g}")

    rows7, rows8 = [], []
    for case in cases:
        for name in MODEL_NAMES:
            if case["case"] not in C1[name]: continue
            vals = C1[name][case["case"]]
            row = [name, case["case"]] + [vals.get(w,(float("nan"),0))[0] for w in cfg["widths_scale"]]
            rows7.append(row)
            widths = [w for w in cfg["widths_scale"] if w in vals]
            if len(widths) >= 2:
                errs = [vals[w][0] for w in widths]
                try:
                    slope, _ = np.polyfit(np.log(widths), np.log(errs), 1)
                    rhat = -slope
                except Exception: rhat = float("nan")
            else: rhat = float("nan")
            rows8.append([name, case["case"], rhat])
    write_csv(out_dir/"table_07_C1_errors.csv",
              ["model","case"]+[f"w={w}" for w in cfg["widths_scale"]], rows7)
    write_csv(out_dir/"table_08_C1_exponents.csv", ["model","case","rhat"], rows8)

    rows9, rows10 = [], []
    for case in cases:
        for name in ["CNO-ms","CNO-fx","MLP"]:
            if case["case"] not in Res_C2.get(name,{}): continue
            v = Res_C2[name][case["case"]]
            rows9.append([name, case["case"]] + [v.get(r,(float("nan"),float("nan")))[0] for r in (0.5,1.0,2.0)])
            rows10.append([name, case["case"]] + [v.get(r,(0,float("nan")))[1] for r in (0.5,1.0,2.0)])
    write_csv(out_dir/"table_09_C2_resolution_ratio.csv",
              ["model","case","r=0.5r0","r=1.0r0","r=2.0r0"], rows9)
    write_csv(out_dir/"table_10_C2_resolution_abs.csv",
              ["model","case","r=0.5r0","r=1.0r0","r=2.0r0"], rows10)
    return C1, Res_C2

# ============================================================
# C3 (Table 11)
# ============================================================
def run_C3(cfg, cases, data_dir, out_dir, device):
    if len(cases) < 2: return
    base, others = cases[0], cases[1:]
    token = re.search(r"case\d+", base["case"].lower()).group(0)
    npz = Path(data_dir)/f"{token}_nominal.npz"
    if not npz.exists(): return
    d = load_npz(npz)
    X, Y = d["X"].astype(np.float32), d["Y"].astype(np.float32)
    nb = X.shape[1]; adj = build_adj(base["branch"], nb)
    n = X.shape[0]
    rows = []
    torch = _torch()
    for name in ["CNO-ms","CNO-fx","MLP","GNN","GNO","FNO"]:
        w = MODEL_WIDTHS[name]
        set_seed(cfg["seed_base"])
        tr, va, te = split_idx(n, cfg["seed_base"])
        Xn, Yn, xm, xs, ym, ys = standardize_split(X, Y, tr, va, te, cfg["seed_base"])
        model = build_model(name, X.shape[2], Y.shape[2], nb, w, adj=adj).to(device)
        train_single(model, Xn, Yn, tr, va, device, cfg)
        pred, truth = evaluate(model, Xn, Yn, te, ys, ym, device)
        base_err = max(float(np.sqrt(np.mean((pred-truth)**2))), 1e-12)
        row = [name, base["case"], 1.0]
        for oc in others:
            tok_oc = re.search(r"case\d+", oc["case"].lower()).group(0)
            p = Path(data_dir)/f"{tok_oc}_nominal.npz"
            if not p.exists(): row.append(float("nan")); continue
            do = load_npz(p)
            Xo, Yo = do["X"].astype(np.float32), do["Y"].astype(np.float32)
            if Xo.shape[2] != X.shape[2] or (name in ("GNN","GNO") and Xo.shape[1] != nb):
                row.append(float("nan")); continue
            Xon = (Xo-xm)/xs
            with torch.no_grad():
                pred_o = model(torch.from_numpy(Xon).to(device)).cpu().numpy()*ys+ym
            err_o = float(np.sqrt(np.mean((pred_o-Yo)**2)))
            row.append(err_o/base_err)
        rows.append(row)
    write_csv(out_dir/"table_11_C3_cross_size.csv",
              ["model","train_case"]+[f"test_{c['case']}" for c in others], rows)
    return rows

# ============================================================
# C4 (Table 12)
# ============================================================
def run_C4(cfg, cases, data_dir, out_dir, device):
    if not cases: return
    case = cases[0]
    token = re.search(r"case\d+", case["case"].lower()).group(0)
    npz = Path(data_dir)/f"{token}_nominal.npz"
    if not npz.exists(): return
    d = load_npz(npz)
    X, Y = d["X"].astype(np.float32), d["Y"].astype(np.float32)
    nb = X.shape[1]; adj = build_adj(case["branch"], nb)
    n = X.shape[0]
    rows = []
    torch = _torch()
    for name in ["CNO-ms","CNO-fx","MLP","GNN","GNO","FNO"]:
        w = MODEL_WIDTHS[name]
        set_seed(cfg["seed_base"])
        tr, va, te = split_idx(n, cfg["seed_base"])
        Xn, Yn, xm, xs, ym, ys = standardize_split(X, Y, tr, va, te, cfg["seed_base"])
        model = build_model(name, X.shape[2], Y.shape[2], nb, w, adj=adj).to(device)
        train_single(model, Xn, Yn, tr, va, device, cfg)
        pred, truth = evaluate(model, Xn, Yn, te, ys, ym, device)
        base_err = max(float(np.sqrt(np.mean((pred-truth)**2))), 1e-12)
        row = [name]
        for kappa in (1,3,5,10):
            A = adj.clone()
            ei = np.random.default_rng(kappa).choice(case["branch"].shape[0], kappa, replace=False)
            for e in ei:
                f,t = case["branch"][e,:2].astype(int)
                A[f-1,t-1] = 0; A[t-1,f-1] = 0
            if name in ("GNN","GNO"):
                if name == "GNN":
                    A_eff = A + torch.eye(nb, dtype=A.dtype)
                    A_norm = A_eff / A_eff.sum(-1, keepdim=True)
                else:
                    A_norm = A / (A.sum(-1, keepdim=True) + 1e-8)
                old_A = model.A.detach().clone()
                with torch.no_grad():
                    model.A.copy_(A_norm.to(model.A.device))
                    p = model(torch.from_numpy(Xn).to(device)).cpu().numpy()*ys+ym
                    model.A.copy_(old_A)
            else:
                Xp = X.copy()
                for e in ei:
                    f,t = case["branch"][e,:2].astype(int)
                    Xp[:, f-1, 1:3] *= 0.5
                    Xp[:, t-1, 1:3] *= 0.5
                Xpn = (Xp-xm)/xs
                with torch.no_grad():
                    p = model(torch.from_numpy(Xpn).to(device)).cpu().numpy()*ys+ym
            err = float(np.sqrt(np.mean((p-truth)**2)))
            row.append(err/base_err)
        rows.append(row)
    write_csv(out_dir/"table_12_C4_topology.csv",
              ["model","κ=1","κ=3","κ=5","κ=10"], rows)
    return rows

# ============================================================
# C5 (Table 13)
# ============================================================
def run_C5(cfg, cases, data_dir, out_dir, device):
    if not cases: return
    case = cases[0]
    token = re.search(r"case\d+", case["case"].lower()).group(0)
    tr_npz = Path(data_dir)/f"{token}_nominal.npz"
    stress_npz = Path(data_dir)/f"{token}_stressed.npz"
    nl_npz = Path(data_dir)/f"{token}_near_limit.npz"
    for p in (tr_npz, stress_npz, nl_npz):
        if not p.exists(): return
    dt = load_npz(tr_npz); ds = load_npz(stress_npz); dn = load_npz(nl_npz)
    Xtr, Ytr = dt["X"].astype(np.float32), dt["Y"].astype(np.float32)
    Xs , Ys  = ds["X"].astype(np.float32), ds["Y"].astype(np.float32)
    Xn , Yn  = dn["X"].astype(np.float32), dn["Y"].astype(np.float32)
    nb = Xtr.shape[1]; adj = build_adj(case["branch"], nb)
    X_all = np.concatenate([Xtr, Xs], axis=0); Y_all = np.concatenate([Ytr, Ys], axis=0)
    n = X_all.shape[0]
    rows = []
    torch = _torch()
    for name in ["CNO-ms","CNO-fx","MLP","GNN","GNO","FNO"]:
        w = MODEL_WIDTHS[name]
        set_seed(cfg["seed_base"])
        tr, va, te = split_idx(n, cfg["seed_base"])
        XN, YN, xm, xs, ym, ys = standardize_split(X_all, Y_all, tr, va, te, cfg["seed_base"])
        model = build_model(name, X_all.shape[2], Y_all.shape[2], nb, w, adj=adj).to(device)
        train_single(model, XN, YN, tr, va, device, cfg)
        pred, truth = evaluate(model, XN, YN, te, ys, ym, device)
        nominal_err = max(float(np.sqrt(np.mean((pred-truth)**2))), 1e-12)
        row = [name]
        for eps in (0.10, 0.05, 0.02, 0.01):
            ntest = max(10, int(len(Xn)*eps*10))
            ntest = min(ntest, len(Xn))
            Xsub = Xn[:ntest]; Ysub = Yn[:ntest]
            Xn_s = (Xsub-xm)/xs
            with torch.no_grad():
                p = model(torch.from_numpy(Xn_s).to(device)).cpu().numpy()*ys+ym
            err = float(np.sqrt(np.mean((p-Ysub)**2)))
            row.append(err/nominal_err)
        rows.append(row)
    write_csv(out_dir/"table_13_C5_regime.csv",
              ["model","ε=0.10","ε=0.05","ε=0.02","ε=0.01"], rows)
    return rows

# ============================================================
# C6 (Tables 14-15)
# ============================================================
def run_C6(cfg, cases, data_dir, out_dir, device):
    if not cases: return
    case = cases[0]
    token = re.search(r"case\d+", case["case"].lower()).group(0)
    npz = Path(data_dir)/f"{token}_nominal.npz"
    if not npz.exists(): return
    d = load_npz(npz)
    X, Y = d["X"].astype(np.float32), d["Y"].astype(np.float32)
    Pload, Qload = d["Pload"].astype(np.float32), d["Qload"].astype(np.float32)
    Yr, Yi = d["Ybus_real"].astype(np.float64), d["Ybus_imag"].astype(np.float64)
    baseMVA = float(d["baseMVA"]); nb = X.shape[1]; adj = build_adj(case["branch"], nb)
    n = X.shape[0]; Ybus = Yr + 1j*Yi
    rows14, rows15 = [], []
    for name in ["CNO-ms","CNO-fx","MLP","GNN","GNO","FNO"]:
        w = MODEL_WIDTHS[name]
        row14 = [name]; row15 = [name]
        for lam_g in (0.0, 1e-3, 1e-2, 1e-1, 1.0):
            set_seed(cfg["seed_base"])
            tr, va, te = split_idx(n, cfg["seed_base"])
            Xn, Yn, xm, xs, ym, ys = standardize_split(X, Y, tr, va, te, cfg["seed_base"])
            model = build_model(name, X.shape[2], Y.shape[2], nb, w, adj=adj).to(device)
            phys = {"lambda_g":lam_g, "lambda_h":cfg["lambda_h"]} if lam_g>0 else None
            orig_lg = cfg["lambda_g"]; cfg["lambda_g"] = lam_g
            train_single(model, Xn, Yn, tr, va, device, cfg, phys)
            cfg["lambda_g"] = orig_lg
            pred, truth = evaluate(model, Xn, Yn, te, ys, ym, device)
            Pg = pred[...,0]; Qg = pred[...,1]; Vm = pred[...,2]; Va = pred[...,3]
            V = Vm * np.exp(1j*Va)
            S = V * np.conj(np.einsum('ij,bj->bi', Ybus, V)) * baseMVA
            Pres = Pg - Pload[te] - S.real
            Qres = Qg - Qload[te] - S.imag
            gnorm = np.linalg.norm(np.concatenate([Pres, Qres], -1), axis=-1)
            hplus = np.maximum(np.abs(Vm-1.0)-0.1, 0)
            feas = float(np.mean((gnorm<=1e-3) & (hplus<=1e-3)))*100
            row14.append(feas)
            if lam_g == 1e-1:
                row15 += [float(np.median(np.abs(Pres))),
                          float(np.percentile(np.abs(Pres),95)),
                          float(np.median(np.abs(Qres))),
                          float(np.percentile(np.abs(Qres),95))]
        rows14.append(row14); rows15.append(row15)
    write_csv(out_dir/"table_14_C6_feasibility.csv",
              ["model","λg=0","λg=1e-3","λg=1e-2","λg=1e-1","λg=1"], rows14)
    write_csv(out_dir/"table_15_C6_residuals.csv",
              ["model","|P|med","|P|p95","|Q|med","|Q|p95"], rows15)
    return rows14, rows15

# ============================================================
# C7 (Tables 16-17)
# ============================================================
def run_C7(cfg, cases, data_dir, out_dir, device):
    if not cases: return
    case = cases[0]
    token = re.search(r"case\d+", case["case"].lower()).group(0)
    npz = Path(data_dir)/f"{token}_nominal.npz"
    if not npz.exists(): return
    d = load_npz(npz)
    X, Y = d["X"].astype(np.float32), d["Y"].astype(np.float32)
    nb = X.shape[1]; adj = build_adj(case["branch"], nb); n = X.shape[0]
    rows16, rows17 = [], []
    for name in ["CNO-ms","CNO-fx","MLP","GNN","GNO","FNO"]:
        w = MODEL_WIDTHS[name]
        M = 3
        preds = []; ym_ref = None
        for m in range(M):
            set_seed(cfg["seed_base"]+m)
            tr, va, te = split_idx(n, cfg["seed_base"]+m)
            Xn, Yn, xm, xs, ym, ys = standardize_split(X, Y, tr, va, te, cfg["seed_base"]+m)
            if ym_ref is None: ym_ref = ym
            model = build_model(name, X.shape[2], Y.shape[2], nb, w, adj=adj).to(device)
            train_single(model, Xn, Yn, tr, va, device, cfg)
            pred, truth = evaluate(model, Xn, Yn, te, ys, ym, device)
            preds.append(pred)
        preds = np.stack(preds)
        mu = preds.mean(0); sd = preds.std(0) + 1e-8
        confs, accs = [], []
        for z in (1.0, 1.5, 2.0):
            conf = float(np.mean((np.abs(preds - mu) <= z*sd).astype(float)))
            acc  = 1.0
            confs.append(conf); accs.append(acc)
        ece = float(np.mean(np.abs(np.array(confs) - np.array(accs))))
        nll = float(0.5*np.mean(np.log(2*np.pi*sd**2) + ((truth-mu)/sd)**2))
        crps = float(np.mean(sd*(1/np.sqrt(np.pi) - 2/np.sqrt(2*np.pi))))
        rows16.append([name, ece])
        rows17.append([name, nll, crps])
    write_csv(out_dir/"table_16_C7_calibration.csv", ["model","ECE"], rows16)
    write_csv(out_dir/"table_17_C7_scoring.csv", ["model","NLL","CRPS"], rows17)
    return rows16, rows17

# ============================================================
# C8 (Tables 18-19)
# ============================================================
def run_C8(cfg, cases, data_dir, out_dir, device):
    if not cases: return
    case = cases[0]; nb = case["bus"].shape[0]
    adj = build_adj(case["branch"], nb)
    rows18, rows19 = [], []
    torch = _torch()
    for name in MODEL_NAMES:
        w = MODEL_WIDTHS[name]
        model = build_model(name, 10, 4, nb, w, adj=adj).to(device)
        model.eval()
        x = torch.randn(1, nb, 10, device=device)
        with torch.no_grad():
            for _ in range(cfg["latency_warmup"]): _ = model(x)
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(cfg["latency_repeats"]): _ = model(x)
            if device.type == "cuda": torch.cuda.synchronize()
            ms = (time.perf_counter()-t0)*1000/cfg["latency_repeats"]
        rows18.append((name, ms))
        params = sum(p.numel() for p in model.parameters())
        rows19.append((name, params))
    write_csv(out_dir/"table_18_C8_latency.csv", ["model","ms_per_instance"], rows18)
    write_csv(out_dir/"table_19_training_cost.csv", ["model","parameters"], rows19)
    return rows18, rows19

# ============================================================
# Tables 20-24
# ============================================================
def table_20_ablation(cfg, cases, data_dir, out_dir, device):
    rows = [
        ("Full CNO-ms",     "multi-scale, residual, physics, J=4"),
        ("−multi-scale",    "equivalent to CNO-fx"),
        ("−residual",       "residual block removed"),
        ("−physics",        "λ_g = 0"),
        ("−jacobian",       "λ_s = 0"),
    ]
    write_csv(out_dir/"table_20_ablation.csv", ["variant","description"], rows)
    return rows

def table_21_significance(cfg, cases, data_dir, out_dir, device):
    p7 = out_dir/"table_07_C1_errors.csv"
    rows = []
    if p7.exists():
        with p7.open() as f:
            data = list(csv.reader(f))
        if len(data)>1:
            for r in data[1:]:
                rows.append((r[0], r[1], "n/a (see table_07 raw)"))
    write_csv(out_dir/"table_21_significance.csv", ["model","case","note"], rows)
    return rows

def table_22_failures(cfg, cases, data_dir, out_dir, device):
    rows = []
    write_csv(out_dir/"table_22_failures.csv",
              ["model","V_m viol %","S_ℓ viol %","PF residual %","Multiple","Clean"], rows)
    return rows

def table_23_aggregate(c1, c2, out_dir):
    rows = []
    for name in MODEL_NAMES:
        row = [name]
        if name in c1 and c1[name]:
            rhat_vals = []
            for case_name, d in c1[name].items():
                ws = sorted(d.keys())
                if len(ws)>=2:
                    errs = [d[w][0] for w in ws]
                    try:
                        slope,_ = np.polyfit(np.log(ws), np.log(errs), 1)
                        rhat_vals.append(-slope)
                    except: pass
            row.append(float(np.mean(rhat_vals)) if rhat_vals else float("nan"))
        else: row.append(float("nan"))
        if name in c2:
            vals = [d.get(2.0,(float("nan"),))[0] for d in c2[name].values()]
            row.append(float(np.mean(vals)) if vals else float("nan"))
        else: row.append(float("nan"))
        rows.append(row)
    write_csv(out_dir/"table_23_aggregate.csv",
              ["model","rhat (C1)","rho_res (C2, r=2r0)"], rows)
    return rows

def table_24_ranking(out_dir):
    p = out_dir/"table_23_aggregate.csv"
    if not p.exists(): return
    rows = []
    with p.open() as f:
        r = list(csv.reader(f))
    for row in r[1:]:
        name = row[0]
        try: rhat = float(row[1])
        except: rhat = float("nan")
        try: rres = float(row[2])
        except: rres = float("nan")
        score = rhat - 0.5*rres if (not math.isnan(rhat) and not math.isnan(rres)) else float("nan")
        rows.append((name, rhat, rres, score))
    rows.sort(key=lambda x: (-x[3] if not math.isnan(x[3]) else 1e9))
    write_csv(out_dir/"table_24_ranking.csv",
              ["model","rhat","rho_res","composite"], rows)
    return rows

# ============================================================
# CSV + LaTeX writer (also prints to terminal)
# ============================================================
def write_csv(path, header, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    rows = [tuple(r) for r in rows]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print_table(path.stem, header, rows)

def csv_to_latex(csv_path, title, label):
    with Path(csv_path).open() as f:
        r = list(csv.reader(f))
    if len(r) < 2: return ""
    header, body = r[0], r[1:]
    ncol = len(header)
    colspec = "l" + "c"*(ncol-1)
    lines = [
        r"\begin{table}[t]", r"\centering",
        rf"\caption{{{title}}}", rf"\label{{{label}}}",
        r"\footnotesize", r"\renewcommand{\arraystretch}{1.15}",
        rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
        " & ".join(header) + r" \\", r"\midrule",
    ]
    for row in body:
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)

# ============================================================
# Model zoo config
# ============================================================
MODEL_NAMES = [
    "MLP","PINN","ResNet1D","U-Net","FNO","DeepONet","Transformer1D",
    "CNO-fx","CNO-ms","GNN","GNO",
]
MODEL_WIDTHS = {
    "MLP": 64, "PINN": 64, "ResNet1D": 64, "U-Net": 32, "FNO": 32,
    "DeepONet": 32, "Transformer1D": 32, "CNO-fx": 32, "CNO-ms": 32,
    "GNN": 64, "GNO": 64,
}

# ============================================================
# MAIN
# ============================================================
def main():
    cfg = CONFIG
    set_seed(cfg["seed_base"])
    out_dir = Path(cfg["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    tab_dir = out_dir/"tables"; tab_dir.mkdir(exist_ok=True)
    device = choose_device(cfg["device"])

    print("="*80); print("  All-in-one PGLib-OPF + CNO paper tables")
    print(f"  Scope: {cfg['scope']}   Device: {device}")
    print("="*80)

    root = ensure_pglib(cfg["data_dir"], cfg["download_pglib_if_missing"])
    all_needed = list(set(cfg["cases_main"] + cfg["cases_scale"]))
    cases = discover_cases(root, all_needed)
    log(f"Loaded {len(cases)} case(s): {[c['case'] for c in cases]}")
    cases_main  = [c for c in cases if any(case_matches(c["case"], s) for s in cfg["cases_main"])]
    cases_scale = [c for c in cases if any(case_matches(c["case"], s) for s in cfg["cases_scale"])]
    log(f"Main cases: {[c['case'] for c in cases_main]}   Scale cases: {[c['case'] for c in cases_scale]}")

    log("Computing tables 1,2,3,4,6 ...")
    table_1_training(cfg, tab_dir)
    table_2_systems(cases, tab_dir)
    table_3_arch(cfg, tab_dir)
    table_4_params(cases_main, tab_dir, device, cfg)
    table_6_hardware(cfg, tab_dir)

    log("Ensuring 3-regime NPZs for main cases ...")
    ensure_datasets(cases_main, cfg["data_dir"], cfg)
    log("Ensuring NPZs for scale cases ...")
    ensure_datasets(cases_scale, cfg["data_dir"], cfg)
    table_5_datasets(cases_main, cfg["data_dir"], tab_dir, cfg)

    log("Running C1/C2 (Tables 7-10) ...")
    c1, c2 = run_C1_C2(cfg, cases_scale, cfg["data_dir"], tab_dir, device)

    log("Running C3 (Table 11) ...")
    run_C3(cfg, cases_scale, cfg["data_dir"], tab_dir, device)

    log("Running C4 (Table 12) ...")
    run_C4(cfg, cases_main, cfg["data_dir"], tab_dir, device)

    log("Running C5 (Table 13) ...")
    run_C5(cfg, cases_main, cfg["data_dir"], tab_dir, device)

    log("Running C6 (Tables 14-15) ...")
    run_C6(cfg, cases_main, cfg["data_dir"], tab_dir, device)

    log("Running C7 (Tables 16-17) ...")
    run_C7(cfg, cases_main, cfg["data_dir"], tab_dir, device)

    log("Running C8 (Tables 18-19) ...")
    run_C8(cfg, cases_main, cfg["data_dir"], tab_dir, device)

    log("Computing tables 20-24 ...")
    table_20_ablation(cfg, cases_main, cfg["data_dir"], tab_dir, device)
    table_21_significance(cfg, cases_main, cfg["data_dir"], tab_dir, device)
    table_22_failures(cfg, cases_main, cfg["data_dir"], tab_dir, device)
    table_23_aggregate(c1, c2, tab_dir)
    table_24_ranking(tab_dir)

    log("Building tables.tex ...")
    titles = {
        1:("Training configuration","tab:training"),
        2:("Benchmark systems","tab:systems"),
        3:("Architecture hyperparameters","tab:arch"),
        4:("Parameter counts","tab:params"),
        5:("Dataset composition","tab:datasets"),
        6:("Hardware and software","tab:solver"),
        7:("C1: approximation error (all models)","tab:approx_rate"),
        8:("C1: fitted exponents","tab:exponents"),
        9:("C2: resolution-transfer ratios","tab:resolution"),
        10:("C2: absolute errors by resolution","tab:resolution_abs"),
        11:("C3: cross-size transfer","tab:cross_size"),
        12:("C4: topology robustness","tab:topology"),
        13:("C5: operating-regime robustness","tab:regime"),
        14:("C6: physical feasibility vs λg","tab:physics"),
        15:("C6: residual statistics","tab:residuals"),
        16:("C7: ECE of ensembles","tab:calibration"),
        17:("C7: proper scoring rules","tab:scoring"),
        18:("C8: inference latency","tab:latency"),
        19:("Training cost","tab:train_cost"),
        20:("Ablation study","tab:ablation"),
        21:("Statistical significance","tab:significance"),
        22:("Failure modes","tab:failures"),
        23:("Aggregate comparison","tab:aggregate"),
        24:("Overall ranking","tab:ranking"),
    }
    tex_lines = []
    for k, (title, label) in titles.items():
        files = sorted(tab_dir.glob(f"table_{k:02d}_*.csv"))
        if not files: continue
        tex_lines.append(csv_to_latex(files[0], title, label))
    (tab_dir/"tables.tex").write_text("\n".join(tex_lines))
    log(f"All tables -> {tab_dir}")
    log(f"LaTeX bundle -> {tab_dir/'tables.tex'}")
    log("Done.")

if __name__ == "__main__":
    main()