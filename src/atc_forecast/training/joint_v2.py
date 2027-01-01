"""Joint training of the SBM and the CTP, and the hidden-label runs of the journal version.

Run A   two branches, one shared history encoder, every semantic label:
    python -m atc_forecast.training.joint_v2 --branches both --out runs/v4/joint_a
Run B   SBM alone, labels of a share of the aircraft only:
    ... --branches sbm --label-frac 0.1 --out runs/v4/sbm_b
Run C   B + trajectory scores on the transcripts whose labels are hidden:
    ... --branches sbm --label-frac 0.1 --score-weight 1 --scorer runs/v4/mdn_lab.pt --out ...
Run D   B + matching of transcripts and future trajectories in one space, with callsign
        mismatches, for comparison:
    ... --branches sbm --label-frac 0.1 --align-weight 1 --out ...

The interpretation Z stays between the branches: the CTP is conditioned on the semantic label in
training and on sampled interpretations at prediction. The CTP loss therefore reaches the shared
history encoder but never the text encoder. The trajectory scores are what lets the flown
trajectory teach the reading of the transcript:

    L_score = - log sum_Z q(Z | O, X) p(Y | X, Z)^alpha      over the 16 most probable Z

with p a fixed mixture-density model. Its gradient equals that of a cross-entropy whose target is
the posterior q p^alpha / sum, i.e. the SBM moves toward the interpretations that explain the
motion. The future trajectory Y enters losses only, never a model input. alpha < 1 because p is
overconfident over 18 coefficients (choose it with --pick-alpha, on labelled validation aircraft).

The scorer must not have seen the hidden labels: train it with traj_v2 --model mdn --label-frac
at the same share (checked below). The unlabelled transcripts leave out the "swap" counterexamples,
whose motion contradicts their label by construction.

Outputs are ordinary checkpoints, <out>_sbm.pt and <out>_ctp.pt, that compose_v2 loads unchanged.
Both hold the weight average (EMA), so the two files contain the same history encoder.

--time-test N times N steps and one validation, saves nothing, and prints the projected duration.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data import atoms as A
from ..models.baselines import load_mdn
from ..models.ctp import CTP, CTPConfig, save_ctp
from ..models.encoders import callsign_match
from ..models.sbm import SBM, SBMConfig, save_sbm
from . import sbm_v2, traj_v2
from .common import pick_device
from .data_v2 import MessageStore, WindowStore, drop_confidence, labelled_windows
from .tracking import Tracker, add_args


class Joint(nn.Module):
    """The SBM and, optionally, a CTP that uses the SBM's own history encoder."""

    def __init__(self, sbm, ctp=None, align=False):
        super().__init__()
        self.sbm, self.ctp = sbm, ctp
        if ctp is not None:
            ctp.hist = sbm.hist                      # one module, registered in both models
        if align:                                    # run D only, dropped after training
            d = sbm.cfg.d
            self.to_text = nn.Linear(d, d)
            self.to_traj = nn.Sequential(nn.Linear(18 + d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))


@torch.no_grad()
def density(mdn, b, z):
    """log p(Y | X, Z) of the recorded future for candidates z [B, K, 4], [B, K]. Both statuses
    without a motion instruction mean the same to a trajectory model, so they are scored as one."""
    B, K = z.shape[:2]
    z = torch.where(z[..., :1] == 0, z, torch.tensor([1, A.NONE, A.NONE, A.NONE], device=z.device))
    rep = {k: b[k].repeat_interleave(K, 0)
           for k in ("hist", "ctx", "wake", "engine", "n_engines", "state")}
    rep["z"] = z.reshape(B * K, 4)
    x = mdn.space.encode(b["fut_vel"] - b["center"][:, None])[..., 0].repeat_interleave(K, 0)
    logit, mu, ls = mdn.params(rep)
    lp = (-0.5 * ((x[:, None] - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)
    return torch.logsumexp(F.log_softmax(logit, -1) + lp, -1).view(B, K)


def candidates(sbm, b, width, enc):
    """The most probable consistent interpretations, without gradient, dropout off."""
    was, sbm.constrain = sbm.constrain, True
    training = sbm.training
    sbm.eval()
    z = sbm.beam(b, width, enc=tuple(None if e is None else e.detach() for e in enc))[0]
    sbm.train(training)
    sbm.constrain = was
    return z


def score_loss(sbm, mdn, b, alpha, width=16):
    """-log sum_Z q(Z|O,X) p(Y|X,Z)^alpha, up to a constant per transcript."""
    enc = sbm.encode(b)
    z = candidates(sbm, b, width, enc)
    B, K = z.shape[:2]
    lp = density(mdn, b, z)
    enc_r = tuple(None if e is None else e.repeat_interleave(K, 0) for e in enc)
    was, sbm.constrain = sbm.constrain, True
    lq = sbm.log_prob(None, z.reshape(B * K, 4), enc_r).view(B, K)
    sbm.constrain = was
    return -torch.logsumexp(lq + alpha * (lp - lp.max(1, keepdim=True).values), 1).mean()


def nearest_other_callsign(cs):
    """For each callsign [N, Lc], the row of the batch whose callsign shares the most words with
    it without being the same, and whether there is one."""
    eq = (cs[:, None] == cs[None]).float().mean(-1)
    v, i = eq.masked_fill(eq == 1, -1.0).max(1)
    return i, v >= 0


def align_loss(model, ctp_space, b):
    """Symmetric contrastive loss between a transcript and the future flown after it.

    Only transcripts whose heard callsign equals the ADS-B callsign word for word are paired with
    the flight: this needs no label, and on synthetic data 99 % of them are for that aircraft.
    Each of them is also entered a second time with the most similar other callsign of the batch
    as the aircraft's own. The words are the same but no longer for this aircraft, so this copy
    must match no flight."""
    keep = callsign_match(b["cs_tokens"], b["tokens"])[1][:, 0] >= 0.999
    if keep.sum() < 2:
        return 0.0 * sum(p.sum() for p in (model.to_text.weight, model.log_scale))
    k = keep.cpu().numpy()
    w = torch.as_tensor(np.asarray(b["window_id"])[k], device=keep.device)
    b = {n: v[keep] for n, v in b.items() if torch.is_tensor(v)}

    def text_vector(text, pad):
        on = (~pad).float()[..., None]
        return F.normalize(model.to_text((text * on).sum(1) / on.sum(1)), dim=-1)

    text, pad, hist = model.sbm.encode(b)
    t = text_vector(text, pad)
    c = ctp_space.encode(b["fut_vel"] - b["center"][:, None])[..., 0]
    y = F.normalize(model.to_traj(torch.cat([c, hist.mean(1).detach()], -1)), dim=-1)
    scale = model.log_scale.clamp(max=math.log(100)).exp()
    s = scale * t @ y.T
    # two transcripts of one window share its future: both count as matches
    same = (w[:, None] == w[None]).float()
    target = same / same.sum(1, keepdim=True)
    i, ok = nearest_other_callsign(b["cs_tokens"])
    wrong = text_vector(*model.sbm.text(b["cs_tokens"][i[ok]], b["tokens"][ok], b["kappa"][ok]))
    per_flight = torch.cat([s.T, scale * y @ wrong.T], 1)        # flight against right and wrong copies
    return -0.5 * ((target * F.log_softmax(s, 1)).sum(1).mean()
                   + (target * F.log_softmax(per_flight, 1)[:, :len(s)]).sum(1).mean())


def pick_alpha(sbm, mdn, ms, rows, device, grid=(0, .05, .1, .2, .3, .5, .7, 1.0), n=256):
    """Validation negative log-likelihood of the label among the 16 best interpretations after
    re-weighting by p^alpha, for each alpha. alpha = 0 is the SBM alone."""
    sbm.eval()
    tot, cnt = np.zeros(len(grid)), 0
    with torch.no_grad():
        for i in range(0, len(rows), n):
            b = ms.batch(rows[i:i + n], device)
            sbm.constrain = True
            z, lq, _ = sbm.beam(b, 16)
            sbm.constrain = False
            lp = density(mdn, b, z)
            hit = (z == b["z"][:, None]).all(-1)
            has = hit.any(1)
            for j, a in enumerate(grid):
                post = F.log_softmax(lq + a * lp, 1)
                tot[j] += -post[has][hit[has]].sum().item()
            cnt += int(has.sum())
    nll = tot / max(cnt, 1)
    for a, v in zip(grid, nll):
        print(f"alpha {a:<5} label NLL {v:.4f}", flush=True)
    best = grid[1 + int(nll[1:].argmin())]
    print(f"best alpha {best} on {cnt} transcripts", flush=True)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/v3")
    ap.add_argument("--profile", default="jacktol_ho")
    ap.add_argument("--out", required=True, help="prefix: writes <out>_sbm.pt and <out>_ctp.pt")
    ap.add_argument("--branches", default="both", choices=("both", "sbm"))
    ap.add_argument("--init-sbm", help="start the SBM branch from this checkpoint")
    ap.add_argument("--init-ctp", help="start the CTP branch from this checkpoint")
    ap.add_argument("--label-frac", type=float, default=1.0, help="share of aircraft with labels")
    ap.add_argument("--traj-weight", type=float, default=1.0, help="weight of the CTP loss")
    ap.add_argument("--score-weight", type=float, default=0.0)
    ap.add_argument("--scorer", help="mixture-density checkpoint, for --score-weight")
    ap.add_argument("--score-alpha", type=float, default=0.2)
    ap.add_argument("--score-k", type=int, default=16)
    ap.add_argument("--align-weight", type=float, default=0.0)
    ap.add_argument("--extra-start", type=int, default=500,
                    help="step at which the trajectory scores or the matching start")
    ap.add_argument("--extra-batch", type=int, default=256, help="unlabelled transcripts per step")
    ap.add_argument("--pick-alpha", metavar="SBM.pt", help="print the best alpha and stop")
    ap.add_argument("--p-no-conf", type=float, default=0.3)
    ap.add_argument("--p-null", type=float, default=0.2)
    ap.add_argument("--p-maintain", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=512, help="labelled transcripts per step")
    ap.add_argument("--traj-batch", type=int, default=256, help="trajectory windows per step")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-n", type=int, default=20000, help="validation transcripts")
    ap.add_argument("--time-test", type=int, default=0, metavar="N")
    ap.add_argument("--resume", action="store_true", help="continue from <out>.resume.pt")
    ap.add_argument("--allow-leaky-scorer", action="store_true", help="for the timing test only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    add_args(ap)
    a = ap.parse_args()
    both, score, align = a.branches == "both", a.score_weight > 0, a.align_weight > 0
    if (score or align) and a.label_frac >= 1:
        raise SystemExit("trajectory scores and matching use unlabelled transcripts: --label-frac < 1")

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = pick_device(a.device)
    ws = WindowStore(a.data)
    ms = MessageStore(a.data, a.profile, ws)
    lab = labelled_windows(ws, a.label_frac)[ms.window_id]
    tr, va = ms.rows("train"), ms.rows("val")
    un = tr[~lab[tr] & (ms.variant[tr] != "swap")]
    tr, va = tr[lab[tr]], va[lab[va]]                # no label of a hidden aircraft, validation too
    w, w_un = ms.weights(tr), ms.weights(un) if len(un) else None
    val = np.sort(np.random.default_rng(123).choice(va, min(a.eval_n, len(va)), replace=False,
                                                    p=ms.weights(va)))
    if (score or align) and not a.time_test and a.extra_start >= a.eval_every:
        raise SystemExit("--extra-start must come before the first validation (--eval-every): otherwise "
                         "a checkpoint that never saw the extra loss can be kept")
    mdn = None
    if a.scorer:
        mdn, ck = load_mdn(a.scorer, device)
        mdn.requires_grad_(False)
        seen = ck["args"].get("label_frac", 1.0)
        if seen > a.label_frac and not a.allow_leaky_scorer:
            raise SystemExit(f"{a.scorer} was trained on labels of {seen:.0%} of the aircraft, more "
                             f"than this run may use ({a.label_frac:.0%})")
    if a.pick_alpha:
        from ..models.sbm import load_sbm
        pick_alpha(load_sbm(a.pick_alpha, device)[0], mdn, ms, val, device)
        return
    if score and mdn is None:
        raise SystemExit("--score-weight needs --scorer")

    sbm = SBM(SBMConfig(vocab_size=len(ms.vocab), cs_match=True, conf_avail=True))
    if a.init_sbm:
        sbm_v2.init_from(sbm, a.init_sbm, ms.vocab)
        sbm.temperature.fill_(1.0)
    ctp = CTP(CTPConfig(), ws.basis) if both else None
    if both and a.init_ctp:
        ctp.load_state_dict(torch.load(a.init_ctp, map_location="cpu", weights_only=False)["state"])
    model = Joint(sbm, ctp, align).to(device)
    space = CTP(CTPConfig(), ws.basis).space.to(device) if align else None
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if both:
        assert ema.ctp.hist is ema.sbm.hist
        ta = argparse.Namespace(**{**vars(a), "condition": "atoms", "train_kinds": None,
                                   "eval_n": 5000, "eval_samples": 32, "nfe": 12})
        batcher = traj_v2.Batcher(ta, ws, device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5
                                              * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_par = sum(p.numel() for p in model.parameters())      # shared modules counted once
    print(f"joint {a.branches}: {n_par / 1e6:.2f}M parameters on {device}, {len(tr)} labelled and "
          f"{len(un)} unlabelled train transcripts", flush=True)

    def train_step(step):
        model.train()
        b = drop_confidence(ms.batch(rng.choice(tr, a.batch, p=w), device), a.p_no_conf, rng)
        sem, per = model.sbm.loss(b)
        parts = {"semantic": sem}
        if both:
            parts["trajectory"] = a.traj_weight * model.ctp.loss(batcher.train_batch(a.traj_batch))
        if (score or align) and step > a.extra_start:
            u = drop_confidence(ms.batch(rng.choice(un, a.extra_batch, p=w_un), device),
                                a.p_no_conf, rng)
            u.pop("z")                                      # hidden: no loss may read it
            if score:
                parts["score"] = a.score_weight * score_loss(model.sbm, mdn, u, a.score_alpha, a.score_k)
            if align:
                parts["align"] = a.align_weight * align_loss(model, space, u)
        opt.zero_grad(set_to_none=True)
        sum(parts.values()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - a.ema)
        return {k: v.item() for k, v in parts.items()}

    def validate():
        """Selection: log label NLL, plus log energy score when there is a CTP. Logs make the two
        branches count equally whatever their units."""
        sc = {f"sbm_{k}": v for k, v in sbm_v2.evaluate(ema.sbm, ms, val, device).items()}
        sel = math.log(sc["sbm_nll"])
        if both:
            t, _ = traj_v2.evaluate(ema.ctp, batcher, ta)
            sc |= {f"ctp_{k}": float(v) for k, v in t.items()}
            sel += math.log(t["select"])
        return sc | {"select": sel}

    if a.time_test:
        sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device, lambda: None)
        first = a.extra_start + 1                            # every loss switched on
        for i in range(20):
            train_step(first + i)
        sync()
        t = time.time()
        for i in range(a.time_test):
            train_step(first + 20 + i)
        sync()
        ms_step = (time.time() - t) / a.time_test * 1000
        t = time.time()
        validate()
        sync()
        ev = time.time() - t
        hours = (a.steps * ms_step / 1000 + math.ceil(a.steps / a.eval_every) * ev) / 3600
        mem = f", {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device == "cuda" else ""
        print(f"TIMING {out.name}: {ms_step:.0f} ms/step, validation {ev:.0f} s{mem} -> "
              f"{hours:.1f} h for {a.steps} steps", flush=True)
        return

    state_path = out.with_name(out.name + ".resume.pt")
    best, best_state, best_step, t0, start = float("inf"), None, 0, time.time(), 1
    if a.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        for k, m in (("model", model), ("ema", ema), ("opt", opt), ("sched", sched)):
            m.load_state_dict(st[k])
        rng.bit_generator.state = st["rng"]
        if both:
            batcher.rng.bit_generator.state = st["traj_rng"]
        torch.set_rng_state(st["torch_rng"].cpu())
        if st.get("steps", a.steps) != a.steps:
            raise SystemExit(f"{state_path} belongs to a run of {st['steps']} steps: use another --out")
        best, best_state, start = st["best"], st["best_state"], st["step"] + 1
        best_step = st.get("best_step", 0)
        t0 -= st["seconds"]
        print(f"resumed at step {st['step']}", flush=True)
    log = open(out.with_name(out.name + ".log.jsonl"), "a" if start > 1 else "w")
    tracker = Tracker(a.wandb, a.wandb_project, a.run_name or out.name, {**vars(a), "n_params": n_par},
                      group=a.wandb_group, tags=["joint", a.branches])
    run = []
    for step in range(start, a.steps + 1):
        run.append(train_step(step))
        if step % 500 == 0:
            m = {k: float(np.mean([r[k] for r in run[-500:] if k in r])) for k in run[-1]}
            pace = (time.time() - t0) / step * 1000
            print(f"step {step} " + " ".join(f"{k} {v:.4f}" for k, v in m.items())
                  + f" {pace:.0f} ms/step", flush=True)
            tracker.log({f"train/{k}": v for k, v in m.items()} | {"train/ms_per_step": pace}, step)
            run = run[-500:]
        if step % a.eval_every == 0 or step == a.steps:
            sc = validate()
            rec = {"step": step, "minutes": (time.time() - t0) / 60, **sc}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
            tracker.log({f"val/{k}": v for k, v in sc.items()}, step)
            if sc["select"] < best:
                best, best_state, best_step = sc["select"], copy.deepcopy(ema.state_dict()), step
            tmp = state_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                        "traj_rng": batcher.rng.bit_generator.state if both else None,
                        "torch_rng": torch.get_rng_state(), "best": best, "best_state": best_state,
                        "best_step": best_step, "steps": a.steps,
                        "step": step, "seconds": time.time() - t0}, tmp)
            tmp.replace(state_path)
    ema.load_state_dict(best_state)
    temps = sbm_v2.fit_temperatures(ema.sbm, ms, val, device)
    sc = validate()
    extra = {"args": vars(a), "val": sc, "best_step": best_step}
    print(f"kept step {best_step} of {a.steps}", flush=True)
    save_sbm(ema.sbm, f"{out}_sbm.pt", {**extra, "temperatures": temps, "vocab": ms.vocab,
                                        "mix": ms.mix, "addressed_prior": ms.addressed_share})
    if both:
        save_ctp(ema.ctp, f"{out}_ctp.pt", extra)
    state_path.unlink(missing_ok=True)
    print("temperatures", temps, "final validation", sc)
    tracker.summary({f"final/{k}": v for k, v in sc.items()})
    tracker.finish()


if __name__ == "__main__":
    main()
