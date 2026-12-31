"""Joint training: one history encoder, scores that teach the SBM, labels that stay hidden."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from test_models_v2 import B, V, basis, batch

from atc_forecast.models.baselines import MDN, MDNConfig
from atc_forecast.models.ctp import CTP, CTPConfig, load_ctp, save_ctp
from atc_forecast.models.sbm import SBM, SBMConfig, load_sbm, save_sbm
from atc_forecast.training import joint_v2 as J
from atc_forecast.training.data_v2 import labelled_windows


def sbm(**kw):
    torch.manual_seed(0)
    return SBM(SBMConfig(vocab_size=V, d=32, text_layers=1, hist_layers=1, slot_blocks=1,
                         dropout=0.0, cs_match=True, conf_avail=True, **kw))


def test_branches_share_the_history_encoder_and_export_it_twice(tmp_path):
    m = J.Joint(sbm(), CTP(CTPConfig(d=32, hist_layers=1, dec_layers=1, dropout=0.0), basis()))
    assert m.ctp.hist is m.sbm.hist
    n = sum(p.numel() for p in m.parameters())
    assert n == sum(p.numel() for q in (m.sbm, m.ctp) for p in q.parameters()) - sum(
        p.numel() for p in m.sbm.hist.parameters())
    b = batch(True)
    m.ctp.out.weight.data.normal_()                # zero at initialization: no gradient behind it
    m.ctp.loss(b).backward()
    assert m.sbm.hist.patch.weight.grad.abs().sum() > 0       # the trajectory trains the history
    assert all(p.grad is None for p in m.sbm.text.parameters())   # and never the text encoder
    save_sbm(m.sbm, tmp_path / "s.pt")
    save_ctp(m.ctp, tmp_path / "c.pt")
    s, c = load_sbm(tmp_path / "s.pt")[0], load_ctp(tmp_path / "c.pt")[0]
    assert all(torch.equal(x, y) for x, y in zip(s.hist.parameters(), c.hist.parameters()))


def test_score_loss_moves_the_belief_toward_the_interpretation_that_explains_the_motion(monkeypatch):
    m, b = sbm(), batch(True)
    b.pop("z")                                                 # the label is never read
    m.constrain = True
    z = m.beam(b, 16)[0]
    m.constrain = False
    good = z[:, 5]                                             # an unlikely candidate fits the motion
    monkeypatch.setattr(J, "density", lambda mdn, b, z: 20.0 * (z == good[:, None]).all(-1).float())
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    p0 = m.log_prob(b, good).mean().item()
    for _ in range(20):
        opt.zero_grad()
        J.score_loss(m, None, b, alpha=1.0).backward()
        opt.step()
    assert m.log_prob(b, good).mean().item() > p0 + 0.5
    assert m.text.tok.weight.grad.abs().sum() > 0 and not m.constrain


def test_density_ignores_which_no_instruction_status_was_drawn():
    mdn = MDN(MDNConfig(d=32, hist_layers=1), basis()).eval()
    b = batch()
    z = torch.tensor([[[1, 0, 0, 0], [2, 0, 0, 0], [0, 50, 20, 0]]] * B)
    lp = J.density(mdn, b, z)
    assert lp.shape == (B, 3) and torch.allclose(lp[:, 0], lp[:, 1])
    ref = -torch.stack([mdn.loss({k: (v[i:i + 1]) for k, v in b.items()}) for i in range(B)])
    assert torch.allclose(lp[:, 2], ref, atol=1e-3)            # equals the density it was trained with


def test_labels_are_hidden_by_aircraft_and_nested():
    ac = np.repeat([f"a{i}" for i in range(200)], 3)
    ws = SimpleNamespace(meta=pd.DataFrame({"icao24": ac}))
    ten, one = labelled_windows(ws, 0.1), labelled_windows(ws, 0.01)
    assert set(ac[ten]).isdisjoint(ac[~ten]) and len(set(ac[ten])) == 20
    assert (ten | ~one).all() and labelled_windows(ws, 1.0).all()


def test_matching_uses_heard_callsigns_and_learns_to_reject_the_wrong_one():
    m = J.Joint(sbm(), None, align=True)
    space, b = CTP(CTPConfig(d=32, hist_layers=1, dec_layers=1), basis()).space, batch(True)
    n, lc = b["cs_tokens"].shape
    b["window_id"] = np.arange(n)
    b["cs_tokens"] = torch.randint(1, V, (n, lc))
    b["cs_tokens"][:, 0] = 1                                   # same airline, other numbers
    b["tokens"][:, :lc] = b["cs_tokens"]                       # heard correctly ...
    b["tokens"][0, :lc] = b["cs_tokens"][1]                    # ... except by the first aircraft
    i, ok = J.nearest_other_callsign(b["cs_tokens"])
    assert ok.all() and (b["cs_tokens"][i] != b["cs_tokens"]).any(1).all()
    ref = J.align_loss(m, space, b).item()
    b["fut_vel"][0] += 5.0                                     # not paired: its flight is unused
    assert abs(J.align_loss(m, space, b).item() - ref) < 1e-6
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(60):
        opt.zero_grad()
        loss = J.align_loss(m, space, b)
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * ref and m.sbm.text.tok.weight.grad.abs().sum() > 0

    def vec(cs):
        text, pad = m.sbm.text(cs, b["tokens"], b["kappa"])
        on = (~pad).float()[..., None]
        return torch.nn.functional.normalize(m.to_text((text * on).sum(1) / on.sum(1)), dim=-1)
    c = space.encode(b["fut_vel"] - b["center"][:, None])[..., 0]
    hist = m.sbm.encode(b)[2].mean(1)
    y = torch.nn.functional.normalize(m.to_traj(torch.cat([c, hist], -1)), dim=-1)
    right, wrong = (vec(b["cs_tokens"]) * y).sum(-1)[1:], (vec(b["cs_tokens"][i]) * y).sum(-1)[1:]
    assert right.mean() > wrong.mean() + 0.2
