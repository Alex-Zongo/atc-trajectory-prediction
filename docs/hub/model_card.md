---
license: mit
library_name: pytorch
tags:
  - trajectory-prediction
  - air-traffic-control
  - speech-recognition
  - flow-matching
  - uncertainty-quantification
  - ads-b
pipeline_tag: other
---

# Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription

Checkpoints for [atc-trajectory-prediction](https://github.com/Alex-Zongo/atc-trajectory-prediction): prediction of an aircraft's next 60 s from its 30 s of ADS-B history and an imperfect ATC transcript from automatic speech recognition. Project page: https://alexzongo.com/publication/atc-trajectory-prediction

```
p(Y | O, X)  ≈  Σ_Z  q_φ(Z | O, X) · p_θ(Y | X, Z)
```

- **Semantic belief model (SBM)** `q_φ(Z | O, X)`: a distribution over structured instruction representations (transmission status, lateral, vertical and speed instruction) from the transcript, each word's ASR confidence, the aircraft's own ADS-B callsign and its 30 s history.
- **Conditional trajectory predictor (CTP)** `p_θ(Y | X, Z)`: a flow-matching model on 18 PCA coefficients of the future velocity.
- **SBM sampling + CTP**: 12 representations drawn from the SBM, 6 future trajectories under each.

## Files

| file | contents |
|---|---|
| `runs-v2.tar.gz` | the main model and its baselines, first training run: final SBM, CTP, ADS-B-only predictor, transcript-conditioned flow, mixture-density CTP |
| `SHA256SUMS` | checksums, verified by `scripts/artifacts.py fetch` |

Install into a clone of the repository:

```bash
uv run python scripts/artifacts.py fetch --hub alexzongo --models-only
```

Then, for example:

```python
from atc_forecast.inference import Forecaster, load_states
fc = Forecaster.load("runs/v2/sbm_jacktol_ho_s0.pt", "runs/v2/ctp_basis_atoms_zfix_s0.pt")
```

## Results (synthetic test set, three training runs)

Horizontal energy score in metres over 60 s, lower is better, on own-aircraft maneuver instructions: ADS-B only 3,202; SBM most probable + CTP 1,727 ± 2; **SBM sampling + CTP 1,682 ± 5**; semantic label + CTP (reference) 1,556 ± 2. On 4,863 recorded controller transmissions at two airports, transcribed by ATC-fine-tuned recognizers and matched to ADS-B, SBM sampling + CTP lowers the horizontal energy score by 22 % relative to ADS-B only (34 % on heading, altitude or speed instructions); no model was trained, tuned or selected on these data. Details: `docs/v2/results.md` in the repository.

## Intended use and limits

Research on trajectory prediction under communication uncertainty. Not for operational use.

- Trained on synthetic ATC transcripts built from recorded ADS-B over the San Francisco Bay Area (five days), corrupted by a heuristic recognition-error model informed by measured ASR errors.
- The representation covers heading, altitude and speed instructions. Route change, conditional and procedure instructions, and runway or surface operations, are outside it.
- The flow with 12 Euler steps is slightly overconfident (nominal 90 % intervals cover 0.86; 32 Heun steps reach 0.90). On recorded speech coverage is 0.81, and the vertical score is worse than ADS-B only overall.
- Speed targets are compared with ground speed, and headings with track.

## Citation

```bibtex
@software{zongo2026atc,
  author  = {Zongo, Alex and Petit, Mathurin and Brusset, Louis and Kam, Jordan and
             Torun, Emir and Ghazanfari, Mahyar and Yoon, Seokbin and
             McNaughton, Nathan and Bayen, Alexandre and Wei, Peng},
  title   = {Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription},
  year    = {2026},
  note    = {Software; paper submitted to arXiv}
}
```
