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
| `models-v3.tar.gz` | **current version**: SBM, CTP, ADS-B-only predictor, mixture-density predictor, direct-transcript predictor |
| `runs-v2.tar.gz` | the models of the first arXiv version |
| `SHA256SUMS` | checksums, verified by `scripts/artifacts.py fetch` |

Install the current models into a clone of the repository, in `models/v3/`:

```bash
uv run --with huggingface_hub python scripts/artifacts.py fetch --hub alexzongo
```

Then, for example:

```python
from atc_forecast.inference import Forecaster, load_states
fc = Forecaster.load("models/v3/sbm.pt", "models/v3/ctp.pt", constrain=True, magnetic_headings=True)
```

The earlier models: `fetch --set v2 --hub alexzongo --models-only`.

## Results

Horizontal energy score over 60 s in meters, lower is better, averaged over three sampling seeds. Each model is trained once. Synthetic test set, 7,289 ATC transcripts, 1,705 of them maneuver instructions for the target aircraft:

| | all ATC transcripts | maneuver instructions |
|---|---|---|
| ADS-B only | 2,537 | 5,861 |
| Direct transcript, SBM initialization | 1,744 | **1,820** |
| Most probable interpretation + CTP | 1,740 | 1,959 |
| **SBM sampling + CTP** | **1,688** | 1,894 |
| *Semantic label + CTP (reference)* | *1,562* | *1,725* |

On 9,010 recorded ATC transcripts from two airports, SBM sampling + CTP lowers the score by 17.6 % relative to ADS-B only on the 1,851 heading, altitude and speed instructions, but raises it by 19.5 % over all transcripts. Neither the SBM nor the CTP was trained on these recordings. Part of them was used to train the speech recognizer that transcribed them, including 1,257 of the 1,851 instructions.

## Intended use and limits

Research on trajectory prediction under communication uncertainty. Not for operational use.

- Trained on synthetic ATC transcripts built from recorded ADS-B over the San Francisco Bay Area (five days), with recognition errors based on three ATC-fine-tuned Whisper models.
- The representation covers heading, altitude and speed instructions. Route, conditional and procedure instructions, approach and landing clearances, and surface operations are outside it, and can degrade the prediction.
- The prediction intervals are slightly too narrow: 90 % intervals contain 84.4 % of the recorded positions with 12 Euler steps, and 89.0 % with 32 Heun steps.
- Real ATC headings are magnetic: use `magnetic_headings=True`. Speed targets are compared with ground speed.

## Citation

```bibtex
@software{zongo2026atc,
  author  = {Zongo, Alex and Petit, Mathurin and Brusset, Louis and Kam, Jordan and
             Torun, Emir and Ghazanfari, Mahyar and Yoon, Seokbin and
             McNaughton, Nathan and Bayen, Alexandre and Wei, Peng},
  title   = {Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription},
  year    = {2026},
  note    = {Software; paper: arXiv:2612.19422}
}
```
