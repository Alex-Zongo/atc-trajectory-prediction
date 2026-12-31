Models of the current version of the paper, [arXiv:2612.19422](https://arxiv.org/abs/2612.19422). They are now the default.

## Install

```bash
git pull
uv sync --all-extras
uv run python scripts/artifacts.py fetch   # into models/v3/
```

## Use

```python
from atc_forecast.inference import Forecaster

fc = Forecaster.load("models/v3/sbm.pt", "models/v3/ctp.pt",
                     constrain=True, magnetic_headings=True)
```

## What changed since `data-v2`

- **Training data:** the synthetic dataset was rebuilt. Predictions now start from 12 s before to 8 s after the start of a maneuver, about half of the trajectory-model training windows are independent of maneuvers, and recognition errors follow three ATC-fine-tuned Whisper models instead of one.
- **Missing word confidences:** the SBM is told when confidences are missing. Pass words without a probability, and do not fill them with 1.
- **Magnetic headings:** `magnetic_headings=True` converts instructed headings to true. Use it for real ATC transcripts.
- **Consistent instructions:** `constrain=True` excludes contradictory combinations of instruction fields.
- **File names and folder:** `models/v3/sbm.pt`, `ctp.pt`, `ads_b_only.pt`, `mixture_density.pt`, `direct_transcript.pt`.

**Do not compare scores with `data-v2` directly.** The synthetic test set changed as well, so evaluate both versions on the same data.

## Earlier models

The `data-v2` models still work and install into `runs/v2/`:

```bash
uv run python scripts/artifacts.py fetch --set v2 --models-only
```

## Limits

Research use only, not for operational use. On recorded ATC transcripts, the framework improves on ADS-B-only prediction for heading, altitude and speed instructions (17.6 % lower horizontal energy score), but not over all transcripts (19.5 % higher).
