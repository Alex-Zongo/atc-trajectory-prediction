# Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription

Predicting an aircraft's next 60 s of flight from its last 30 s of ADS-B history and an imperfect transcript of ATC radio communication, with a generative model trained with flow matching.

**[Project page](https://alexzongo.com/publication/atc-trajectory-prediction)** · **[Interactive demo](https://alexzongo.com/demos/atc-traj/)** · **[Paper](https://arxiv.org/abs/2612.19422)**

![Prediction from an imperfect ATC transcript: candidate interpretations with their probabilities, and the trajectories predicted from the most probable one only and from sampled ones](docs/assets/overview.png)

*The callsign was not transcribed. The most probable interpretation, "for another aircraft", misses the turn, while sampled interpretations include it.*

## Why

Air traffic control (ATC) advisories often determine how an aircraft maneuvers, before the change appears in surveillance data. This project studies whether generative aircraft trajectory prediction improves when it is conditioned on ATC communication, through transcripts obtained by automatic speech recognition (ASR).

ASR models specialized for ATC still introduce transcription errors, which can obscure both the maneuver advisory and the identity of the aircraft it is for (the callsign). The prediction therefore faces two uncertainties:

- **Semantic uncertainty:** what the transcript says, and whether it addresses this aircraft at all. A descent advisory whose target altitude was lost supports several altitude targets.
- **Conditional motion uncertainty:** how the aircraft flies a given instruction, if it follows it at all: it can respond late, partially, or not at all within the minute. Response timing, aircraft performance, operating conditions and later instructions hidden at prediction time all spread the trajectory, even when the transcript is perfect.

A semantic belief model (SBM) estimates a distribution over structured instruction representations. A conditional trajectory predictor (CTP), trained with flow matching, generates future trajectories conditioned on each sampled representation. Sampling from both models carries the two uncertainties into the prediction, instead of committing to one reading of the transcript.

The paper's contributions:

1. a multimodal generative aircraft trajectory prediction framework, with flow matching conditioned on ATC transcription;
2. a formulation that separates the semantic uncertainty of an ATC advisory from the conditional uncertainty of aircraft motion;
3. a composition of the semantic belief with the flow-matching trajectory predictor through sampling;
4. an evaluation, with ablations, on synthetic transcripts and on recorded controller speech, both paired with ADS-B.

## The approach

```
p(Y | O, X)  ≈  Σ_Z  q_φ(Z | O, X) · p_θ(Y | X, Z)
```

| | |
|---|---|
| `O` | the ASR transcript, one confidence value per word |
| `X` | the aircraft's last 30 s of ADS-B history at 1 Hz, its current state, wake category, engine class and callsign |
| `Z` | the structured instruction representation: the transmission status (own-aircraft motion instruction, own-aircraft transmission without a motion instruction, other-aircraft transmission) and the lateral, vertical and speed instruction |
| `Y` | the next 60 s of positions, in the frame aligned with the current ground track |

```
transcript O ─► semantic belief model (SBM) ─► K = 12 sampled instruction representations Z_k
history X  ─┬──────────────────────────────┘
            └► conditional trajectory predictor (CTP) ─► S = 6 trajectories per Z_k ─► 72 trajectories
```

- The **semantic belief model** returns a probability distribution over structured instruction representations, not only a best guess, so a misheard digit or a clipped callsign stays visible as uncertainty. It compares the callsign it hears with the aircraft's own callsign from ADS-B, and uses the aircraft's history to judge which instructions are plausible.
- The **conditional trajectory predictor** is a flow-matching model over 18 principal-component (PCA) coefficients of the future velocity. It represents the variation that remains once the instruction is fixed: response delay, maneuver rates, aircraft performance and operating conditions.
- **SBM sampling + CTP** draws K representations from the belief and S trajectories under each. **SBM most probable + CTP** conditions all 72 trajectories on the single most probable representation, which isolates the effect of retaining semantic alternatives. With several aircraft on a frequency, recipient identification uses the fact that a transmission addresses at most one of them.

### Results on synthetic ATC transcripts

Recorded OpenSky ADS-B over the San Francisco Bay Area, with ATC transcripts constructed from the recorded maneuvers and corrupted with recognition errors measured on three ATC-fine-tuned Whisper models. The test set has 7,289 transcripts, 1,705 of them maneuver instructions for the target aircraft. Horizontal energy score over 60 s in meters, lower is better, averaged over three sampling seeds (each model is trained once):

| | all ATC transcripts | maneuver instructions |
|---|---|---|
| ADS-B only | 2,537 | 5,861 |
| Direct transcript, from scratch | 1,842 | 2,295 |
| Direct transcript, SBM initialization | 1,744 | **1,820** |
| Most probable interpretation + CTP | 1,740 | 1,959 |
| **SBM sampling + CTP (ours)** | **1,688** | 1,894 |
| *Semantic label + CTP (reference)* | *1,562* | *1,725* |

- **Transcripts help:** SBM sampling lowers the score by 33.5 % relative to ADS-B only, and by 67.7 % on maneuver instructions. The benefit grows with the lead time.
- **Keeping alternatives helps when the SBM is uncertain:** by about 15 to 24 % when the most probable interpretation has a probability below 0.8, and by 27.6 % when it is wrong.
- **The recipient matters:** 6.2 % of the instructions for another aircraft are wrongly assigned to the target aircraft, from 2.4 % when the callsign is transcribed correctly to 13.5 % when it is lost, and they cause most of the loss on such transcripts.
- **Calibration:** 90 % prediction intervals contain 84.4 % of recorded positions with 12 Euler steps, and 89.0 % with 32 Heun steps.

### Results on recorded ATC transcripts

9,010 transmissions from LiveATC.net feeds at two airports, transcribed automatically and paired with ADS-B. They have no verified semantic labels, so predictions are compared with the trajectory flown. Neither the SBM nor the CTP was trained on them. Part of the recordings was also used to train the speech recognizer, including 1,257 of the 1,851 instructions below. Change in horizontal energy score with SBM sampling + CTP relative to ADS-B only:

| ATC transcripts | n | change |
|---|---|---|
| Heading, altitude, or speed instructions | 1,851 | **−17.6 %** |
| All | 9,010 | +19.5 % |

The framework helps when a transcript contains an instruction it can represent. Over all transcripts, ADS-B only remains more accurate. The loss is largest for approach and landing clearances, which are outside the representation. An operational system should first determine whether a transcript is relevant to the target aircraft.

The dataset belongs to a research collaboration and is not released; only aggregate results are reported.

### Cost

On an Apple M4 Pro laptop GPU, interpreting one transcript and sampling 72 trajectories takes about 40 ms, without speech recognition.

### Interactive demo

The [online demo](https://alexzongo.com/demos/atc-traj/) shows aircraft on one sector frequency, the transcribed advisories, the interpretations sampled by the SBM, and the predicted trajectories, all computed in advance with the models evaluated in the paper. Its source is in [`demo/prototype/`](demo/prototype/).

The rest of the [`demo/`](demo/README.md) folder serves the released models (first arXiv version) on your own machine, where you can also type your own transmissions:

- **Live sector:** a few held-out flights on one day, synthetic transmissions arriving on the shared frequency, recipient identification across the aircraft, a replay clock, and transmissions you type yourself.
- **Try a transmission:** edit a transcript word by word, lower a word's ASR confidence, and compare SBM sampling + CTP with SBM most probable + CTP, the semantic label, ADS-B only, the transcript-conditioned flow and the kinematic rule.
- **Compare models:** two SBMs, CTPs or flow samplers side by side on one scale.

Each view can show the sampled trajectories, the 50 % and 90 % regions where the aircraft is predicted to be at +20, +40 and +60 s, or both. To run it after cloning (CPU is enough; about 0.2 s per prediction):

```bash
uv sync --extra demo                                           # in a fresh clone; otherwise --all-extras
gh auth login                                                  # once
uv run python scripts/artifacts.py fetch --models-only --demo  # models of the first arXiv version + the demo's extra models and data (~80 MB)
uv run uvicorn demo.server.app:app --port 7860                 # then open http://localhost:7860
```

The demo data are held-out windows with airline callsigns, positions relative to the aircraft or to the scene centre, and synthetic transmissions; no raw ADS-B and no recorded speech. Only the variants whose checkpoints are installed appear in the menus.

## Install

Managed with [uv](https://docs.astral.sh/uv/); `uv.lock` pins every dependency. Python 3.11+.

```bash
uv sync --all-extras          # .venv from the lock
uv run pytest                 # in seconds; the 3 demo tests need the demo bundle
```

PyTorch picks CUDA, then Apple MPS, then CPU; override with `--device`.

## Get the trained models

The weights are release assets, not in git. The default release, `data-v3`, holds the models of the current paper, which give the results above:

```bash
gh auth login                             # once
uv run python scripts/artifacts.py fetch  # into models/v3/ (~38 MB)
```

They are also on the [Hugging Face Hub](https://huggingface.co/alexzongo/atc-trajectory-prediction): `uv run --with huggingface_hub python scripts/artifacts.py fetch --hub alexzongo`.

| checkpoint | what it is |
|---|---|
| `models/v3/sbm.pt` | semantic belief model (vocabulary included) |
| `models/v3/ctp.pt` | conditional trajectory predictor: flow on 18 PCA coefficients (basis included) |
| `models/v3/ads_b_only.pt` | ADS-B-only predictor: the same history encoder and flow, without instruction tokens |
| `models/v3/mixture_density.pt` | mixture-density predictor over the same coefficients: similar accuracy, better coverage, faster, less smooth trajectories |
| `models/v3/direct_transcript.pt` | flow conditioned directly on the transcript, with its text encoder initialized from the SBM |

Downloads are checked against `SHA256SUMS`. Without the GitHub CLI, download the assets from the `data-v3` release page and run `fetch --from <folder>`.

**Models of the first arXiv version.** They stay available in the `data-v2` release and install into `runs/v2/`, so results obtained with them can still be reproduced: `uv run python scripts/artifacts.py fetch --set v2 --models-only`. Their processed dataset is derived from OpenSky data and shared only through a gated Hugging Face dataset: request access on its page, run `hf auth login`, then `uv run --with huggingface_hub python scripts/artifacts.py fetch --set v2 --hub alexzongo` (~2 GB). The dataset of the current version is not published.

## Run it on your data

Real transcripts plus ADS-B, from OpenSky or adsb.lol:

```python
from atc_forecast.inference import Forecaster, load_states

fc = Forecaster.load("models/v3/sbm.pt", "models/v3/ctp.pt",
                     constrain=True,            # consistent instructions only, as in the paper
                     magnetic_headings=True)    # real ATC headings are magnetic, ADS-B tracks are true
states = load_states("adsb/*.parquet")                 # or adsb.lol traces: source="readsb"
out = fc.forecast(states, icao24="a1b2c3", t0=1767225612.4,
                  words=[{"word": "united", "probability": 0.98}, ...])   # faster-whisper words
out["readings"]                       # most probable structured instruction representations: [("own_motion | L270 | descend 5,000 | -", 0.81, atoms), ...]
out["lat"], out["lon"], out["alt_ft"] # 72 future trajectories x 60 s
```

When the recognizer gives no word confidences, pass the plain text, or words without a `probability`: the SBM is then told that they are missing. Do not fill them with 1. To predict from synthetic transcripts whose headings are true tracks, leave `magnetic_headings` out.

To evaluate a set of matched transmissions against what the aircraft then flew:

```bash
uv run python -m atc_forecast.evaluation.real_v2 \
    --transmissions transmissions.jsonl --adsb "adsb/*.parquet" \
    --sbm models/v3/sbm.pt --ctp models/v3/ctp.pt --constrain \
    --hist-only models/v3/ads_b_only.pt --scene-radius-nm 40 \
    --out results/real.json --per-message results/real_messages.jsonl
```

The input format, what a matched set does and does not measure, and the checks behind it are in [docs/v2/real-data.md](docs/v2/real-data.md). One of those checks: on test transmissions rebuilt from raw ADS-B, the real-data path reproduces the training inputs bit for bit, and reproduces the test evaluation's scores exactly.

## Documentation

| | |
|---|---|
| [docs/v2/real-data.md](docs/v2/real-data.md) | running and evaluating on real transcripts and ADS-B |
| [docs/v2/results.md](docs/v2/results.md) | results, ablations, calibration, where the error remains, open directions |
| [docs/v2/pipeline.md](docs/v2/pipeline.md) | rebuilding everything: data, transmissions, training, W&B, evaluation, diagnosis, hyperparameters, code map |
| [docs/v1.md](docs/v1.md) | the v1 two-stage model |

## Repository layout

```
src/atc_forecast/
  inference/    real data: ADS-B readers (OpenSky, readsb/adsb.lol), transcripts, Forecaster
  data/         ADS-B to 1 Hz windows (resample, frames, Kalman), atoms, messages
  channel/      the heuristic recognition-error model and simulated word confidence
  models/       sbm.py, ctp.py, baselines.py (MDN, anchors, kinematic rule), prim.py
  training/     sbm_v2.py, traj_v2.py, joint_v2.py (one joint model, in development), batches, W&B
  evaluation/   compose_v2.py (test set), addressee_v2.py (frequencies), real_v2.py, metrics_v2.py
  collect/      OpenSky download, aircraft type database
  asr/          transcription of real audio (faster-whisper)
  app/          the v1 viewer
demo/           web demo: model service (FastAPI), front end, bundle builder, Space packaging
scripts/        server/ (training and evaluation of the current version), run_v2.sh (first arXiv version), artifacts.py (releases), diagnosis and inspection
tests/
```

v1 modules (`models/stage1.py`, `models/stage2.py`, `data/windows.py`, `evaluation/compose.py`) sit alongside v2 and are untouched.

## Data handling

- Raw OpenSky ADS-B is never redistributed: OpenSky's terms restrict it. The processed 1 Hz windows are shared only through the gated Hugging Face dataset, and GitHub releases carry the model weights only.
- Recorded controller speech (LiveATC) is used for evaluation only. The recorded evaluation dataset belongs to a research collaboration and is not released; neither audio nor transcripts are shipped, and results are reported as aggregates.
- The recognition-error model and word confidences are fitted on ATCO2 and ATCOSIM benchmark transcripts. The recordings, their labels and the fitted word-confidence file are for internal research use and are not shipped; without them the transmission builder uses a parametric word-confidence fallback of the same shape.

## Citation

```bibtex
@article{zongo2026atc,
  author        = {Zongo, Alex and Petit, Mathurin and Brusset, Louis and Kam, Jordan and
                   Torun, Emir and Ghazanfari, Mahyar and Yoon, Seokbin and
                   McNaughton, Nathan and Bayen, Alexandre and Wei, Peng},
  title         = {Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription},
  journal       = {arXiv preprint arXiv:2612.19422},
  year          = {2026},
  eprint        = {2612.19422},
  archivePrefix = {arXiv}
}
```

If you use the ADS-B data, please also cite the OpenSky Network:

```bibtex
@inproceedings{schafer2014opensky,
  author    = {Sch{\"a}fer, Matthias and Strohmeier, Martin and Lenders, Vincent and
               Martinovic, Ivan and Wilhelm, Matthias},
  title     = {Bringing Up {OpenSky}: A Large-scale {ADS-B} Sensor Network for Research},
  booktitle = {Proceedings of the 13th International Symposium on Information
               Processing in Sensor Networks (IPSN)},
  year      = {2014},
  pages     = {83--94}
}
```

## Acknowledgements

This project was inspired by [Louis Brusset](https://github.com/LouisBrusset) and [Mathurin Petit](https://github.com/matu1003)'s earlier work. Aircraft surveillance data comes from the [OpenSky Network](https://opensky-network.org); the recognition-error model is fitted on the [ATCO2](https://www.atco2.org) corpus.

## License

MIT; see [`LICENSE`](LICENSE).
