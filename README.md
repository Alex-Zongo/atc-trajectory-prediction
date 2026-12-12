# Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription

Predicting an aircraft's next 60 s of flight from its last 30 s of ADS-B history and an imperfect transcript of ATC radio communication, with a generative model trained with flow matching.

**[Project page](https://alexzongo.com/publication/atc-trajectory-prediction)** · **[Interactive demo](https://alexzongo.com/demos/atc-traj/)** · Paper: arXiv preprint (link to follow)

![Three synthetic test transmissions on real ADS-B tracks: the transcript as heard, the most probable instruction representations, the 72 predicted trajectories against the ADS-B-only prediction, and the flown trajectory](docs/assets/demo.gif)

*Synthetic test transmissions with simulated recognition errors on recorded ADS-B tracks. Words are shaded by ASR confidence. Blue: SBM sampling + CTP, 12 sampled instruction representations × 6 trajectories. Gray: ADS-B only. Dashed: the flown trajectory.*

![Live sector: five held-out flights on one day, transmissions arriving on the shared frequency, the recipient identified across the aircraft, and its predicted 50 % and 90 % regions at +20, +40 and +60 s](docs/assets/sector.gif)

*Several aircraft on one frequency. Every transmission is heard by every aircraft; recipient identification across them picks the addressed aircraft, whose next 60 s are shown as the 50 % and 90 % regions at +20, +40 and +60 s, as in the [interactive demo](https://alexzongo.com/demos/atc-traj/).*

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

### Synthetic test set

Recorded OpenSky ADS-B over the San Francisco Bay Area, with synthetic ATC transcripts constructed from each segment's maneuver and corrupted by a heuristic model of recognition errors. The corruption profile combines errors measured from an ATC-fine-tuned Whisper recognizer on one hour of ATCO2 recordings with assumptions for sparsely observed errors; word confidences are sampled from that recognizer's score distributions. 5,000 held-out trajectory segments, each with an own-aircraft motion instruction, an own-aircraft transmission without a motion instruction, and an other-aircraft transmission (15,000 transcripts). Horizontal energy score over 60 s in metres (lower is better); means over three training runs, ± standard deviation:

| | own-aircraft maneuver instructions | all transmissions | ADE, maneuver (m) | 90 % coverage, maneuver |
|---|---|---|---|---|
| **SBM sampling + CTP (ours)** | **1,682 ± 5** | **2,701** | 238 | 0.86 |
| SBM most probable + CTP | 1,727 ± 2 | 2,732 | 236 | 0.84 |
| SBM sampling + mixture-density CTP | 1,672 ± 2 | 2,762 | 240 | 0.90 |
| Transcript-conditioned flow (no SBM) | 2,187 | 2,751 | 303 | 0.85 |
| ADS-B only | 3,202 | 2,988 | 435 | 0.85 |
| *Semantic label + CTP (reference)* | *1,556 ± 2* | *2,615* | *215* | *0.85* |
| *Semantic label + kinematic rule* | – | – | *399* | – |

- **Transcripts help:** SBM sampling + CTP retains 92 % of the improvement over ADS-B-only prediction that conditioning on the semantic label gives.
- **Retaining semantic alternatives helps where the reading is wrong:** against SBM most probable + CTP, the paired difference is −46 m (±3 m across runs, 95 % interval [−66, −30] m). On the 16 % of maneuver instructions whose most probable representation is wrong, composition lowers the energy score from 2,520 m to 2,116 m; where it is right, the score rises by 1.3 %.
- **The explicit representation beats direct transcript conditioning** in the tested configurations (2,187 m, or 2,108 m with the text encoder initialized from the SBM).
- **Limits:** ADS-B-only prediction remains better on transmissions without a motion instruction for the aircraft and on other-aircraft transmissions. With 12 Euler steps the flow is slightly overconfident; 32 Heun steps on the same weights bring marginal coverage to 0.90.

### Recorded controller speech

A privately shared dataset of ATC speech recorded from LiveATC.net feeds at two airports, Airport A inside the trajectory-training region and Airport B outside it, paired with OpenSky ADS-B by callsign. Transcripts are machine outputs of two regional ATC-fine-tuned Whisper large-v3 recognizers, with no human labels, so scores are measured against the trajectory each aircraft then flew and combine semantic and motion errors. Word confidences are unavailable, so every token enters the SBM with confidence one, and 16 % of tokens fall outside the SBM's training vocabulary. No model was trained, tuned or selected on these data. Horizontal energy score in metres; means over three training runs (ADS-B only is one fixed model):

| transmissions | n | ADS-B only | SBM most probable + CTP | **SBM sampling + CTP** | vertical ES (ft), ours (ADS-B only) |
|---|---|---|---|---|---|
| controller | 4,863 | 4,400 | 3,649 ± 15 | **3,452 ± 46** | 1,050 (1,006) |
| · heading, altitude or speed | 1,851 | 5,064 | 3,582 ± 37 | **3,360 ± 26** | 1,001 (1,106) |
| · handoff | 1,180 | 3,953 | 3,850 ± 58 | **3,738 ± 66** | 1,203 (1,109) |
| · runway or ground | 351 | 2,342 | 1,948 ± 73 | **1,726 ± 52** | 593 (487) |
| · other | 1,481 | 4,415 | 3,975 ± 92 | **3,747 ± 112** | 1,099 (922) |
| · Airport A (inside the training region) | 2,353 | 3,667 | 3,426 ± 40 | **3,228 ± 42** | 1,023 (930) |
| · Airport B (outside it) | 2,510 | 5,088 | 3,858 ± 65 | **3,661 ± 85** | 1,076 (1,078) |
| pilot | 2,512 | 4,039 | 3,785 ± 45 | **3,529 ± 99** | 943 (903) |
| all evaluated | 9,010 | 4,189 | 3,665 ± 43 | **3,463 ± 84** | 1,003 (960) |

- **Horizontal prediction improves:** by 22 % over ADS-B only on controller transmissions, 34 % on heading, altitude or speed instructions, and 23 % on the 1,352 controller transmissions whose audio was outside the recognizers' training data.
- **The gain depends on content:** about 5 % on handoffs. The 26 % on runway or ground transcripts does not show that runway or surface operations are understood, since the representation does not encode them; "visual two eight left" can be read as a left turn to heading 280.
- **Outside the training region:** 28 % at Airport B against 12 % at Airport A, although both predictors have higher errors at Airport B, and traffic, content and recognizers differ between the airports.
- **Limits:** the vertical score is worse than ADS-B only overall, though better on heading, altitude or speed instructions. The prediction is underdispersed: nominal 90 % intervals cover 0.81 of flown position coordinates (0.74 for ADS-B only), and 24 % of flown horizontal trajectories fall in the outer tenth of the rank distribution.

The dataset belongs to a research collaboration and is not released; only aggregate results are reported.

### Cost

One prediction with SBM sampling + CTP (one transmission, one aircraft, 72 trajectories, 12 Euler steps) takes a median 178 ms on a laptop CPU (Apple M4 Pro, four threads), about 93 % of it in the flow integration. 32 Heun steps take about 889 ms.

### Interactive demo

A [static version](https://alexzongo.com/demos/atc-traj/) runs in the browser with precomputed predictions, also embedded in the [project page](https://alexzongo.com/publication/atc-trajectory-prediction). The [`demo/`](demo/README.md) folder serves the models behind the same interface on your own machine, where you can also type your own transmissions:

- **Live sector:** a few held-out flights on one day, synthetic transmissions arriving on the shared frequency, recipient identification across the aircraft, a replay clock, and transmissions you type yourself (the second animation above).
- **Try a transmission:** edit a transcript word by word, lower a word's ASR confidence, and compare SBM sampling + CTP with SBM most probable + CTP, the semantic label, ADS-B only, the transcript-conditioned flow and the kinematic rule.
- **Compare models:** two SBMs, CTPs or flow samplers side by side on one scale.

Each view can show the sampled trajectories, the 50 % and 90 % regions where the aircraft is predicted to be at +20, +40 and +60 s, or both. To run it after cloning (CPU is enough; about 0.2 s per prediction):

```bash
uv sync --extra demo                                           # in a fresh clone; otherwise --all-extras
gh auth login                                                  # once
uv run python scripts/artifacts.py fetch --models-only --demo  # main models + the demo's extra models and data (~80 MB)
uv run uvicorn demo.server.app:app --port 7860                 # then open http://localhost:7860
```

The demo data are held-out windows with airline callsigns, positions relative to the aircraft or to the scene centre, and synthetic transmissions; no raw ADS-B and no recorded speech. Only the variants whose checkpoints are installed appear in the menus.

## Install

Managed with [uv](https://docs.astral.sh/uv/); `uv.lock` pins every dependency. Python 3.11+.

```bash
uv sync --all-extras          # .venv from the lock
uv run pytest                 # 69 tests in seconds; the 3 demo tests need the demo bundle
```

PyTorch picks CUDA, then Apple MPS, then CPU; override with `--device`.

## Get the trained models

The weights are release assets, not in git. The processed dataset is derived from OpenSky data, so it is shared only through a gated Hugging Face dataset: request access on its page first.

```bash
gh auth login                                          # once
uv run python scripts/artifacts.py fetch --models-only # the main model and its baselines (~38 MB)
hf auth login                                          # once, after access is granted
uv run python scripts/artifacts.py fetch --hub alexzongo   # the models and the processed v2 dataset (~2 GB)
```

The models are also on the Hub (`fetch --hub alexzongo --models-only`).

| checkpoint | what it is |
|---|---|
| `runs/v2/sbm_jacktol_ho_s0.pt` | final semantic belief model: callsign contrast and handoff phrases (vocabulary included) |
| `runs/v2/ctp_basis_atoms_zfix_s0.pt` | conditional trajectory predictor: flow on 18 PCA coefficients (basis included) |
| `runs/v2/ctp_basis_none_s0.pt` | ADS-B-only predictor: the same history encoder and flow, without instruction tokens |
| `runs/v2/anchors_atoms_zfix_s0.pt` | mixture-density CTP: a Gaussian mixture over the same coefficients, similar accuracy on maneuver instructions, coverage closer to nominal, one network call |
| `runs/v2/ctp_basis_text_s0.pt` | transcript-conditioned flow (no SBM): the trajectory predictor conditioned on the transcript tokens directly |

Downloads are checked against `SHA256SUMS`. Without the GitHub CLI, download the assets from the `data-v2` release page and run `fetch --from <folder>`.

## Run it on your data

Real transcripts plus ADS-B, from OpenSky or adsb.lol:

```python
from atc_forecast.inference import Forecaster, load_states

fc = Forecaster.load("runs/v2/sbm_jacktol_ho_s0.pt", "runs/v2/ctp_basis_atoms_zfix_s0.pt")
states = load_states("adsb/*.parquet")                 # or adsb.lol traces: source="readsb"
out = fc.forecast(states, icao24="a1b2c3", t0=1767225612.4,
                  words=[{"word": "united", "probability": 0.98}, ...])   # faster-whisper words
out["readings"]                       # most probable structured instruction representations: [("own_motion | L270 | descend 5,000 | -", 0.81, atoms), ...]
out["lat"], out["lon"], out["alt_ft"] # 72 future trajectories x 60 s
```

To evaluate a set of matched transmissions against what the aircraft then flew:

```bash
uv run python -m atc_forecast.evaluation.real_v2 \
    --transmissions transmissions.jsonl --adsb "adsb/*.parquet" \
    --sbm runs/v2/sbm_jacktol_ho_s0.pt --ctp runs/v2/ctp_basis_atoms_zfix_s0.pt \
    --hist-only runs/v2/ctp_basis_none_s0.pt --scene-radius-nm 40 \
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
  training/     sbm_v2.py, traj_v2.py, batches, W&B
  evaluation/   compose_v2.py (test set), addressee_v2.py (frequencies), real_v2.py, metrics_v2.py
  collect/      OpenSky download, aircraft type database
  asr/          transcription of real audio (faster-whisper)
  app/          the v1 viewer
demo/           web demo: model service (FastAPI), front end, bundle builder, Space packaging
scripts/        run_v2.sh (the whole plan), artifacts.py (releases), diagnosis and inspection
tests/
```

v1 modules (`models/stage1.py`, `models/stage2.py`, `data/windows.py`, `evaluation/compose.py`) sit alongside v2 and are untouched.

## Data handling

- Raw OpenSky ADS-B is never redistributed: OpenSky's terms restrict it. The processed 1 Hz windows are shared only through the gated Hugging Face dataset, and GitHub releases carry the model weights only.
- Recorded controller speech (LiveATC) is used for evaluation only. The recorded evaluation dataset belongs to a research collaboration and is not released; neither audio nor transcripts are shipped, and results are reported as aggregates.
- The recognition-error model and word confidences are fitted on ATCO2 and ATCOSIM benchmark transcripts. The recordings, their labels and the fitted word-confidence file are for internal research use and are not shipped; without them the transmission builder uses a parametric word-confidence fallback of the same shape.

## Citation

The paper has been submitted to arXiv; its entry will be added here once it is announced. Until then, please cite the software (GitHub's **Cite this repository** button gives the same entry from `CITATION.cff`):

```bibtex
@software{zongo2026atc,
  author  = {Zongo, Alex and Petit, Mathurin and Brusset, Louis and Kam, Jordan and
             Torun, Emir and McNaughton, Nathan and Bayen, Alexandre and
             Ghazanfari, Mahyar and Wei, Peng},
  title   = {Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription},
  year    = {2026},
  version = {0.1.0},
  note    = {Software; paper submitted to arXiv}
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
