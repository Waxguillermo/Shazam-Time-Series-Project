# Shazam-Style Audio Fingerprinting on FMA-small

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Algorithm](https://img.shields.io/badge/Algorithm-Wang_(2003)-1a73e8)](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf)
[![Dataset](https://img.shields.io/badge/Dataset-FMA--small-0F9D58)](https://github.com/mdeff/fma)
[![License: MIT](https://img.shields.io/badge/License-MIT-5f6368)](LICENSE)

From-scratch Python implementation of [Avery Wang's 2003 landmark-hashing algorithm](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf) (the core algorithm behind Shazam), treating raw audio as a 1-D time series and evaluating retrieval accuracy, noise robustness, and unknown-track rejection on the [FMA-small](https://github.com/mdeff/fma) dataset.

---

## Pipeline Overview

![Shazam-style Audio Fingerprinting Pipeline](docs/assets/pipeline.png)

Each 30-second track (`22,050 Hz` mono, `660,984` samples) is transformed into a compact, time-shift-invariant set of **32-bit landmark hashes**:

```text
32-bit hash = (f1 & 0x3FF) << 22 | (f2 & 0x3FF) << 12 | (dt & 0xFFF)
               └─ 10 bits ─┘        └─ 10 bits ─┘        └─ 12 bits ─┘
               anchor freq bin      target freq bin      frame delta (t2 - t1)
```

At query time, matching hashes vote on the time-alignment offset `Δt = t_db - t_query`. True matches produce a sharp histogram spike at the exact start frame of the excerpt, while random collisions spread uniformly across offsets.

---

## Visual Walkthrough

### 1. Spectrogram & Constellation Map (`0.05%` Peak Sparsity)

From a `(1025, 1291)` magnitude STFT in dB, a 2-D maximum filter keeps only local spectral maxima above `-40 dB` (`670` peaks on track `000002.mp3` — discarding `99.95%` of time-frequency bins while retaining energy peaks resilient to additive noise).

![Constellation map on track 000002.mp3](docs/assets/constellation_map.png)

### 2. Combinatorial Landmark Pairing (`anchor → target`)

Each anchor peak pairs with up to `FANOUT = 10` future peaks inside a bounded target zone (`Δt ∈ [1, 100]` frames ≈ `2.3 s`, `|Δf| ≤ 200` bins), yielding `6,483` hashes (`6,338` unique) for a single 30 s track.

![Landmark pairs anchor to target](docs/assets/landmark_pairs.png)

### 3. Out-of-Catalog Rejection (`404` vs `3` Median Votes)

Evaluating 30 known excerpts against 30 tracks absent from the 300-track catalog reveals a clean **13× separation gap** with zero overlap:

![In-catalog vs out-of-catalog match scores](docs/assets/in_vs_out_catalog.png)

<details>
<summary><strong>More plots from <code>shazam.ipynb</code> (FMA-small EDA &amp; Hash Multiplicity)</strong></summary>

#### Dataset EDA (150-track sample from 8,000 FMA-small tracks)
Median duration `30.0 s` (`std = 0.01 s`), median RMS `-15.5 dB`, median spectral centroid `1,877 Hz`, median ZCR `0.073`.

![FMA-small audio feature distributions](docs/assets/dataset_eda.png)

#### Hash Multiplicity Across the 300-Track Catalog
Out of `1,155,255` unique hashes (`1,347,875` total postings, `1.17` entries/hash), **`1,104,246` (`95.6%`) appear in a single track**, keeping inverted-index lookups fast and discriminative.

![Hash multiplicity across 300-track catalog](docs/assets/hash_multiplicity.png)

</details>

---

## Experimental Results

Evaluated in [`shazam.ipynb`](shazam.ipynb) on a **300-track catalog** indexed in **`22.2 s`** (`0.07 s/track`, `1,155,255` unique hashes).

### Noise & Clip-Length Robustness (`30` queries per condition)

| Query Condition | Duration | Additive White Noise | Top-1 Accuracy |
| :--- | :---: | :---: | :---: |
| Clean excerpt | `10 s` | None | **30 / 30 (100%)** |
| Moderate noise | `10 s` | `SNR = 10 dB` | **30 / 30 (100%)** |
| Heavy noise (equal signal & noise power) | `10 s` | `SNR = 0 dB` | **30 / 30 (100%)** |
| Short clean excerpt | `5 s` | None | **30 / 30 (100%)** |
| Ultra-short clean excerpt | `3 s` | None | **30 / 30 (100%)** |
| Short & noisy excerpt | `3 s` | `SNR = 5 dB` | **30 / 30 (100%)** |

### Catalog Discrimination & Latency

| Metric | Observed Value |
| :--- | :--- |
| Catalog indexing speed (300 tracks) | `22.2 s` (`0.07 s/track`) |
| Single query latency (`8.0 s` excerpt) | **`13 ms`** (`1,807` query hashes → `1,340` DB hits) |
| In-catalog top-1 votes (`30` queries) | median **`404`** (`min = 65`, `max = 862`) |
| Out-of-catalog top-1 votes (`30` queries) | median **`3`** (`min = 1`, `max = 5`) |

---

## Quickstart

### 1. Install Dependencies

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or with standard Python `venv`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Download FMA-small (~7.2 GB)

The audio dataset is not committed to Git. Download and extract it so `./fma_small/` sits at the repository root:

```bash
curl -O https://os.unil.cloud.switch.ch/fma/fma_small.zip
unzip fma_small.zip
```

### 3. Run the Notebook

```bash
jupyter notebook shazam.ipynb
```

---

## Usage Example

Run indexing and recognition directly from [`fingerprint.py`](fingerprint.py):

```python
import fingerprint as fp

# 1. Index 300 tracks from FMA-small (~22 s)
paths = fp.list_dataset("fma_small")[:300]
catalog = fp.build_catalog(paths)

# 2. Query an 8-second excerpt starting at t = 12.0 s of track 10
query = fp.load_audio(catalog.songs[10], offset=12.0, duration=8.0)
result = fp.match(query, catalog, top_k=5)

for rank, (sid, votes, offset, total) in enumerate(result["ranking"], start=1):
    sec = float(fp.frames_to_seconds(offset))
    print(f"#{rank}  song={sid:<4} votes={votes:<4} offset={offset} frames ({sec:.1f}s)  {catalog.songs[sid]}")
```

Observed output from [`shazam.ipynb`](shazam.ipynb) (`0.013 s` match time, exact alignment `517` frames = `12.0 s`):

```text
Query: 8.0s starting at t=12.0s of track 10
Matched in 0.013s (1807 query hashes, 1340 DB hits)

rank song_id   best_off    votes     matches   file
1    10        517         997       1090      116447.mp3  <-- truth
2    241       214         3         8         108962.mp3
3    107       131         2         7         113972.mp3
4    102       1139        2         3         115775.mp3
```

---

## Key Parameters (`fingerprint.py`)

| Parameter | Default | Role |
| :--- | :---: | :--- |
| `SAMPLE_RATE` | `22050` Hz | Mono resampling rate (`11,025 Hz` Nyquist) |
| `N_FFT` / `HOP_LENGTH` | `2048` / `512` | STFT window & hop (`~23.2 ms` per time frame) |
| `PEAK_NEIGH_FREQ` / `PEAK_NEIGH_TIME` | `20` / `20` | 2-D local-maximum filter half-widths (`41 × 41` neighborhood) |
| `PEAK_MIN_DB` | `-40.0` dB | Minimum peak amplitude relative to track max (`0 dB`) |
| `FANOUT` | `10` | Max target peaks paired per anchor |
| `TARGET_DT_MIN` / `TARGET_DT_MAX` | `1` / `100` frames | Target-zone time window (`~23 ms` to `~2.3 s`) |
| `TARGET_DF_MAX` | `200` bins | Maximum frequency delta `|f2 - f1|` between paired peaks |

---

## Repository Map

| Path | Purpose |
| :--- | :--- |
| [`fingerprint.py`](fingerprint.py) | Core engine: STFT (`compute_spectrogram`), 2-D peak picking (`find_peaks`), 32-bit landmark hashing (`make_hashes`), `Catalog` inverted index, and offset-voting `match()`. |
| [`shazam.ipynb`](shazam.ipynb) | End-to-end walkthrough on FMA-small: dataset EDA, step-by-step plots, 300-track benchmark, noise/duration robustness, and out-of-catalog rejection. |
| [`docs/assets/`](docs/assets/) | Pipeline architecture diagram and experimental plots embedded in this README. |
| [`requirements.txt`](requirements.txt) | Python dependencies (`numpy`, `scipy`, `librosa`, `matplotlib`, `soundfile`, `tqdm`, `jupyter`). |
| [`LICENSE`](LICENSE) | MIT license. |

---

## References & Citation

### Algorithm
> Wang, A. (2003). *An Industrial-Strength Audio Search Algorithm.* Proceedings of the 4th International Conference on Music Information Retrieval (ISMIR). [PDF](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf)

### Dataset (FMA-small)
> Defferrard, M., Benzi, K., Vandergheynst, P., & Bresson, X. (2017). *FMA: A Dataset for Music Analysis.* ISMIR. [arXiv:1612.01840](https://arxiv.org/abs/1612.01840) · [github.com/mdeff/fma](https://github.com/mdeff/fma)

```bibtex
@inproceedings{fma_dataset,
  title         = {{FMA}: A Dataset for Music Analysis},
  author        = {Defferrard, Micha\"el and Benzi, Kirell
                   and Vandergheynst, Pierre and Bresson, Xavier},
  booktitle     = {18th International Society for Music Information
                   Retrieval Conference (ISMIR)},
  year          = {2017},
  archiveprefix = {arXiv},
  eprint        = {1612.01840},
}
```

## License

MIT — see [`LICENSE`](LICENSE).
