from pathlib import Path
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfilt, sosfiltfilt
from scipy.io import wavfile

root = Path("./icl_earEEG_data/upload_folder")
h5_path = root / "eeg_data.h5"
plots_dir = Path("./eda_plots")
plots_dir.mkdir(exist_ok=True)

FS_EEG = 256.0
FS_PROC = 64.0
DECIM = int(FS_EEG // FS_PROC)
MAX_LAG = 64  # L = 64 próbek przy 64 Hz -> pełna 1.0 sekunda (0..984 ms)
LAM_GRID = np.logspace(-4, 3, 11).tolist()

b_notch, a_notch = iirnotch(50.0, Q=30.0, fs=FS_EEG)
sos_hp_eeg = butter(4, 0.5, btype="highpass", fs=FS_EEG, output="sos")


def zscore(x: np.ndarray, axis: int = 0) -> np.ndarray:
    return (x - np.mean(x, axis=axis, keepdims=True)) / (np.std(x, axis=axis, keepdims=True) + 1e-8)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0))
    return float(np.sum(a0 * b0) / denom) if denom > 1e-12 else 0.0


def score_prediction(Y_hat: np.ndarray, Y_att: np.ndarray, Y_ign: np.ndarray) -> tuple[float, float]:
    if Y_hat.ndim == 1:
        return pearson(Y_hat, Y_att), pearson(Y_hat, Y_ign)
    r_a = np.mean([pearson(Y_hat[:, k], Y_att[:, k]) for k in range(Y_hat.shape[1])])
    r_i = np.mean([pearson(Y_hat[:, k], Y_ign[:, k]) for k in range(Y_hat.shape[1])])
    return float(r_a), float(r_i)


# === 1. BANK 28 FILTRÓW ERB / GAMMATONE-STYLE (50 Hz - 5 kHz) ===
def make_erb_filterbank(fs_aud: float, low_freq: float = 50.0, high_freq: float = 5000.0, n_bands: int = 28):
    low_erb = 21.4 * np.log10(0.00437 * low_freq + 1.0)
    high_erb = 21.4 * np.log10(0.00437 * high_freq + 1.0)
    erbs = np.linspace(low_erb, high_erb, n_bands)
    fc = (10.0 ** (erbs / 21.4) - 1.0) / 0.00437
    bw = 1.019 * 24.7 * (0.00437 * fc + 1.0)
    filters = []
    for f_c, b_w in zip(fc, bw):
        lo = max(15.0, f_c - 0.5 * b_w)
        hi = min(fs_aud * 0.48, f_c + 0.5 * b_w)
        filters.append(butter(2, [lo, hi], btype="bandpass", fs=fs_aud, output="sos"))
    return filters


FS_AUD_DS = 14700.0  # 44100 / 3 (Nyquist = 7350 Hz > 5300 Hz, przyspiesza liczenie 3x)
ERB_FILTERS = make_erb_filterbank(FS_AUD_DS)
SOS_AA_ENV = butter(4, 28.0, btype="lowpass", fs=FS_AUD_DS, output="sos")


def extract_paper_audio(wav_path: Path, target_len_64: int) -> dict[str, np.ndarray]:
    sr, audio = wavfile.read(wav_path)
    audio = audio.astype(np.float64)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio -= audio.mean()

    if sr == 44100:
        aud_ds = resample_poly(audio, up=1, down=3)
    else:
        n_ds = int(len(audio) * FS_AUD_DS / sr)
        aud_ds = np.interp(np.linspace(0.0, 1.0, n_ds), np.linspace(0.0, 1.0, len(audio)), audio)

    # Sumowanie wyprostowanych połowicznie 28 podpasm (Biesmans et al. / sekcja II-C)
    sub_sum = np.zeros_like(aud_ds)
    for sos_b in ERB_FILTERS:
        sub_sum += np.maximum(0.0, sosfilt(sos_b, aud_ds))
    env_ds = sub_sum / len(ERB_FILTERS)
    env_ds = sosfiltfilt(SOS_AA_ENV, env_ds)

    x_old = np.linspace(0.0, 1.0, len(env_ds))
    x_new = np.linspace(0.0, 1.0, target_len_64)
    env_64 = np.interp(x_new, x_old, env_ds)
    onset_64 = np.maximum(0.0, np.diff(env_64, prepend=env_64[0]))

    return {
        "env": zscore(env_64),
        "onset": zscore(onset_64),
        "both": np.column_stack([zscore(env_64), zscore(onset_64)]),
    }


def preprocess_eeg_paper(eeg_raw: np.ndarray, mad_k: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    x = eeg_raw.astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    x = filtfilt(b_notch, a_notch, x, axis=1)
    x = sosfiltfilt(sos_hp_eeg, x, axis=1)

    # Wersja bez przycinania (jak w artykule)
    x_noclip = zscore(resample_poly(x, up=1, down=DECIM, axis=1).T, axis=0)

    # Wersja z MAD clipping (nasza poprawka z EDA)
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True) * 1.4826 + 1e-12
    x_clip = np.clip(x, med - mad_k * mad, med + mad_k * mad)
    x_clip_64 = zscore(resample_poly(x_clip, up=1, down=DECIM, axis=1).T, axis=0)
    return x_noclip, x_clip_64


def build_lagged_X(eeg_64: np.ndarray, n_samples: int) -> np.ndarray:
    n = n_samples - MAX_LAG
    return np.hstack([eeg_64[tau : tau + n, :] for tau in range(MAX_LAG)])


def eval_subject_nested(trials_Xy):
    D = trials_Xy[0][0].shape[1]
    eye_D = np.eye(D)
    XtXs = [X.T @ X for X, _, _ in trials_Xy]
    Xtys = [X.T @ Ya for X, Ya, _ in trials_Xy]
    sum_XtX = sum(XtXs)
    sum_Xty = sum(Xtys)

    r_atts, r_igns, chosen_lams = [], [], []
    win_secs = [5, 10, 30, 60]
    win_hits = {s: [] for s in win_secs}

    for i, (X_val, Ya_val, Yi_val) in enumerate(trials_Xy):
        XtX_pool = sum_XtX - XtXs[i]
        Xty_pool = sum_Xty - Xtys[i]

        inner_scores = np.zeros(len(LAM_GRID))
        for j, (X_in, Ya_in, _) in enumerate(trials_Xy):
            if j == i:
                continue
            XtX_in = XtX_pool - XtXs[j]
            Xty_in = Xty_pool - Xtys[j]
            mean_diag_in = np.trace(XtX_in) / D
            for k, lam in enumerate(LAM_GRID):
                w_in = np.linalg.solve(XtX_in + (lam * mean_diag_in) * eye_D, Xty_in)
                r_in, _ = score_prediction(X_in @ w_in, Ya_in, Ya_in)
                inner_scores[k] += r_in

        best_lam = LAM_GRID[int(np.argmax(inner_scores))]
        chosen_lams.append(best_lam)

        reg = best_lam * (np.trace(XtX_pool) / D)
        w = np.linalg.solve(XtX_pool + reg * eye_D, Xty_pool)
        Y_hat = X_val @ w

        ra, ri = score_prediction(Y_hat, Ya_val, Yi_val)
        r_atts.append(ra)
        r_igns.append(ri)

        for sec in win_secs:
            w_len = int(sec * FS_PROC)
            for start in range(0, len(Y_hat) - w_len + 1, w_len):
                sl = slice(start, start + w_len)
                rw_a, rw_i = score_prediction(Y_hat[sl], Ya_val[sl], Yi_val[sl])
                win_hits[sec].append(rw_a > rw_i)

    return {
        "acc_trial": float(np.mean(np.array(r_atts) > np.array(r_igns)) * 100),
        "acc_60s": float(np.mean(win_hits[60]) * 100),
        "acc_30s": float(np.mean(win_hits[30]) * 100),
        "acc_10s": float(np.mean(win_hits[10]) * 100),
        "acc_5s": float(np.mean(win_hits[5]) * 100),
        "r_att": float(np.mean(r_atts)),
        "r_ign": float(np.mean(r_igns)),
        "med_lam": float(np.median(chosen_lams)),
    }


print("1. Ekstrakcja 28-pasmowych cech Gammatone/ERB i onsetów (32 pliki .wav)...")
with h5py.File(h5_path, "r") as f:
    subs = sorted(f["eeg"].keys())
    audio_feats = {}
    for i in range(1, 17):
        tr = f"trial_{i:02d}"
        n_64 = int(np.ceil(f["eeg"]["sub-000"][tr].shape[1] / DECIM))
        audio_feats[tr] = {
            "att": extract_paper_audio(root / "audio" / f"{tr}_attended.wav", n_64),
            "ign": extract_paper_audio(root / "audio" / f"{tr}_ignored.wav", n_64),
        }

    print("2. Preprocessing EEG (0.5 Hz HP -> 64 Hz) dla 19 badanych...")
    cache = {}
    for sub in subs:
        cache[sub] = []
        for i in range(1, 17):
            tr = f"trial_{i:02d}"
            raw = f["eeg"][sub][tr][:]
            if raw.shape[1] < int(FS_EEG * 30):
                continue
            e_noclip, e_clip = preprocess_eeg_paper(raw, mad_k=4.0)
            cache[sub].append((tr, e_noclip, e_clip))

configs = [
    ("1_Paper_Envelope", False, "env"),
    ("2_Paper_Onset", False, "onset"),
    ("3_Paper_Onset_MAD", True, "onset"),
    ("4_Paper_Both_MAD", True, "both"),
]

summary_rows = []
per_sub_tables = {}

print("3. Benchmark Nested LOO (L=64 / 1.0 s, szeroka siatka lambda)...")
for name, use_clip, feat_key in configs:
    sub_res = {}
    for sub in subs:
        trials_Xy = []
        for tr, e_nc, e_c in cache[sub]:
            e = e_c if use_clip else e_nc
            fa = audio_feats[tr]["att"][feat_key]
            fi = audio_feats[tr]["ign"][feat_key]
            m = min(len(e), len(fa))
            X = build_lagged_X(e[:m], m)
            n = len(X)
            trials_Xy.append((X, fa[:n], fi[:n]))
        sub_res[sub] = eval_subject_nested(trials_Xy)
    df_s = pd.DataFrame.from_dict(sub_res, orient="index")
    per_sub_tables[name] = df_s
    summary_rows.append({
        "Model": name,
        "5s (%)": df_s["acc_5s"].mean(),
        "10s (%)": df_s["acc_10s"].mean(),
        "30s (%)": df_s["acc_30s"].mean(),
        "60s (%)": df_s["acc_60s"].mean(),
        "Trial (%)": df_s["acc_trial"].mean(),
        "r_att": df_s["r_att"].mean(),
        "r_ign": df_s["r_ign"].mean(),
        "sub-006 (%)": df_s.loc["sub-006", "acc_trial"],
        "med_lam": df_s["med_lam"].median(),
    })
    print(f"  Ukończono: {name} -> Trial = {df_s['acc_trial'].mean():.2f}% | 10s = {df_s['acc_10s'].mean():.2f}%")

df_sum = pd.DataFrame(summary_rows)
print("\n=== BENCHMARK WG PARAMETRÓW ARTYKUŁU (19 BADANYCH, L=64 / 1s, 0.5 Hz HP) ===")
print(df_sum.round(3).to_string(index=False))

best_name = df_sum.sort_values("10s (%)", ascending=False).iloc[0]["Model"]
print(f"\n=== SZCZEGÓŁY PER BADANY DLA NAJLEPSZEGO NA 10s ({best_name}) ===")
print(per_sub_tables[best_name][["acc_5s", "acc_10s", "acc_30s", "acc_60s", "acc_trial", "med_lam"]].round(1).to_string())

# Wykres porównawczy jak Ryc. 4 w artykule
fig, ax = plt.subplots(figsize=(9, 5))
win_labels = ["5 s", "10 s", "30 s", "60 s", "Trial (~2.5 min)"]
win_cols = ["5s (%)", "10s (%)", "30s (%)", "60s (%)", "Trial (%)"]
for _, row in df_sum.iterrows():
    ax.plot(win_labels, [row[c] for c in win_cols], marker="o", linewidth=2, label=row["Model"])
ax.axhline(50, color="gray", linestyle="--", label="Szansa losowa (50%)")
ax.set_ylabel("Skuteczność dekodowania [%]")
ax.set_xlabel("Długość okna decyzyjnego")
ax.set_title("Benchmark liniowy (L=64 / 1 s, 0.5 Hz, Gammatone/ERB) vs długość okna")
ax.set_ylim(45, 90)
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(plots_dir / "06_paper_benchmark.png", dpi=150)
plt.close(fig)
print("\nZapisano wykres: ./eda_plots/06_paper_benchmark.png")