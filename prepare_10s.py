"""
Przygotowanie danych pod PyTorcha: okna 10 s (640 próbek @ 64 Hz) -> prepared_10s.npz

Uruchomienie (z katalogu projektu, gdzie leży exp02_paper_baseline.py):

    # 1) test na jednym nagraniu - sprawdź wymiary, NIC nie zapisuje
    python prepare_10s.py --test sub-016 trial_01

    # 2) cała pętla 19 osób x 16 triali
    python prepare_10s.py --all

Opcjonalnie: --root icl_earEEG_data/upload_folder  --out prepared_10s.npz
"""
import argparse
import os
import numpy as np
from scipy.signal import iirnotch, butter, sosfiltfilt, filtfilt, resample_poly

FS_EEG = 256
FS_OUT = 64
WIN = 640                      # 10 s @ 64 Hz
WIN_RAW = WIN * (FS_EEG // FS_OUT)   # 2560 próbek @ 256 Hz = to samo okno czasowe
MIN_SAMPLES = FS_EEG * 30      # poniżej 30 s -> pomijamy trial
CLIP_K = 4.0                   # przycięcie do +-4*MAD
CLEAN_K = 8.0                  # próg artefaktu: max|x| > 8*MAD triala
CHANNELS = ("left_ear", "right_ear")
N_SUB, N_TRIAL = 19, 16


# ----------------------------------------------------------------- audio ----
def get_extract_paper_audio():
    """Bierze gotową extract_paper_audio z exp02_paper_baseline.py (bez kopiowania kodu).
    Zwykły import odpaliłby cały benchmark z tego pliku, więc wykonujemy tylko jego początek
    (importy, filtry, funkcje) - do linijki, od której zaczyna się benchmark."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "exp02_paper_baseline.py"), encoding="utf-8") as f:
        src = f.read()
    cut = src.index('print("1. Ekstrakcja')
    ns = {"__name__": "exp02_paper_baseline"}
    exec(compile(src[:cut], "exp02_paper_baseline.py", "exec"), ns)
    return ns["extract_paper_audio"]


def load_all_audio(audio_dir, h5):
    """16 triali x (attended, ignored) -> tablice (N_64, 2) = [obwiednia, onset].
    Docelowa długość jak w baseline: ceil(T_EEG sub-000 / 4)."""
    extract_paper_audio = get_extract_paper_audio()
    cache = {}
    for t in range(1, N_TRIAL + 1):
        n_64 = int(np.ceil(h5["eeg"]["sub-000"][f"trial_{t:02d}"].shape[1] / (FS_EEG // FS_OUT)))
        for kind in ("attended", "ignored"):
            p = os.path.join(audio_dir, f"trial_{t:02d}_{kind}.wav")
            cache[(t, kind)] = extract_paper_audio(p, n_64)["both"]
            print(f"  audio trial_{t:02d}_{kind}: {cache[(t, kind)].shape}")
    return cache


# ------------------------------------------------------------------- EEG ----
def mad_of(x):
    """MAD per kanał, x: (C, T) -> (C, 1). Skalowany 1.4826."""
    med = np.median(x, axis=1, keepdims=True)
    return np.median(np.abs(x - med), axis=1, keepdims=True) * 1.4826


def filter_eeg(raw):
    """raw: (2, T) @256 Hz -> odjęta średnia, notch 50 Hz, high-pass 0.5 Hz."""
    x = raw.astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    b, a = iirnotch(50.0, Q=30.0, fs=FS_EEG)
    x = filtfilt(b, a, x, axis=1)
    sos = butter(4, 0.5, btype="highpass", fs=FS_EEG, output="sos")
    x = sosfiltfilt(sos, x, axis=1)
    return x


def preprocess_eeg(raw):
    """Zwraca: eeg64 (T64, 2) z-score, filt256 (2, T) przed przycinaniem, mad (2, 1)."""
    filt = filter_eeg(raw)                       # wersja "na bok" do flag is_clean
    mad = mad_of(filt)
    med = np.median(filt, axis=1, keepdims=True)
    clipped = np.clip(filt, med - CLIP_K * mad, med + CLIP_K * mad)
    x64 = resample_poly(clipped, up=1, down=FS_EEG // FS_OUT, axis=1)
    mu = x64.mean(axis=1, keepdims=True)
    sd = x64.std(axis=1, keepdims=True)
    x64 = (x64 - mu) / np.where(sd < 1e-12, 1.0, sd)
    return x64.T, filt, mad                      # (T64, 2)


# ---------------------------------------------------------------- okna 10 s --
def window_trial(eeg, att, ign, filt256, mad, raw256=None):
    """Tnie jeden trial na okna po 640 próbek, bez zakładki, końcówkę odrzuca."""
    n = min(len(eeg), len(att), len(ign))
    eeg, att, ign = eeg[:n], att[:n], ign[:n]
    n_win = n // WIN
    E, A, I, C = [], [], [], []
    for k in range(n_win):
        s, e = k * WIN, (k + 1) * WIN
        E.append(eeg[s:e]); A.append(att[s:e]); I.append(ign[s:e])
        seg = filt256[:, k * WIN_RAW:(k + 1) * WIN_RAW]   # to samo okno czasowe @256 Hz
        too_big = np.any(np.abs(seg).max(axis=1) > CLEAN_K * mad[:, 0])
        flat = np.any(seg.std(axis=1) < 1e-6)
        if raw256 is not None:      # płaski odcinek łatwiej złapać na surowym sygnale (filtr 'dzwoni' po skoku)
            flat = flat or np.any(raw256[:, k * WIN_RAW:(k + 1) * WIN_RAW].std(axis=1) < 1e-6)
        C.append(not (too_big or flat))
    if n_win == 0:
        z = np.zeros((0, WIN, 2), np.float32)
        return z, z.copy(), z.copy(), np.zeros(0, bool)
    return (np.stack(E).astype(np.float32), np.stack(A).astype(np.float32),
            np.stack(I).astype(np.float32), np.array(C, dtype=bool))


def process_recording(h5, sub, trial, audio, verbose=False):
    """Jedno nagranie (osoba+trial). Zwraca (E, A, I, C) albo None gdy pominięte."""
    raw = np.asarray(h5["eeg"][sub][trial][()])
    if raw.ndim != 2:
        raise ValueError(f"{sub}/{trial}: oczekiwano 2D, jest {raw.shape}")
    if raw.shape[0] != 2 and raw.shape[1] == 2:
        raw = raw.T                                                      # (T, 2) -> (2, T)
    if raw.shape[1] < MIN_SAMPLES:
        print(f"  POMIJAM {sub}/{trial}: {raw.shape[1]} próbek (< {MIN_SAMPLES})")
        return None
    t = int(trial.split("_")[1])
    eeg, filt, mad = preprocess_eeg(raw)
    att, ign = audio[(t, "attended")], audio[(t, "ignored")]
    if verbose:
        print(f"  raw {raw.shape} | eeg64 {eeg.shape} | att {att.shape} | ign {ign.shape}")
        print(f"  mediana |raw| = {np.median(np.abs(raw)):.3e}  (sprawdź jednostki: V czy uV)")
        print(f"  MAD kanałów = {mad.ravel()}")
    return window_trial(eeg, att, ign, filt, mad)


# ------------------------------------------------------------------ main ----
def main():
    import h5py
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="icl_earEEG_data/upload_folder")
    ap.add_argument("--out", default="prepared_10s.npz")
    ap.add_argument("--test", nargs=2, metavar=("SUB", "TRIAL"))
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if not (a.test or a.all):
        ap.error("podaj --test SUB TRIAL albo --all")

    h5 = h5py.File(os.path.join(a.root, "eeg_data.h5"), "r")
    print("Audio (64 Hz):")
    audio = load_all_audio(os.path.join(a.root, "audio"), h5)

    if a.test:
        sub, trial = a.test
        print(f"\nTEST {sub}/{trial}")
        res = process_recording(h5, sub, trial, audio, verbose=True)
        if res is None:
            return
        E, A, I, C = res
        print(f"  okna: eeg {E.shape} {E.dtype} | att {A.shape} | ign {I.shape} | clean {C.sum()}/{len(C)}")
        assert E.shape == A.shape == I.shape and E.shape[1:] == (WIN, 2)
        assert not np.isnan(E).any() and not np.isnan(A).any() and not np.isnan(I).any()
        print("TEST OK - jeśli wymiary się zgadzają, odpal --all")
        return

    E_all, A_all, I_all, C_all, S_all, T_all = [], [], [], [], [], []
    for s in range(N_SUB):
        sub = f"sub-{s:03d}"
        for t in range(1, N_TRIAL + 1):
            trial = f"trial_{t:02d}"
            res = process_recording(h5, sub, trial, audio)
            if res is None or len(res[0]) == 0:
                continue
            E, A, I, C = res
            E_all.append(E); A_all.append(A); I_all.append(I); C_all.append(C)
            S_all.append(np.full(len(E), s, np.int32))
            T_all.append(np.full(len(E), t, np.int32))
        print(f"{sub} gotowe")

    np.savez(a.out,
             eeg=np.concatenate(E_all).astype(np.float32),
             audio_att=np.concatenate(A_all).astype(np.float32),
             audio_ign=np.concatenate(I_all).astype(np.float32),
             subject_id=np.concatenate(S_all).astype(np.int32),
             trial_id=np.concatenate(T_all).astype(np.int32),
             is_clean=np.concatenate(C_all).astype(bool))
    print(f"Zapisano {a.out}")


if __name__ == "__main__":
    main()
