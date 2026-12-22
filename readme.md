# Przygotowanie danych pod PyTorcha (okna 10 s)

Poprzedni prosty model potrzebował 2–3 minut nagrania, żeby dobrze zgadnąć mówcę (77,5%), a na 10 sekundach spadał do ~58%. Żeby odpalić na tym sieć w PyTorchu, musimy pociąć długie nagrania na równe kawałki po 10 sekund i zapisać wszystko w jednym czystym pliku.

## Pliki wejściowe (`icl_earEEG_data/upload_folder/`)
- `eeg_data.h5` – 19 osób (`sub-000`..`sub-018`), po 16 triali (`trial_01`..`trial_16`), 2 kanały (`left_ear`, `right_ear`), 256 Hz. Uwaga: `sub-002 / trial_01` jest pusty (0 próbek), trzeba go pominąć.
- `audio/` – 32 pliki `.wav` mono, 44 100 Hz (`trial_XX_attended.wav` i `trial_XX_ignored.wav`).

## Co trzeba zrobić

Najpierw przetestuj cały kod tylko na jednym nagraniu (np. `sub-016`, `trial_01`) i sprawdź wymiary tablic. Dopiero jak to przejdzie, odpal pętlę na wszystkich 19 osobach.

1. **Audio (64 Hz)**
   Dla każdego z 16 triali (`attended` i `ignored`) wyciągnij obwiednię i onsety przy 64 Hz. Użyj gotowej funkcji `extract_paper_audio` z pliku `exp02_paper_baseline.py`, nie pisz tych 28 filtrów od zera. Dostaniesz tablice `(N_64, 2)` (obwiednia + onset).

2. **EEG (256 Hz -> 64 Hz)**
   Dla każdego badanego i triala:
   - Jeśli `raw.shape[1] < 256 * 30` (poniżej 30 s), pomiń trial i wypisz to w konsoli.
   - Odejmij średnią z każdego kanału, wytnij 50 Hz (notch) i przepuść przez high-pass 0.5 Hz.
   - Zachowaj sobie na boku ten przefiltrowany sygnał przed przycinaniem pików – przyda się za chwilę do sprawdzenia artefaktów.
   - Przytnij skrajne skoki do `±4.0 * MAD` na każdym kanale (`MAD = median(|x - median(x)|) * 1.4826`).
   - Zejdź z 256 Hz na 64 Hz (`resample_poly` z `up=1, down=4`) i zrób z-score na każdym kanale.
   - Przytnij `eeg`, `audio_att` i `audio_ign` do tej samej długości `min(...)`.

3. **Cięcie na okna 10 s (640 próbek)**
   - Tnij każdy trial osobno, nie sklejaj triali ze sobą przed cięciem.
   - Bierz kolejne bloki po 640 próbek (10 s przy 64 Hz), bez zakładki. Końcówkę krótszą niż 640 próbek odrzuć.
   - Dla każdego okna ustaw flagę `is_clean`: spójrz na wersję sprzed przycinania MAD w tym samym 10-sekundowym kawałku – jeśli `max(|x|) > 8 * MAD` całego triala albo `std < 1e-6`, ustaw `is_clean = False`, inaczej `True`.

4. **Zapis (`prepared_10s.npz`)**
   Zapisz dane jako `np.float32` (zajmują połowę mniej miejsca i od razu pasują do PyTorcha):
   - `eeg`: `(N, 640, 2)`, `float32`
   - `audio_att`: `(N, 640, 2)`, `float32`
   - `audio_ign`: `(N, 640, 2)`, `float32`
   - `subject_id`: `(N,)`, `int32` (`0..18`)
   - `trial_id`: `(N,)`, `int32` (`1..16`)
   - `is_clean`: `(N,)`, `bool`

   `subject_id` i `trial_id` są ważne po to, żeby przy dzieleniu na train/test nie wrzucić fragmentów tego samego triala po obu stronach.

## Sprawdzenie na koniec
Odpal to po zapisaniu pliku i zobacz, czy wszystko przechodzi:

```python
import numpy as np

d = np.load("prepared_10s.npz")
eeg = d["eeg"]
att = d["audio_att"]
ign = d["audio_ign"]
sub_id = d["subject_id"]
tr_id = d["trial_id"]
clean = d["is_clean"]

assert eeg.dtype == np.float32 and att.dtype == np.float32 and ign.dtype == np.float32
assert eeg.shape == att.shape == ign.shape
assert eeg.ndim == 3 and eeg.shape[1] == 640 and eeg.shape[2] == 2
assert not np.isnan(eeg).any() and not np.isinf(eeg).any()
assert not np.isnan(att).any() and not np.isnan(ign).any()
assert not np.any((sub_id == 2) & (tr_id == 1))

print(f"Okien 10s: {len(eeg)} (powinno wyjść ok. 5100–5300)")
print(f"Czyste (is_clean=True): {clean.sum()} / {len(clean)} ({clean.mean()*100:.1f}%)")
for s in range(19):
    m = sub_id == s
    print(f"  sub-{s:03d}: okien={m.sum():3d} | czyste={clean[m].mean()*100:5.1f}%")
```