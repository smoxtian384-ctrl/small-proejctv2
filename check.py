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

print(f"Okien 10s: {len(eeg)} (powinno wyjść ok. 5100-5300)")
print(f"Czyste (is_clean=True): {clean.sum()} / {len(clean)} ({clean.mean()*100:.1f}%)")
for s in range(19):
    m = sub_id == s
    print(f"  sub-{s:03d}: okien={m.sum():3d} | czyste={clean[m].mean()*100:5.1f}%")