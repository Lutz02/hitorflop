"""
Schritt 2: Alle Mel-Spektrogramme in EINE kleinere Datei packen
===============================================================

Wozu: Für das Training auf dem GPUHub müssen die Spektrogramme auf den Server.
Statt 2000 einzelner Dateien (rund 660 MB) lädt man so nur eine Datei hoch.

Was passiert:
  - Die Zeitachse wird halbiert (646 -> 323 Schritte), genau wie im Notebook.
  - Die Werte werden als float16 gespeichert (halb so gross, für dB-Werte genau genug).
  - Ergebnis: spektrogramme.npz im Projektordner.

Ausführen (lokal auf dem Laptop, im Ordner hit-or-flop):
    python 02_spektrogramme_packen.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent                     # Projektordner hit-or-flop
ZIEL = ROOT / "spektrogramme.npz"

songs = pd.read_csv(ROOT / "data" / "songs_mit_audio.csv")
songs = songs[songs["audio_ok"] == True]

ids, bilder = [], []
for song_id in songs["id"]:
    datei = ROOT / "spektrogramme" / f"{song_id}.npy"
    if not datei.exists():
        continue
    s = np.load(datei)
    s = s[:, : s.shape[1] // 2 * 2].reshape(s.shape[0], -1, 2).mean(axis=2)   # Zeitachse halbieren
    ids.append(song_id)
    bilder.append(s.astype(np.float16))

np.savez_compressed(ZIEL, ids=np.array(ids), spektro=np.stack(bilder))
groesse = ZIEL.stat().st_size / 1e6
print(f"{len(ids)} Spektrogramme gepackt -> {ZIEL.name} ({groesse:.0f} MB)")
