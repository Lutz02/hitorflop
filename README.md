# Hit oder Flop?

**Kann ein neuronales Netz am Klang erkennen, ob ein Song ein Hit wird?**

Einzelarbeit im Modul EDS – Artificial Intelligence, HSLU, HS26 · Luis Joss

---

## Fragestellung

1. Kann ein neuronales Netz vorhersagen, ob ein Song ein **Hit** (Billboard Hot 100) oder ein **Flop** war?
2. Steckt im **rohen Klang** (Mel-Spektrogramm + CNN) mehr Hit-Information als in den **Spotify-Kennzahlen** (logistische Regression, FFNN)?
3. Was macht einen Hit aus, und hat sich das über sechs Jahrzehnte verändert?

## Ergebnis auf einen Blick

| Modell | Eingabe | Accuracy (Test) | ROC-AUC |
|---|---|---|---|
| Raten (Baseline) | – | [XX] % | [XX] |
| Logistische Regression (Baseline) | 15 Spotify-Kennzahlen | [XX] % | [XX] |
| Feedforward-Netz (FFNN) | 15 Spotify-Kennzahlen | [XX] % | [XX] |
| CNN | Mel-Spektrogramm (30 s Hörprobe) | [XX] % | [XX] |

**Kernaussage:** [wird nach dem Lauf ergänzt]

## Daten

- **Hit Predictor Dataset:** Ansari, F. (2020). *The Spotify Audio Features Hit Predictor Dataset (1960–2019).* 4TU.ResearchData. https://doi.org/10.4121/uuid:d77e74b0-66bc-47ac-8b25-5796d3084478
  41'106 Songs aus sechs Jahrzehnten, je zur Hälfte Hits und Flops, mit 15 Spotify-Kennzahlen pro Song. Liegt in `data/`.
- **Hörproben:** Für eine Stichprobe von 1000 Hits und 1000 Flops wurde über die öffentliche Deezer-API die 30-Sekunden-Hörprobe geladen und in ein Mel-Spektrogramm (128 Mel-Bänder × 30 s) umgerechnet.
  Die MP3-Dateien und Spektrogramme sind aus urheberrechtlichen Gründen bzw. wegen ihrer Grösse **nicht** im Repository. Sie lassen sich mit dem Skript neu erzeugen (siehe unten).

## Aufbau des Repositorys

```
hit-or-flop/
├── data/                         Hit Predictor Dataset (6 CSV-Dateien) + songs_mit_audio.csv
├── notebooks/
│   └── hit_oder_flop.ipynb       Hauptnotebook: Daten, Modelle, Vergleich, Experimente, Fazit
├── 01_audio_herunterladen.py     Lädt die Hörproben und berechnet die Mel-Spektrogramme
├── requirements.txt              Benötigte Python-Pakete
└── README.md
```

Nicht im Repository (siehe `.gitignore`): `audio/` (MP3-Hörproben) und `spektrogramme/` (rund 600 MB).

## Reproduzieren

```bash
pip install -r requirements.txt

# 1. Hörproben laden und Mel-Spektrogramme berechnen (ca. 1 Stunde)
python 01_audio_herunterladen.py

# 2. Notebook ausführen
jupyter notebook notebooks/hit_oder_flop.ipynb
```

Alle Zufallszahlen sind mit `SEED = 42` fixiert. Weil Deezer seine Auswahl an Hörproben ändern kann, können die Ergebnisse bei einem neuen Download leicht abweichen.

## Methodik

- **Faire Aufteilung:** Training 70 %, Validierung 15 %, Test 15 %, aufgeteilt **nach Künstler**. Kein Künstler kommt in Training und Test vor, damit die Modelle allgemeine Hit-Merkmale lernen und nicht den Klang einzelner Stars.
- **Gleiche Testdaten für alle Modelle**, damit der Vergleich fair ist.
- **Baselines:** Raten (50 %) und logistische Regression.
- **FFNN:** 2 versteckte Schichten (32, 16 Neuronen), Dropout, Early Stopping.
- **CNN:** 4 Faltungsblöcke (16–64 Filter), Global Average Pooling, Dropout, Early Stopping.
- **Messgrössen:** Accuracy mit 95%-Vertrauensintervall, ROC-AUC, Konfusionsmatrix.
- **Experimente:** Gewichte der logistischen Regression («Was macht einen Hit aus?») und Zeitreise (Training 1960–2009, Test 2010er).

## Grenzen

- Bekanntheit, Marketing und Zufall bestimmen den Erfolg stark mit, stehen aber nicht in den Daten.
- Die 50:50-Verteilung ist künstlich; in der Realität sind Hits viel seltener.
- Für Flops findet Deezer seltener eine Hörprobe, die Flop-Stichprobe ist daher eher «bekannter».
- 2000 Songs sind für ein CNN wenig.
- «Hit» heisst hier US-Charts, nicht weltweit oder in der Schweiz.

## Quellen

- Ansari, F. (2020). *The Spotify Audio Features Hit Predictor Dataset (1960–2019).* 4TU.ResearchData.
- Middlebrook, K. & Sheik, K. (2019). *Song Hit Prediction: Predicting Billboard Hits Using Spotify Data.* arXiv:1908.08609
- Yang, L.-C. et al. (2017). *Revisiting the problem of audio-based hit song prediction using convolutional neural networks.* ICASSP. arXiv:1704.01280
- Deezer API: https://developers.deezer.com
- McFee, B. et al. *librosa: Audio and Music Signal Analysis in Python.* https://librosa.org
