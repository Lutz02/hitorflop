# Hit oder Flop?

**Kann ein neuronales Netz am Klang erkennen, ob ein Song ein Hit wird?**

Einzelarbeit im Modul EDS – Artificial Intelligence, HSLU, HS26 · Luis Joss

---

## Fragestellung

1. Kann ein neuronales Netz vorhersagen, ob ein Song ein **Hit** (Billboard Hot 100) oder ein **Flop** war?
2. Steckt im **rohen Klang** (Mel-Spektrogramm + CNN) mehr Hit-Information als in den **Spotify-Kennzahlen** (logistische Regression, FFNN)?
3. Was macht einen Hit aus, und hat sich das über sechs Jahrzehnte verändert?

## Ergebnis auf einen Blick

| Modell | Eingabe | Accuracy (Test, ± 95%-KI) | ROC-AUC |
|---|---|---|---|
| Raten (Baseline) | – | 53,1 % (± 5,8) | 0,55 |
| Logistische Regression (Baseline, statsmodels) | 15 Spotify-Kennzahlen | 68,9 % (± 5,4) | 0,76 |
| Feedforward-Netz (FFNN) | 15 Spotify-Kennzahlen | 68,5 % (± 5,4) | 0,78 |
| **CNN** | **Mel-Spektrogramm (30 s Hörprobe)** | **77,6 % (± 4,8)** | **0,85** |

Getestet auf 286 Songs, deren Künstler im Training nicht vorkamen.

**Kernaussage:** Das CNN auf dem rohen Klang erkennt Hits um 8,7 Prozentpunkte besser als die logistische Regression auf den Spotify-Kennzahlen, mehr als die statistische Unsicherheit. Im Klang steckt also mehr Hit-Information als in den 15 Kennzahlen. Das FFNN bringt gegenüber der logistischen Regression keinen Vorteil.

**Genauigkeit vs. Nachvollziehbarkeit:** Das CNN sagt genauer voraus, ist aber eine Black Box. Die logistische Regression ist weniger genau, dafür vollständig nachvollziehbar: Jedes Merkmal hat ein Gewicht, einen p-Wert und eine Odds Ratio.

**Weitere Erkenntnisse:**
- Für einen Hit sprechen vor allem Tanzbarkeit (Odds Ratio 1,8) und Lautstärke, gegen einen Hit ein hoher Instrumentalanteil (Odds Ratio 0,36). 14 von 15 Merkmalen sind signifikant, McFadden Pseudo-R² = 0,24.
- Hits wurden seit den 1960ern deutlich weniger akustisch (0,54 → 0,16) und weniger fröhlich (0,66 → 0,49).
- Zeitreise: Ein Modell, das nur mit Songs von 1960–2009 trainiert wurde, erkennt die Hits der 2010er zu 74,2 %, ein Modell mit 2010er-Daten zu 79,3 %. Der Hit-Geschmack hat sich verändert.

## Daten

- **Hit Predictor Dataset:** Ansari, F. (2020). *The Spotify Audio Features Hit Predictor Dataset (1960–2019).* 4TU.ResearchData. https://doi.org/10.4121/uuid:d77e74b0-66bc-47ac-8b25-5796d3084478
  41'106 Songs aus sechs Jahrzehnten (40'560 nach Entfernen doppelter Einträge), je zur Hälfte Hits und Flops, mit 15 Spotify-Kennzahlen pro Song. Liegt in `data/`.
- **Hörproben:** Für eine Stichprobe von 1000 Hits und 1000 Flops wurde über die öffentliche Deezer-API die 30-Sekunden-Hörprobe geladen und in ein Mel-Spektrogramm (128 Mel-Bänder × 30 s) umgerechnet.
  Die MP3-Dateien und Spektrogramme sind aus urheberrechtlichen Gründen bzw. wegen ihrer Grösse **nicht** im Repository. Sie lassen sich mit dem Skript neu erzeugen (siehe unten).

## Aufbau des Repositorys

```
hit-or-flop/
├── data/                         Hit Predictor Dataset (6 CSV-Dateien) + songs_mit_audio.csv
├── notebooks/
│   └── hit_oder_flop.ipynb       Hauptnotebook: Daten, Modelle, Vergleich, Experimente, Fazit
├── 01_audio_herunterladen.py     Lädt die Hörproben und berechnet die Mel-Spektrogramme
├── 02_spektrogramme_packen.py    Packt alle Spektrogramme in eine Datei (für den GPUHub)
├── requirements.txt              Benötigte Python-Pakete
└── README.md
```

Nicht im Repository (siehe `.gitignore`): `audio/` (MP3-Hörproben), `spektrogramme/` (rund 660 MB) und `spektrogramme.npz` (rund 125 MB).

## Reproduzieren

```bash
pip install -r requirements.txt

# 1. Hörproben laden und Mel-Spektrogramme berechnen (ca. 1 Stunde)
python 01_audio_herunterladen.py

# 2. Optional, für das Training auf einem Server: Spektrogramme packen
python 02_spektrogramme_packen.py

# 3. Notebook ausführen (trainiert wurde auf dem GPUHub der HSLU)
jupyter notebook notebooks/hit_oder_flop.ipynb
```

Alle Zufallszahlen sind mit `SEED = 42` fixiert. Weil Deezer seine Auswahl an Hörproben ändern kann, können die Ergebnisse bei einem neuen Download leicht abweichen.

## Methodik

- **Faire Aufteilung:** Training 70 %, Validierung 15 %, Test 15 %, aufgeteilt **nach Künstler**. Kein Künstler kommt in Training und Test vor, damit die Modelle allgemeine Hit-Merkmale lernen und nicht den Klang einzelner Stars.
- **Gleiche Testdaten für alle Modelle**, damit der Vergleich fair ist.
- **Baselines:** Raten (50 %) und logistische Regression, geschätzt mit **statsmodels** (`GLM`, Binomial) inkl. Summary, p-Werten, Odds Ratios und McFadden Pseudo-R².
- **FFNN:** 2 versteckte Schichten (32, 16 Neuronen), Dropout, Early Stopping.
- **CNN:** 4 Faltungsblöcke (16–64 Filter), **Global Average Pooling** statt Flatten + Dense, Dropout, Early Stopping. Grund: Mit Flatten + Dense(64) hätte das Netz 715'713 statt 60'289 Parameter, zu viel für 1392 Trainingssongs. Preis: Das Netz weiss nur noch, wie stark ein Muster vorkommt, nicht wann und in welcher Tonhöhe.
- **Messgrössen:** Accuracy mit 95%-Vertrauensintervall, ROC-AUC, Konfusionsmatrix.
- **Experimente:** Gewichte der logistischen Regression («Was macht einen Hit aus?») und Zeitreise (Training 1960–2009, Test 2010er).

## Grenzen

- Bekanntheit, Marketing und Zufall bestimmen den Erfolg stark mit, stehen aber nicht in den Daten.
- Die 50:50-Verteilung ist künstlich; in der Realität sind Hits viel seltener.
- Für Flops findet Deezer seltener eine Hörprobe, die Flop-Stichprobe ist daher eher «bekannter».
- 2000 Songs sind für ein CNN wenig.
- «Hit» heisst hier US-Charts. Viele Flops sind Songs aus anderen Ländern und Genres. Das CNN hat daher möglicherweise teilweise gelernt, wie US-Pop klingt, und nicht nur, was einen Hit ausmacht.

## Quellen

- Ansari, F. (2020). *The Spotify Audio Features Hit Predictor Dataset (1960–2019).* 4TU.ResearchData.
- Middlebrook, K. & Sheik, K. (2019). *Song Hit Prediction: Predicting Billboard Hits Using Spotify Data.* arXiv:1908.08609
- Yang, L.-C. et al. (2017). *Revisiting the problem of audio-based hit song prediction using convolutional neural networks.* ICASSP. arXiv:1704.01280
- McFadden, D. (1979). Quantitative methods for analysing travel behaviour of individuals: some recent developments. In D. Hensher & P. Stopher (Hrsg.), *Behavioural Travel Modelling*, 279–318.
- Seabold, S. & Perktold, J. (2010). *statsmodels: Econometric and statistical modeling with Python.* SciPy Conference.
- Lin, M., Chen, Q. & Yan, S. (2014). *Network In Network.* ICLR. arXiv:1312.4400
- Deezer API: https://developers.deezer.com
- McFee, B. et al. *librosa: Audio and Music Signal Analysis in Python.* https://librosa.org
