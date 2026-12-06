"""
Schritt 1: Hörproben von Deezer holen und Mel-Spektrogramme berechnen
=====================================================================

Was das Skript macht:
  1. Liest die 6 CSV-Dateien aus data/ (Hit Predictor Dataset, 1960–2019).
  2. Wählt zufällig gleich viele Hits und Flops aus, gleichmässig über die Jahrzehnte.
  3. Sucht jeden Song bei Deezer (Künstler + Titel) und prüft, ob der Treffer passt.
  4. Lädt die 30-Sekunden-Hörprobe herunter (Ordner audio/, kommt NICHT ins Repo).
  5. Berechnet daraus ein Mel-Spektrogramm (Ordner spektrogramme/).
  6. Schreibt eine Übersicht nach data/songs_mit_audio.csv.

Ausführen (im Ordner hit-or-flop):
    pip install librosa requests pandas
    python 01_audio_herunterladen.py

Dauer: rund 30–60 Minuten. Das Skript kann jederzeit abgebrochen und neu
gestartet werden: Was schon heruntergeladen ist, wird übersprungen.
"""

import re
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------- Einstellungen
SONGS_PRO_KLASSE = 1000          # 1000 Hits + 1000 Flops
ZUFALL = 42                      # gleicher Zufall = gleiche Auswahl bei jedem Lauf
SAMPLE_RATE = 22050              # Abtastrate für librosa
N_MELS = 128                     # Anzahl Mel-Bänder (Höhe des Bildes)
HOP = 1024                       # Schrittweite: 30 s ergeben rund 646 Zeitschritte (Breite)
PAUSE = 0.15                     # Sekunden Pause pro Anfrage (Deezer erlaubt ca. 50 pro 5 s)

DATA = Path("data")
AUDIO = Path("audio")
SPEKTRO = Path("spektrogramme")
AUDIO.mkdir(exist_ok=True)
SPEKTRO.mkdir(exist_ok=True)


# ---------------------------------------------------------------- 1. Daten laden
def daten_laden():
    teile = []
    for j in ["60s", "70s", "80s", "90s", "00s", "10s"]:
        df = pd.read_csv(DATA / f"dataset-of-{j}.csv")
        df["jahrzehnt"] = j
        teile.append(df)
    songs = pd.concat(teile, ignore_index=True)
    songs = songs.drop_duplicates(subset="uri")              # gleicher Song nur einmal
    songs["id"] = songs["uri"].str.replace("spotify:track:", "", regex=False)
    return songs


# ---------------------------------------------------------------- 2. Auswahl
def auswahl(songs):
    """Gleich viele Hits und Flops, gleichmässig über die 6 Jahrzehnte verteilt.
    Wir ziehen etwas mehr als nötig, weil Deezer nicht jeden Song findet."""
    pro_gruppe = int(SONGS_PRO_KLASSE / 6 * 1.4)
    teile = []
    for (jahrzehnt, target), gruppe in songs.groupby(["jahrzehnt", "target"]):
        teile.append(gruppe.sample(min(len(gruppe), pro_gruppe), random_state=ZUFALL))
    stichprobe = pd.concat(teile)
    return stichprobe.sample(frac=1, random_state=ZUFALL).reset_index(drop=True)


# ---------------------------------------------------------------- 3. Deezer-Suche
def einfach(text):
    """Kleinbuchstaben, ohne Klammern, ohne Sonderzeichen: 'Don't Stop (Remastered)' -> 'dont stop'"""
    text = str(text).lower()
    text = re.sub(r"\(.*?\)|\[.*?\]", "", text)               # (Remastered), [Live] ...
    text = text.split(" - ")[0]                                # 'Song - 2011 Remaster'
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return " ".join(text.split())


def erster_kuenstler(artist):
    """'Simon & Garfunkel' bleibt, aber 'Drake Featuring Rihanna' -> 'drake'"""
    return einfach(re.split(r" featuring | feat\.? | ft\.? ", str(artist).lower())[0])


def deezer_suchen(track, artist):
    """Gibt (deezer_id, preview_link) des passenden Treffers zurück, sonst (None, None)."""
    titel, kuenstler = einfach(track), erster_kuenstler(artist)
    for q in [f'artist:"{kuenstler}" track:"{titel}"', f"{kuenstler} {titel}"]:
        try:
            antwort = requests.get("https://api.deezer.com/search", params={"q": q}, timeout=15).json()
        except Exception:
            return None, None
        time.sleep(PAUSE)
        for treffer in antwort.get("data", []):
            k = einfach(treffer["artist"]["name"])
            t = einfach(treffer["title"])
            kuenstler_passt = kuenstler in k or k in kuenstler
            titel_passt = titel == t or titel in t or t in titel
            if kuenstler_passt and titel_passt and treffer.get("preview"):
                return treffer["id"], treffer["preview"]
    return None, None


# ---------------------------------------------------------------- 4. + 5. Download und Spektrogramm
def mel_spektrogramm(mp3_pfad):
    signal, _ = librosa.load(mp3_pfad, sr=SAMPLE_RATE, mono=True, duration=30)
    signal = np.pad(signal, (0, max(0, SAMPLE_RATE * 30 - len(signal))))   # kürzere auf 30 s auffüllen
    mel = librosa.feature.melspectrogram(y=signal, sr=SAMPLE_RATE, n_mels=N_MELS, hop_length=HOP)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)          # in Dezibel, wie das Ohr hört


def main():
    songs = daten_laden()
    kandidaten = auswahl(songs)
    print(f"{len(songs)} Songs geladen, {len(kandidaten)} Kandidaten ausgewählt.")

    liste_pfad = DATA / "songs_mit_audio.csv"
    fertig = pd.read_csv(liste_pfad) if liste_pfad.exists() else pd.DataFrame()
    schon_geprueft = set(fertig["id"]) if len(fertig) else set()
    zeilen = fertig.to_dict("records") if len(fertig) else []

    anzahl = {0: 0, 1: 0}
    for z in zeilen:
        if z["audio_ok"]:
            anzahl[z["target"]] += 1

    for i, song in kandidaten.iterrows():
        if anzahl[0] >= SONGS_PRO_KLASSE and anzahl[1] >= SONGS_PRO_KLASSE:
            break
        if song["id"] in schon_geprueft or anzahl[song["target"]] >= SONGS_PRO_KLASSE:
            continue

        deezer_id, preview = deezer_suchen(song["track"], song["artist"])
        ok = False
        if preview:
            mp3 = AUDIO / f"{song['id']}.mp3"
            npy = SPEKTRO / f"{song['id']}.npy"
            try:
                mp3.write_bytes(requests.get(preview, timeout=30).content)
                np.save(npy, mel_spektrogramm(mp3))
                ok = True
                anzahl[song["target"]] += 1
            except Exception as fehler:
                print("  Fehler bei", song["track"], "->", fehler)

        zeilen.append({**song.to_dict(), "deezer_id": deezer_id, "audio_ok": ok})
        if len(zeilen) % 25 == 0:                              # Zwischenstand speichern
            pd.DataFrame(zeilen).to_csv(liste_pfad, index=False)
            print(f"  {len(zeilen)} geprüft | Hits: {anzahl[1]} | Flops: {anzahl[0]}")

    pd.DataFrame(zeilen).to_csv(liste_pfad, index=False)
    gefunden = pd.DataFrame(zeilen)
    print("\nFertig.")
    print(f"Geprüft: {len(gefunden)} | gefunden: {gefunden['audio_ok'].mean():.0%}")
    print(f"Hits mit Audio: {anzahl[1]} | Flops mit Audio: {anzahl[0]}")


if __name__ == "__main__":
    main()
