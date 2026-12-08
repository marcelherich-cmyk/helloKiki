# Hallo Kiki

Eigenes Aktivierungswort „Hallo Kiki“ für den Home Assistant Voice PE (microWakeWord).
Das Training läuft auf GitHub Actions (CPU, mehrere Stunden), nach dem Colab-Notebook von
[pafernanr/custom-microwakeword-training-colab](https://github.com/pafernanr/custom-microwakeword-training-colab).

- Einstellungen: `config.json` (Schreibweisen in `VARIANTS`, Sprache, Trainingsschritte)
- Gegen Fehlauslöser: `NEGATIVE_PHRASES` werden mit allen Stimmen als deutsche Gegenbeispiele erzeugt
  (`NEG_SAMPLES_PER_COMBO` je Satz und Stimme)
- Starten: Änderung an `config.json` pushen oder unter **Actions → Hallo Kiki trainieren → Run workflow**
  - `hoerproben`: nur eine Aufnahme je Schreibweise und Stimme erzeugen (Artefakt „hoerproben“) zum Anhören
  - `training`: komplettes Modell
- Mehrere Varianten: jede Datei in der Matrix des Workflows (`config.json`, `config-v1.json`) wird parallel trainiert;
  der Release-Name steht in `RELEASE` (z. B. **modell-v1**, **modell-v3**). Release **modell** = Variante v2.
- Ergebnis: Release mit `hallo_kiki.tflite` und `hallo_kiki.json`

Einbinden in ESPHome (Voice PE):

```yaml
micro_wake_word:
  models:
    - model: https://github.com/marcelherich-cmyk/helloKiki/releases/download/modell/hallo_kiki.json
```

Gepflegt vom Pi (Remote `gh-hellokiki`). Das Training läuft auf GitHub-Runnern, der Pi holt das fertige Modell aus dem Release.
