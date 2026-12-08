"""microWakeWord-Training ohne Notebook (für GitHub Actions, CPU).

Nach dem Colab-Notebook von pafernanr/custom-microwakeword-training-colab, Zellen als Schritte.
Aufruf: python train.py <schritt> ...   Schritte: setup, voices, test, samples, augment, features,
negatives, config, train, export. Ohne Schritt laufen alle der Reihe nach.
Arbeitsverzeichnis: ./work (Zwischenstände), Ergebnis: ./out
"""
import glob, json, os, shutil, subprocess, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
OUT = ROOT / "out"
CFG = json.loads((ROOT / os.environ.get("KONFIG", "config.json")).read_text(encoding="utf-8"))
MWW = WORK / "microWakeWord"
PSG = WORK / "piper-sample-generator"


def sh(*cmd, cwd=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)


def download(url, dst):
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    sh("wget", "-q", "-O", dst, url)
    return dst


def step_setup():
    """Zelle 2 + 3: Abhängigkeiten und Patch der Stride-Prüfung."""
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    sh(*pip, "datasets==2.21.0")
    sh(*pip, "git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f")
    if not MWW.exists():
        sh("git", "clone", "--depth", "1", "https://github.com/kahrendt/microWakeWord", MWW)
    utils = MWW / "microwakeword" / "utils.py"
    code = utils.read_text()
    old = "            assert spectrogram.shape[0] % stride == 0"
    if old in code:
        utils.write_text(code.replace(old, "            remainder = spectrogram.shape[0] % stride\n"
                                           "            if remainder != 0:\n"
                                           "                spectrogram = spectrogram[:spectrogram.shape[0] - remainder]"))
        print("utils.py gepatcht")
    sh(*pip, "-e", MWW)
    sh(*pip, "piper-tts", "soundfile", "pydub", "librosa", "pyyaml")
    # TensorFlow >= 2.20 bringt TensorBoard nicht mehr mit; das Training schreibt aber tf.summary-Werte
    sh(*pip, "tensorboard")
    if not PSG.exists():
        sh("git", "clone", "--depth", "1", "https://github.com/rhasspy/piper-sample-generator", PSG)
    sh(*pip, "torch", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cpu")
    sh(*pip, "piper-phonemize-cross==1.2.1")
    sh(*pip, "datasets==2.21.0")   # falls ein anderes Paket eine neuere Version gezogen hat


def voices():
    path = download("https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json", WORK / "voices.json")
    allv = json.loads(path.read_text(encoding="utf-8"))
    lang, quality = CFG["LANGUAGE"], CFG["VOICE_QUALITY"]
    out = {}
    for key, info in sorted(allv.items()):
        if key.startswith(lang + "-") and info.get("quality") == quality:
            speaker = key[len(lang) + 1:].rsplit("-", 1)[0]
            out[key] = (f"https://huggingface.co/rhasspy/piper-voices/resolve/main/"
                        f"{lang.split('_')[0]}/{lang}/{speaker}/{quality}/{key}.onnx")
    if not out:
        raise SystemExit(f"Keine Piper-Stimmen für {lang}/{quality}")
    return out


def step_voices():
    """Zelle 4: Stimmen laden."""
    v = voices()
    print("Stimmen:", list(v))
    for name, url in v.items():
        download(url, WORK / "voices" / f"{name}.onnx")
        download(url + ".json", WORK / "voices" / f"{name}.onnx.json")


def generate(text, model, n, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sh(sys.executable, "-m", "piper_sample_generator", text, "--model", model,
       "--max-samples", n, "--batch-size", min(n, 50), "--output-dir", out_dir, cwd=PSG)


def step_test():
    """Zelle 5: je Schreibweise und Stimme eine Hörprobe nach out/hoerproben."""
    for name in voices():
        for i, word in enumerate(CFG["VARIANTS"]):
            tmp = WORK / "test" / f"{i}_{name}"
            generate(word, WORK / "voices" / f"{name}.onnx", 1, tmp)
            dst = OUT / "hoerproben" / f"{i}_{word.replace(' ', '_')}__{name}.wav"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(tmp / "0.wav", dst)


def step_samples():
    """Zelle 6: Trainingsbeispiele erzeugen."""
    dst = WORK / "generated_samples"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    idx = 0
    for word in CFG["VARIANTS"]:
        for name in voices():
            tmp = WORK / "tmp_gen" / f"{word.replace(' ', '_')}__{name}"
            if tmp.exists():
                shutil.rmtree(tmp)
            generate(word, WORK / "voices" / f"{name}.onnx", CFG["SAMPLES_PER_COMBO"], tmp)
            for f in sorted(tmp.glob("*.wav")):
                f.rename(dst / f"{idx}.wav")
                idx += 1
    print("Beispiele:", idx)
    if idx == 0:
        raise SystemExit("Keine Beispiele erzeugt")
    # Deutsche Gegenbeispiele (ähnlich klingende Wörter, Alltags- und Fernsehsätze) gegen Fehlauslöser
    neg = WORK / "generated_negatives"
    if neg.exists():
        shutil.rmtree(neg)
    neg.mkdir(parents=True)
    n = 0
    for phrase in CFG.get("NEGATIVE_PHRASES", []):
        for name in voices():
            tmp = WORK / "tmp_gen" / f"neg__{abs(hash(phrase))}__{name}"
            if tmp.exists():
                shutil.rmtree(tmp)
            generate(phrase, WORK / "voices" / f"{name}.onnx", CFG.get("NEG_SAMPLES_PER_COMBO", 20), tmp)
            for f in sorted(tmp.glob("*.wav")):
                f.rename(neg / f"{n}.wav")
                n += 1
    print("Gegenbeispiele:", n)
    # Echte Aufnahmen (z. B. aus dem privaten Daten-Repo): Stille abschneiden, mehrfach übernehmen
    idx = add_real(CFG.get("REAL_POS_DIR"), dst, idx, CFG.get("REAL_POS_REPEAT", 20), "pos")
    n = add_real(CFG.get("REAL_NEG_DIR"), neg, n, CFG.get("REAL_NEG_REPEAT", 5), "neg")


def add_real(src, dst, idx, repeat, kind):
    """Echte WAV-Aufnahmen auf 16 kHz mono bringen, Stille vorn/hinten kürzen und `repeat`-mal als Beispiel ablegen."""
    if not src or not (ROOT / src).is_dir():
        return idx
    import librosa
    files = sorted((ROOT / src).glob("*.wav"))
    for f in files:
        y, _ = librosa.load(f, sr=16000, mono=True)
        t, (a, b) = librosa.effects.trim(y, top_db=30)
        a, b = max(0, a - 1600), min(len(y), b + 1600)       # 0,1 s Rand behalten
        if b - a < 4000:                                       # unter 0,25 s: leer/abgeschnitten
            continue
        for _ in range(repeat):
            write_wav(dst / f"{idx}.wav", y[a:b], 16000)
            idx += 1
    print(f"Echte Aufnahmen ({kind}): {len(files)} Dateien x {repeat}")
    return idx


def write_wav(path, data, sr):
    import numpy as np, scipy.io.wavfile
    if len(data.shape) > 1:
        data = data[:, 0]
    if sr != 16000:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    scipy.io.wavfile.write(path, 16000, (np.clip(data, -1, 1) * 32767).astype(np.int16))


def step_augment():
    """Zelle 7: Raumimpulse (MIT), AudioSet, FMA als Hintergrund."""
    import numpy as np, scipy.io.wavfile, soundfile as sf
    from datasets import Audio, load_dataset
    os.chdir(WORK)
    if not glob.glob("mit_rirs/*.wav"):
        os.makedirs("mit_rirs", exist_ok=True)
        ds = load_dataset("davidscripka/MIT_environmental_impulse_responses", split="train")
        ds = ds.cast_column("audio", Audio(decode=False))
        for i, row in enumerate(ds):
            p = row["audio"]["path"]
            if p and os.path.exists(p):
                data, sr = sf.read(p)
                write_wav(f"mit_rirs/rir_{i}.wav", data, sr)
    if not glob.glob("audioset_16k/*.wav"):
        # AudioSet liegt seit 2025 als Parquet (Audio eingebettet) statt als tar mit FLAC-Dateien
        import io, pyarrow.parquet as pq
        pqf = download("https://huggingface.co/datasets/agkphysics/AudioSet/resolve/main/data/bal_train/09.parquet",
                       "audioset/09.parquet")
        os.makedirs("audioset_16k", exist_ok=True)
        table = pq.ParquetFile(str(pqf))
        n = 0
        for batch in table.iter_batches(batch_size=64):
            rows = batch.to_pylist()
            for k, row in enumerate(rows):
                audio = next((v for v in row.values() if isinstance(v, dict) and v.get("bytes")), None)
                if not audio:
                    continue
                try:
                    data, sr = sf.read(io.BytesIO(audio["bytes"]))
                    name = Path(str(audio.get("path") or row.get("video_id") or f"as_{n}")).stem
                    write_wav(f"audioset_16k/{name}.wav", data, sr)
                    n += 1
                except Exception:
                    pass
        print("AudioSet-Clips:", n)
        if n == 0:
            raise SystemExit("Keine AudioSet-Clips gelesen (Format geändert?)")
        shutil.rmtree("audioset")
    if not glob.glob("fma_16k/*.wav"):
        download("https://huggingface.co/datasets/mchl914/fma_xsmall/resolve/main/fma_xs.zip", "fma/fma_xs.zip")
        sh("unzip", "-q", "-o", "fma_xs.zip", cwd="fma")
        from pydub import AudioSegment
        os.makedirs("fma_16k", exist_ok=True)
        for mp3 in Path("fma/fma_small").glob("**/*.mp3"):
            try:
                a = AudioSegment.from_mp3(str(mp3)).set_frame_rate(16000).set_channels(1)
                scipy.io.wavfile.write(f"fma_16k/{mp3.stem}.wav", 16000, np.array(a.get_array_of_samples(), dtype=np.int16))
            except Exception:
                pass
        shutil.rmtree("fma")
    print("Hintergrunddaten:", {d: len(glob.glob(d + "/*.wav")) for d in ("mit_rirs", "audioset_16k", "fma_16k")})


def step_features():
    """Zelle 8: Spektrogramme der Beispiele (mit Augmentierung)."""
    from microwakeword.audio.augmentation import Augmentation
    from microwakeword.audio.clips import Clips
    from microwakeword.audio.spectrograms import SpectrogramGeneration
    from mmap_ninja.ragged import RaggedMmap
    os.chdir(WORK)
    def build(src, out, repeat):
        clips = Clips(input_directory=src, file_pattern="*.wav", max_clip_duration_s=None,
                      remove_silence=False, random_split_seed=10, split_count=0.1)
        aug = Augmentation(
            augmentation_duration_s=3.2,
            augmentation_probabilities={"SevenBandParametricEQ": 0.1, "TanhDistortion": 0.1, "PitchShift": 0.1,
                                        "BandStopFilter": 0.1, "AddColorNoise": 0.1, "AddBackgroundNoise": 0.75,
                                        "Gain": 1.0, "RIR": 0.5},
            impulse_paths=["mit_rirs"], background_paths=["fma_16k", "audioset_16k"],
            background_min_snr_db=-5, background_max_snr_db=10, min_jitter_s=0.195, max_jitter_s=0.205)
        out = Path(out)
        if out.exists():
            shutil.rmtree(out)
        for split in ("training", "validation", "testing"):
            name = {"training": "train", "validation": "validation", "testing": "test"}[split]
            spec = SpectrogramGeneration(clips=clips, augmenter=aug, slide_frames=1 if split == "testing" else 10, step_ms=10)
            (out / split).mkdir(parents=True, exist_ok=True)   # mmap_ninja >= 0.9 legt nur den letzten Ordner an
            RaggedMmap.from_generator(out_dir=str(out / split / "wakeword_mmap"),
                                      sample_generator=spec.spectrogram_generator(split=name, repeat=repeat if split == "training" else 1),
                                      batch_size=100, verbose=True)

    build("generated_samples", "generated_augmented_features", 2)
    if glob.glob("generated_negatives/*.wav"):
        build("generated_negatives", "generated_negative_features", 1)


def step_negatives():
    """Zelle 9: vorberechnete Negativbeispiele (ohne dinner_party_eval, falls nicht gewünscht)."""
    os.chdir(WORK)
    # Platz schaffen: die WAV-Beispiele stecken jetzt in den Spektrogrammen, die großen Zips brauchen den Platz
    for d in ("tmp_gen", "generated_samples", "generated_negatives"):
        shutil.rmtree(d, ignore_errors=True)
    names = ["dinner_party", "no_speech", "speech"] + (["dinner_party_eval"] if CFG["USE_DINNER_PARTY_EVAL"] else [])
    for n in names:
        if Path(f"negative_datasets/{n}").exists():
            continue
        z = download(f"https://huggingface.co/datasets/kahrendt/microwakeword/resolve/main/{n}.zip", f"negative_datasets/{n}.zip")
        sh("unzip", "-q", "-o", z.name, cwd="negative_datasets")
        z.unlink()


def step_config():
    """Zelle 10: Trainingsparameter."""
    import yaml
    feats = [
        {"features_dir": "generated_augmented_features", "sampling_weight": 2.0, "penalty_weight": 1.0, "truth": True, "truncation_strategy": "truncate_start", "type": "mmap"},
        {"features_dir": "negative_datasets/speech", "sampling_weight": 10.0, "penalty_weight": 1.0, "truth": False, "truncation_strategy": "random", "type": "mmap"},
        {"features_dir": "negative_datasets/dinner_party", "sampling_weight": 10.0, "penalty_weight": 1.0, "truth": False, "truncation_strategy": "random", "type": "mmap"},
        {"features_dir": "negative_datasets/no_speech", "sampling_weight": 5.0, "penalty_weight": 1.0, "truth": False, "truncation_strategy": "random", "type": "mmap"},
    ]
    if (WORK / "generated_negative_features").exists():
        # eigene deutsche Gegenbeispiele: Wort steht wie bei den Positiven am Ende des Ausschnitts
        feats.append({"features_dir": "generated_negative_features", "sampling_weight": CFG.get("NEG_SAMPLING_WEIGHT", 6.0),
                      "penalty_weight": CFG.get("NEG_PENALTY_WEIGHT", 2.0),
                      "truth": False, "truncation_strategy": "truncate_start", "type": "mmap"})
    if CFG["USE_DINNER_PARTY_EVAL"]:
        feats.append({"features_dir": "negative_datasets/dinner_party_eval", "sampling_weight": 1.0, "penalty_weight": 1.0, "truth": False, "truncation_strategy": "split", "type": "mmap"})
    c = {"window_step_ms": 10, "train_dir": f"trained_models/{CFG['WAKE_WORD_NAME']}", "features": feats,
         "training_steps": [CFG["TRAINING_STEPS"]], "positive_class_weight": [1], "negative_class_weight": [CFG["NEGATIVE_CLASS_WEIGHT"]],
         "learning_rates": [0.001], "batch_size": 128, "time_mask_max_size": [0], "time_mask_count": [0],
         "freq_mask_max_size": [0], "freq_mask_count": [0], "eval_step_interval": CFG["EVAL_STEP_INTERVAL"],
         "clip_duration_ms": CFG["CLIP_DURATION_MS"], "target_minimization": 0.9, "minimization_metric": None,
         "maximization_metric": "average_viable_recall"}
    (WORK / "training_parameters.yaml").write_text(yaml.dump(c))


def step_train():
    """Zelle 11: Training (MixedNet), Export als gestreamtes, quantisiertes TFLite-Modell."""
    sh(sys.executable, "-m", "microwakeword.model_train_eval", "--training_config=training_parameters.yaml",
       "--train", "1", "--restore_checkpoint", "1", "--test_tf_nonstreaming", "0", "--test_tflite_nonstreaming", "0",
       "--test_tflite_nonstreaming_quantized", "0", "--test_tflite_streaming", "0", "--test_tflite_streaming_quantized", "1",
       "--use_weights", "best_weights", "mixednet", "--pointwise_filters", "64,64,64,64", "--repeat_in_block", "1, 1, 1, 1",
       "--mixconv_kernel_sizes", "[5], [7,11], [9,15], [23]", "--residual_connection", "0,0,0,0",
       "--first_conv_filters", "32", "--first_conv_kernel_size", "5", "--stride", "3", cwd=WORK)


def step_export():
    """Zelle 12: Modell + Manifest nach out/."""
    name = CFG["WAKE_WORD_NAME"]
    found = sorted(Path(WORK / "trained_models" / name).glob("**/stream_state_internal_quant/*.tflite")) or \
        sorted(Path(WORK / "trained_models" / name).glob("**/*.tflite"))
    if not found:
        raise SystemExit("Kein .tflite gefunden")
    OUT.mkdir(exist_ok=True)
    shutil.copy(found[0], OUT / f"{name}.tflite")
    manifest = {"type": "micro", "wake_word": CFG["WAKE_WORD_TEXT"], "author": "helloKiki (GitHub Actions)",
                "website": "https://github.com/marcelherich-cmyk/helloKiki", "model": f"{name}.tflite",
                "trained_languages": [CFG["LANGUAGE"].split("_")[0]], "version": 2,
                "micro": {"probability_cutoff": CFG["PROBABILITY_CUTOFF"], "feature_step_size": 10,
                          "sliding_window_size": 5, "tensor_arena_size": 30000, "minimum_esphome_version": "2024.7.0"}}
    (OUT / f"{name}.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    for log in Path(WORK / "trained_models" / name).glob("**/*.txt"):
        shutil.copy(log, OUT / log.name)
    print("Exportiert:", found[0], "->", OUT)


STEPS = ["setup", "voices", "test", "samples", "augment", "features", "negatives", "config", "train", "export"]

if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    for s in sys.argv[1:] or STEPS:
        print(f"\n===== {s} =====", flush=True)
        os.chdir(ROOT)
        globals()[f"step_{s}"]()
