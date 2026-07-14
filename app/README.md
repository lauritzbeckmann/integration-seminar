# Malaria Scanner – minimale Flutter/Android-App

On-Device-Pipeline: Galerie-Bild → Segmentierung (Boxen) → pro Zelle Diagnose → Parasitämie-%.
Bewusst minimal: nur Bounding-Boxen (keine Pixelmasken), FP32-Modelle, einfache UI.

## 1. Projekt anlegen
```bash
flutter create malaria_scanner
cd malaria_scanner
# dann pubspec.yaml und lib/main.dart aus diesem Ordner ersetzen
flutter pub get
```

## 2. Modelle als TFLite exportieren (FP32!)
Auf Kaggle/lokal, aus deinen trainierten Modellen:
```python
from ultralytics import YOLO
# Segmentierung: FP32 (einfacheres Postprocessing als INT8)
YOLO('runs/distill/weights/best.pt').export(format='tflite', imgsz=640, int8=False)
# -> erzeugt best_float32.tflite
```
Das Diagnose-FP32-TFLite hast du bereits: `diagnosis_fp32.tflite` (aus train_diagnosis.py).

Beide Dateien nach `assets/models/` kopieren und umbenennen:
```
assets/models/segmentation.tflite   <- best_float32.tflite
assets/models/diagnosis.tflite      <- diagnosis_fp32.tflite
```

## 3. WICHTIG – Output-Struktur prüfen (Output-Check)
Der Dart-Code nimmt an: Seg-Output-Shape (1, 37, 8400), Reihenfolge
[cx,cy,w,h,score,...coeffs], Pixel-Koordinaten. Das ist versionsabhängig.
Prüfe es EINMAL mit deinem exportierten Modell:
```python
import tensorflow as tf
it = tf.lite.Interpreter('best_float32.tflite'); it.allocate_tensors()
for d in it.get_output_details():
    print(d['name'], d['shape'], d['dtype'])
```
- Kommt **eine** Shape wie `(1, 37, 8400)` → passt zum Code.
- Kommt `(1, 8400, 37)` → Achsen im Code vertauscht lesen.
- Kommen **zwei** Outputs (Detection + Prototype-Masken `(1,160,160,32)`)
  → nur den Detection-Output nutzen; `run` ggf. durch
  `runForMultipleInputs` mit beiden Puffern ersetzen.
- Sind die Box-Werte < 1.0 → Koordinaten sind normalisiert, dann im Code
  `* kSegInputSize` vor dem Zurückskalieren ergänzen.

Die im Code mit `(!)` markierten Stellen sind genau diese Anpassungspunkte.

## 4. Android-Berechtigungen
`android/app/src/main/AndroidManifest.xml` – für Galerie-Zugriff meist nichts
Extra nötig (image_picker regelt das ab Android 13 über den Photo Picker).
Falls doch: `READ_MEDIA_IMAGES` ergänzen.

## 5. Bauen & starten
```bash
flutter run   # Gerät/Emulator angeschlossen
```

## Ehrliche Grenzen dieser Minimallösung
- **Nicht getestet/kompiliert**: Dieses Gerüst wurde gegen die bekannten APIs
  geschrieben, aber nicht auf einem Gerät verifiziert. Rechne mit kleinen
  Anpassungen (Paketversionen, Output-Achsen).
- **Boxen statt Masken**: Die „segmentierte Ansicht" sind Rechtecke, keine
  pixelgenauen Konturen. Für echte Masken müsste das Prototype-Masken-
  Postprocessing in Dart ergänzt werden (deutlich mehr Aufwand).
- **Einfaches Resize** statt Letterbox: leichte Verzerrung, minimal schlechtere
  Segmentierung. Für den Prototyp vertretbar.
- **Domain-Gap** bleibt bestehen (Diagnose-CNN auf NIH trainiert): die Prozent-
  zahl ist ein Demowert, keine klinische Aussage.
- **Performance**: FP32-Seg-Modell (~13 MB) läuft auf CPU; für flüssige
  Nutzung ggf. GPU-Delegate/NNAPI in tflite_flutter aktivieren.
