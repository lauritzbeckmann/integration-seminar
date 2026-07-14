// main.dart
// ============================================================================
// Minimale On-Device-Pipeline (Android):
//   Galerie-Bild  ->  Segmentierung (YOLOv8n-seg, nur Boxen)  ->  Overlay
//                 ->  pro Zelle: Crop -> Diagnose-CNN -> parasitiert?  ->  %
//
// Bewusste Vereinfachungen fuer die Minimalloesung:
//   - Es werden nur Bounding-Boxen genutzt, KEINE Pixelmasken (spart das
//     aufwaendige Prototype-Masken-Postprocessing in Dart).
//   - FP32-TFLite-Modelle (float rein/raus), keine INT8-Dequantisierung.
//   - Einfaches Resize auf 640x640 (leichte Verzerrung; Letterbox waere
//     genauer, aber mehr Code).
//
// WICHTIG - vor dem ersten Lauf pruefen (siehe README, "Output-Check"):
//   Die Output-Tensor-Struktur des exportierten YOLO-seg TFLite haengt von
//   Ultralytics-Version und Export-Flags ab. Die Annahmen hier:
//     * Detection-Output Shape (1, 4+1+32, 8400) = (1, 37, 8400) bei nc=1
//     * Reihenfolge pro Anchor: [cx, cy, w, h, class_score, ...32 coeffs]
//     * Koordinaten in Pixeln des 640er-Inputs (NICHT normalisiert)
//   Weichen diese ab, die mit (!) markierten Stellen anpassen.
// ============================================================================

import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

void main() => runApp(const MalariaApp());

class MalariaApp extends StatelessWidget {
  const MalariaApp({super.key});
  @override
  Widget build(BuildContext context) =>
      const MaterialApp(home: ScannerPage());
}

// ---- Konfiguration (an dein Modell anpassen) --------------------------------
const int kSegInputSize = 640; // Segmentierungs-Eingabegroesse
const int kDiagInputSize = 64; // Diagnose-Eingabegroesse (= --img-size beim Training)
const double kConfThreshold = 0.25; // Konfidenz-Schwelle Segmentierung
const double kNmsIouThreshold = 0.45; // IoU-Schwelle fuer NMS
const double kDiagThreshold = 0.5; // >= 0.5 => parasitiert
const int kNumAnchors = 8400; // (!) Anzahl Anchor-Boxen im Seg-Output
const int kSegChannels = 37; // (!) 4 + nc(=1) + 32 ; bei anderem nc anpassen

class ScannerPage extends StatefulWidget {
  const ScannerPage({super.key});
  @override
  State<ScannerPage> createState() => _ScannerPageState();
}

class _ScannerPageState extends State<ScannerPage> {
  Interpreter? _seg;
  Interpreter? _diag;
  Uint8List? _overlayPng; // segmentiertes Bild (mit Boxen) als PNG-Bytes
  String? _diagnosisText; // aufzublendendes Ergebnis
  bool _busy = false;
  bool _showDiagnosis = false;

  @override
  void initState() {
    super.initState();
    _loadModels();
  }

  Future<void> _loadModels() async {
    _seg = await Interpreter.fromAsset('assets/models/segmentation.tflite');
    _diag = await Interpreter.fromAsset('assets/models/diagnosis.tflite');
    setState(() {});
  }

  // --- Hauptablauf: Bild waehlen und komplette Pipeline durchlaufen ----------
  Future<void> _pickAndRun() async {
    final picked =
        await ImagePicker().pickImage(source: ImageSource.gallery);
    if (picked == null) return;

    setState(() {
      _busy = true;
      _showDiagnosis = false;
      _overlayPng = null;
      _diagnosisText = null;
    });

    final bytes = await picked.readAsBytes();
    final original = img.decodeImage(bytes);
    if (original == null || _seg == null || _diag == null) {
      setState(() => _busy = false);
      return;
    }

    // 1) Segmentierung -> Liste von Boxen (in Originalbild-Koordinaten)
    final boxes = _runSegmentation(original);

    // 2) Overlay zeichnen (Boxen zunaechst neutral)
    final annotated = img.Image.from(original);
    for (final b in boxes) {
      img.drawRect(annotated,
          x1: b.left.toInt(),
          y1: b.top.toInt(),
          x2: b.right.toInt(),
          y2: b.bottom.toInt(),
          color: img.ColorRgb8(0, 180, 255),
          thickness: 2);
    }

    // 3) Pro Box: Crop -> Diagnose
    int infected = 0;
    for (final b in boxes) {
      final score = _runDiagnosis(original, b);
      final isInfected = score >= kDiagThreshold;
      if (isInfected) infected++;
      // parasitierte Zellen rot ueberzeichnen
      if (isInfected) {
        img.drawRect(annotated,
            x1: b.left.toInt(),
            y1: b.top.toInt(),
            x2: b.right.toInt(),
            y2: b.bottom.toInt(),
            color: img.ColorRgb8(255, 0, 0),
            thickness: 3);
      }
    }

    final total = boxes.length;
    final pct = total == 0 ? 0.0 : 100.0 * infected / total;
    final overlayPng = Uint8List.fromList(img.encodePng(annotated));

    // 4) erst segmentiertes Bild zeigen, dann Diagnose aufblenden
    setState(() {
      _overlayPng = overlayPng;
      _diagnosisText = total == 0
          ? 'No cells detected.'
          : '$total cells detected\n'
              '$infected parasitized\n'
              'Parasitemia: ${pct.toStringAsFixed(1)} %';
      _busy = false;
    });
    await Future.delayed(const Duration(milliseconds: 600));
    setState(() => _showDiagnosis = true);
  }

  // --- Segmentierung: Preprocess -> Inferenz -> Boxen ------------------------
  // (!) Output-Check (11.07.2026) ergab fuer dieses Modell:
  //   - Input NCHW (1,3,640,640), nicht NHWC.
  //   - Zwei Outputs: (1,37,8400) Detection + (1,32,160,160) Prototype-Masken
  //     (werden hier nicht genutzt, muessen aber als Puffer abgeholt werden).
  //   - Box-Koordinaten normalisiert (0..1) -> * kSegInputSize vor dem Rescale.
  List<_Box> _runSegmentation(img.Image original) {
    // Preprocess: resize auf 640x640, normalisieren auf [0,1], NCHW float32
    final resized = img.copyResize(original,
        width: kSegInputSize, height: kSegInputSize);
    final rPlane = List.generate(
        kSegInputSize,
        (y) => List.generate(
            kSegInputSize, (x) => resized.getPixel(x, y).rNormalized));
    final gPlane = List.generate(
        kSegInputSize,
        (y) => List.generate(
            kSegInputSize, (x) => resized.getPixel(x, y).gNormalized));
    final bPlane = List.generate(
        kSegInputSize,
        (y) => List.generate(
            kSegInputSize, (x) => resized.getPixel(x, y).bNormalized));
    final input = [
      [rPlane, gPlane, bPlane]
    ];

    // Output-Puffer: Output 0 = Detection (1,37,8400), Output 1 = Prototype-
    // Masken (1,32,160,160) - wird nicht ausgewertet, aber die Runtime
    // verlangt einen passenden Puffer fuer JEDEN Output-Tensor.
    final detOutput = List.generate(
        1,
        (_) => List.generate(
            kSegChannels, (_) => List.filled(kNumAnchors, 0.0)));
    const kProtoChannels = 32, kProtoSize = 160;
    final protoOutput = List.generate(
        1,
        (_) => List.generate(kProtoChannels,
            (_) => List.generate(kProtoSize, (_) => List.filled(kProtoSize, 0.0))));
    _seg!.runForMultipleInputs(
        [input], <int, Object>{0: detOutput, 1: protoOutput});

    // Postprocess: pro Anchor Box + Score lesen, nach Konfidenz filtern
    final o = detOutput[0]; // [37][8400]
    final candidates = <_Box>[];
    final sx = original.width / kSegInputSize;
    final sy = original.height / kSegInputSize;
    for (int i = 0; i < kNumAnchors; i++) {
      final score = o[4][i]; // (!) Kanal 4 = class_score bei nc=1
      if (score < kConfThreshold) continue;
      // (!) Koordinaten sind normalisiert (0..1) -> auf 640er-Rahmen skalieren.
      final cx = o[0][i] * kSegInputSize;
      final cy = o[1][i] * kSegInputSize;
      final w = o[2][i] * kSegInputSize;
      final h = o[3][i] * kSegInputSize;
      // Von 640er-Koordinaten auf Originalbild zurueckskalieren
      final left = (cx - w / 2) * sx;
      final top = (cy - h / 2) * sy;
      final right = (cx + w / 2) * sx;
      final bottom = (cy + h / 2) * sy;
      candidates.add(_Box(
          left.clamp(0, original.width - 1).toDouble(),
          top.clamp(0, original.height - 1).toDouble(),
          right.clamp(0, original.width - 1).toDouble(),
          bottom.clamp(0, original.height - 1).toDouble(),
          score));
    }
    return _nms(candidates, kNmsIouThreshold);
  }

  // --- Diagnose: Crop -> Preprocess -> Inferenz -> Sigmoid-Score -------------
  double _runDiagnosis(img.Image original, _Box b) {
    final w = (b.right - b.left).toInt().clamp(1, original.width);
    final h = (b.bottom - b.top).toInt().clamp(1, original.height);
    final crop = img.copyCrop(original,
        x: b.left.toInt(), y: b.top.toInt(), width: w, height: h);
    final square = img.copyResize(crop,
        width: kDiagInputSize, height: kDiagInputSize);

    // NHWC float32 [0,1], RGB (package:image liefert RGB - passt zum Training)
    final input = List.generate(
        1,
        (_) => List.generate(
            kDiagInputSize,
            (y) => List.generate(kDiagInputSize, (x) {
                  final p = square.getPixel(x, y);
                  return [p.rNormalized, p.gNormalized, p.bNormalized];
                })));
    final output = List.generate(1, (_) => List.filled(1, 0.0));
    _diag!.run(input, output);
    return output[0][0]; // Sigmoid: P(parasitiert)
  }

  // --- Non-Max-Suppression ---------------------------------------------------
  List<_Box> _nms(List<_Box> boxes, double iouThr) {
    boxes.sort((a, b) => b.score.compareTo(a.score));
    final keep = <_Box>[];
    final removed = List<bool>.filled(boxes.length, false);
    for (int i = 0; i < boxes.length; i++) {
      if (removed[i]) continue;
      keep.add(boxes[i]);
      for (int j = i + 1; j < boxes.length; j++) {
        if (removed[j]) continue;
        if (_iou(boxes[i], boxes[j]) > iouThr) removed[j] = true;
      }
    }
    return keep;
  }

  double _iou(_Box a, _Box b) {
    final x1 = math.max(a.left, b.left);
    final y1 = math.max(a.top, b.top);
    final x2 = math.min(a.right, b.right);
    final y2 = math.min(a.bottom, b.bottom);
    final inter = math.max(0.0, x2 - x1) * math.max(0.0, y2 - y1);
    final areaA = (a.right - a.left) * (a.bottom - a.top);
    final areaB = (b.right - b.left) * (b.bottom - b.top);
    return inter / (areaA + areaB - inter + 1e-6);
  }

  @override
  Widget build(BuildContext context) {
    final ready = _seg != null && _diag != null;
    return Scaffold(
      appBar: AppBar(title: const Text('Malaria Scanner (Minimal)')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            ElevatedButton(
              onPressed: ready && !_busy ? _pickAndRun : null,
              child: Text(ready
                  ? (_busy ? 'Processing...' : 'Choose image from gallery')
                  : 'Loading models...'),
            ),
            const SizedBox(height: 16),
            if (_overlayPng != null)
              Expanded(child: Image.memory(_overlayPng!)),
            const SizedBox(height: 16),
            AnimatedOpacity(
              opacity: _showDiagnosis ? 1.0 : 0.0,
              duration: const Duration(milliseconds: 500),
              child: Text(
                _diagnosisText ?? '',
                textAlign: TextAlign.center,
                style: const TextStyle(
                    fontSize: 22, fontWeight: FontWeight.bold),
              ),
            ),
            const SizedBox(height: 12),
            const Text(
              'Developed by Hervane Ouedragogo, Lauritz Beckmann, '
              'Frederik Schäfer and Zoulkarneene Nikiema',
              textAlign: TextAlign.center,
              style: TextStyle(fontSize: 12, color: Colors.grey),
            ),
          ],
        ),
      ),
    );
  }
}

class _Box {
  final double left, top, right, bottom, score;
  _Box(this.left, this.top, this.right, this.bottom, this.score);
}
