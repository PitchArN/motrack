import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:pose_estimation/helper/pose_painter.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;

void logBox(String title, dynamic value) {
  debugPrint('🟢 $title: $value');
}

void logError(String title, dynamic value) {
  debugPrint('🔴 $title: $value');
}

class PoseCameraScreen extends StatefulWidget {
  final CameraController? cameraController;

  const PoseCameraScreen({
    super.key,
    this.cameraController,
  });

  @override
  State<PoseCameraScreen> createState() => _PoseCameraScreenState();
}

class _PoseCameraScreenState extends State<PoseCameraScreen> {
  Interpreter? _poseDetector;
  Interpreter? _poseLandmark;

  bool _isDetecting = false;
  List<List<double>> landmarks = [];

  @override
  void initState() {
    super.initState();
    _loadModels();
    widget.cameraController?.startImageStream(_processCameraImage);
  }

  void debugDetector() {
    print(_poseDetector!.getOutputTensors());
  }

  // ---------------- MODELS ----------------

  Future<void> _loadModels() async {
    _poseDetector = await Interpreter.fromAsset(
      'assets/pose_detection.tflite',
      options: InterpreterOptions()..threads = 4,
    );

    _poseLandmark = await Interpreter.fromAsset(
      'assets/pose_landmark_lite.tflite',
      options: InterpreterOptions()..threads = 4,
    );
    logBox('PoseDetector outputs', _poseDetector!.getOutputTensors());
    logBox('PoseLandmark outputs', _poseLandmark!.getOutputTensors());
  }

  // ---------------- CAMERA STREAM ----------------

  void _processCameraImage(CameraImage image) async {
    if (_isDetecting) return;
    _isDetecting = true;

    try {
      final img.Image rgb = img.copyRotate(
        _convertYUV420(image),
        angle: 90,
      );

      final detection = _runPoseDetection(rgb);
      if (detection == null) {
        _isDetecting = false;
        return;
      }

      final cropped = _cropROI(
        rgb,
        detection[0],
        detection[1],
        detection[2],
        detection[3],
      );

      final result = _runPoseLandmark(cropped);

      setState(() {
        print(landmarks);
        landmarks = result;
      });
    } catch (e) {
      debugPrint(e.toString());
    }

    _isDetecting = false;
  }

  // ---------------- IMAGE ----------------

  img.Image _convertYUV420(CameraImage image) {
    final img.Image out = img.Image(width: image.width, height: image.height);

    final y = image.planes[0].bytes;
    final u = image.planes[1].bytes;
    final v = image.planes[2].bytes;

    final uvRowStride = image.planes[1].bytesPerRow;
    final uvPixelStride = image.planes[1].bytesPerPixel!;

    for (int h = 0; h < image.height; h++) {
      for (int w = 0; w < image.width; w++) {
        final yp = y[h * image.width + w];
        final uvIndex = (h ~/ 2) * uvRowStride + (w ~/ 2) * uvPixelStride;
        final up = u[uvIndex];
        final vp = v[uvIndex];

        int r = (yp + 1.402 * (vp - 128)).round();
        int g = (yp - 0.344 * (up - 128) - 0.714 * (vp - 128)).round();
        int b = (yp + 1.772 * (up - 128)).round();

        out.setPixelRgb(
          w,
          h,
          r.clamp(0, 255),
          g.clamp(0, 255),
          b.clamp(0, 255),
        );
      }
    }
    return out;
  }

  // ---------------- INFERENCE ----------------

  List<double>? _runPoseDetection(img.Image image) {
    final resized = img.copyResize(image, width: 224, height: 224);

    final input = List.generate(
      1,
      (_) => List.generate(
        224,
        (_) => List.generate(224, (_) => List.filled(3, 0.0)),
      ),
    );

    for (int y = 0; y < 224; y++) {
      for (int x = 0; x < 224; x++) {
        final p = resized.getPixel(x, y);
        input[0][y][x][0] = p.r / 255.0;
        input[0][y][x][1] = p.g / 255.0;
        input[0][y][x][2] = p.b / 255.0;
      }
    }

    // ✅ REAL MediaPipe outputs
    final boxes = List.generate(
        1, (_) => List.generate(2254, (_) => List.filled(4, 0.0)));
    final scores = List.generate(1, (_) => List.filled(2254, 0.0));

    final outputs = {
      0: boxes,
      1: scores,
    };

    _poseDetector!.runForMultipleInputs([input], outputs);

    int bestIndex = -1;
    double bestScore = 0.0;

    for (int i = 0; i < scores[0].length; i++) {
      if (scores[0][i] > bestScore) {
        bestScore = scores[0][i];
        bestIndex = i;
      }
    }

    logBox('Best detection score', bestScore);

    if (bestIndex == -1 || bestScore < 0.5) {
      logError('No valid person detected', bestScore);
      return null;
    }

    final box = boxes[0][bestIndex];
    logBox('Selected box [cx,cy,w,h]', box);

    return box;
  }

  img.Image _cropROI(
    img.Image image,
    double cx,
    double cy,
    double w,
    double h,
  ) {
    final x = ((cx - w / 2) * image.width).clamp(0, image.width - 1).toInt();
    final y = ((cy - h / 2) * image.height).clamp(0, image.height - 1).toInt();

    final cw = (w * image.width).clamp(1, image.width - x).toInt();
    final ch = (h * image.height).clamp(1, image.height - y).toInt();

    logBox('ROI crop', 'x=$x y=$y w=$cw h=$ch');

    return img.copyCrop(image, x: x, y: y, width: cw, height: ch);
  }

  List<List<double>> _runPoseLandmark(img.Image image) {
    final resized = img.copyResize(image, width: 256, height: 256);

    final input = List.generate(
      1,
      (_) => List.generate(
        256,
        (_) => List.generate(256, (_) => List.filled(3, 0.0)),
      ),
    );

    for (int y = 0; y < 256; y++) {
      for (int x = 0; x < 256; x++) {
        final p = resized.getPixel(x, y);
        input[0][y][x][0] = p.r / 255.0;
        input[0][y][x][1] = p.g / 255.0;
        input[0][y][x][2] = p.b / 255.0;
      }
    }

    final output = List.generate(
      1,
      (_) => List.generate(33, (_) => List.filled(4, 0.0)),
    );
    logBox('Landmark[0]', output[0][0]);

    _poseLandmark!.run(input, output);
    return output[0];
  }

  // ---------------- UI ----------------

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Stack(
        fit: StackFit.loose,
        children: [
          CameraPreview(widget.cameraController!),
          CustomPaint(
            painter: PosePainter(
              landmarks: landmarks,
              imageSize: Size(
                widget.cameraController!.value.previewSize!.height,
                widget.cameraController!.value.previewSize!.width,
              ),
            ),
          ),
          Positioned(
            bottom: 20,
            left: 20,
            child: Text(
              'Landmarks: ${landmarks.length}',
              style: const TextStyle(
                color: Colors.green,
                fontSize: 18,
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
        ],
      ),
    );
  }

  @override
  void dispose() {
    widget.cameraController?.stopImageStream();
    _poseDetector?.close();
    _poseLandmark?.close();
    super.dispose();
  }
}
