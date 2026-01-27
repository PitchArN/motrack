import 'dart:io';
import 'dart:isolate';
import 'dart:math';
import 'dart:ui';
import 'package:camera/camera.dart';
import 'package:image/image.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

import '../image_utils.dart';
import '../models/33body_part.dart';
import '../models/33key_point.dart';
import '../models/33person.dart';

enum InferenceModelType { detection, landmark }

class Isolate33Inference {
  final ReceivePort _receivePort = ReceivePort();
  late Isolate _isolate;
  SendPort? _sendPort;

  SendPort? get sendPort => _sendPort;

  Future<void> start() async {
    _isolate = await Isolate.spawn(entryPoint, _receivePort.sendPort);
    _sendPort = await _receivePort.first;
  }

  Future<void> close() async {
    _receivePort.close();
    _isolate.kill();
  }

  // Converting the image to a matrix.
  static getImageMatrix(Image inputImage) {
    final imageMatrix = List.generate(
      inputImage.height,
      (y) => List.generate(
        inputImage.width,
        (x) {
          final pixel = inputImage.getPixel(x, y);
          // normalize -1 to 1
          return [
            (pixel.r - 127.5) / 127.5,
            (pixel.g - 127.5) / 127.5,
            (pixel.b - 127.5) / 127.5
          ];
        },
      ),
    );
    return [imageMatrix];
  }

  // Prepare output for BlazePose detection model ([1, 2254, 12])
  static Map<int, Object> prepareDetectionOutput() {
    final outputMap = <int, Object>{};
    // [1, 2254, 12] output for BlazePose detection
    outputMap[0] = List.generate(
        1, (_) => List.generate(2254, (_) => List.filled(12, 0.0)));
    return outputMap;
  }

  // Prepare output for landmark model (33 keypoints)
  static Map<int, Object> prepareLandmarkOutput() {
    final outputMap = <int, Object>{};
    // 1x1x33x3 for landmark coordinates
    outputMap[0] = List.generate(
        1,
        (_) => List.generate(
            1, (_) => List.generate(33, (_) => List.filled(3, 0.0))));
    // 1x1x1 for score
    outputMap[1] =
        List.generate(1, (_) => List.generate(1, (_) => List.filled(1, 0.0)));
    return outputMap;
  }

  static sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
  }

  // Post-process detection model outputs (17 keypoints)
  static Person postProcessDetection(
      List<List<List<List<double>>>> heatMap,
      List<List<List<List<double>>>> offsets,
      int inputImageWidth,
      int inputImageHeight,
      int originalWidth,
      int originalHeight,
      double ratio) {
    final height = heatMap[0].length;
    final width = heatMap[0][0].length;
    final numKeypoints = heatMap[0][0][0].length;

    final keypointPositions = <List<int>>[];
    for (var keypoint = 0; keypoint < numKeypoints; keypoint++) {
      var maxVal = heatMap[0][0][0][keypoint];
      var maxRow = 0;
      var maxCol = 0;
      for (var row = 0; row < height; row++) {
        for (var col = 0; col < width; col++) {
          if (heatMap[0][row][col][keypoint] > maxVal) {
            maxVal = heatMap[0][row][col][keypoint];
            maxRow = row;
            maxCol = col;
          }
        }
      }
      keypointPositions.add([maxRow, maxCol]);
    }

    final xCoords = List.filled(numKeypoints, 0.0);
    final yCoords = List.filled(numKeypoints, 0.0);
    final confidenceScores = List.filled(numKeypoints, 0.0);
    for (var idx = 0; idx < keypointPositions.length; idx++) {
      final positionY = keypointPositions[idx][0];
      final positionX = keypointPositions[idx][1];
      final inputImageCoordinateY =
          positionY / (height - 1.0) * inputImageHeight +
              offsets[0][positionY][positionX][idx];
      final double ratioHeight = originalHeight / inputImageHeight;
      yCoords[idx] = inputImageCoordinateY * ratioHeight;
      final inputImageCoordinateX =
          positionX / (width - 1.0) * inputImageWidth +
              offsets[0][positionY][positionX][idx + numKeypoints];
      final double ratioWidth = originalWidth / inputImageWidth;
      xCoords[idx] = inputImageCoordinateX * ratioWidth;
      confidenceScores[idx] = sigmoid(heatMap[0][positionY][positionX][idx]);
    }
    final keypointList = <KeyPoint>[];
    var totalScore = 0.0;
    for (var value in BodyPart.values) {
      totalScore += confidenceScores[value.index];
      keypointList.add(KeyPoint(
          bodyPart: value,
          coordinate: Offset(xCoords[value.index], yCoords[value.index]),
          score: confidenceScores[value.index]));
    }
    return Person(keyPoints: keypointList, score: totalScore / numKeypoints);
  }

  // Post-process landmark model outputs (33 keypoints)
  static Person postProcessLandmark(List<List<List<List<double>>>> landmark,
      List<List<List<double>>> score, int originalWidth, int originalHeight) {
    final keypointList = <KeyPoint>[];
    for (var i = 0; i < 33; i++) {
      final x = landmark[0][0][i][0] * originalWidth;
      final y = landmark[0][0][i][1] * originalHeight;
      final z = landmark[0][0][i][2];
      keypointList.add(KeyPoint(
        bodyPart: BodyPart.values[i],
        coordinate: Offset(x, y),
        score: score[0][0]
            [0], // All keypoints share the same score in BlazePose
      ));
    }
    return Person(keyPoints: keypointList, score: score[0][0][0]);
  }

  static void entryPoint(SendPort sendPort) async {
    final port = ReceivePort();
    sendPort.send(port.sendPort);
    await for (final InferenceModel message in port) {
      var originalImage = ImageUtils.convertCameraImage(message.cameraImage);
      if (Platform.isAndroid) {
        originalImage = copyRotate(originalImage!, angle: 90);
      }
      final inputImage = copyResize(originalImage!,
          width: message.inputShape[2], height: message.inputShape[1]);
      final inputData = getImageMatrix(inputImage);

      // Load interpreter from asset path inside the isolate
      final interpreter = await Interpreter.fromAsset(message.modelAssetPath);

      if (message.modelType == InferenceModelType.detection) {
        final outputData = prepareDetectionOutput();
        interpreter.runForMultipleInputs([inputData], outputData);
        message.responsePort.send(outputData[0]);
      } else if (message.modelType == InferenceModelType.landmark) {
        final outputData = prepareLandmarkOutput();
        interpreter.runForMultipleInputs([inputData], outputData);
        final landmark = outputData[0] as List<List<List<List<double>>>>;
        final score = outputData[1] as List<List<List<double>>>;
        final person = postProcessLandmark(
            landmark, score, originalImage.width, originalImage.height);
        message.responsePort.send(person);
      }
      interpreter.close();
    }
  }
}

class InferenceModel {
  CameraImage cameraImage;
  String modelAssetPath;
  List<int> inputShape;
  late SendPort responsePort;
  InferenceModelType modelType;

  InferenceModel(
      this.cameraImage, this.modelAssetPath, this.inputShape, this.modelType);
}
