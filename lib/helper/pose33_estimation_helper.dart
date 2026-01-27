import 'dart:isolate';

import 'package:camera/camera.dart';
import 'package:pose_estimation/models/33person.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

import 'isolate33_inference.dart';
import '../models/33body_part.dart';
import '../models/33key_point.dart';
import 'package:flutter/material.dart';

class Pose33EstimationHelper {
  late final Interpreter _poseDetectionInterpreter;
  late final Interpreter _poseLandmarkInterpreter;
  late final Tensor _detectionInputTensor;
  late final Tensor _landmarkInputTensor;
  late final Isolate33Inference _isolateInference;

  // Load both BlazePose detection and landmark models
  Future<void> _loadModels() async {
    _poseDetectionInterpreter =
        await Interpreter.fromAsset('assets/pose_detection.tflite');
    // Choose one of the landmark models: full, heavy, or lite
    _poseLandmarkInterpreter =
        await Interpreter.fromAsset('assets/pose_landmark_lite.tflite');
    _detectionInputTensor = _poseDetectionInterpreter.getInputTensors().first;
    _landmarkInputTensor = _poseLandmarkInterpreter.getInputTensors().first;
  }

  Future<void> initHelper() async {
    await _loadModels();
    _isolateInference = Isolate33Inference();
    await _isolateInference.start();
  }

  // This is a placeholder for the actual BlazePose pipeline.
  // In a real implementation, you would:
  // 1. Run pose detection to get ROI.
  // 2. Crop/transform the image to the ROI.
  // 3. Run pose landmark model on the ROI.
  // 4. Post-process the output to get Person.
  // 4. Track landmarks over time (simple tracker)
  // You can maintain a history of Person objects and smooth the keypoints.
  // For a basic tracker, store the last detected Person and apply temporal smoothing.
  Person? _lastPerson;
  double smoothing = 0.7; // 0 = no smoothing, 1 = full smoothing

  Person smoothPerson(Person current) {
    if (_lastPerson == null) {
      _lastPerson = current;
      return current;
    }
    final smoothedKeypoints = <KeyPoint>[];
    for (int i = 0; i < current.keyPoints.length; i++) {
      final prev = _lastPerson!.keyPoints[i];
      final curr = current.keyPoints[i];
      final smoothedX =
          smoothing * prev.coordinate.dx + (1 - smoothing) * curr.coordinate.dx;
      final smoothedY =
          smoothing * prev.coordinate.dy + (1 - smoothing) * curr.coordinate.dy;
      smoothedKeypoints.add(KeyPoint(
        bodyPart: curr.bodyPart,
        coordinate: Offset(smoothedX, smoothedY),
        score: curr.score,
      ));
    }
    final smoothedPerson = Person(
      keyPoints: smoothedKeypoints,
      score: current.score,
    );
    _lastPerson = smoothedPerson;
    return smoothedPerson;
  }

  Future<Person> estimatePoses(CameraImage cameraImage) async {
    print('[estimatePoses] Step 1: Running pose detection model...');
    final detectionModel = InferenceModel(
      cameraImage,
      'assets/pose_detection.tflite',
      _detectionInputTensor.shape,
      InferenceModelType.detection,
    );
    ReceivePort detectionResponsePort = ReceivePort();
    detectionModel.responsePort = detectionResponsePort.sendPort;
    print('[estimatePoses] Sending detection model to isolate...');
    _isolateInference.sendPort?.send(detectionModel);
    final detectionResult = await detectionResponsePort.first;
    print('[estimatePoses] Detection Result: $detectionResult');

    // Step 2: Extract ROI from detectionResult
    print('[estimatePoses] Step 2: Extracting ROI from detection result...');
    final roi = extractRoiFromDetection(detectionResult);
    print('[estimatePoses] ROI: $roi');
    final roiImage = cropAndTransform(cameraImage, roi);
    print('[estimatePoses] ROI Image: $roiImage');

    // Step 3: Run pose landmark model on ROI
    print('[estimatePoses] Step 3: Running pose landmark model on ROI...');
    final landmarkModel = InferenceModel(
      roiImage,
      'assets/pose_landmark_lite.tflite',
      _landmarkInputTensor.shape,
      InferenceModelType.landmark,
    );
    ReceivePort landmarkResponsePort = ReceivePort();
    landmarkModel.responsePort = landmarkResponsePort.sendPort;
    print('[estimatePoses] Sending landmark model to isolate...');
    _isolateInference.sendPort?.send(landmarkModel);
    final landmarkResult = await landmarkResponsePort.first;
    print('[estimatePoses] Landmark Result: $landmarkResult');

    Person processLandmarkResultToPerson(dynamic landmarkResult) {
      print('[processLandmarkResultToPerson] Processing landmark result...');
      // Expecting output as: [landmark, score]
      // landmark: List<List<List<List<double>>>> (1x1x33x3)
      // score: List<List<List<double>>> (1x1x1)
      final landmark = landmarkResult[0] as List<List<List<List<double>>>>;
      final score = landmarkResult[1] as List<List<List<double>>>;
      print('[processLandmarkResultToPerson] Landmark raw: $landmark');
      print('[processLandmarkResultToPerson] Score raw: $score');
      final keypointList = <KeyPoint>[];
      for (var i = 0; i < 33; i++) {
        final x = landmark[0][0][i][0];
        final y = landmark[0][0][i][1];
        print(
            '[processLandmarkResultToPerson] KeyPoint $i: x=$x, y=$y, score=${score[0][0][0]}');
        keypointList.add(KeyPoint(
          bodyPart: BodyPart.values[i],
          coordinate: Offset(x, y),
          score: score[0][0][0],
        ));
      }
      print('[processLandmarkResultToPerson] All keypoints: $keypointList');
      return Person(keyPoints: keypointList, score: score[0][0][0]);
    }

    final person = processLandmarkResultToPerson(landmarkResult);
    print('[estimatePoses] Final Person: $person');
    return person;
  }

  void close() {
    _poseDetectionInterpreter.close();
    _poseLandmarkInterpreter.close();
  }

  // Placeholder: Extract ROI from detection result
  Rect extractRoiFromDetection(dynamic detectionResult) {
    // Example: detectionResult[0] = [ymin, xmin, ymax, xmax]
    // You must adjust this based on your actual detection model output!
    final bbox = detectionResult[0] as List<double>;
    return Rect.fromLTRB(
      bbox[1], // left (xmin)
      bbox[0], // top (ymin)
      bbox[3], // right (xmax)
      bbox[2], // bottom (ymax)
    );
  }

  // Placeholder: Just returns the original image for now
  CameraImage cropAndTransform(CameraImage image, Rect roi) {
    // TODO: Implement actual cropping and resizing to model input size
    // For now, just return the original image
    return image;
  }
}
