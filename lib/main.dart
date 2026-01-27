/*
 * Copyright 2023 The TensorFlow Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *             http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import 'dart:io';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:pose_estimation/helper/pose33_estimation_helper.dart';
import 'package:pose_estimation/models/33person.dart';
import 'package:pose_estimation/screen/pose_camera_screen.dart';

import 'models/33body_part.dart';

late List<CameraDescription> _cameras;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  _cameras = await availableCameras();
  runApp(MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({
    super.key,
  });

  // This widget is the root of your application.
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Pose Estimation',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.orange),
        useMaterial3: true,
      ),
      // home: const MyHomePage(title: 'Pose Estimation home page'),
      home: MainPage(),
    );
  }
}

class MainPage extends StatefulWidget {
  const MainPage({super.key});

  @override
  State<MainPage> createState() => _MainPageState();
}

class _MainPageState extends State<MainPage> with WidgetsBindingObserver {
  CameraController? _cameraController;
  bool _isProcessing = false;
  Person? _person;
  late Pose33EstimationHelper _poseEstimationHelper;
  late CameraDescription _cameraDescription;

  _initCamera() {
    _cameraDescription = _cameras.firstWhere(
        (element) => element.lensDirection == CameraLensDirection.front);
    _cameraController = CameraController(
        _cameraDescription, ResolutionPreset.ultraHigh,
        enableAudio: false,
        imageFormatGroup: Platform.isIOS
            ? ImageFormatGroup.bgra8888
            : ImageFormatGroup.yuv420);
    _cameraController!.initialize().then((value) {
      _cameraController!.startImageStream(_imageAnalysis);
      if (mounted) {
        setState(() {});
      }
    });
  }

  Future<void> _imageAnalysis(CameraImage cameraImage) async {
    // if image is still analyze, skip this frame
    if (_isProcessing) {
      return;
    }
    _isProcessing = true;
    final persons = await _poseEstimationHelper.estimatePoses(cameraImage);
    print('Persons: $persons');
    _isProcessing = false;
    if (mounted) {
      setState(() {
        _person = persons;
      });
    }
  }

// this function using config camera and init model
  _initHelper() async {
    _initCamera();
    _poseEstimationHelper = Pose33EstimationHelper();
    await _poseEstimationHelper.initHelper();
  }

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) async {
      await _initHelper();
    });
  }

  // handle app lifecycle state change (pause/resume)
  @override
  Future<void> didChangeAppLifecycleState(AppLifecycleState state) async {
    switch (state) {
      case AppLifecycleState.paused:
        _cameraController?.stopImageStream();
        break;
      case AppLifecycleState.resumed:
        if (_cameraController != null &&
            !_cameraController!.value.isStreamingImages) {
          await _cameraController!.startImageStream(_imageAnalysis);
        }
        break;
      default:
    }
  }

  // dispose camera
  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _cameraController?.dispose();
    super.dispose();
  }

  // camera widget to display camera preview and person
  Widget resultWidget(context) {
    if (_cameraController == null) return Container();

    final scale = MediaQuery.of(context).size.width /
        _cameraController!.value.previewSize!.height;

    return Stack(
      children: [
        CameraPreview(_cameraController!),
        _person != null
            ? CustomPaint(
                painter: OverlayView(scale: scale)..updatePerson(_person!),
              )
            : Container(),
        Padding(
            padding: const EdgeInsets.all(20),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Spacer(),
                // const Text(
                //   'Model: PoseNet',
                //   textAlign: TextAlign.left,
                // ),
                Text(
                  'Score: ${_person?.score.toStringAsFixed(2) ?? 0.00}',
                  textAlign: TextAlign.left,
                ),
              ],
            ))
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: resultWidget(context),
    );
  }
}

class OverlayView extends CustomPainter {
  OverlayView({required double scale}) : _scale = scale;
  static const _minConfidence = 0.2;
  static const _bodyJoints = [
    [BodyPart.nose, BodyPart.leftEyeInner],
    [BodyPart.leftEyeInner, BodyPart.leftEye],
    [BodyPart.leftEye, BodyPart.leftEyeOuter],
    [BodyPart.leftEyeOuter, BodyPart.leftEar],
    [BodyPart.nose, BodyPart.rightEyeInner],
    [BodyPart.rightEyeInner, BodyPart.rightEye],
    [BodyPart.rightEye, BodyPart.rightEyeOuter],
    [BodyPart.rightEyeOuter, BodyPart.rightEar],
    [BodyPart.mouthLeft, BodyPart.mouthRight],
    [BodyPart.leftShoulder, BodyPart.rightShoulder],
    [BodyPart.leftShoulder, BodyPart.leftElbow],
    [BodyPart.leftElbow, BodyPart.leftWrist],
    [BodyPart.leftWrist, BodyPart.leftPinky],
    [BodyPart.leftWrist, BodyPart.leftIndex],
    [BodyPart.leftWrist, BodyPart.leftThumb],
    [BodyPart.rightShoulder, BodyPart.rightElbow],
    [BodyPart.rightElbow, BodyPart.rightWrist],
    [BodyPart.rightWrist, BodyPart.rightPinky],
    [BodyPart.rightWrist, BodyPart.rightIndex],
    [BodyPart.rightWrist, BodyPart.rightThumb],
    [BodyPart.leftShoulder, BodyPart.leftHip],
    [BodyPart.rightShoulder, BodyPart.rightHip],
    [BodyPart.leftHip, BodyPart.rightHip],
    [BodyPart.leftHip, BodyPart.leftKnee],
    [BodyPart.leftKnee, BodyPart.leftAnkle],
    [BodyPart.leftAnkle, BodyPart.leftHeel],
    [BodyPart.leftAnkle, BodyPart.leftFootIndex],
    [BodyPart.rightHip, BodyPart.rightKnee],
    [BodyPart.rightKnee, BodyPart.rightAnkle],
    [BodyPart.rightAnkle, BodyPart.rightHeel],
    [BodyPart.rightAnkle, BodyPart.rightFootIndex],
    [BodyPart.leftHeel, BodyPart.leftFootIndex],
    [BodyPart.rightHeel, BodyPart.rightFootIndex],
  ];
  final double _scale;
  Person? _persons;

  final Paint _circlePaint = Paint()
    ..color = Colors.red
    ..strokeWidth = 3
    ..style = PaintingStyle.fill;

  updatePerson(Person persons) {
    _persons = persons;
  }

  // Generate a color for each line based on its index
  Color _getLineColor(int index) {
    // Use HSV to get visually distinct colors
    final hue = (index * 360 / _bodyJoints.length) % 360;
    return HSVColor.fromAHSV(1.0, hue, 0.8, 0.9).toColor();
  }

  @override
  void paint(Canvas canvas, Size size) {
    if (_persons == null) return;
    // draw circles
    if (_persons!.score > _minConfidence) {
      _persons?.keyPoints.forEach((element) {
        canvas.drawCircle(
            Offset(
                element.coordinate.dx * _scale, element.coordinate.dy * _scale),
            5,
            _circlePaint);
      });
      for (var i = 0; i < _bodyJoints.length; i++) {
        var index = _bodyJoints[i];
        final pointA = _persons?.keyPoints[index[0].index].coordinate;
        final pointB = _persons?.keyPoints[index[1].index].coordinate;
        if (pointA != null && pointB != null) {
          final Paint linePaint = Paint()
            ..color = _getLineColor(i)
            ..strokeWidth = 5
            ..style = PaintingStyle.stroke;
          canvas.drawLine(Offset(pointA.dx * _scale, pointA.dy * _scale),
              Offset(pointB.dx * _scale, pointB.dy * _scale), linePaint);
        }
      }
    }
  }

  @override
  bool shouldRepaint(covariant OverlayView oldDelegate) {
    return oldDelegate._persons != _persons;
  }
}
