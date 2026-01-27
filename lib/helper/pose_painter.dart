import 'package:flutter/material.dart';

class PosePainter extends CustomPainter {
  final List<List<double>> landmarks;
  final Size imageSize;

  PosePainter({
    required this.landmarks,
    required this.imageSize,
  });

  static const List<List<int>> connections = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 7],
    [0, 4],
    [4, 5],
    [5, 6],
    [6, 8],
    [11, 12],
    [11, 23],
    [12, 24],
    [23, 24],
    [11, 13],
    [13, 15],
    [15, 17],
    [15, 19],
    [15, 21],
    [12, 14],
    [14, 16],
    [16, 18],
    [16, 20],
    [16, 22],
    [23, 25],
    [25, 27],
    [27, 29],
    [29, 31],
    [24, 26],
    [26, 28],
    [28, 30],
    [30, 32],
  ];

  @override
  void paint(Canvas canvas, Size size) {
    if (landmarks.isEmpty) return;

    final paintPoint = Paint()
      ..color = Colors.green
      ..strokeWidth = 4
      ..style = PaintingStyle.fill;

    final paintLine = Paint()
      ..color = Colors.greenAccent
      ..strokeWidth = 3;

    // Draw points
    for (final lm in landmarks) {
      final x = lm[0] * size.width;
      final y = lm[1] * size.height;

      canvas.drawCircle(Offset(x, y), 4, paintPoint);
    }

    // Draw skeleton
    for (final c in connections) {
      final p1 = landmarks[c[0]];
      final p2 = landmarks[c[1]];

      canvas.drawLine(
        Offset(p1[0] * size.width, p1[1] * size.height),
        Offset(p2[0] * size.width, p2[1] * size.height),
        paintLine,
      );
    }
  }

  @override
  bool shouldRepaint(PosePainter oldDelegate) {
    return oldDelegate.landmarks != landmarks;
  }
}
