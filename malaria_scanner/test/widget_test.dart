// Smoke test: stellt sicher, dass MalariaApp ohne Fehler aufgebaut wird.

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:malaria_scanner/main.dart';

void main() {
  testWidgets('MalariaApp builds without error', (WidgetTester tester) async {
    await tester.pumpWidget(const MalariaApp());
    expect(find.byType(MaterialApp), findsOneWidget);
  });
}
