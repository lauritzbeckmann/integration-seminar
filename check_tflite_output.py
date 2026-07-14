#!/usr/bin/env python3
"""Output-Shape-Check fuer die exportierten TFLite-Modelle, siehe app/README.md Abschnitt 3."""
import sys
from ai_edge_litert.interpreter import Interpreter

def check(path):
    print(f"\n== {path} ==")
    it = Interpreter(model_path=path)
    it.allocate_tensors()
    print("Inputs:")
    for d in it.get_input_details():
        print(" ", d["name"], d["shape"], d["dtype"])
    print("Outputs:")
    for d in it.get_output_details():
        print(" ", d["name"], d["shape"], d["dtype"])

if __name__ == "__main__":
    paths = sys.argv[1:] or [
        "malaria_scanner/assets/models/segmentation.tflite",
        "malaria_scanner/assets/models/diagnosis.tflite",
    ]
    for p in paths:
        check(p)
