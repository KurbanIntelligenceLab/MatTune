"""Command-line entry point for MatTune."""
import argparse
import importlib
import sys


def main():
    commands = {"train": ("mattune.train.conditioned", "cli"), "generate": ("mattune.generate", "main"), "correct": ("mattune.correct", "main"), "verify": ("mattune.evaluation.verify", "main")}
    parser = argparse.ArgumentParser(description="MatTune: density-targeted composition and cell generation")
    parser.add_argument("command", choices=commands)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    module, function = commands[args.command]
    sys.argv = [f"mattune {args.command}", *args.arguments]
    getattr(importlib.import_module(module), function)()
