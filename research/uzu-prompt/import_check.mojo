"""Compile-only API probe for the installed Modular release."""
from linalg.matmul.gpu.apple.matmul_8x8 import enqueue_apple_matmul_8x8


def main():
    print("Apple 8x8 import resolved")
