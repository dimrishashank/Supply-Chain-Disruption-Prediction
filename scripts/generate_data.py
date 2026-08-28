"""
Supply Chain Risk Intelligence Framework - Data Generation Script
=================================================================
Generates synthetic supply-chain data for DRAM, Neon, Copper, and Lithium
with embedded historical disruption events.

Usage:
    python scripts/generate_data.py
"""

import sys
import os

# Ensure project root is on the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Fix Windows console encoding for Unicode
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from src.data.data_generator import generate_all


if __name__ == "__main__":
    print("=" * 60)
    print("  Supply Chain Risk Intelligence Framework")
    print("  Data Generation Pipeline")
    print("=" * 60)
    print()

    try:
        generate_all()
        print()
        print("Data generation complete!")
        print("Check data/raw/ for outputs.")
    except Exception as e:
        print(f"\nData generation failed: {e}")
        raise
