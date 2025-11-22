#!/usr/bin/env python
"""
Entry point script for SysEvolve
"""
import sys
import os

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from sysevolve.cli import main

if __name__ == "__main__":
    sys.exit(main())


