#!/usr/bin/env python3
"""
Deployment script for Streamlit Cloud
This ensures the app runs from the correct location
"""

import subprocess
import sys
import os

def main():
    """Run the Streamlit app"""
    # Change to the directory containing super_app.py
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # Run streamlit
    subprocess.run([sys.executable, "-m", "streamlit", "run", "super_app.py"])

if __name__ == "__main__":
    main()
