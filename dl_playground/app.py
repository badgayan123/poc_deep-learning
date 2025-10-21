"""
Redirect to the main app at root level
This ensures Streamlit Cloud runs the correct app
"""

import sys
import os

# Add the parent directory to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import and run the main app
from super_app import main

if __name__ == "__main__":
    main()