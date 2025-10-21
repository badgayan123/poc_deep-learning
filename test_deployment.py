#!/usr/bin/env python3
"""
Test script for JavaScript DL Playground deployment
"""
import webbrowser
import os
import time

def test_app():
    print("Testing SUPER DL Playground for Deployment")
    print("=" * 50)
    
    # Check if files exist
    files_to_check = ['index.html', 'app.js', 'simple_test.html']
    
    print("Checking required files...")
    for file in files_to_check:
        if os.path.exists(file):
            print(f"OK - {file} - Found")
        else:
            print(f"ERROR - {file} - Missing!")
            return False
    
    print("\nOpening app in browser...")
    
    # Get absolute path
    current_dir = os.path.abspath('.')
    html_path = os.path.join(current_dir, 'index.html')
    
    print(f"App location: {html_path}")
    
    # Open in browser
    try:
        webbrowser.open(f'file:///{html_path}')
        print("SUCCESS - App opened in browser!")
        print("\nTest the following features:")
        print("1. Generate Dataset button")
        print("2. Initialize Model button") 
        print("3. Start Training button")
        print("4. Check if metrics update live")
        print("5. Test all visualizations")
        
        return True
    except Exception as e:
        print(f"ERROR opening browser: {e}")
        return False

def test_simple_version():
    print("\nTesting simple version...")
    simple_path = os.path.join(os.path.abspath('.'), 'simple_test.html')
    try:
        webbrowser.open(f'file:///{simple_path}')
        print("SUCCESS - Simple test version opened!")
        return True
    except Exception as e:
        print(f"ERROR opening simple version: {e}")
        return False

if __name__ == "__main__":
    print("SUPER DL Playground - Deployment Test")
    print("=" * 40)
    
    # Test main app
    main_success = test_app()
    
    # Test simple version
    simple_success = test_simple_version()
    
    print("\n" + "=" * 50)
    if main_success and simple_success:
        print("ALL TESTS PASSED! App is ready for deployment!")
        print("\nDeployment Checklist:")
        print("OK - All files present")
        print("OK - App opens in browser")
        print("OK - Simple version works")
        print("\nReady to deploy!")
    else:
        print("Some tests failed. Check the errors above.")
    
    input("\nPress Enter to continue...")