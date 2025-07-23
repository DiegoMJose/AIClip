# src/test_setup.py
import requests    # HTTP Library allowing you to interact with websites
import json     # Python Javascript encoder/decoder
from datetime import datetime       # Class from the module datetime to handle conflicts with time


def test_internet_connection():
    """Test if we can make HTTP requests"""
    try:
        # Attempt to Gain HTTP Response
        response = requests.get("https://httpbin.org/json")
        # HTTP CODE: 200 = Success, 300 = Redirect, 400 = No Permission 500 = Server Issue
        if response.status_code == 200:
            # If you get HTTP requests of 200, you get various JS information
            print("✅ Internet connection working!")
            print(f"Response: {response.json()}")
        else:
            # Else print out error
            print("❌ HTTP request failed")
    except Exception as e:
        print(f"❌ Error: {e}")


def test_file_operations():
    """Test if we can read/write files"""
    try:
        # Write test data manually in proper format
        test_data = {
            "project": "viral-clipper-ai",
            "setup_date": datetime.now().isoformat(),
            "status": "environment ready"
        }
        # Open 'test_output.json' in 'w' called write mode
        # 'with' means to automatically close
        with open("test_output.json", "w") as f:
            # After you convert the Python data to JSON format, you write to file
            # After you write to file you properly indent
            json.dump(test_data, f, indent=2)

        # Read it back using open, and 'r' mode as read
        with open("test_output.json", "r") as f:
            # Parse JSON content back into Python
            data = json.load(f)
        # Properly print data as python format
        print("✅ File operations working!")
        print(f"Data: {data}")

    except Exception as e:
        print(f"❌ File error: {e}")

# When running it print's out text messages and tests to see if file operations and internet works
if __name__ == "__main__":
    print("🚀 Testing development environment...")
    test_internet_connection()
    test_file_operations()
    print("🎉 Setup complete! Ready for Week 1.")