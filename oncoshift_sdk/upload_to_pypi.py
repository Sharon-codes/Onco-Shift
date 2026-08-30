"""
Helper script to publish the OncoShift package to PyPI using credentials from a .env file.
Author: Sharon Melhi
"""

import os
import subprocess
import sys

def main():
    sdk_dir = os.path.dirname(os.path.abspath(__file__))
    env_file = os.path.join(sdk_dir, ".env")
    
    if os.path.exists(env_file):
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ[key.strip()] = val.strip()

    if not os.environ.get("TWINE_USERNAME") or not os.environ.get("TWINE_PASSWORD"):
        print("Error: TWINE_USERNAME or TWINE_PASSWORD not set in environment or .env file.")
        print("Please run the setup command to save your PyPI token to the .env file.")
        sys.exit(1)

    dist_dir = os.path.join(sdk_dir, "dist")
    if not os.path.exists(dist_dir):
        print(f"Error: Distribution directory {dist_dir} does not exist. Run build first.")
        sys.exit(1)
        
    dist_files = [os.path.join(dist_dir, f) for f in os.listdir(dist_dir) if os.path.isfile(os.path.join(dist_dir, f))]
    if not dist_files:
        print("Error: No built packages found in dist/ directory.")
        sys.exit(1)

    print("Uploading distribution packages to PyPI via twine...")
    cmd = [sys.executable, "-m", "twine", "upload", "--skip-existing"] + dist_files
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print("Successfully uploaded to PyPI!")
    else:
        print(f"Twine upload failed with exit code {result.returncode}")
        
    sys.exit(result.returncode)

if __name__ == "__main__":
    main()
