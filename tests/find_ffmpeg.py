import subprocess
import os
import sys


def check_ffmpeg():
    print("Searching for FFmpeg...")

    # Common locations on macOS
    locations = [
        '/opt/homebrew/bin/ffmpeg',
        '/opt/homebrew/Cellar/ffmpeg/8.0.1/bin/ffmpeg',
        '/opt/homebrew/Cellar/ffmpeg/7.0.1/bin/ffmpeg',
        '/usr/local/bin/ffmpeg',
        '/usr/bin/ffmpeg',
        '/usr/local/Cellar/ffmpeg/8.0.1/bin/ffmpeg',
        '/usr/local/Cellar/ffmpeg/7.0.1/bin/ffmpeg',
    ]

    found = False
    for loc in locations:
        if os.path.exists(loc):
            print(f"Found at: {loc}")
            found = True

            # Test it
            try:
                result = subprocess.run([loc, '-version'],
                                        capture_output=True, text=True)
                if result.returncode == 0:
                    lines = result.stdout.split('\n')
                    version = lines[0] if lines else "Unknown"
                    print(f"   Version: {version}")

                    # Offer to add to PATH
                    print(f"\nTo add to PATH, run:")
                    print(f'   echo \'export PATH="{os.path.dirname(loc)}:$PATH"\' >> ~/.zshrc')
                    print(f'   source ~/.zshrc')
                    return loc
            except Exception as e:
                print(f"   Error testing: {e}")

    if not found:
        print("FFmpeg not found in common locations")

        # Search more broadly
        print("\nSearching entire Homebrew directory...")
        try:
            result = subprocess.run(['find', '/opt/homebrew', '-name', 'ffmpeg', '-type', 'f'],
                                    capture_output=True, text=True)
            if result.stdout.strip():
                print("Found these FFmpeg executables:")
                for line in result.stdout.strip().split('\n'):
                    print(f"  • {line}")
            else:
                print("None found in /opt/homebrew")
        except (OSError, subprocess.SubprocessError) as e:
            print(f"Search failed: {e}")

        # Install with a different method
        print("\nQuick install options:")
        print("1. Try: brew install --force-bottle ffmpeg")
        print(
            "2. Or: curl -L https://evermeet.cx/ffmpeg/ffmpeg-7.0.1.zip -o ffmpeg.zip && unzip ffmpeg.zip && sudo mv ffmpeg /usr/local/bin/")

    return None


if __name__ == "__main__":
    check_ffmpeg()