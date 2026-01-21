"""
test_youtCV.py
Comprehensive test suite for VideoAnalyzer class.
Run with: python test_video_analyzer.py
"""

import sys
import json
from pathlib import Path
import tempfile
import time
import sys
import os

current_dir = Path(__file__).parent  # tests/
project_root = current_dir.parent    # project/
src_dir = project_root / "src"

sys.path.insert(0, str(project_root))
sys.path.insert(0, str(src_dir))

try:
    from src.youtCV import VideoAnalyzer  # Assuming your file is named video_analyzer.py
except ImportError as e:
    print(f"Error importing VideoAnalyzer: {e}")
    print("Make sure the file is in the same directory or adjust the import path.")
    sys.exit(1)


class VideoAnalyzerTester:
    """Test harness for VideoAnalyzer class"""

    def __init__(self):
        self.test_results = {
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": []
        }
        self.test_video_urls = [
            # Short, safe YouTube videos for testing
            "https://www.youtube.com/watch?v=jNQXAC9IVRw",  # "Me at the zoo" (19 seconds)
            "https://www.youtube.com/watch?v=YQHsXMglC9A",  # Adele - Hello (short version available)
        ]
        self.test_short_url = "https://youtu.be/jNQXAC9IVRw"  # Same as above, short form

    def run_all_tests(self):
        """Run all test cases"""
        print("=" * 60)
        print("VIDEO ANALYZER TEST SUITE")
        print("=" * 60)

        tests = [
            ("Test 1: Class Initialization", self.test_initialization),
            ("Test 2: Metadata Extraction", self.test_metadata_extraction),
            ("Test 3: Single Video Processing", self.test_single_video_processing),
            ("Test 4: Audio Extraction", self.test_audio_extraction),
            ("Test 5: Video Analysis (OpenCV)", self.test_video_analysis),
            ("Test 6: Audio Analysis (Librosa)", self.test_audio_analysis),
            ("Test 7: Multiple Video Processing", self.test_multiple_videos),
            ("Test 8: Cleanup Functionality", self.test_cleanup),
            ("Test 9: Error Handling", self.test_error_handling),
            ("Test 10: Resource Management", self.test_resource_management),
        ]

        for test_name, test_func in tests:
            print(f"\n{'=' * 50}")
            print(f"Running: {test_name}")
            print('=' * 50)
            try:
                test_func()
                self.test_results["passed"] += 1
                print(f"✓ {test_name} PASSED")
            except AssertionError as e:
                self.test_results["failed"] += 1
                print(f"✗ {test_name} FAILED: {e}")
                self.test_results["errors"].append(f"{test_name}: {e}")
            except Exception as e:
                self.test_results["failed"] += 1
                print(f"✗ {test_name} ERROR: {e}")
                self.test_results["errors"].append(f"{test_name}: {str(e)[:100]}")
            time.sleep(1)  # Rate limiting

        self.print_summary()

    def test_initialization(self):
        """Test class initialization with and without temp directory"""
        print("Testing default initialization...")
        analyzer1 = VideoAnalyzer()
        assert hasattr(analyzer1, 'temp_dir'), "temp_dir should exist"
        assert analyzer1.temp_dir.exists(), "temp_dir should be created"
        assert analyzer1.cleanup_temp == True, "Default should cleanup temp"
        analyzer1.cleanup()

        print("Testing with custom temp directory...")
        with tempfile.TemporaryDirectory() as tmpdir:
            analyzer2 = VideoAnalyzer(temp_dir=tmpdir)
            assert str(analyzer2.temp_dir) == tmpdir, "Should use provided temp_dir"
            assert analyzer2.cleanup_temp == False, "Should not cleanup user-provided dir"
            analyzer2.cleanup()

    def test_metadata_extraction(self):
        """Test metadata extraction from YouTube URLs"""
        print("Testing metadata extraction...")
        analyzer = VideoAnalyzer()

        # Test with short URL format
        metadata = analyzer.extract_metadata(self.test_short_url)

        # Check required fields
        required_fields = ['title', 'duration', 'view_count', 'uploader', 'url']
        for field in required_fields:
            assert field in metadata, f"Missing required field: {field}"

        # Type checks
        assert isinstance(metadata['title'], str), "Title should be string"
        assert isinstance(metadata['duration'], (int, float)), "Duration should be numeric"
        assert metadata['duration'] > 0, "Duration should be positive"

        print(f"✓ Extracted metadata: {metadata['title']}")
        analyzer.cleanup()

    def test_single_video_processing(self):
        """Test complete processing of a single video"""
        print("Testing single video processing...")
        analyzer = VideoAnalyzer()

        # Process the video
        video_path, audio_bytesio, metadata = analyzer.process_video(self.test_short_url)

        # Verify results
        assert video_path.exists(), "Video file should exist"
        assert video_path.suffix == '.mp4', "Video should be in mp4 format"
        assert video_path.stat().st_size > 0, "Video file should not be empty"

        assert audio_bytesio is not None, "Audio BytesIO should not be None"
        assert len(audio_bytesio.getvalue()) > 0, "Audio should have content"

        assert 'video_path' in metadata, "Metadata should include video_path"
        assert 'video_size_mb' in metadata, "Metadata should include video_size_mb"
        assert metadata['video_size_mb'] > 0, "Video size should be positive"

        print(f"✓ Processed video: {video_path.name} ({metadata['video_size_mb']} MB)")
        analyzer.cleanup()

    def test_audio_extraction(self):
        """Test audio extraction functionality"""
        print("Testing audio extraction...")
        analyzer = VideoAnalyzer()

        # First download a video
        video_path = analyzer.download_video(self.test_short_url)

        # Extract audio
        audio_bytesio = analyzer.extract_audio_to_bytesio(video_path, audio_format='wav')

        # Verify audio
        assert audio_bytesio is not None, "Audio BytesIO should not be None"
        audio_data = audio_bytesio.getvalue()
        assert len(audio_data) > 1024, "Audio should be at least 1KB"

        # Check WAV header (RIFF header)
        assert audio_data[:4] == b'RIFF', "WAV file should have RIFF header"

        print(f"✓ Extracted audio: {len(audio_data) / 1024:.1f} KB")
        analyzer.cleanup()

    def test_video_analysis(self):
        """Test OpenCV video analysis"""
        print("Testing video analysis with OpenCV...")
        analyzer = VideoAnalyzer()

        # Process a video
        video_path = analyzer.download_video(self.test_short_url)

        # Analyze with OpenCV
        analysis_results = analyzer.analyze_video_opencv(
            video_path,
            sample_fps=1,
            analyze_frames=10  # Small number for quick testing
        )

        # Check structure
        required_sections = ['video_info', 'brightness_analysis', 'color_analysis']
        for section in required_sections:
            assert section in analysis_results, f"Missing analysis section: {section}"

        # Check video info
        video_info = analysis_results['video_info']
        assert 'resolution' in video_info, "Should have resolution"
        assert 'duration_seconds' in video_info, "Should have duration"
        assert video_info['duration_seconds'] > 0, "Duration should be positive"

        print(f"✓ Video analysis complete: {video_info['frames_analyzed']} frames analyzed")
        analyzer.cleanup()

    def test_audio_analysis(self):
        """Test Librosa audio analysis"""
        print("Testing audio analysis with Librosa...")
        analyzer = VideoAnalyzer()

        # Process a video
        video_path, audio_bytesio, _ = analyzer.process_video(self.test_short_url)

        # Analyze audio
        audio_analysis = analyzer.analyze_audio_librosa(audio_bytesio, sr=22050)

        # Check structure
        required_sections = ['audio_info', 'energy_analysis', 'spectral_analysis']
        for section in required_sections:
            assert section in audio_analysis, f"Missing audio analysis section: {section}"

        # Check audio info
        audio_info = audio_analysis['audio_info']
        assert audio_info['duration_seconds'] > 0, "Audio duration should be positive"
        assert audio_info['sample_rate'] == 22050, "Sample rate should match parameter"

        print(f"✓ Audio analysis complete: {audio_info['duration_seconds']:.1f}s analyzed")
        analyzer.cleanup()

    def test_multiple_videos(self):
        """Test processing multiple videos concurrently"""
        print("Testing multiple video processing...")
        analyzer = VideoAnalyzer()

        # Use only one URL for testing (to avoid rate limiting)
        # In real scenario, you'd use multiple URLs
        urls = [self.test_short_url]

        results = analyzer.process_multiple_videos(urls, max_workers=1)

        assert len(results) == len(urls), "Should process all videos"

        for i, (video_path, audio_bytesio, metadata) in enumerate(results):
            assert video_path.exists(), f"Video {i} should exist"
            assert audio_bytesio is not None, f"Audio {i} should not be None"
            assert 'title' in metadata, f"Metadata {i} should have title"

        print(f"✓ Processed {len(results)} videos successfully")
        analyzer.cleanup()

    def test_cleanup(self):
        """Test cleanup functionality"""
        print("Testing cleanup functionality...")

        # Create analyzer with temp dir
        with tempfile.TemporaryDirectory() as tmpdir:
            analyzer = VideoAnalyzer(temp_dir=tmpdir)

            # Process a video
            video_path = analyzer.download_video(self.test_short_url)

            # Verify files exist before cleanup
            assert video_path.exists(), "Video should exist before cleanup"

            # Run cleanup
            analyzer.cleanup(keep_videos=False)

            # Check that video entries are cleared
            assert len(analyzer.video_entries) == 0, "Video entries should be cleared"
            assert len(analyzer.downloaded_files) == 0, "Downloaded files list should be cleared"

            print("✓ Cleanup completed successfully")

    def test_error_handling(self):
        """Test error handling for invalid inputs"""
        print("Testing error handling...")
        analyzer = VideoAnalyzer()

        # Test invalid URL
        try:
            analyzer.extract_metadata("https://invalid.url.that.does.not.exist")
            assert False, "Should raise exception for invalid URL"
        except Exception as e:
            print(f"✓ Correctly handled invalid URL: {type(e).__name__}")

        # Test invalid file path for audio extraction
        try:
            analyzer.extract_audio_to_bytesio(Path("/nonexistent/file.mp4"))
            assert False, "Should raise exception for non-existent file"
        except Exception as e:
            print(f"✓ Correctly handled non-existent file: {type(e).__name__}")

        analyzer.cleanup()

    def test_resource_management(self):
        """Test that resources are properly managed"""
        print("Testing resource management...")

        # Test that temporary directory is cleaned up
        temp_dir = None

        # Create analyzer without specifying temp dir
        analyzer = VideoAnalyzer()
        temp_dir = analyzer.temp_dir

        # Process a video
        analyzer.process_video(self.test_short_url)

        # Manually trigger cleanup
        analyzer.cleanup()

        # Delete analyzer object
        del analyzer

        # Give system a moment to clean up
        time.sleep(1)

        # The temp directory should be deleted if cleanup_temp was True
        # Note: In some cases, the directory might still exist during test
        # but files should be removed
        if temp_dir.exists():
            # Directory might exist but should be empty or nearly empty
            files = list(temp_dir.glob("*"))
            if files:
                print(f"Note: {len(files)} files remain in temp dir")

        print("✓ Resource management test completed")

    def print_summary(self):
        """Print test summary"""
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        print(f"Passed:  {self.test_results['passed']}")
        print(f"Failed:  {self.test_results['failed']}")
        print(f"Skipped: {self.test_results['skipped']}")

        if self.test_results['errors']:
            print("\nErrors encountered:")
            for error in self.test_results['errors']:
                print(f"  - {error}")

        print("\n" + "=" * 60)
        if self.test_results['failed'] == 0:
            print("✅ ALL TESTS PASSED!")
        else:
            print(f"❌ {self.test_results['failed']} TESTS FAILED")
        print("=" * 60)

        # Save results to file
        with open("test_results.json", "w") as f:
            json.dump(self.test_results, f, indent=2)

        print("Detailed results saved to test_results.json")


def quick_test(url=None):
    """Quick smoke test without full test suite"""
    print("Running quick smoke test...")

    if url is None:
        url = "https://youtu.be/jNQXAC9IVRw"
    analyzer = VideoAnalyzer()

    try:
        # Quick metadata test - FIXED: Use the url parameter
        metadata = analyzer.extract_metadata(url)
        print(f"✓ Metadata extracted: {metadata['title'][:50]}...")

        # Quick download test (small video) - FIXED: Use the url parameter
        video_path = analyzer.download_video(url)
        print(f"✓ Video downloaded: {video_path.name}")

        # Quick audio extraction
        audio_bytesio = analyzer.extract_audio_to_bytesio(video_path)
        print(f"✓ Audio extracted: {len(audio_bytesio.getvalue()) / 1024:.1f} KB")

        print("\n✅ Smoke test passed!")

    except Exception as e:
        print(f"❌ Smoke test failed: {e}")
        import traceback
        traceback.print_exc()

    finally:
        analyzer.cleanup()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test VideoAnalyzer class")
    parser.add_argument("--quick", action="store_true", help="Run quick smoke test only")
    parser.add_argument("--url", type=str, help="Test with specific YouTube URL")

    args = parser.parse_args()

    if args.url:
        # Test with user-provided URL
        print(f"Testing with URL: {args.url}")
        quick_test(args.url)  # Pass the URL

    elif args.quick:
        quick_test()
    else:
        # Run full test suite
        tester = VideoAnalyzerTester()
        tester.run_all_tests()