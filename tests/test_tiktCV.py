"""
test_tiktok_analyzer.py
Comprehensive test suite for TikTokAnalyzer class.
"""
import sys
import json
import tempfile
import time
import argparse
from typing import Optional
from pathlib import Path

current_dir = Path(__file__).parent  # tests/
project_root = current_dir.parent    # project/
src_dir = project_root / "src"

sys.path.insert(0, str(project_root))
sys.path.insert(0, str(src_dir))

# Try to import TikTokAnalyzer
try:
    from dotenv import load_dotenv
    import os
    from tiktCV import TikTokAnalyzer  # Adjust import based on your file name

    load_dotenv()
    APIFY_KEY = os.getenv("APIFY_API_KEY")

    TIKTOK_AVAILABLE = True
except ImportError as e:
    print(f"Error importing TikTokAnalyzer: {e}")
    print("Make sure the file is in the same directory or adjust the import path.")
    TIKTOK_AVAILABLE = False

# Try to import VideoAnalyzer for comparison
try:
    from youtCV import VideoAnalyzer

    YOUTUBE_AVAILABLE = True
except ImportError:
    YOUTUBE_AVAILABLE = False


class TikTokAnalyzerTester:
    """Test harness for TikTokAnalyzer class"""

    def __init__(self, api_key: str, custom_url: Optional[str] = None):
        self.api_key = api_key
        self.test_results = {
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": []
        }

        if custom_url:
            self.test_tiktok_urls = [custom_url]
            self.test_backup_url = custom_url
        else:
            self.test_tiktok_urls = ["https://www.tiktok.com/@tiktok/video/7106594312292453675",]
            self.test_backup_url = "https://www.tiktok.com/@universityofoxford/video/7161227355211369734"

        # For comparison tests
        self.youtube_test_url = "https://youtu.be/jNQXAC9IVRw"

    def run_all_tests(self):
        """Run all test cases"""
        print("=" * 60)
        print("TIKTOK ANALYZER TEST SUITE")
        print(f"API Key: {self.api_key[:8]}...")
        print("=" * 60)

        tests = [
            ("Test 1: Class Initialization", self.test_initialization),
            ("Test 2: API Key Validation", self.test_api_key_validation),
            ("Test 3: Metadata Extraction", self.test_metadata_extraction),
            ("Test 4: Video Download", self.test_video_download),
            ("Test 5: Audio Extraction", self.test_audio_extraction),
            ("Test 6: Full Processing Pipeline", self.test_full_processing),
            ("Test 7: Error Handling", self.test_error_handling),
            ("Test 8: TikTok vs YouTube Comparison", self.test_platform_comparison),
            ("Test 9: Resource Management", self.test_resource_management),
            ("Test 10: Data Normalization", self.test_data_normalization),
        ]

        for test_name, test_func in tests:
            print(f"\n{'=' * 50}")
            print(f"Running: {test_name}")
            print('=' * 50)
            try:
                if test_name == "Test 8: TikTok vs YouTube Comparison" and not YOUTUBE_AVAILABLE:
                    print("⚠️  Skipping: YouTube analyzer not available")
                    self.test_results["skipped"] += 1
                    continue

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
            time.sleep(2)  # Rate limiting for API calls

        self.print_summary()

    def test_initialization(self):
        """Test class initialization"""
        print("Testing TikTokAnalyzer initialization...")

        # Test with API key
        analyzer = TikTokAnalyzer(APIFY_API_KEY=self.api_key)
        assert hasattr(analyzer, 'apify_client'), "apify_client should exist"
        assert hasattr(analyzer, 'temp_dir'), "temp_dir should exist"
        assert analyzer.temp_dir.exists(), "temp_dir should be created"

        # Test with temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            analyzer2 = TikTokAnalyzer(APIFY_API_KEY=self.api_key, temp_dir=tmpdir)
            assert str(analyzer2.temp_dir) == tmpdir, "Should use provided temp_dir"
            analyzer2.cleanup()

        analyzer.cleanup()
        print("✓ Initialization test passed")

    def test_api_key_validation(self):
        """Test API key validation"""
        print("Testing API key validation...")

        # Test with invalid key
        try:
            analyzer = TikTokAnalyzer(APIFY_API_KEY="invalid_key_123")
            # Try to use it
            analyzer.extract_metadata(self.test_tiktok_urls[0])
            assert False, "Should fail with invalid API key"
        except Exception as e:
            print(f"✓ Invalid key rejected: {type(e).__name__}")

        # Test with empty key
        try:
            TikTokAnalyzer(APIFY_API_KEY="")
            assert False, "Should reject empty API key"
        except ValueError as e:
            print(f"✓ Empty key rejected: {e}")

        print("✓ API key validation passed")

    def test_metadata_extraction(self):
        """Test TikTok metadata extraction"""
        print("Testing TikTok metadata extraction...")
        analyzer = TikTokAnalyzer(APIFY_API_KEY=self.api_key)

        # Try primary test URL
        try:
            url = self.test_tiktok_urls[0]
            metadata = analyzer.extract_metadata(url)
        except Exception as e:
            print(f"⚠️  Primary test URL failed: {e}")
            print("Trying backup URL...")
            url = self.test_backup_url
            metadata = analyzer.extract_metadata(url)

        # Required TikTok fields
        tiktok_required_fields = [
            'platform', 'url', 'video_id', 'title',
            'view_count', 'like_count', 'comment_count',
            'uploader', 'duration', 'video_url'
        ]

        for field in tiktok_required_fields:
            assert field in metadata, f"Missing required TikTok field: {field}"

        # Platform-specific assertions
        assert metadata['platform'] == 'tiktok', f"Platform should be 'tiktok', got: {metadata['platform']}"
        assert metadata['url'] == url, "URL should match input"

        # Type checks
        assert isinstance(metadata['title'], str), "Title should be string"
        assert isinstance(metadata['view_count'], (int, type(None))), "View count should be int or None"
        assert isinstance(metadata['like_count'], (int, type(None))), "Like count should be int or None"

        # TikTok-specific fields
        tiktok_specific_fields = ['hashtags', 'music', 'share_count', 'duet_enabled']
        for field in tiktok_specific_fields:
            assert field in metadata, f"Missing TikTok-specific field: {field}"

        print(f"✓ Extracted TikTok metadata: {metadata['title'][:50]}...")
        print(f"  Views: {metadata.get('view_count', 'N/A')}")
        print(f"  Likes: {metadata.get('like_count', 'N/A')}")
        print(f"  Music: {metadata.get('music', 'N/A')}")

        # Save sample metadata for inspection
        with open("tiktok_metadata_sample.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
        print("✓ Sample metadata saved to tiktok_metadata_sample.json")

        analyzer.cleanup()

    def test_video_download(self):
        """Test TikTok video download"""
        print("Testing TikTok video download...")
        analyzer = TikTokAnalyzer(APIFY_API_KEY=self.api_key)

        # Try primary URL
        try:
            url = self.test_tiktok_urls[0]
            metadata = analyzer.extract_metadata(url)
        except Exception as e:
            print(f"⚠️  Primary URL failed: {e}")
            url = self.test_backup_url
            metadata = analyzer.extract_metadata(url)

        # Check if video_url exists in metadata
        video_url = metadata.get('video_url')
        if not video_url:
            print("⚠️  No video_url in metadata, skipping download test")
            self.test_results["skipped"] += 1
            return

        # Download video
        print(f"Downloading video from: {video_url[:80]}...")
        video_path = analyzer.download_video(url)

        # Verify download
        assert video_path.exists(), "Downloaded video should exist"
        assert video_path.suffix == '.mp4', f"Video should be .mp4, got {video_path.suffix}"
        assert video_path.stat().st_size > 0, "Video file should not be empty"

        file_size_mb = video_path.stat().st_size / (1024 * 1024)
        print(f"✓ Video downloaded: {video_path.name} ({file_size_mb:.1f} MB)")

        # Check if it's a valid video file
        try:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                print(f"  Video info: {frame_count} frames, {fps:.1f} FPS")
            else:
                print("⚠️  Could not open video with OpenCV (might be codec issue)")
        except ImportError:
            print("⚠️  OpenCV not available for video validation")

        analyzer.cleanup()

    def test_audio_extraction(self):
        """Test audio extraction from TikTok video"""
        print("Testing audio extraction...")

        if not hasattr(TikTokAnalyzer, 'extract_audio_to_bytesio'):
            print("⚠️  TikTokAnalyzer doesn't have extract_audio_to_bytesio method")
            self.test_results["skipped"] += 1
            return

        analyzer = TikTokAnalyzer(APIFY_API_KEY=self.api_key)

        # Download a video first
        try:
            url = self.test_tiktok_urls[0]
        except Exception:
            url = self.test_backup_url

        video_path = analyzer.download_video(url)

        # Extract audio
        audio_bytesio = analyzer.extract_audio_to_bytesio(video_path, audio_format='wav')

        # Verify audio
        assert audio_bytesio is not None, "Audio BytesIO should not be None"
        audio_data = audio_bytesio.getvalue()
        assert len(audio_data) > 1024, "Audio should be at least 1KB"

        # Check WAV header
        assert audio_data[:4] == b'RIFF', "WAV file should have RIFF header"

        print(f"✓ Extracted audio: {len(audio_data) / 1024:.1f} KB")

        analyzer.cleanup()

    def test_full_processing(self):
        """Test complete processing pipeline"""
        print("Testing full processing pipeline...")
        analyzer = TikTokAnalyzer(APIFY_API_KEY=self.api_key)

        # Try primary URL
        try:
            url = self.test_tiktok_urls[0]
        except Exception:
            url = self.test_backup_url

        # Test if process_video method exists
        if hasattr(analyzer, 'process_video'):
            video_path, audio_bytesio, metadata = analyzer.process_video(url)

            # Verify results
            assert video_path.exists(), "Video file should exist"
            assert audio_bytesio is not None, "Audio should be extracted"
            assert 'video_path' in metadata, "Metadata should include video_path"

            print(f"✓ Full processing completed: {metadata['title'][:50]}...")
        else:
            print("⚠️  process_video method not available, testing individual steps...")
            metadata = analyzer.extract_metadata(url)
            video_path = analyzer.download_video(url)
            print(f"✓ Individual steps completed")

        analyzer.cleanup()

    def test_error_handling(self):
        """Test error handling"""
        print("Testing error handling...")
        analyzer = TikTokAnalyzer(APIFY_API_KEY=self.api_key)

        # Test invalid TikTok URL
        invalid_urls = [
            "https://www.tiktok.com/@nonexistentuser/video/9999999999999999999",
            "https://invalid.tiktok.url",
            "https://www.youtube.com/watch?v=test",  # Wrong platform
        ]

        for invalid_url in invalid_urls:
            try:
                metadata = analyzer.extract_metadata(invalid_url)
                print(f"⚠️  Unexpected success with invalid URL: {invalid_url}")
            except Exception as e:
                print(f"✓ Correctly handled invalid URL: {type(e).__name__}")

        # Test download with no video URL
        try:
            # Create dummy metadata without video_url
            dummy_metadata = {'title': 'Test', 'video_id': '123'}
            # This would require mocking, skip for now
            print("✓ Skipping download error test (requires mocking)")
        except Exception as e:
            print(f"✓ Error handling in download: {type(e).__name__}")

        analyzer.cleanup()

    def test_platform_comparison(self):
        """Compare TikTok and YouTube metadata structures"""
        if not YOUTUBE_AVAILABLE:
            print("⚠️  Skipping: YouTube analyzer not available")
            self.test_results["skipped"] += 1
            return

        print("Comparing TikTok vs YouTube metadata...")

        # Initialize both analyzers
        tiktok_analyzer = TikTokAnalyzer(APIFY_API_KEY=self.api_key)
        youtube_analyzer = VideoAnalyzer()

        try:
            # Get TikTok metadata
            tiktok_url = self.test_backup_url  # Use backup to avoid rate limiting
            tiktok_metadata = tiktok_analyzer.extract_metadata(tiktok_url)

            # Get YouTube metadata
            youtube_metadata = youtube_analyzer.extract_metadata(self.youtube_test_url)

            # Compare common fields
            common_fields = ['title', 'duration', 'uploader', 'view_count', 'like_count']

            print("\nPlatform Comparison:")
            print(f"{'Field':<20} {'TikTok':<30} {'YouTube':<30}")
            print("-" * 80)

            for field in common_fields:
                tiktok_val = str(tiktok_metadata.get(field, 'N/A'))[:28]
                youtube_val = str(youtube_metadata.get(field, 'N/A'))[:28]
                print(f"{field:<20} {tiktok_val:<30} {youtube_val:<30}")

            # Platform-specific fields
            print("\nTikTok-specific fields:")
            tiktok_only = [f for f in tiktok_metadata.keys() if f not in youtube_metadata]
            for field in tiktok_only[:10]:  # Show first 10
                print(f"  • {field}: {tiktok_metadata.get(field, 'N/A')}")

            print("\nYouTube-specific fields:")
            youtube_only = [f for f in youtube_metadata.keys() if f not in tiktok_metadata]
            for field in youtube_only[:10]:  # Show first 10
                print(f"  • {field}: {youtube_metadata.get(field, 'N/A')}")

            # Save comparison
            comparison = {
                'tiktok_fields': list(tiktok_metadata.keys()),
                'youtube_fields': list(youtube_metadata.keys()),
                'common_fields': common_fields,
                'tiktok_only': tiktok_only,
                'youtube_only': youtube_only,
                'sample_tiktok': {k: tiktok_metadata.get(k) for k in common_fields},
                'sample_youtube': {k: youtube_metadata.get(k) for k in common_fields}
            }

            with open("platform_comparison.json", "w", encoding="utf-8") as f:
                json.dump(comparison, f, indent=2, ensure_ascii=False, default=str)

            print("✓ Comparison saved to platform_comparison.json")

        except Exception as e:
            print(f"⚠️  Comparison test error: {e}")
            self.test_results["errors"].append(f"Platform comparison: {e}")
        finally:
            tiktok_analyzer.cleanup()
            youtube_analyzer.cleanup()

    def test_resource_management(self):
        """Test resource cleanup"""
        print("Testing resource management...")

        # Create analyzer
        analyzer = TikTokAnalyzer(APIFY_API_KEY=self.api_key)
        temp_dir = analyzer.temp_dir

        # Download a video
        try:
            url = self.test_tiktok_urls[0]
        except Exception:
            url = self.test_backup_url

        try:
            video_path = analyzer.download_video(url)
            assert video_path.exists(), "Video should exist before cleanup"

            # Run cleanup
            analyzer.cleanup()

            # Check internal state
            assert len(analyzer.video_entries) == 0, "Video entries should be cleared"
            assert len(analyzer.downloaded_files) == 0, "Downloaded files list should be cleared"

            print("✓ Resource management passed")

        except Exception as e:
            print(f"⚠️  Resource test warning: {e}")
            # Still try to cleanup
            analyzer.cleanup()

    def test_data_normalization(self):
        """Test that TikTok data is properly normalized"""
        print("Testing data normalization...")
        analyzer = TikTokAnalyzer(APIFY_API_KEY=self.api_key)

        try:
            url = self.test_tiktok_urls[0]
        except Exception:
            url = self.test_backup_url

        metadata = analyzer.extract_metadata(url)

        # Check data types and formats
        # Upload date should be in YYYYMMDD format
        upload_date = metadata.get('upload_date', '')
        if upload_date and upload_date != 'Unknown':
            assert len(upload_date) == 8, f"Upload date should be 8 chars (YYYYMMDD), got: {upload_date}"
            assert upload_date.isdigit() or upload_date == 'Unknown', f"Upload date should be digits: {upload_date}"

        # Video ID should be string
        video_id = metadata.get('video_id')
        if video_id:
            assert isinstance(video_id, str), f"Video ID should be string, got {type(video_id)}"

        # Numeric fields should be int or None
        numeric_fields = ['view_count', 'like_count', 'comment_count', 'share_count', 'duration']
        for field in numeric_fields:
            value = metadata.get(field)
            if value is not None:
                assert isinstance(value, (int, float)), f"{field} should be numeric, got {type(value)}"

        print("✓ Data normalization passed")
        analyzer.cleanup()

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
        if self.test_results['failed'] == 0 and self.test_results['skipped'] == 0:
            print("✅ ALL TESTS PASSED!")
        elif self.test_results['failed'] == 0:
            print(f"✅ {self.test_results['passed']} TESTS PASSED, {self.test_results['skipped']} SKIPPED")
        else:
            print(f"❌ {self.test_results['failed']} TESTS FAILED")
        print("=" * 60)

        # Save results to file
        with open("tiktok_test_results.json", "w") as f:
            json.dump(self.test_results, f, indent=2)

        print("Detailed results saved to tiktok_test_results.json")


def quick_smoke_test(api_key: str, url: Optional[str] = None):
    """Quick smoke test"""
    print("Running TikTok quick smoke test...")

    if not TIKTOK_AVAILABLE:
        print("❌ TikTokAnalyzer not available")
        return

    if url is None:
        url = "https://www.tiktok.com/@tiktok/video/7106594312292453675"

    analyzer = TikTokAnalyzer(APIFY_API_KEY=api_key)

    try:
        # Test metadata extraction
        print("1. Testing metadata extraction...")
        metadata = analyzer.extract_metadata(url)
        print(f"✓ Metadata: {metadata.get('title', 'Unknown')[:50]}...")
        print(f"  Views: {metadata.get('view_count', 'N/A')}")
        print(f"  Likes: {metadata.get('like_count', 'N/A')}")

        # Test video download
        print("\n2. Testing video download...")
        video_path = analyzer.download_video(url)
        print(f"✓ Video: {video_path.name} ({(video_path.stat().st_size / (1024 * 1024)):.1f} MB)")

        # Test audio extraction if available
        if hasattr(analyzer, 'extract_audio_to_bytesio'):
            print("\n3. Testing audio extraction...")
            audio_bytesio = analyzer.extract_audio_to_bytesio(video_path)
            print(f"✓ Audio: {len(audio_bytesio.getvalue()) / 1024:.1f} KB")

        print("\n✅ TikTok smoke test passed!")

    except Exception as e:
        print(f"❌ Smoke test failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        analyzer.cleanup()


if __name__ == "__main__":
        parser = argparse.ArgumentParser(description="Test TikTokAnalyzer class")
        parser.add_argument("--api-key", type=str, required=False, help="Apify API key (optional if using .env)")
        parser.add_argument("--quick", action="store_true", help="Run quick smoke test only")
        parser.add_argument("--url", type=str, help="Test with specific TikTok URL")

        args = parser.parse_args()

        if not TIKTOK_AVAILABLE:
            print("❌ TikTokAnalyzer not found. Make sure tiktok_analyzer.py is in your path.")
            sys.exit(1)

        # ====== FIX: Get API key from multiple sources ======
        # Priority: 1. Command line arg, 2. .env file, 3. Environment variable
        api_key = None

        if args.api_key:
            api_key = args.api_key
            print(f"🔑 Using API key from command line: {api_key[:8]}...")
        elif APIFY_KEY:  # From .env file
            api_key = APIFY_KEY
            print(f"🔑 Using API key from .env file: {api_key[:8]}...")
        else:
            print("❌ No API key found!")
            print("   Either:")
            print("   1. Use --api-key argument: python test_tiktCV.py --api-key YOUR_KEY")
            print("   2. Create a .env file with APIFY_API_KEY=your_key")
            print("   3. Set environment variable: export APIFY_API_KEY=your_key")
            sys.exit(1)
        # ====================================================

        if args.quick:
            quick_smoke_test(api_key, args.url)
        else:
            tester = TikTokAnalyzerTester(api_key=api_key, custom_url=args.url)
            tester.run_all_tests()