import io
import subprocess
import glob
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path

from base_analyzer import BaseAnalyzer


class TikTokAnalyzer(BaseAnalyzer):
    """
    Standalone TikTok video analyzer using Apify for metadata and yt-dlp for downloads.

    Inherits all shared OpenCV / librosa / audio-extraction / cleanup logic from
    BaseAnalyzer; only the TikTok-specific metadata + download methods live here.
    """

    def __init__(self, APIFY_API_KEY: str, temp_dir: Optional[str] = None):
        # Apify Configuration - REQUIRED for TikTok metadata
        if not APIFY_API_KEY:
            raise ValueError("Apify API key is required for TikTokAnalyzer")

        # Set up shared state (temp_dir, video_entries, downloaded_files, cleanup) first.
        super().__init__(temp_dir)

        from apify_client import ApifyClient
        self.apify_client = ApifyClient(APIFY_API_KEY)
        self.tiktok_actor_id = "clockworks/tiktok-scraper"

        # Verify yt-dlp is installed
        self._check_ytdlp()

        print(f"✅ TikTokAnalyzer initialized | Temp dir: {self.temp_dir}")

    def _check_ytdlp(self):
        """Verify yt-dlp is installed"""
        try:
            result = subprocess.run(['yt-dlp', '--version'], capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✅ yt-dlp version: {result.stdout.strip()}")
            else:
                raise FileNotFoundError
        except FileNotFoundError:
            print("⚠️  WARNING: yt-dlp not found! Install with: pip install yt-dlp")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()

    # ==================== TIKTOK-SPECIFIC METHODS ====================

    def extract_metadata(self, url: str) -> Dict[str, Any]:
        """
        Extract TikTok metadata using Apify scraper.
        Returns normalized metadata matching our analysis schema.
        """
        try:
            actor_client = self.apify_client.actor(self.tiktok_actor_id)
            run_input = {
                "postURLs": [url],
                "maxItems": 1,
                "extendOutputFunction": """async ({ data, item, page, request, customData, Apify }) => {
                    return item;
                }""",
                "proxyConfiguration": {"useApifyProxy": True},
            }

            print(f"🔍 Fetching TikTok metadata: {url}")
            run = actor_client.call(run_input=run_input)

            dataset_client = self.apify_client.dataset(run["defaultDatasetId"])
            items = list(dataset_client.iterate_items(limit=1))

            if not items:
                raise Exception("No data returned from Apify scraper")

            item = items[0]
            print(f"✅ Got data from Apify. Keys: {list(item.keys())}")

            metadata = self._normalize_tiktok_metadata(item, url)
            return metadata

        except Exception as e:
            raise Exception(f"❌ Failed to extract TikTok metadata: {str(e)}")

    def _normalize_tiktok_metadata(self, raw_data: Dict, url: str) -> Dict[str, Any]:
        """Normalize Apify's TikTok data to our standard format"""

        video_meta = raw_data.get("videoMeta", {})
        author_meta = raw_data.get("authorMeta", {})
        music_meta = raw_data.get("musicMeta", {})
        media_urls = raw_data.get("mediaUrls", [])

        video_url = media_urls[0] if media_urls else None

        metadata = {
            # Core identification
            "platform": "tiktok",
            "url": url,
            "video_url": video_url,
            "video_id": raw_data.get("id", ""),

            # Content
            "title": (raw_data.get("text") or "TikTok Video")[:200],
            "description": (raw_data.get("text") or "")[:500],

            # Video info
            "duration": video_meta.get("duration", 0),
            "cover_url": video_meta.get("coverUrl") or video_meta.get("cover"),
            "width": video_meta.get("width", 0),
            "height": video_meta.get("height", 0),

            # Engagement stats
            "view_count": raw_data.get("playCount", 0),
            "like_count": raw_data.get("diggCount", 0),
            "comment_count": raw_data.get("commentCount", 0),
            "share_count": raw_data.get("shareCount", 0),
            "collect_count": raw_data.get("collectCount", 0),
            "repost_count": raw_data.get("repostCount", 0),

            # Dates
            "upload_date": self._format_tiktok_date(raw_data.get("createTimeISO")),
            "create_time": raw_data.get("createTime"),

            # Creator info
            "uploader": author_meta.get("nickName") or author_meta.get("name", "Unknown"),
            "uploader_id": author_meta.get("id", ""),
            "uploader_username": author_meta.get("name", ""),
            "uploader_verified": author_meta.get("verified", False),
            "uploader_followers": author_meta.get("fans", 0),
            "uploader_following": author_meta.get("following", 0),
            "uploader_likes": author_meta.get("heart", 0),
            "uploader_videos": author_meta.get("video", 0),
            "uploader_avatar": author_meta.get("avatar"),

            # Music
            "music": music_meta.get("musicName") or music_meta.get("title", ""),
            "music_author": music_meta.get("musicAuthor") or music_meta.get("authorName", ""),
            "music_id": music_meta.get("musicId") or music_meta.get("id", ""),
            "music_url": music_meta.get("playUrl"),
            "music_original": music_meta.get("musicOriginal", False),

            # Hashtags
            "hashtags": [
                tag.get("name", "") if isinstance(tag, dict) else str(tag)
                for tag in raw_data.get("hashtags", [])[:10]
            ],

            # TikTok-specific features
            "is_ad": raw_data.get("isAd", False),
            "is_sponsored": raw_data.get("isSponsored", False),
            "is_slideshow": raw_data.get("isSlideshow", False),
            "is_pinned": raw_data.get("isPinned", False),
            "duet_enabled": raw_data.get("duetEnabled", True),
            "stitch_enabled": raw_data.get("stitchEnabled", True),
            "location_created": raw_data.get("locationCreated", ""),
            "text_language": raw_data.get("textLanguage", ""),

            # Mentions
            "mentions": raw_data.get("mentions", []),

            # URLs
            "web_video_url": raw_data.get("webVideoUrl", url),
            "media_urls": media_urls,

            # Raw data for debugging
            "_raw_video_meta": video_meta,
            "_raw_author_meta": author_meta,

            # Audio metadata placeholders
            "audio_sample_rate": None,
            "audio_channels": None,
            "audio_duration": video_meta.get("duration"),
            "audio_bitrate": None,
        }

        return metadata

    def _format_tiktok_date(self, iso_date: Optional[str]) -> str:
        """Convert ISO date to YYYYMMDD format"""
        if not iso_date:
            return "Unknown"
        try:
            date_part = iso_date.split("T")[0]
            return date_part.replace("-", "")
        except Exception:
            return str(iso_date)

    def download_video(self, url: str, custom_filename: Optional[str] = None, metadata: Optional[Dict] = None) -> Path:
        """
        Download TikTok video using yt-dlp.

        Args:
            url: TikTok video URL
            custom_filename: Optional custom filename (without extension)
            metadata: Optional pre-fetched metadata (to avoid double Apify call)
        """
        try:
            # 1. Use provided metadata or fetch new
            if metadata is None:
                metadata = self.extract_metadata(url)

            # 2. Generate filename
            if not custom_filename:
                safe_title = "".join(
                    c if c.isalnum() or c in ' -_' else '_'
                    for c in metadata.get('title', 'video')[:60]
                )
                filename = f"tiktok_{safe_title}_{metadata.get('video_id', 'unknown')}"
            else:
                filename = custom_filename

            output_template = str(self.temp_dir / f"{filename}.%(ext)s")

            # 3. Download with yt-dlp
            print(f"⬇️  Downloading with yt-dlp: {metadata.get('title', 'Unknown')[:50]}...")

            cmd = [
                'yt-dlp',
                '--no-warnings',
                '-f', 'best[ext=mp4]/best',
                '-o', output_template,
                '--no-playlist',
                url
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

            if result.returncode != 0:
                raise Exception(f"yt-dlp error: {result.stderr}")

            # 4. Find the downloaded file
            pattern = str(self.temp_dir / f"{filename}.*")
            files = glob.glob(pattern)

            if not files:
                raise Exception("yt-dlp completed but no file found")

            video_path = Path(files[0])

            # 5. Verify download
            if not video_path.exists() or video_path.stat().st_size == 0:
                raise Exception("Downloaded file is empty or missing")

            file_size_mb = video_path.stat().st_size / (1024 * 1024)

            # 6. Update metadata and store
            metadata['downloaded_path'] = str(video_path)
            metadata['file_size_mb'] = round(file_size_mb, 2)

            self.downloaded_files.append(video_path)
            self.video_entries.append((video_path, None, metadata))

            print(f"✅ Downloaded: {video_path.name} ({file_size_mb:.1f} MB)")
            return video_path

        except FileNotFoundError:
            raise Exception("yt-dlp not found. Install with: pip install yt-dlp")
        except subprocess.TimeoutExpired:
            raise Exception("Download timed out after 120 seconds")
        except Exception as e:
            raise Exception(f"❌ Failed to download TikTok video: {str(e)}")

    def process_video(self, url: str) -> Tuple[Path, io.BytesIO, Dict[str, Any]]:
        """
        Process a single video: fetch metadata, download, extract audio.

        OPTIMIZED: Only calls Apify once (metadata is passed to download_video)
        """
        try:
            # 1. Extract metadata ONCE
            metadata = self.extract_metadata(url)

            # 2. Download video (pass metadata to avoid second Apify call)
            video_path = self.download_video(url, metadata=metadata)

            # 3. Extract audio
            audio_bytesio = self.extract_audio_to_bytesio(video_path)

            # 4. Update metadata with file info
            metadata.update({
                'video_path': str(video_path),
                'video_size_mb': round(video_path.stat().st_size / (1024 * 1024), 2),
                'audio_size_mb': round(len(audio_bytesio.getvalue()) / (1024 * 1024), 2),
                'audio_sample_rate': 44100,
                'audio_channels': 2,
            })

            # 5. Update the stored entry with audio
            for i, (vp, _, m) in enumerate(self.video_entries):
                if vp == video_path:
                    self.video_entries[i] = (video_path, audio_bytesio, metadata)
                    break

            return (video_path, audio_bytesio, metadata)

        except Exception as e:
            raise Exception(f"Failed to process video: {str(e)}")



if __name__ == "__main__":
    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("APIFY_API_KEY")

    if not api_key:
        print("❌ Set APIFY_API_KEY in .env file")
        exit(1)

    test_url = "https://www.tiktok.com/@tiktok/video/7106594312292453675"

    print("=" * 60)
    print("QUICK TEST")
    print("=" * 60)

    with TikTokAnalyzer(api_key) as analyzer:
        # Test metadata
        print("\n1. Testing metadata extraction...")
        metadata = analyzer.extract_metadata(test_url)
        print(f"   Title: {metadata['title'][:50]}...")
        print(f"   Views: {metadata['view_count']:,}")

        # Test download
        print("\n2. Testing video download...")
        video_path = analyzer.download_video(test_url, metadata=metadata)
        print(f"   File: {video_path.name}")

        # Test audio extraction
        print("\n3. Testing audio extraction...")
        audio = analyzer.extract_audio_to_bytesio(video_path)
        print(f"   Audio size: {len(audio.getvalue()) / 1024:.1f} KB")

        print("\n✅ All tests passed!")


