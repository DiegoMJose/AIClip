import io
import subprocess
import threading
import numpy as np
import shutil
import re
import time
import json
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
import sys

from base_analyzer import BaseAnalyzer

@dataclass
class VideoSegment:
    """" Data Class that represents a single segment within a VOD"""
    segment_index: int
    start_time: int
    duration: int
    video_path: Path
    audio_bytesio:Optional[io.BytesIO] = None
    analysis: Optional[Dict[str, Any]] = None
    next_segment: Optional['VideoSegment'] = None

    def __repr__(self) -> str:
        # String Representation
        return f"Segment({self.segment_index}: {self.start_time}s-{self.start_time + self.duration}s)"

    def get_info(self) -> Dict[str, Any]:
        info = {
            # Segment Information, such as the time of the video it starts
            'segment_index': self.segment_index,
            'start_time': self.start_time,
            'duration': self.duration,
            'video_path': str(self.video_path),
            'file_size_mb': round(self.video_path.stat().st_size / (1024 * 1024), 2),
            'has_audio': self.audio_bytesio is not None,
            'has_analysis': self.analysis is not None
        }

        if self.analysis and 'ad_detection' in self.analysis:
            info['ad_detection'] = self.analysis['ad_detection']
            info['likely_ad'] = self.analysis['ad_detection'].get('has_ads', False)
        return info

class SegmentedVOD:
    """ Connects VOD segments using linked list. """
    def __init__(self, url: str, metadata: Dict[str, Any]):
        # Initializes a new segment with a new vod
        self.url = url
        self.metadata = metadata
        self.total_duration = metadata.get('duration', 0)
        self.first_segment: Optional[VideoSegment] = None
        self.last_segment: Optional[VideoSegment] = None
        self.segments_count = 0

    def add_segment(self, segment: VideoSegment) -> None:
        # Add a new segment to the VOD
        if self.first_segment is None:
           self.first_segment = segment
           self.last_segment = segment
        else:
            self.last_segment.next_segment = segment
            self.last_segment = segment
        self.segments_count += 1

    def get_segments(self) -> List[VideoSegment]:
        # Get a list of segments
        segments = []
        current = self.first_segment
        while current:
            segments.append(current)
            current = current.next_segment
        return segments

    def get_segments_by_index(self, index: int) -> Optional[VideoSegment]:
        # Get Segments by Indexes
        current = self.first_segment
        while current:
            if current.segment_index == index:
                return current
            current = current.next_segment
        return None

    def traverse_segments(self):
        # Creates method that allows transversal of said VOD
        current = self.first_segment
        while current:
            yield current
            current = current.next_segment

    def get_total_analyzed_duration(self) -> int:
        # Calculate the total amount of time during VOD
        total = 0
        for segment in self.traverse_segments():
            total += segment.duration
        return total

    def to_dict(self) -> Dict[str, Any]:
        # JSON Dict for Segment information
        segments_info = []
        for segment in self.traverse_segments():
            segments_info.append(segment.get_info())

        return {
            'url': self.url,
            'total_duration': self.total_duration,
            'segments_count': self.segments_count,
            'total_analyzed_duration': self.get_total_analyzed_duration(),
            'segments': segments_info,
            'metadata': self.metadata
        }
# ============================================================================
# MAIN ANALYZER CLASS
# ============================================================================
class TwitchAnalyzer(BaseAnalyzer):
    def __init__(self, TWITCH_ID: str, TWITCH_SECRET: str, temp_dir: Optional[str] = None):
        # Validates to see if I have Twitch API Codes
        if not TWITCH_ID or not TWITCH_SECRET:
            raise ValueError("Twitch Client ID and Client Secret are required for TwitchAnalyzer")

        # Generic temp-dir / video_entries / downloaded_files lifecycle from the base.
        super().__init__(temp_dir)

        self.twitch_id = TWITCH_ID
        self.twitch_secret = TWITCH_SECRET
        self.access_token = None

        # Get OAth Token for API Calls
        self.get_oauth_token()

        # Twitch-specific storage for Segmented VODs
        self.segmented_vods: Dict[str, SegmentedVOD] = {}

        self.stop_event = threading.Event()

        import signal
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)

        print(f"✅ TwitchAnalyzer initialized")
        print(f"   Temp directory: {self.temp_dir}")
        print(f"   API authenticated: {'Yes' if self.access_token else 'No'}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass

    def signal_handler(self, signum, frame):
        # Handles Control + C
        print("\n⏹️  Stop signal received (Ctrl+C)")
        print("   Finishing current segment and saving data...")
        self.stop_event.set()

    def stop_recording(self):
        print("⏹️  Stop requested programmatically")
        self.stop_event.set()

    def cleanup(self):
        """Clean up temporary files and memory"""
        if hasattr(self, 'downloaded_files'):
            for file_path in self.downloaded_files:
                try:
                    if file_path.exists():
                        file_path.unlink()
                except Exception:
                    pass

        if hasattr(self, 'segmented_vods'):
            for url, segmented_vod in self.segmented_vods.items():
                for segment in segmented_vod.traverse_segments():
                    if segment.audio_bytesio is not None:
                        try:
                            segment.audio_bytesio.close()
                        except Exception:
                            pass

        if hasattr(self, 'video_entries'):
            for video_entry in self.video_entries:
                audio_bytesio = video_entry[1] if len(video_entry) > 1 else None
                if audio_bytesio is not None:
                    try:
                        audio_bytesio.close()
                    except Exception:
                        pass

        if hasattr(self, 'cleanup_temp') and self.cleanup_temp:
            if hasattr(self, 'temp_dir') and self.temp_dir.exists():
                try:
                    shutil.rmtree(self.temp_dir)
                except Exception:
                    pass

    def get_oauth_token(self) -> None:
        # Set parameters
        auth_url = "https://id.twitch.tv/oauth2/token"
        params = {
            'client_id': self.twitch_id,
            'client_secret': self.twitch_secret,
            'grant_type': 'client_credentials'
        }
        # Try to access Twitch API, raise errors also
        try:
            print("🔐 Authenticating with Twitch API...")
            response = requests.post(auth_url, params=params, timeout=10)
            response.raise_for_status()  # Raise exception for bad status codes

            token_data = response.json()
            self.access_token = token_data['access_token']
            print(f"✅ Twitch OAuth token obtained (expires in {token_data.get('expires_in', 0)}s)")

        except requests.exceptions.RequestException as e:
            raise Exception(f"Failed to get Twitch OAuth token. Check your credentials. Error: {str(e)}")

    def make_twitch_api_request(self, endpoint: str, params: Optional[Dict] = None ) -> Dict[str, Any]:
        if not self.access_token:
            raise Exception("Not authenticated. Call get_oauth_token() first.")
        # Authorize with Twitch ID
        headers = {
            'Client-ID': self.twitch_id,
            'Authorization' : f'Bearer {self.access_token}'
        }
        # Heix is Twitch Base API ID
        base_url = "https://api.twitch.tv/helix/"
        url = f"{base_url}{endpoint}"
        # After you try the header, you wait for response
        try:
            response = requests.get(url, headers=headers, params=params, timeout=15)
            response.raise_for_status()
            return response.json()
        # If error is raised, retry, than raise error again
        except requests.exceptions.HTTPError as e:
            if response.status_code == 401:
                # Token expired, try to refresh
                print("🔄 Access token expired, refreshing...")
                self.get_oauth_token()
                # Retry with new token
                headers['Authorization'] = f'Bearer {self.access_token}'
                response = requests.get(url, headers=headers, params=params, timeout=15)
                response.raise_for_status()
                return response.json()
            else:
                raise Exception(f"Twitch API error {response.status_code}: {response.text}")

        except requests.exceptions.RequestException as e:
            raise Exception(f"Twitch API request failed: {str(e)}")

    def detect_content_type(self, url: str) -> str:
        url_lower = url.lower()
        # If, Else to determine if the url has clips or videos in url to determine content type
        if '/clip/' in url_lower or 'clips.twitch.tv' in url_lower:
            return 'clip'

        elif '/videos/' in url_lower:
            return 'vod'

        else:
            raise ValueError(f'Unknown Twitch content. Got: {url}')

    def extract_metadata(self, url: str) -> Dict[str, Any]:
        # Extract MetaData depending on the content type
        try:
            content_type = self.detect_content_type(url)

            if content_type == 'clip':
                return self.extract_clip_metadata(url)
            else:   # If not clips it can only be video
                return self.extract_vod_metadata(url)

        except Exception as e:
            raise Exception(f"Failed to extract Twitch metadata: {str(e)}")

    def extract_vod_metadata(self, url: str) -> Dict[str, Any]:
        # If the URL doesn't match raise error, we proceed
        match = re.search(r'/videos/(\d+)', url)
        if not match:
            raise ValueError(f"Invalid VOD URL format. Expected /videos/bunchanumbers, but instead got: {url}")

        video_id = match.group(1)
        # Collect data using twitch API requests. Raise an error to handle access just incase
        data = self.make_twitch_api_request("videos", {'id': video_id})
        if not data.get('data'):
            raise Exception(f"No VDO data returned from Twitch API for ID: {video_id}")

        video_data = data['data'][0]

        user_id = video_data['user_id']
        user_data = self.make_twitch_api_request("users", {'id': user_id})
        user_info = user_data['data'][0] if user_data.get('data') else {}

        game_info = {}
        if video_data.get('game_id'):
            game_data = self.make_twitch_api_request("games", {'id': video_data['game_id']})
            game_info = game_data['data'][0] if game_data.get('data') else {}
        # Normalize information attained from API
        return self.normalize_vod_metadata(video_data, user_info, game_info, url)

    def extract_clip_metadata(self, url: str) -> Dict[str, Any]:
        clip_slug = None
        # If the format isn't clips of some sort you raise an error
        if 'clips.twitch.tv' in url:
            # Format: https://clips.twitch.tv/ClipSlug
            clip_slug = url.split('/')[-1].split('?')[0]
        else:
            # Format: https://www.twitch.tv/streamer/clip/ClipSlug
            match = re.search(r'/clip/([^/?]+)', url)
            if not match:
                raise ValueError(f"Invalid clip URL format. Expected '/clip/NAME' or clips.twitch.tv. Got: {url}")
            clip_slug = match.group(1)
            # Collect data to eventually normalize
        data = self.make_twitch_api_request("clips", {'id': clip_slug})

        if not data.get('data'):
            raise Exception(f"No clip data returned from Twitch API for slug: {clip_slug}")

        clip_data = data['data'][0]

        # Normalize to standard format
        return self.normalize_clip_metadata(clip_data, url)

    def normalize_vod_metadata(self, video_data: Dict, user_data: Dict, game_data: Dict, url: str) -> Dict[str, Any]:
        duration_seconds = self.parse_iso_duration(video_data.get('duration', ''))

        video_type = video_data.get('type', 'vod')
        if video_type == 'highlight':
            display_type = 'highlight'
        elif video_type == 'archive':
            display_type = 'vod'
        else:
            display_type = video_type

        # Build normalized metadata
        metadata = {
            # Core identification
            "platform": "twitch",
            "url": url,
            "video_id": video_data.get('id', ''),
            "video_type": display_type,
            "twitch_video_type": video_type,

            # Content
            "title": video_data.get('title', 'Twitch VOD')[:200],
            "description": video_data.get('description', '')[:500],

            # Video info
            "duration": duration_seconds,
            "cover_url": video_data.get('thumbnail_url', '').replace('%{width}', '1280').replace('%{height}', '720'),
            "width": 1280,  # Typical Twitch VOD resolution
            "height": 720,

            # Engagement stats
            "view_count": video_data.get('view_count', 0),
            "like_count": 0,  # VODs don't have like counts in basic API
            "comment_count": 0,  # Would need separate API calls
            "share_count": 0,

            # Dates
            "upload_date": video_data.get('created_at', '').split('T')[0].replace('-', ''),
            "create_time": video_data.get('created_at', ''),

            # Streamer info
            "uploader": user_data.get('display_name', 'Unknown'),
            "uploader_id": user_data.get('id', ''),
            "uploader_username": user_data.get('login', ''),
            "uploader_avatar": user_data.get('profile_image_url', ''),

            # Game/category info
            "game": game_data.get('name', ''),
            "game_id": game_data.get('id', ''),

            # Twitch-specific
            "language": video_data.get('language', ''),
            "viewable": video_data.get('viewable', 'public'),

            # Raw data for debugging
            "raw_video_data": video_data,
            "raw_user_data": user_data,

            # Audio metadata placeholders (filled during analysis)
            "audio_sample_rate": None,
            "audio_channels": None,
            "audio_duration": None,
            "audio_bitrate": None,
        }

        return metadata


    def normalize_clip_metadata(self, clip_data: Dict, url: str) -> Dict[str, Any]:
        metadata = {
            # Core identification
            "platform": "twitch",
            "url": url,
            "video_id": clip_data.get('id', ''),
            "video_type": "clip",

            # Content
            "title": clip_data.get('title', 'Twitch Clip')[:200],

            # Video info
            "duration": clip_data.get('duration', 0),
            "cover_url": clip_data.get('thumbnail_url', ''),
            "width": clip_data.get('thumbnail_width', 1280),
            "height": clip_data.get('thumbnail_height', 720),

            # Engagement stats
            "view_count": clip_data.get('view_count', 0),

            # Dates
            "upload_date": clip_data.get('created_at', '').split('T')[0].replace('-', ''),
            "create_time": clip_data.get('created_at', ''),

            # Creator info
            "creator": clip_data.get('creator_name', ''),
            "creator_id": clip_data.get('creator_id', ''),

            # Streamer info
            "uploader": clip_data.get('broadcaster_name', ''),
            "uploader_id": clip_data.get('broadcaster_id', ''),

            # Game info
            "game": clip_data.get('game_id', ''),  # This is game ID, not name

            # URLs
            "embed_url": clip_data.get('embed_url', ''),

            # Raw data
            "raw_clip_data": clip_data,

            # Audio metadata placeholders
            "audio_sample_rate": None,
            "audio_channels": None,
            "audio_duration": None,
            "audio_bitrate": None,
        }

        return metadata

    def parse_iso_duration(self, duration_str: str) -> float:
        if not duration_str:
            return 0.0

        # Check if it's in Twitch's format (e.g., "1h44m16s") vs ISO format ("PT1H44M16S")
        if duration_str.startswith('PT'):
            # ISO format: remove 'PT' prefix
            duration_str = duration_str[2:]
        else:
            # Twitch format: keep as is (e.g., "1h44m16s")
            pass

        total_seconds = 0

        # Parse hours (if present) - handle both 'H' and 'h'
        if 'H' in duration_str.upper():
            hours_part = duration_str.split('H')[0] if 'H' in duration_str else duration_str.split('h')[0]
            try:
                hours = float(hours_part)
                total_seconds += hours * 3600
                # Remove the hours part from the string
                if 'H' in duration_str:
                    duration_str = duration_str.split('H', 1)[1]
                else:
                    duration_str = duration_str.split('h', 1)[1]
            except (ValueError, IndexError):
                pass

        # Parse minutes (if present) - handle both 'M' and 'm'
        if 'M' in duration_str.upper():
            minutes_part = duration_str.split('M')[0] if 'M' in duration_str else duration_str.split('m')[0]
            try:
                minutes = float(minutes_part)
                total_seconds += minutes * 60
                # Remove the minutes part from the string
                if 'M' in duration_str:
                    duration_str = duration_str.split('M', 1)[1]
                else:
                    duration_str = duration_str.split('m', 1)[1]
            except (ValueError, IndexError):
                pass

        # Parse seconds (if present) - handle both 'S' and 's'
        if 'S' in duration_str.upper():
            seconds_part = duration_str.split('S')[0] if 'S' in duration_str else duration_str.split('s')[0]
            try:
                seconds = float(seconds_part)
                total_seconds += seconds
            except ValueError:
                pass

        return total_seconds

    def download_content(self, url: str, content_type: str, start_time: Optional[int] = None,
                         duration: Optional[int] = None, segment_index: int = 0) -> Path:

        try:
            # Generate filename based on content type
            if content_type == 'clip':
                filename = f"clip_{segment_index:03d}.mp4"
            else:  # vod
                if start_time is not None and duration is not None:
                    filename = f"vod_segment_{segment_index:03d}_{start_time}s_{duration}s.mp4"
                else:
                    filename = f"vod_full_{segment_index:03d}.mp4"

            output_path = self.temp_dir / filename

            print(f"⬇️  Downloading {content_type} segment {segment_index}...")

            # Format selection. VOD segments are for ANALYSIS only -- we downscale
            # to ~320px and sample ~2fps anyway, so pulling 1080p60 is pure waste
            # (~6-8x the bytes). Use <=480p for VOD analysis; keep full quality for
            # actual clip downloads (those are final content, not analysis input).
            # High-res for a chosen clip span is the clipper's job, fetched later.
            if content_type == 'vod':
                fmt = 'best[height<=480][ext=mp4]/best[height<=480]/best[ext=mp4]/best'
            else:
                fmt = 'best[ext=mp4]/best'

            # Build yt-dlp command
            cmd = [
                'yt-dlp',
                '--no-warnings',
                '-f', fmt,
                '-o', str(output_path),
                '--no-playlist',
                '--retries', '10',
                '--fragment-retries', '10',
            ]

            # Add download sections for VOD segments
            if content_type == 'vod' and start_time is not None and duration is not None:
                # Convert seconds to HH:MM:SS
                start_formatted = f"{start_time // 3600:02d}:{(start_time % 3600) // 60:02d}:{start_time % 60:02d}"
                end_formatted = f"{(start_time + duration) // 3600:02d}:{((start_time + duration) % 3600) // 60:02d}:{(start_time + duration) % 60:02d}"
                cmd.extend(['--download-sections', f'*{start_formatted}-{end_formatted}'])

            # Add Twitch authentication headers
            if self.access_token:
                cmd.extend([
                    '--add-header', f'Authorization: Bearer {self.access_token}',
                    '--add-header', f'Client-Id: {self.twitch_id}'
                ])

            cmd.append(url)

            # Set timeout based on content type
            timeout = 300 if content_type == 'clip' else 1800  # 5min vs 30min

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

            if result.returncode != 0:
                raise Exception(f"yt-dlp error: {result.stderr}")

            # Verify download
            if not output_path.exists() or output_path.stat().st_size == 0:
                raise Exception("Downloaded file is empty or missing")

            file_size_mb = output_path.stat().st_size / (1024 * 1024)
            self.downloaded_files.append(output_path)

            print(f"✅ Downloaded: {filename} ({file_size_mb:.1f} MB)")
            return output_path

        except subprocess.TimeoutExpired:
            raise Exception(f"Download timed out after {timeout} seconds")
        except Exception as e:
            raise Exception(f"❌ Failed to download content: {str(e)}")

    def process_vod_with_pipeline(self, url: str, total_hours: int = 2, segment_minutes: int = 30,
                                  max_segments: Optional[int] = None):
        print(f"\n{'=' * 60}")
        print(f"Starting VOD pipeline processing")
        print(f"URL: {url}")
        print(f"Processing: {total_hours} hours")
        print(f"Segment length: {segment_minutes} minutes")
        print(f"{'=' * 60}")

        # Get VOD metadata
        metadata = self.extract_metadata(url)
        total_vod_duration = metadata.get('duration', 0)

        # Calculate segments
        total_segments = (total_hours * 3600) // (segment_minutes * 60)
        if max_segments:
            total_segments = min(total_segments, max_segments)

        print(f"VOD duration: {total_vod_duration / 3600:.1f}h")
        print(f"Will process {total_segments} segment(s)")

        # Create SegmentedVOD object
        segmented_vod = SegmentedVOD(url, metadata)
        self.segmented_vods[url] = segmented_vod

        # Use ThreadPoolExecutor for pipeline
        with ThreadPoolExecutor(max_workers=2) as executor:
            download_future = None
            segment_index = 0

            while segment_index < total_segments:
                # Calculate segment timing
                start_time = segment_index * segment_minutes * 60
                duration = segment_minutes * 60

                # Adjust last segment if it goes beyond VOD duration
                if start_time + duration > total_vod_duration:
                    duration = total_vod_duration - start_time
                    if duration <= 0:
                        break

                print(f"\n[Pipeline] Processing segment {segment_index + 1}/{total_segments}")
                print(f"   Time: {start_time // 3600}:{(start_time % 3600) // 60:02d} - "
                      f"{(start_time + duration) // 3600}:{((start_time + duration) % 3600) // 60:02d}")

                if download_future is not None:
                    # Wait for previous download to complete
                    try:
                        video_path = download_future.result(timeout=1800)

                        # Start downloading NEXT segment (if any)
                        if segment_index < total_segments - 1:
                            next_start = (segment_index + 1) * segment_minutes * 60
                            next_duration = segment_minutes * 60

                            # Don't exceed VOD duration
                            if next_start + next_duration > total_vod_duration:
                                next_duration = total_vod_duration - next_start

                            if next_duration > 0:
                                print(f"   [Worker 1] Starting download of segment {segment_index + 2}")
                                download_future = executor.submit(
                                    self.download_content,
                                    url, 'vod', next_start, next_duration, segment_index + 1
                                )
                            else:
                                download_future = None
                        else:
                            download_future = None

                        # Analyze CURRENT segment
                        if video_path:
                            print(f"   [Worker 2] Starting analysis of segment {segment_index}")

                            # Create segment object
                            segment = VideoSegment(
                                segment_index=segment_index,
                                start_time=start_time,
                                duration=duration,
                                video_path=video_path
                            )

                            # Analyze segment
                            self.analyze_segment(segment)

                            # Add to segmented VOD
                            segmented_vod.add_segment(segment)

                            # Save intermediate results
                            self.save_vod_progress(segmented_vod)

                    except Exception as e:
                        print(f"   ❌ Segment {segment_index} failed: {e}")
                        # Continue with next segment instead of failing entirely

                else:
                    # First segment - just start download
                    print(f"   [Worker 1] Starting download of segment 1")
                    download_future = executor.submit(
                        self.download_content,
                        url, 'vod', start_time, duration, segment_index
                    )

                segment_index += 1

            # Handle final download if any
            if download_future:
                try:
                    video_path = download_future.result(timeout=1800)
                    if video_path:
                        # Create and analyze final segment
                        segment = VideoSegment(
                            segment_index=segment_index - 1,
                            start_time=start_time - duration,
                            duration=duration,
                            video_path=video_path
                        )
                        self.analyze_segment(segment)
                        segmented_vod.add_segment(segment)
                except Exception as e:
                    print(f"   ❌ Final segment failed: {e}")

        print(f"\n✅ VOD pipeline complete!")
        print(f"   Processed {segmented_vod.segments_count} segments")
        print(f"   Total analyzed: {segmented_vod.get_total_analyzed_duration() / 3600:.1f}h")

        # Generate final summary
        summary = self.generate_vod_summary(segmented_vod)
        self.save_final_results(segmented_vod, summary)

        return segmented_vod

    def process_clip(self, url: str) -> Dict[str, Any]:
        """Process a single clip - download and analyze"""
        print(f"\n{'=' * 60}")
        print(f"Starting clip processing")
        print(f"URL: {url}")
        print(f"{'=' * 60}")

        # Get metadata
        metadata = self.extract_metadata(url)

        # Download clip
        video_path = self.download_content(url, 'clip', segment_index=0)

        # Create segment object (clips are single segments)
        segment = VideoSegment(
            segment_index=0,
            start_time=0,
            duration=metadata.get('duration', 0),
            video_path=video_path
        )

        # Analyze segment
        analysis = self.analyze_segment(segment)

        # Prepare results
        results = {
            'metadata': metadata,
            'analysis': analysis,
            'video_path': str(video_path),
            'segment_info': segment.get_info()
        }

        # Save results
        results_file = self.temp_dir / f"clip_results_{int(time.time())}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"✅ Clip analysis complete!")
        print(f"   Results saved to {results_file}")

        return results
    def save_vod_progress(self, segmented_vod: SegmentedVOD) -> None:
        """Save progress during VOD processing."""
        progress_file = self.temp_dir / f"vod_progress_{time.time()}.json"
        with open(progress_file, 'w') as f:
            json.dump(segmented_vod.to_dict(), f, indent=2)
        print(f"   💾 Progress saved to {progress_file.name}")

    def generate_vod_summary(self, segmented_vod: SegmentedVOD) -> Dict[str, Any]:
        segments = segmented_vod.get_segments()
        if not segments:
            return {}
            # Collect video analysis stats
        video_stats = []
        audio_stats = []

        for segment in segments:
            if segment.analysis and 'video_analysis' in segment.analysis:
                video_stats.append(segment.analysis['video_analysis'])
            if segment.analysis and 'audio_analysis' in segment.analysis:
                audio_stats.append(segment.analysis['audio_analysis'])

        summary = {
            'vod_info': {
                'url': segmented_vod.url,
                'total_duration': segmented_vod.total_duration,
                'segments_analyzed': segmented_vod.segments_count,
                'total_analyzed_duration': segmented_vod.get_total_analyzed_duration(),
            },
            'video_summary': self.summarize_video_analysis(video_stats),
            'audio_summary': self.summarize_audio_analysis(audio_stats),
            'processing_timestamp': datetime.now().isoformat()
            }

        return summary

    def summarize_video_analysis(self,video_stats: List[Dict]) -> Dict[str, Any]:
        if not video_stats:
            return {}
        try:
            brightness_means = [v.get('brightness_analysis', {}).get('mean', 0) for v in video_stats if
                                v.get('brightness_analysis')]
            vibrancy_scores = [v.get('color_analysis', {}).get('avg_vibrancy', 0) for v in video_stats if
                               v.get('color_analysis')]
            motion_values = [v.get('motion_analysis', {}).get('avg_motion', 0) for v in video_stats if
                             v.get('motion_analysis')]

            summary = {
                'avg_brightness': float(np.mean(brightness_means)) if brightness_means else 0.0,
                'avg_vibrancy': float(np.mean(vibrancy_scores)) if vibrancy_scores else 0.0,
                'avg_motion': float(np.mean(motion_values)) if motion_values else 0.0,
                'total_frames_analyzed': sum([v.get('video_info', {}).get('frames_analyzed', 0) for v in video_stats]),
            }
        except Exception as e:
            print(f"Warning: Error summarizing video analysis: {e}")
            summary = {}

        return summary

    def summarize_audio_analysis(self, audio_stats: List[Dict]) -> Dict[str, Any]:
        if not audio_stats:
            return {}

        try:
            rms_means = [a.get('energy_analysis', {}).get('rms_mean', 0) for a in audio_stats if
                         a.get('energy_analysis')]
            silence_ratios = [a.get('energy_analysis', {}).get('silence_ratio', 0) for a in audio_stats if
                              a.get('energy_analysis')]
            speech_flags = [1 if a.get('activity_analysis', {}).get('is_predominantly_speech', False) else 0
                            for a in audio_stats if a.get('activity_analysis')]
            tempos = [a.get('rhythm_analysis', {}).get('estimated_tempo_bpm', 0) for a in audio_stats if
                      a.get('rhythm_analysis')]

            summary = {
                'avg_loudness': float(np.mean(rms_means)) if rms_means else 0.0,
                'avg_silence_ratio': float(np.mean(silence_ratios)) if silence_ratios else 0.0,
                'speech_percentage': (float(np.mean(speech_flags)) * 100) if speech_flags else 0.0,
                'avg_tempo': float(np.mean(tempos)) if tempos else 0.0,
            }
        except Exception as e:
            print(f"Warning: Error summarizing audio analysis: {e}")
            summary = {}

        return summary

    def save_final_results(self, segmented_vod: SegmentedVOD, summary: Dict) -> None:
        """Save final VOD analysis results."""
        results_file = self.temp_dir / f"vod_results_{int(time.time())}.json"
        results = {
            'summary': summary,
            'segmented_vod': segmented_vod.to_dict(),
            'analysis_timestamp': datetime.now().isoformat()
        }
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"   📊 Final results saved to {results_file}")

    def analyze_segment(self, segment: VideoSegment) -> Dict[str, Any]:
        print(f"🔍 Analyzing segment {segment.segment_index}...")

        try:
            # 1. Extract audio (same as TikTokAnalyzer)
            audio_bytesio = self.extract_audio_to_bytesio(segment.video_path)
            segment.audio_bytesio = audio_bytesio

            # 2. Video analysis with OpenCV
            video_analysis = self.analyze_video_opencv(segment.video_path)

            # 3. Audio analysis with Librosa
            audio_analysis = self.analyze_audio_librosa(audio_bytesio)

            # 4. Combine results
            segment.analysis = {
                'segment_info': {
                    'index': segment.segment_index,
                    'start_time': segment.start_time,
                    'end_time': segment.start_time + segment.duration,
                    'duration': segment.duration
                },
                'video_analysis': video_analysis,
                'audio_analysis': audio_analysis
            }

            print(f"✅ Segment {segment.segment_index} analyzed")
            return segment.analysis

        except Exception as e:
            print(f"❌ Failed to analyze segment {segment.segment_index}: {e}")
            segment.analysis = {'error': str(e)}
            return segment.analysis

    """
    ========================================
    Live Streaming Methods Section
    ========================================
    """
    def is_channel_live(self, channel_name: str) -> Optional[Dict[str, Any]]:
        try:
            user_data = self.make_twitch_api_request("users", {'login': channel_name})

            if not user_data.get('data'):
                raise ValueError(f"Channel '{channel_name}' not found")

            user_id = user_data['data'][0]['id']

            # Check if streaming
            stream_data = self.make_twitch_api_request("streams", {'user_id': user_id})

            if stream_data.get('data') and len(stream_data['data']) > 0:
                stream_info = stream_data['data'][0]
                print(f"✅ {channel_name} is LIVE!")
                print(f"   Title: {stream_info.get('title', 'N/A')}")
                print(f"   Viewers: {stream_info.get('viewer_count', 0):,}")
                print(f"   Game: {stream_info.get('game_name', 'N/A')}")
                return stream_info
            else:
                print(f"📴 {channel_name} is offline")
                return None

        except Exception as e:
            print(f"❌ Error checking {channel_name}: {e}")
            return None

    def wait_for_stream_start(self, channel_name: str, check_interval: int = 60, max_wait_minutes: int = 120) -> Optional[Dict]:

        print(f" Waiting for {channel_name} to go live...")
        print(f" Checking every {check_interval}s (max{max_wait_minutes} min)")

        checks = 0
        max_checks = (max_wait_minutes * 60) // check_interval

        while checks < max_checks:
            stream_info = self.is_channel_live(channel_name)

            if stream_info:
                return stream_info

            checks += 1
            remaining = max_wait_minutes - (checks * check_interval // 60)
            print(f"   Still offline... ({remaining} min remaining)")
            time.sleep(check_interval)

        print(f"⏰ Timeout: {channel_name} didn't go live in {max_wait_minutes} min")
        return None

    def record_live_segment(self, channel_name: str, duration_minutes: int, segment_index: int) -> Optional[Path]:
        try:
            filename = f"live_{channel_name}_seg{segment_index:03d}.mp4"
            output_path = self.temp_dir / filename

            print(f"🔴 Recording live segment {segment_index} ({duration_minutes} min)...")

            # Build streamlink command
            channel_url = f"https://www.twitch.tv/{channel_name}"

            # NOTE: '--twitch-disable-ads' was REMOVED in streamlink 6+ (we're on
            # 8.x); passing it makes streamlink exit instantly with "unrecognized
            # argument" (looks like a 1s "stream ended"). The OAuth header passed
            # an APP token as a USER OAuth header, which is dubious and
            # unnecessary for public streams (verified: plain streamlink resolves
            # the playlist with no auth). Both removed.
            cmd = [
                'streamlink',
                '--hls-live-edge', '3',  # Stay close to live
                '--stream-segment-attempts', '3',   # renamed from --hls-* in streamlink 6+
                '--stream-segment-timeout', '60',   # renamed from --hls-* in streamlink 6+
                '--retry-open', '5',
                '--output', str(output_path),
                channel_url,
                # Low-res for ANALYSIS (same reason as VOD: we downscale + sample).
                # Comma list = streamlink tries each in order, so it works even if
                # a given stream doesn't offer 480p. A chosen live clip can be
                # re-cut at full quality from the auto-saved VOD after the stream
                # ends (an ended live stream becomes a VOD).
                '480p,360p,worst',
                '--force'
            ]

            # Start recording process
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            # Wait for specified duration
            start_time = time.time()
            duration_seconds = duration_minutes * 60

            while time.time() - start_time < duration_seconds:

                if self.stop_event.is_set():
                    print(f"Stop requested during recording.")
                    break

                if process.poll() is not None:
                    elapsed = time.time() - start_time
                    print(f" Stream ended after {elapsed:.1f}s (partial segment)")
                    break

                time.sleep(1)

            # Stop recording
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()

            # Verify file exists and has content
            if not output_path.exists():
                print(f"   ❌ Recording file not created")
                return None

            file_size_mb = output_path.stat().st_size / (1024 * 1024)
            actual_duration = time.time() - start_time

            # Check if file is too small (< 1MB = probably failed)
            if file_size_mb < 0.5:
                print(f"   ❌ Recording too small ({file_size_mb:.2f} MB)")
                output_path.unlink()  # Delete bad file
                return None

            self.downloaded_files.append(output_path)
            if actual_duration < duration_seconds * 0.9:  # Less than 90% of target
                print(f"   ✅ Partial segment: {filename} ({file_size_mb:.1f} MB, {actual_duration:.1f}s)")
            else:
                print(f"   ✅ Full segment: {filename} ({file_size_mb:.1f} MB)")

            return output_path

        except Exception as e:
            print(f"   ❌ Recording failed: {e}")
            return None

    def process_live_stream(self, channel_name: str, segment_minutes: int = 5, wait_for_live: bool = True,
                            max_segments: Optional[int] = None, keep_videos: bool = False, detect_ads: bool = True) -> SegmentedVOD:

        print(f"\n{'=' * 60}")
        print(f"Starting LIVE stream monitoring")
        print(f"Channel: {channel_name}")
        print(f"Segment length: {segment_minutes} minutes")
        print(f"Keep videos: {keep_videos}")
        print(f"{'=' * 60}\n")

        self.stop_event.clear()

        stream_info = self.is_channel_live(channel_name)
        if not stream_info:
            if wait_for_live:
                stream_info = self.wait_for_stream_start(channel_name)
                if not stream_info:
                    raise Exception(f"{channel_name} never went live")
            else:
                raise Exception(f"{channel_name} is not currently live")

        channel_url = f"https://www.twitch.tv/{channel_name}"
        metadata = {
            'platform': 'twitch',
            'video_type': 'live_stream',
            'channel': channel_name,
            'url': channel_url,
            'stream_id': stream_info.get('id', ''),
            'title': stream_info.get('title', ''),
            'started_at': stream_info.get('started_at', ''),
            'game': stream_info.get('game_name', ''),
            'viewer_count': stream_info.get('viewer_count', 0),
        }

        # Create SegmentedVOD
        segmented_vod = SegmentedVOD(channel_url, metadata)
        self.segmented_vods[channel_url] = segmented_vod

        print(f"🎬 Stream started! Beginning recording pipeline...\n")

        # 2-worker pipeline: Record + Analyze in parallel
        with ThreadPoolExecutor(max_workers=2) as executor:
            record_future = None
            segment_index = 0
            stream_active = True

            while stream_active:
                # ✅ Check stop event
                if self.stop_event.is_set():
                    print(f"\n⏹️  Stop requested - finishing current segment...")
                    break

                # Check max segments limit
                if max_segments and segment_index >= max_segments:
                    print(f"\n📊 Reached max segments limit ({max_segments})")
                    break

                print(f"\n[Pipeline] Processing segment {segment_index + 1}")

                if record_future is not None:
                    # Wait for previous recording to finish
                    try:
                        video_path = record_future.result(timeout=segment_minutes * 60 + 120)

                        # ✅ Start recording NEXT segment (Worker 1)
                        if stream_active and not self.stop_event.is_set():
                            # Check if stream still live
                            if not self.is_channel_live(channel_name):
                                print(f"   📴 Stream has ended")
                                stream_active = False
                            else:
                                print(f"   [Worker 1] Starting recording of segment {segment_index + 2}")
                                record_future = executor.submit(
                                    self.record_live_segment,
                                    channel_name,
                                    segment_minutes,
                                    segment_index + 1
                                )

                        # ✅ Analyze CURRENT segment (Worker 2)
                        if video_path:
                            print(f"   [Worker 2] Analyzing segment {segment_index}")

                            # ✅ Get actual duration from video file
                            try:
                                import cv2
                                cap = cv2.VideoCapture(str(video_path))
                                if cap.isOpened():
                                    fps = cap.get(cv2.CAP_PROP_FPS)
                                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                                    actual_duration = int(frame_count / fps) if fps > 0 else segment_minutes * 60
                                    cap.release()
                                else:
                                    actual_duration = segment_minutes * 60
                            except:
                                actual_duration = segment_minutes * 60

                            # ✅ Create VideoSegment with actual duration
                            segment = VideoSegment(
                                segment_index=segment_index,
                                start_time=segment_index * segment_minutes * 60,
                                duration=actual_duration,
                                video_path=video_path
                            )

                            # Analyze segment
                            self.analyze_segment(segment)

                            # ✅ Detect ads if enabled
                            if detect_ads:
                                ad_detection = self.detect_ads_in_segment(segment)
                                segment.analysis['ad_detection'] = ad_detection

                                if ad_detection['has_ads']:
                                    print(f"   ⚠️  Ads detected (prob: {ad_detection['ad_probability']:.0%})")
                                    print(f"      Indicators: {', '.join(ad_detection['ad_indicators'])}")

                            # Add to segmented VOD
                            segmented_vod.add_segment(segment)

                            # Save progress
                            self.save_vod_progress(segmented_vod)

                            # Delete video if not keeping
                            if not keep_videos:
                                video_path.unlink()
                                print(f"   🗑️  Deleted video file to save space")

                        else:
                            # Recording failed - stream probably ended
                            print(f"   ⚠️  Recording failed - stream may have ended")
                            stream_active = False
                            break

                    except Exception as e:
                        print(f"   ❌ Error processing segment {segment_index}: {e}")
                        # Check if stream still live
                        if not self.is_channel_live(channel_name):
                            print(f"   📴 Stream confirmed ended")
                            stream_active = False
                            break

                else:
                    # ✅ First segment - just start recording
                    print(f"   [Worker 1] Starting initial recording (segment 1)")
                    record_future = executor.submit(
                        self.record_live_segment,
                        channel_name,
                        segment_minutes,
                        segment_index
                    )

                segment_index += 1

            # ✅ Handle final segment if any
            if record_future:
                try:
                    video_path = record_future.result(timeout=segment_minutes * 60 + 120)
                    if video_path:
                        print(f"\n[Pipeline] Processing final segment {segment_index}")

                        # Get actual duration
                        try:
                            import cv2
                            cap = cv2.VideoCapture(str(video_path))
                            if cap.isOpened():
                                fps = cap.get(cv2.CAP_PROP_FPS)
                                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                                actual_duration = int(frame_count / fps) if fps > 0 else segment_minutes * 60
                                cap.release()
                            else:
                                actual_duration = segment_minutes * 60
                        except:
                            actual_duration = segment_minutes * 60

                        segment = VideoSegment(
                            segment_index=segment_index - 1,
                            start_time=(segment_index - 1) * segment_minutes * 60,
                            duration=actual_duration,
                            video_path=video_path
                        )
                        self.analyze_segment(segment)

                        if detect_ads:
                            ad_detection = self.detect_ads_in_segment(segment)
                            segment.analysis['ad_detection'] = ad_detection

                        segmented_vod.add_segment(segment)

                        if not keep_videos and video_path.exists():
                            video_path.unlink()
                except Exception as e:
                    print(f"   ❌ Final segment error: {e}")

            # ✅ ALWAYS save data (even if stopped early)
        print(f"\n💾 Saving collected data...")
        summary = self.generate_vod_summary(segmented_vod)

        # ✅ Add ad statistics to summary
        if detect_ads:
            ad_segments = sum(1 for seg in segmented_vod.traverse_segments()
                              if seg.analysis.get('ad_detection', {}).get('has_ads', False))
            total_segments = segmented_vod.segments_count

            summary['ad_statistics'] = {
                'total_segments': total_segments,
                'ad_segments': ad_segments,
                'clean_segments': total_segments - ad_segments,
                'ad_percentage': round((ad_segments / total_segments * 100), 1) if total_segments > 0 else 0
            }

            print(f"\n📊 Ad Statistics:")
            print(f"   Total segments: {total_segments}")
            print(f"   Clean segments: {total_segments - ad_segments}")
            print(f"   Ad segments: {ad_segments} ({summary['ad_statistics']['ad_percentage']}%)")

        self.save_final_results(segmented_vod, summary)

        print(f"\n{'=' * 60}")
        print(f"✅ Recording stopped")
        print(f"   Channel: {channel_name}")
        print(f"   Segments: {segmented_vod.segments_count}")
        print(f"   Duration: {segmented_vod.get_total_analyzed_duration() / 3600:.2f}h")
        print(f"{'=' * 60}\n")

        return segmented_vod

    def detect_ads_in_segment(self, segment: VideoSegment) -> Dict[str, Any]:
        if not segment.analysis:
            return {'has_ads': False, 'ad_probability': 0.0}

        video_analysis = segment.analysis.get('video_analysis', {})
        audio_analysis = segment.analysis.get('audio_analysis', {})

        ad_indicators = []
        ad_probability = 0.0

        # Indicator 1: Very low motion (ads are often static)
        avg_motion = video_analysis.get('motion_analysis', {}).get('avg_motion', 0)
        if avg_motion < 0.5:  # Threshold for "static"
            ad_indicators.append('low_motion')
            ad_probability += 0.3

        # Indicator 2: Sudden brightness changes (content → ad transition)
        brightness_variation = video_analysis.get('brightness_analysis', {}).get('brightness_variation', 0)
        if brightness_variation > 0.4:  # High variation = scene changes
            ad_indicators.append('brightness_changes')
            ad_probability += 0.2

        # Indicator 3: Audio characteristics (commercial music is different)
        tempo = audio_analysis.get('rhythm_analysis', {}).get('estimated_tempo_bpm', 0)
        harmonic_ratio = audio_analysis.get('spectral_analysis', {}).get('harmonic_ratio', 0)

        # Commercial audio often has:
        # - Consistent tempo (background music)
        # - High harmonic ratio (clean production)
        if 100 < tempo < 140 and harmonic_ratio > 0.7:
            ad_indicators.append('commercial_audio_pattern')
            ad_probability += 0.25

        # Indicator 4: Silence or very loud audio (volume normalization in ads)
        rms_std = audio_analysis.get('energy_analysis', {}).get('rms_std', 0)
        if rms_std < 0.01:  # Very consistent volume
            ad_indicators.append('normalized_audio')
            ad_probability += 0.15

        # Indicator 5: Color vibrancy (ads often more saturated)
        avg_vibrancy = video_analysis.get('color_analysis', {}).get('avg_vibrancy', 0)
        if avg_vibrancy > 0.6:  # High saturation
            ad_indicators.append('high_saturation')
            ad_probability += 0.1

        # Cap probability at 1.0
        ad_probability = min(ad_probability, 1.0)

        has_ads = ad_probability > 0.5  # Threshold for ad detection

        return {
            'has_ads': has_ads,
            'ad_probability': round(ad_probability, 2),
            'ad_indicators': ad_indicators,
            'confidence': 'high' if ad_probability > 0.7 else 'medium' if ad_probability > 0.5 else 'low'
        }
