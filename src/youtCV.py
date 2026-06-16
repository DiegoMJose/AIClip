import yt_dlp
import io
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

from base_analyzer import BaseAnalyzer

class VideoAnalyzer(BaseAnalyzer):
    """
    Creating a configurations for downloading and processing videos.
    temp_dir stores files, but can be created if users don't provide one.

    Inherits all shared OpenCV / librosa / audio-extraction / cleanup logic from
    BaseAnalyzer; only the YouTube-specific download + metadata methods live here.
    """
    def __init__(self, temp_dir: Optional[str] = None):
        # Set up the shared state (temp_dir, video_entries, downloaded_files, cleanup) first.
        super().__init__(temp_dir)

        # yt-dlp configuration options. More options are available in the GIT hub menu.
        self.ydl_options = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': False,
            'skip_download': True,
        }
        # yt-dlp configuration dictionary for download.
        self.download_options = {
            # Download of the video, with 720p
            'format': 'bestvideo[height<=720]+bestaudio/best[height<=720]',
            'quiet': True,  # No extra info
            'no_warnings': True,
            'outtmpl': "%(title)s.%(ext)s",  # Title
            'merge_output_format': 'mp4',   # Downloads as a MP4
            'postprocessors': [{
                'key': 'FFmpegVideoConvertor',
                'preferedformat': 'mp4',
            }],
        }

    # method to extract data. uses url, and Dict of type strings, as parameters
    def extract_metadata(self, url : str) -> Dict[str, Any]:
        # Since im working with API's I need to try and catch errors,
        try:
            # Using my Config options I open up I extract the information from the website
            with yt_dlp.YoutubeDL(self.ydl_options) as ydl:
                info = ydl.extract_info(url, download=False)
                metadata = {
                    # Information I look for on YouTube videos
                    "title": info.get("title", "Unknown"),
                    "duration": info.get("duration", 0),
                    "view_count": info.get("view_count", 0),
                    "like_count": info.get("like_count", 0),
                    "comment_count": info.get("comment_count", 0),
                    "upload_date": info.get("upload_date", "Unknown"),
                    "uploader": info.get("uploader", "Unknown"),
                    "description": (info.get("description") or "")[:200] + "...",  # First 200 chars
                    "tags": (info.get("tags") or [])[:10],  # First 10 tags
                    "thumbnail": info.get("thumbnail", ""),
                    "categories": (info.get("categories") or [])[:10],
                    "platform": info.get("extractor", "Unknown"),
                    "url": url,
                    "video_id": info.get("id", ""),
                    # Metadata for audio
                    "audio_sample_rate": None,
                    "audio_channels": None,
                    "audio_duration": None,
                    "audio_bitrate": None,
                }
                # Create "audio_formats" that download only audio
                audio_formats = [f for f in info.get("formats", []) if f.get('acodec') != 'none']
                if audio_formats:
                    # Download the best audio, get bitrate, and the rest
                    best_audio = max(audio_formats, key=lambda x: x.get('abr', 0) or 0)
                    metadata.update({
                        "audio_sample_rate": best_audio.get('asr'),
                        "audio_channels": best_audio.get('audio_channels'),
                        "audio_bitrate": best_audio.get('abr'),
                    })
                # Return the information given
                return metadata
            # Since I'm trying and catching I need to raise an Error
        except Exception as e:
            raise Exception(f"failed to extract metadata: {str(e)}")

    def download_video(self, url: str, quality: str = "720p", custom_filename: Optional[str] = None) -> Path:
        # Try since im using files
        try:
            # Create custom filename with metadata from video, and title of video
            if custom_filename:
                filename = f"{custom_filename}.%(ext)s"
            else:
                metadata = self.extract_metadata(url)
                # Removing anything problematic with titles
                title = metadata.get('title', 'video').replace(' ', '_').replace('/', '_')[:100]
                filename = f'{title}_%(id)s.%(ext)s'

            download_opts = self.download_options.copy()    # Copy the same download options from constructor
            # More Quality Maps can be added later
            quality_map = {"720p": "bestvideo[height<=720]+bestaudio/best[height<=720]", }
            # Format these. Might honestly not be needed since the constructor
            download_opts['format'] = quality_map.get(quality, "bestvideo[height<=720]+bestaudio/best[height<=720]")
            download_opts['outtmpl'] = str(self.temp_dir / filename)
            # Show what video its downloading from
            print(f"Downloading video from {url}: ")
            with yt_dlp.YoutubeDL(download_opts) as ydl:
                # Extract the url
                info = ydl.extract_info(url, download=True)
                # If no video in the file is found, you request the download and start downloading it
                video_path = None
                if '_filename' in info:
                    video_path = Path(info['_filename'])
                elif 'requested_downloads' in info and info['requested_downloads']:
                    video_path = Path(info['requested_downloads'][0]['filename'])
            # Convert file to mp4
                if not video_path or not video_path.exists():
                    for file in self.temp_dir.glob('*mp4'):
                        if file.stat().st_size > 0:
                            video_path = file
                            break
                # get file Size, store info
                if video_path and video_path.exists():
                    file_size_mb = video_path.stat().st_size / (1024 * 1024)
                    print(f"Downloaded: {video_path.name} ({file_size_mb:.1f} MB)")

                    self.downloaded_files.append(video_path)

                    metadata = self.extract_metadata(url)
                    metadata['downloaded_path'] = str(video_path)
                    metadata['file_size_mb'] = round(file_size_mb, 2)
                    # After getting other file information we update it to the video information
                    self.video_entries.append((video_path, None, metadata))
                    return video_path
                else:
                    raise Exception("Download completed but file not found")
        except Exception as e:
            raise Exception(f"Failed to download video: {str(e)}")

    def process_video(self, url: str) -> Tuple[Path, io.BytesIO, Dict[str, Any]]:
        # Function to process single video
        try:
            # 1. Extract metadata
            metadata = self.extract_metadata(url)

            # 2. Download video
            video_path = self.download_video(url)

            # 3. Extract audio (always)
            audio_bytesio = self.extract_audio_to_bytesio(video_path)

            # 4. Update metadata with file info
            metadata.update({
                'video_path': str(video_path),
                'video_size_mb': round(video_path.stat().st_size / (1024 * 1024), 2),
                'audio_size_mb': round(len(audio_bytesio.getvalue()) / (1024 * 1024), 2),
                'audio_sample_rate': 44100,  # We set this in extract_audio_to_bytesio
                'audio_channels': 2,
            })

            # 5. Store entry
            entry = (video_path, audio_bytesio, metadata)
            self.video_entries.append(entry)

            return entry

        except Exception as e:
            raise Exception(f"Failed to process video: {str(e)}")
