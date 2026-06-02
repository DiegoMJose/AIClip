import yt_dlp
import json
import tempfile
import io
import subprocess
import numpy as np
import cv2
import librosa
import shutil
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path

class VideoAnalyzer:
    """
    Creating a configurations for downloading and processing videos.
    temp_dir stores files, but can be created if users don't provide one
    """
    def __init__(self, temp_dir: Optional[str] = None):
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
        # Temporary directory to store video and audio
        if temp_dir:
            self.temp_dir = Path(temp_dir)
            self.temp_dir.mkdir(exist_ok=True, parents=True)
            self.cleanup_temp = False   # User provided directory won't be cleaned
        else:   # If there isn't already a temp dir create one
            self.temp_dir = Path(tempfile.mkdtemp(prefix="video_analyzer_"))
            self.cleanup_temp = True
        print(f"Temporary directory: {self.temp_dir}")

        # Storing video entries for easier AI analysis. mp4 for video, audio, and metadata
        self.video_entries: List[Tuple[Path, Optional[io.BytesIO], Dict[str, Any]]] = []
        # Tracking videos for cleanup
        self.downloaded_files: List[Path] = []

    def __del__(self):
        # Destructor to clean up left over resources when object is done
        # Cleaning BytesIO
        if hasattr(self, 'video_entries'):  # Using hasattr, a python built method you check if video entries exist
            for video_entry in self.video_entries:
                # Get the bytes IO object from video entries in class
                video_bytes = video_entry[1] if len(video_entry) > 1 else None
                # If it exists you release it
                if video_bytes is not None:
                    try:
                        video_bytes.close()
                    except Exception:
                        pass
        # Clear the list to help garbage collector
        self.video_entries.clear()
        # ---------------------------
        # Cleaning up downloaded files
        if hasattr(self, 'downloaded_files'):   # Using a Python built function
            for file_path in self.downloaded_files:
                try:
                    if file_path.exists():
                        file_path.unlink()  # Delete file
                except Exception:
                    pass
        # Clear entire folder
        self.downloaded_files.clear()
        # ---------------------------
        # Cleaning Up Entire Temp Directory
        if (hasattr(self, 'cleanup_temp') and self.cleanup_temp and
            hasattr(self, 'temp_dir') and self.temp_dir.exists()):

            try:
                shutil.rmtree(self.temp_dir)   # recursively deletes everything
                print(f"Wiped out temporary directory: {self.temp_dir}")

            except Exception as e:
                pass

    def cleanup(self, keep_videos: bool = False):
        # If keep videos are false, it will unlink videos, requires user implement to use
        if not keep_videos:
            # Clean video files
            for video_path in self.downloaded_files:
                try:
                    if video_path.exists():
                        video_path.unlink()
                        print(f" Removed video: {video_path.name}")
                except Exception as e:
                    print(f"⚠️  Failed to remove {video_path}: {e}")
            # Close and Clear BytesIO Object
            for video_entry in self.video_entries:
                audio_bytesio = video_entry[1] if len(video_entry) > 1 else None
                if audio_bytesio is not None:
                    try:
                        audio_bytesio.close()
                    except Exception:
                        pass

            # Clear entries after unlinking
            self.video_entries.clear()
            self.downloaded_files.clear()

            print("✅ Cleanup completed")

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

    def extract_audio_to_bytesio(self, video_path: Path, audio_format: str = "wav") -> io.BytesIO:
        try:
            # Creates a temp file for audio
            temp_audio = self.temp_dir / f"audio_{video_path.stem}.{audio_format}"

            #FFmpeg command based output
            if audio_format == 'wav':
                codec = 'pcm_s16le'
            elif audio_format == 'mp3':
                codec = 'libmp3lame'
            else:
                raise ValueError(f"Unsupported audio format: {audio_format}")

            # FFmpeg to extract audio
            cmd = [
                'ffmpeg',
                '-i', str(video_path),  # Input File
                '-vn',  # No Video
                '-acodec', codec,
                '-ar', '44100',
                '-ac', '2',
                '-f', audio_format,
                str(temp_audio)
            ]
            print(f"Extracting audio from {video_path.name}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            # Check if FFmpeg succeeded. 0 means success
            if result.returncode != 0:
                # Stderr is a type of error
                raise Exception(f"FFmpeg error: {result.stderr}")
            # If FFmpeg succeeds it reads the audio file
            with open(temp_audio, 'rb') as f:
                audio_bytes = f.read()
            # Once read it unlinks and deletes
            temp_audio.unlink()
            # Creates Byte Like memory file
            audio_bytesio = io.BytesIO(audio_bytes)
            audio_bytesio.name = f"{video_path.stem}.{audio_format}"

            print(f" Extracted audio: {len(audio_bytes) / 1024:.1f} KB")
            return audio_bytesio
        except FileNotFoundError:
            raise Exception("FFmpeg not found.")
        except Exception as e:
            raise Exception(f"Failed to extract audio: {str(e)}")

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

    def process_multiple_videos(self, urls: List[str], max_workers: int = 2) -> List[Tuple[Path, io.BytesIO, Dict[str, Any]]]:
        # Using ThreadPool manager to manage tasks concurrently. Large batches of info essentially
        from concurrent.futures import ThreadPoolExecutor
        # Stores results
        results = []

        # Processes single videos using previous method
        def process_single(url):
            try:
                return self.process_video(url)
            except Exception as e:
                print(f" Failed to process{url}: {e}")
                return None
        print(f"Processing {len(urls)} videos...")
        # After handling error, it will do a thread pool execution
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Map each future to its URL so we can report which one failed
            future_to_url = {executor.submit(process_single, url): url for url in urls}
            # Futures is a placeholder of an eventual result
            for future in future_to_url:
                url = future_to_url[future]
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                except Exception as e:
                    print(f"Processing error {url}: {e}")
        print(f"Processed {len(results)}/{len(urls)} videos successfully")
        return results

    """
    ========================================
    OpenCV Video Analysis Methods Section
    ========================================
    """
    def analyze_video_opencv(self, video_path: Path, sample_fps: int = 1, analyze_frames: int = 100) -> Dict[str, Any]:
        # Open video using cap
        cap = cv2.VideoCapture(str(video_path))
        # If cap isn't opened raise an exception
        if not cap.isOpened():
            raise Exception(f"Could not open video: {video_path}")

        # Get video properties using the property cap
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / original_fps if original_fps > 0 else 0
        # Some simple data such as resolution, FPS, durations
        print(f"   Resolution: {width}x{height}, FPS: {original_fps:.1f}, Duration: {duration:.1f}s")

        # Calculate frame interval for sampling
        frame_interval = max(1, int(original_fps / sample_fps))

        # Initialize accumulators that will be used to get calculations
        frame_count = 0
        brightness_values = []
        vibrancy_scores = []
        edge_densities = []
        flow_magnitudes = []

        # For optical flow
        prev_gray = None
        prev_frame = None

        # Main loop to read video
        while frame_count < analyze_frames:
            ret, frame = cap.read()
            if not ret:
                break
            # Set a number of frames
            frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

            # Skip frames based on sample rate
            if frame_number % frame_interval != 0:
                continue

            # Convert to appropriate color spaces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

            # 1. Calculate Brightness (average intensity)
            brightness = np.mean(gray)
            brightness_values.append(brightness)

            # 2. Calculate Vibrancy (color saturation and spread)
            vibrancy = self.calculate_vibrancy(hsv, lab)
            vibrancy_scores.append(vibrancy)

            # 3. Edge Detection and Density
            edge_density = self.calculate_edge_density(gray)
            edge_densities.append(edge_density)

            # 4. Dense Optical Flow (if we have previous frame)
            if prev_gray is not None and prev_frame is not None:
                flow_magnitude = self.calculate_optical_flow(prev_gray, gray, prev_frame, frame)
                flow_magnitudes.append(flow_magnitude)

            # Update previous frames
            prev_gray = gray.copy()
            prev_frame = frame.copy()

            frame_count += 1

            if frame_count % 10 == 0:
                print(f"   Processed {frame_count} frames...")
        # Stop watching video once you analyze every frame
        cap.release()

        # Calculate statistics and print it out
        results = {
            "video_info": {
                "resolution": f"{width}x{height}",
                "original_fps": original_fps,
                "sampled_fps": sample_fps,
                "total_frames": total_frames,
                "duration_seconds": duration,
                "frames_analyzed": frame_count,
            },
            "brightness_analysis": self.calculate_brightness_stats(brightness_values),
            "color_analysis": self.calculate_color_stats(vibrancy_scores),
            "edge_analysis": self.calculate_edge_stats(edge_densities),
            "motion_analysis": self.calculate_motion_stats(flow_magnitudes) if flow_magnitudes else {},
        }

        print(f"✅ OpenCV analysis complete: {frame_count} frames analyzed")
        return results

    def calculate_vibrancy(self, hsv_frame, lab_frame) -> Dict[str, float]:
        # Set saturation as array of floats
        saturation = hsv_frame[:, :, 1].astype(np.float32)

        # Colorfulness metric from LAB space
        L, A, B = cv2.split(lab_frame.astype(np.float32))

        # Calculate color spread
        color_spread = np.std(A) + np.std(B)

        # Calculate average saturation
        avg_saturation = np.mean(saturation)

        # Calculate color contrast
        color_contrast = np.std(A - B)

        # Return all data learned
        return {
            'saturation': float(avg_saturation),
            'color_spread': float(color_spread),
            'color_contrast': float(color_contrast),
            'vibrancy_score': float((avg_saturation / 255) * (color_spread / 100)),
        }

    def calculate_edge_density(self, gray_frame) -> Dict[str, float]:
        # Apply Canny edge detection
        edges = cv2.Canny(gray_frame, 50, 150)

        # Calculate edge density (percentage of edge pixels)
        total_pixels = gray_frame.shape[0] * gray_frame.shape[1]
        edge_pixels = np.sum(edges > 0)
        density = edge_pixels / total_pixels

        # Calculate edge distribution (using edge moments)
        moments = cv2.moments(edges)

        # Calculate edge intensity (average gradient magnitude)
        sobel_x = cv2.Sobel(gray_frame, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_frame, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        avg_gradient = np.mean(gradient_magnitude)

        return {
            'density': float(density),
            'intensity': float(avg_gradient),
            'centroid_x': float(moments['m10'] / moments['m00']) if moments['m00'] != 0 else 0.0,
            'centroid_y': float(moments['m01'] / moments['m00']) if moments['m00'] != 0 else 0.0,
        }

    def calculate_optical_flow(self, prev_gray, curr_gray, prev_frame, curr_frame) -> Dict[str, float]:
        # Calculate dense optical flow using Farneback method
        # Flow says error it will still runm issue is because of the None input
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray,None, 0.5, 3, 15, 3, 5, 1.2, 0)

        # Calculate magnitude and angle
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Calculate motion statistics
        avg_magnitude = np.mean(magnitude)
        std_magnitude = np.std(magnitude)
        max_magnitude = np.max(magnitude)

        # Calculate motion direction consistency
        angle_std = np.std(angle)

        # Calculate motion energy (sum of squared magnitudes)
        motion_energy = np.sum(magnitude ** 2)

        return {
            'avg_magnitude': float(avg_magnitude),
            'std_magnitude': float(std_magnitude),
            'max_magnitude': float(max_magnitude),
            'motion_energy': float(motion_energy),
            'direction_consistency': float(1.0 / (1.0 + angle_std)),  # Higher = more consistent direction
        }

    def calculate_brightness_stats(self, brightness_values) -> Dict[str, float]:
        # If empty return
        if not brightness_values:
            return {}
        # Set an array of brightness values
        brightness_array = np.array(brightness_values)
        # Return brightness information
        return {
            'mean': float(np.mean(brightness_array)),
            'std': float(np.std(brightness_array)),
            'min': float(np.min(brightness_array)),
            'max': float(np.max(brightness_array)),
            'range': float(np.ptp(brightness_array)),
            'brightness_variation': float(
                np.std(brightness_array) / np.mean(brightness_array) if np.mean(brightness_array) > 0 else 0),
        }

    def calculate_color_stats(self, vibrancy_scores) -> Dict[str, float]:
        # Return if empty
        if not vibrancy_scores:
            return {}
        # Collection information from vibrancy score
        saturations = [v['saturation'] for v in vibrancy_scores]
        spreads = [v['color_spread'] for v in vibrancy_scores]
        vibrancies = [v['vibrancy_score'] for v in vibrancy_scores]

        vibrancies_array = np.array(vibrancies)
        mean_vibrancy = np.mean(vibrancies_array)

        return {
            'avg_saturation': float(np.mean(saturations)),
            'avg_color_spread': float(np.mean(spreads)),
            'avg_vibrancy': float(mean_vibrancy),
            'color_consistency': float(
                1.0 - (np.std(vibrancies_array) / np.mean(vibrancies) if mean_vibrancy > 0 else 0)),
        }

    def calculate_edge_stats(self, edge_metrics: List[Dict[str, float]]) -> Dict[str, float]:
        if not edge_metrics:
            return {}
        # Similar to previous methods where im iterating information and calcualting it
        densities = [e['density'] for e in edge_metrics]
        intensities = [e['intensity'] for e in edge_metrics]


        return {
            'avg_density': float(np.mean(densities)),
            'avg_intensity': float(np.mean(intensities)),
            'edge_variation': float(np.std(densities) / np.mean(densities) if np.mean(densities) > 0 else 0),
            'texture_richness': float(np.mean(intensities) * np.mean(densities)),
        }

    def calculate_motion_stats(self, flow_magnitudes) -> Dict[str, float]:
        if not flow_magnitudes:
            return {}
        # Calculate magnitude of motion
        magnitudes = [f['avg_magnitude'] for f in flow_magnitudes]
        energies = [f['motion_energy'] for f in flow_magnitudes]

        return {
            'avg_motion': float(np.mean(magnitudes)),
            'motion_variation': float(np.std(magnitudes)),
            'total_motion_energy': float(np.sum(energies)),
            'motion_burstiness': float(np.max(magnitudes) / np.mean(magnitudes) if np.mean(magnitudes) > 0 else 0),
        }

    def analyze_audio_librosa(self, audio_bytesio: io.BytesIO, sr: Optional[int] = 22050) -> Dict[str, Any]:
        try:
            try:
                from scipy.signal.windows import hann
            except ImportError:
                from scipy.signal import hann

            # Load audio from BytesIO
            audio_bytesio.seek(0)
            y, original_sr = librosa.load(audio_bytesio, sr=None)
            # Resamples in case data doesn't match
            if sr and original_sr != sr:
                y = librosa.resample(y, orig_sr=original_sr, target_sr=sr)
            else:
                sr = original_sr
            duration = librosa.get_duration(y=y, sr=sr)
            print(f"Analyzing audio: {duration:.1f}s, {sr} Hz")

            # Zero Crossing Rate which can detect silence or loud activity
            zcr = librosa.feature.zero_crossing_rate(y)  # ignore - Librosa features isn't in __init__
            zcr_mean = float(np.mean(zcr))
            zcr_std = float(np.std(zcr))

            # RMS Energy - measures loudness
            rms = librosa.feature.rms(y=y)  # ignore - Librosa features isn't in __init__
            rms_mean = float(np.mean(rms))
            rms_std = float(np.std(rms))

            # Detect loud vs quiet sections
            rms_threshold = np.percentile(rms, 70)  # 70th percentile as threshold
            loud_frames = np.sum(rms > rms_threshold)
            quiet_frames = np.sum(rms <= rms_threshold)
            loud_percentage = float(loud_frames / len(rms[0]) * 100)

            # Detects Audio Events, or major events
            onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units='frames')
            onset_times = librosa.frames_to_time(onset_frames, sr=sr)
            onset_rate = len(onset_times) / duration if duration > 0 else 0

            # Helps calculate the consistency
            if len(onset_times) > 1:
                onset_intervals = np.diff(onset_times)
                mean_interval = float(np.mean(onset_intervals))
                std_interval = float(np.std(onset_intervals))
                rhythmic_consistency = float(1 - (std_interval / mean_interval if mean_interval > 0 else 0))
            else:
                mean_interval = 0.0
                std_interval = 0.0
                rhythmic_consistency = 0.0

            # Reduces audio spectrum to 13 coefficients. Mimics human hearing
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)  # ignore - Librosa features isn't in __init__
            mfcc_stats = self.compute_mfcc_stats(mfcc)

            # Spectral Centroid - measures power of voice, can pinpoint where sound comes from
            spectral_centroid = librosa.feature.spectral_centroid(y=y,
                                                                  sr=sr)  # ignore - Librosa features isn't in __init__
            centroid_mean = float(np.mean(spectral_centroid))
            centroid_std = float(np.std(spectral_centroid))

            # Spectral Bandwidth - measures frequency spread
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y,
                                                                    sr=sr)  # ignore - Librosa features isn't in __init__
            bandwidth_mean = float(np.mean(spectral_bandwidth))
            bandwidth_std = float(np.std(spectral_bandwidth))

            # Chroma Features - for harmonic analysis. Can help with music
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)  # ignore - Librosa features isn't in __init__
            chroma_std = float(np.std(chroma))  # Chroma variation
            chroma_entropy = self.compute_spectral_entropy(chroma)

            # Tempo estimation
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            tempo = float(tempo[0]) if len(tempo) > 0 else 0.0

            # Silence detection
            silence_ratio = self.compute_silence_ratio(y, sr)

            # Harmonic/Percussive separation
            y_harmonic, y_percussive = librosa.effects.hpss(y)
            harmonic_ratio = float(
                np.mean(np.abs(y_harmonic)) / (np.mean(np.abs(y_harmonic)) + np.mean(np.abs(y_percussive))))
            # Returns data regarding audio
            return {
                "audio_info": {
                    "duration_seconds": float(duration),
                    "sample_rate": sr,
                    "total_samples": len(y),
                    "original_sample_rate": original_sr,
                },
                "energy_analysis": {
                    "rms_mean": rms_mean,
                    "rms_std": rms_std,
                    "loud_percentage": loud_percentage,
                    "silence_ratio": silence_ratio,
                    "dynamic_range": float(np.max(rms) - np.min(rms)),
                },
                "activity_analysis": {
                    "zcr_mean": zcr_mean,
                    "zcr_std": zcr_std,
                    "zcr_variation": zcr_std / zcr_mean if zcr_mean > 0 else 0,
                    "is_predominantly_speech": zcr_mean > 0.1,  # Empirical threshold
                },
                "event_analysis": {
                    "onset_count": len(onset_times),
                    "onset_rate_per_second": onset_rate,
                    "mean_onset_interval": mean_interval,
                    "rhythmic_consistency": rhythmic_consistency,
                    "has_regular_events": rhythmic_consistency > 0.7,
                },
                "spectral_analysis": {
                    "spectral_centroid_mean": centroid_mean,
                    "spectral_centroid_std": centroid_std,
                    "spectral_bandwidth_mean": bandwidth_mean,
                    "spectral_bandwidth_std": bandwidth_std,
                    "harmonic_ratio": harmonic_ratio,
                    "brightness_score": centroid_mean / (sr / 2),  # Normalized to [0,1]
                },
                "timbre_analysis": mfcc_stats,
                "harmonic_analysis": {
                    "chroma_variation": chroma_std,
                    "chroma_entropy": chroma_entropy,
                    "key_stability": 1 - chroma_entropy,  # Lower entropy = more stable key
                },
                "rhythm_analysis": {
                    "estimated_tempo_bpm": tempo,
                    "is_fast_tempo": tempo > 120,
                    "is_slow_tempo": tempo < 80,
                },
                # Summary wires in the previously-unused helper methods so
                # analyze_all_audio() can read a high-level summary.
                "summary": {
                    "audio_type": self.classify_audio_type(zcr_mean, harmonic_ratio, onset_rate),
                    "complexity_score": self.compute_audio_complexity(zcr_std, rms_std, chroma_std, onset_rate),
                    "vocal_presence": self.estimate_vocal_presence(mfcc, zcr_mean),
                }
            }
        except ImportError:
            raise ImportError("Librosa not installed.")
        except Exception as e:
            raise Exception(f"Failed to analyze audio with librosa: {str(e)}")
    def compute_mfcc_stats(self, mfcc: np.ndarray) -> Dict[str, Any]:
        # Calculating MFCC stats from features provided
        mfcc_mean = np.mean(mfcc, axis=1).tolist()
        mfcc_std = np.std(mfcc, axis=1).tolist()
        mfcc_delta = librosa.feature.delta(mfcc)    # ignore - Librosa features isn't in __init__
        mfcc_delta_mean = np.mean(mfcc_delta, axis=1).tolist()

        # Feature correlations can indicate texture complexity
        mfcc_corr = np.corrcoef(mfcc)
        upper_tri = mfcc_corr[np.triu_indices_from(mfcc_corr, k=1)]
        avg_correlation = float(np.mean(np.abs(upper_tri)))

        return {
            "mfcc_means": [float(x) for x in mfcc_mean],
            "mfcc_stds": [float(x) for x in mfcc_std],
            "mfcc_delta_means": [float(x) for x in mfcc_delta_mean],
            "feature_correlation": avg_correlation,
            "timbre_stability": 1.0 - avg_correlation,  # Lower correlation = more stable timbre
        }
    def compute_spectral_entropy(self, chroma: np.ndarray) -> float:
        # Normalize chroma to probability distribution
        chroma_normalized = chroma / np.sum(chroma, axis=0, keepdims=True)
        # Add small epsilon to avoid log(0)
        chroma_normalized = np.clip(chroma_normalized, 1e-10, 1)

        # Compute entropy per frame
        entropy_per_frame = -np.sum(chroma_normalized * np.log2(chroma_normalized), axis=0)
        return float(np.mean(entropy_per_frame))
    def compute_silence_ratio(self, y: np.ndarray, sr: int, threshold_db: float = -40) -> float:
        # Convert to dB
        rms = librosa.feature.rms(y=y)  # ignore - Librosa features isn't in __init__
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)

        # Count silent frames
        silent_frames = np.sum(rms_db < threshold_db)
        total_frames = len(rms_db[0])

        return float(silent_frames / total_frames) if total_frames > 0 else 0.0

    def classify_audio_type(self, zcr_mean: float, harmonic_ratio: float, onset_rate: float) -> str:
        if zcr_mean > 0.15:
            return "speech_dominant"
        elif harmonic_ratio > 0.7:
            if onset_rate > 3:
                return "percussive_music"
            else:
                return "harmonic_music"
        elif onset_rate > 2:
            return "rhythmic_audio"
        else:
            return "ambient_mixed"
    def compute_audio_complexity(self, zcr_std: float, rms_std: float, chroma_std: float, onset_rate: float) -> float:
        # Normalize each component to [0,1] range
        zcr_norm = min(zcr_std / 0.1, 1.0)  # Assuming max zcr_std around 0.1
        rms_norm = min(rms_std / 0.05, 1.0)  # Assuming max rms_std around 0.05
        chroma_norm = min(chroma_std / 0.3, 1.0)  # Assuming max chroma_std around 0.3
        onset_norm = min(onset_rate / 5, 1.0)  # Assuming max onset_rate around 5 per second

        # Weighted average
        complexity = (0.2 * zcr_norm + 0.3 * rms_norm +
                      0.3 * chroma_norm + 0.2 * onset_norm)
        return float(complexity)
    def estimate_vocal_presence(self, mfcc: np.ndarray, zcr_mean: float) -> float:
        # Vocal sounds typically have higher MFCC 1-4 variance
        mfcc_vocal_range = mfcc[1:5, :]  # MFCC coefficients 2-5
        mfcc_variance = np.var(mfcc_vocal_range)

        # Normalize and combine with ZCR
        variance_score = min(mfcc_variance / 100, 1.0)  # Arbitrary scaling
        zcr_score = min(zcr_mean / 0.2, 1.0)  # Normalize

        return float(0.6 * variance_score + 0.4 * zcr_score)
    def analyze_audio_for_video(self, index: int = -1, sr: int = 22050) -> Dict [str, Any]:
        if not self.video_entries:
            raise IndexError("No videos processed")

        video_path, audio_bytesio, metadata = self.video_entries[index]
        print(f"🔊 Analyzing audio for: {video_path.name}")

        return self.analyze_audio_librosa(audio_bytesio, sr)
    def analyze_all_audio(self, sr: int = 22050) -> List[Dict[str, Any]]:
        results = []

        for i, (video_path, audio_bytesio, metadata) in enumerate(self.video_entries):
            print(f"\n🔊 Analyzing audio {i + 1}/{len(self.video_entries)}: {video_path.name}")

            try:
                audio_analysis = self.analyze_audio_librosa(audio_bytesio, sr)

                combined = {
                    'video_info': {
                        'title': metadata.get('title', 'Unknown'),
                        'duration': metadata.get('duration', 0),
                        'path': str(video_path),
                    },
                    'audio_analysis': audio_analysis,
                    'metadata_summary': {
                        'audio_type': audio_analysis['summary']['audio_type'],
                        'complexity': audio_analysis['summary']['complexity_score'],
                        'has_speech': audio_analysis['activity_analysis']['is_predominantly_speech'],
                        'tempo': audio_analysis['rhythm_analysis']['estimated_tempo_bpm'],
                    }
                }

                results.append(combined)

            except Exception as e:
                print(f"❌ Failed to analyze audio for {video_path.name}: {e}")
                results.append({
                    'video': str(video_path),
                    'error': str(e),
                })

        return results