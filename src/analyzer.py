import yt_dlp
import json
from typing import Dict, Any


class VideoAnalyzer:
    def __init__(self):
        # yt-dlp configuration options. More options are available in the GIT hub menu
        self.ydl_options = {
            'quiet': True,
            'no_warnings' : True,
            'extractaudio': False,
            'extract_flat': False,
            'skip-download': True,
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
                    "description": info.get("description", "")[:200] + "...",  # First 200 chars
                    "tags": info.get("tags", [])[:10],  # First 10 tags
                    "thumbnail": info.get("thumbnail", ""),
                    "categories": info.get("categories", [])[:10],
                }
                # Return the information given
                return metadata
            # Since I'm trying and catching I need to raise an Error
        except Exception as e:
            raise Exception(f"failed to extract metadata: {str(e)}")


    # Method to calculate engagement score of videos based off metadata.
    def calculate_engagement_score(self, metadata: Dict[str, Any]) -> float:
        views = metadata.get("view_count", 1)
        likes = metadata.get("like_count", 0)
        comments = metadata.get("comment_count", 0)

        if views == 0:
            return 0.0

        engagement_rate = ((likes + comments * 2) / views) * 100

        # Cap at 100 for sanity
        return min(engagement_rate, 100.0)


# Test this with a URL of Rick and Roll
if __name__ == "__main__":
    analyzer = VideoAnalyzer()

    # Test with a real YouTube URL (use a short one!)
    test_url = "https://youtu.be/dQw4w9WgXcQ"  # Rick Roll - safe test video

    try:
        metadata = analyzer.extract_metadata(test_url)
        engagement = analyzer.calculate_engagement_score(metadata)

        print("📊 Video Analysis Results:")
        print(json.dumps(metadata, indent=2))
        print(f"\n🔥 Engagement Score: {engagement:.2f}%")

        if engagement > 5.0:
            print("✅ HIGH viral potential!")
        else:
            print("📉 Low viral potential")

    except Exception as e:
            print(f"❌ Error: {e}")
