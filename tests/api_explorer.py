# package handling HTTP requests
import requests
# package handling Java Script Oriented Data
import json


class APIExplorer:
    # Initializing instant variables
    def __init__(self):
        # Fake API for testing and protocol
        self.base_url = "https://jsonplaceholder.typicode.com"

    def test_get_request(self):
        """Testing the "GET" method from requests - method retrieves data"""
        print("\n🔍 Testing GET request...")
        # Create Object Called Response that gets data from said website
        response = requests.get(f"{self.base_url}/posts/1")
        # Receive the status code. If it's 200, you can access website
        if response.status_code == 200:
            # Turn Response into JSON data than print results
            data = response.json()
            print(f"✅ GET Success! Title: {data['title']}")
        else:
            print(f"❌ GET Failed: {response.status_code}")

    def test_post_request(self):
        """Testing the "POST" method from requests - sends data"""
        print("\n📤 Testing POST request...")
        # JSON format of data
        new_post = {
            "title": "My Viral Clipper AI Project",
            "body": "Learning to build an AI that predicts viral content!",
            "userId": 1
        }
        # Response Variable that accepts URL, and JSON data in attempt to POST to API
        response = requests.post(f"{self.base_url}/posts", json=new_post)
        # If you can properly "POST" and get the proper HTTP code: '201', your data successfully posted
        if response.status_code == 201:
            # If post is a success, upload response as JSON data into a python variable
            # JSON String -> Python
            data = response.json()
            # Print out if it's a success
            print(f"✅ POST Success! Created post ID: {data['id']}")
        else:
            print(f"❌ POST Failed: {response.status_code}")

    def explore_youtube_metadata(self):
        """Sample data from YouTube - stimulating extensive uses for data """
        print("\n🎥 Simulating YouTube-like metadata...")

        # Fake data - feel free to mess with numbers
        sample_video_data = {
            "title": "WHY I HATE PLAYING MARVEL RIVALS",
            "duration": 45,
            "view_count": 1250000,
            "like_count": 89000,
            "comment_count": 3400,
            "upload_date": "2025-01-20",
            "uploader": "ProGamer2024",
            "tags": ["marvelrivals", "clutch", "gaming", "esports"]
        }
        # Printing Python into JavaScript, with an indentation of two
        print(json.dumps(sample_video_data, indent=2))

        # Calculate engagement rate (this is what our AI will learn from)
        engagement_rate = (sample_video_data["like_count"] + sample_video_data["comment_count"]) / sample_video_data[
            "view_count"] * 100
        print(f"\n📊 Engagement Rate: {engagement_rate: .2f}%")

        # Calculate engagement rate
        if engagement_rate > 5:
            print("🔥 This video has viral potential!")
        else:
            print("📉 Low engagement video")


if __name__ == "__main__":
    explorer = APIExplorer()
    explorer.test_get_request()
    explorer.test_post_request()
    explorer.explore_youtube_metadata()
