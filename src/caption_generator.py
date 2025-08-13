import anthropic
import os
from dotenv import load_dotenv

load_dotenv()


class CaptionGenerator:
    def __init__(self):
        # Define the class with my API get. I need os.getenv in order to hide my ANTHROPIC API KEY
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


    # Method that uses a variable called metadata, in the form of a dict
    def generate_viral_caption(self, video_metadata: dict) -> dict:
        # Video Context I am to receive, can add more
        video_context = f"""
        Video Title: {video_metadata.get('title', 'Unknown')}
        Duration: {video_metadata.get('duration', 0)} seconds
        Views: {video_metadata.get('view_count', 0)}
        Uploader: {video_metadata.get('uploader', 'Unknown')}
        Tags: {', '.join(video_metadata.get('tags', [])[:5])}
        """
        # Using the API Key to access Claude's Model, I send the API various information, such as video context, and the model
        message = self.client.messages.create(
            model="claude-3-5-haiku-20241022",
            max_tokens=8192,
            messages=[{
                "role": "user",
                "content": f"""
                           Based on this video metadata, generate viral social media captions:

                           {video_context}

                           Generate:
                           1. TikTok caption (catchy, trending hashtags, under 150 chars)
                           2. Twitter caption (engaging, under 280 chars)
                           3. YouTube Shorts title (SEO optimized, clickbait but truthful)

                           Format as JSON with keys: tiktok, twitter, youtube_title
                           """}])
        # Return Claude Model Response
        response_text = message.content[0].text
        return {
            'ai_response': response_text,
            'video_context': video_context
        }


if __name__ == "__main__":
    generator = CaptionGenerator()
    # Use fake data to test out the caption generator
    sample_metadata = {
        "title": "INSANE Marvel Rivals Clutch 1v6",
        "duration": 45,
        "view_count": 225000,
        "uploader": "ProGamer",
        "tags": ["marvelrivals", "gaming", "clutch", "esports", "viral"]
    }

    captions = generator.generate_viral_caption(sample_metadata)
    print("🤖 AI Generated Captions:")
    print(captions["ai_response"])
