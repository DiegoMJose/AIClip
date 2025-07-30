# src/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.analyzer import VideoAnalyzer
from caption_generator import CaptionGenerator
import uvicorn

analyzer = VideoAnalyzer()
captions = CaptionGenerator()

# creating a variable of type class FastAPI
app = FastAPI(title="Viral Clipper AI - Week 1", version="0.1.0")


# Two Classes, One that connects to the site, and another that returns information.
class VideoURL(BaseModel):
    url: str
    platform: str = "youtube"


# Two classes in one file b/c we're using API, so setting file up different
class VideoInfo(BaseModel):
    title: str
    duration: int
    views: int
    engagement_score: float


# In-memory storage, Python DICT
fake_video_database = {}


# App goes to root ("/") using decorator.
@app.get("/")
def read_root():
    return {"message": "Viral Clipper AI - Week 1 API", "status": "learning"}


# App will post information up to the "analyze-url" section of the website
@app.post("/analyze-url")
def analyze_video_url(video: VideoURL):
    """
    This simulates what our AI will do:
    1. Receive a video URL
    2. Extract metadata
    3. Return analysis
    """

    # Get all metadata using Analzyer Class, as well as calculate the engagement score. You than use Caption Generator to store generated caption
    try:
        metadata = analyzer.extract_metadata(video.url)
        engagement_score = analyzer.calculate_engagement_score(metadata)
        ai_captions = captions.generate_viral_caption(metadata)
        # Information we aim to receive after accessing the website
        analysis = VideoInfo(
            title=metadata["title"],
            duration=metadata["duration"],
            views=metadata["view_count"],
            engagement_score=engagement_score
        )
        # Upload the video to fake database
        video_id = len(fake_video_database) + 1
        fake_video_database[video_id] = {
            "url": video.url,
            "metadata": metadata,
            "analysis": analysis
        }
        # Return information
        return {
            "video_id": video_id,
            "analysis": analysis,
            "viral_potential": "HIGH" if engagement_score > 5.0 else "LOW",
            "ai_captions": ai_captions,
            "raw_metadata": metadata
        }
    # Raise exception
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to analyze video: {str(e)}")


# Get analysis based off already stored info, if you can't access throw error
@app.get("/videos/{video_id}")
def get_video_analysis(video_id: int):
    """Get previously analyzed video"""
    if video_id not in fake_video_database:
        raise HTTPException(status_code=404, detail="Video not found")

    return fake_video_database[video_id]


# Return the videos
@app.get("/videos")
def list_all_videos():
    """List all analyzed videos"""
    return {"total_videos": len(fake_video_database), "videos": fake_video_database}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
