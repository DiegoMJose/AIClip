# src/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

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


# App will post to analyze-url
@app.post("/analyze-url")
def analyze_video_url(video: VideoURL):
    """
    This simulates what our AI will do:
    1. Receive a video URL
    2. Extract metadata
    3. Return analysis
    """

    # If I can't post to YouTube, or can't access it, I will raise HTTPException of 400
    if "youtube.com" not in video.url and "youtu.be" not in video.url:
        raise HTTPException(status_code=400, detail="Only YouTube URLs supported in Week 1")

    # Will do a potential Analysis based off the info I gained from the class
    fake_analysis = VideoInfo(
        title="Sample Video Title",
        duration=180,  # 3 minutes
        views=50000,
        engagement_score=7.5
    )

    # Create an array for video ID, that stores URL, and Analysis
    video_id = len(fake_video_database) + 1
    # Each Video, at Index video_id (starts at 1), has url, and an analysis based off analysis algorithm
    fake_video_database[video_id] = {
        "url": video.url,
        "analysis": fake_analysis
    }

    return {
        "video_id": video_id,
        "analysis": fake_analysis,
        "viral_potential": "HIGH" if fake_analysis.engagement_score > 7.0 else "LOW"
    }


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
