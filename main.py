import logging
import os
import tempfile
from typing import Optional

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from analyzer.annotator import annotate_video
from analyzer.bulgarian_split_squat_analyzer import analyze_bulgarian_split_squat_video
from analyzer.pike_pushup_analyzer import analyze_pike_pushup_video
from analyzer.plank_analyzer import analyze_plank_video
from analyzer.pushup_analyzer import analyze_pushup_video
from analyzer.romanian_deadlift_analyzer import analyze_romanian_deadlift_video
from analyzer.squat_analyzer import analyze_squat_video

app = FastAPI()
logger = logging.getLogger(__name__)

ANALYZERS = {
    "push_up": analyze_pushup_video,
    "squat": analyze_squat_video,
    "plank": analyze_plank_video,
    "pike_push_up": analyze_pike_pushup_video,
    "bulgarian_split_squat": analyze_bulgarian_split_squat_video,
    "romanian_deadlift": analyze_romanian_deadlift_video,
}


class AnalyzeRequest(BaseModel):
    sessionId: str
    videoUrl: str
    exerciseType: str = "push_up"
    annotatedUploadUrl: Optional[str] = None


def _upload_annotated(video_path: str, result: dict, upload_url: str) -> None:
    out_path = annotate_video(video_path, result)
    try:
        with open(out_path, "rb") as f:
            requests.put(upload_url, data=f, headers={"Content-Type": "video/mp4"},
                         timeout=120).raise_for_status()
    finally:
        os.remove(out_path)


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    analyzer_fn = ANALYZERS.get(req.exerciseType)
    if analyzer_fn is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported exercise type: {req.exerciseType}. Supported: {list(ANALYZERS)}",
        )

    tmp_path = None
    try:
        response = requests.get(req.videoUrl, stream=True, timeout=30)
        response.raise_for_status()

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            tmp_path = tmp_file.name
            for chunk in response.iter_content(chunk_size=8192):
                tmp_file.write(chunk)

        result = analyzer_fn(tmp_path)
        result["sessionId"] = req.sessionId

        if req.annotatedUploadUrl:
            # A drawing or upload problem must not lose the analysis
            try:
                _upload_annotated(tmp_path, result, req.annotatedUploadUrl)
            except Exception:
                logger.exception("Annotated video failed for %s", req.sessionId)

        return result

    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Failed to download video: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except PermissionError:
                # Windows: a failed analyzer can leave the video open
                logger.warning("Could not delete temp file %s", tmp_path)


@app.get("/health")
def health():
    return {"status": "ok"}