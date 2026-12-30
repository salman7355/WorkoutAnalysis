"""
Local test, bypassing FastAPI/Supabase.
Writes <video>_annotated.mp4 next to the input.
"""
import json
import shutil
import sys

from analyzer.annotator import annotate_video
from main import ANALYZERS

if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print(f"Usage: python test_analyzer.py path/to/video.mp4 [{'|'.join(ANALYZERS)}]")
        sys.exit(1)

    video_path = sys.argv[1]
    exercise_type = sys.argv[2] if len(sys.argv) == 3 else "push_up"
    if exercise_type not in ANALYZERS:
        print(f"Unknown exercise type: {exercise_type}. Supported: {list(ANALYZERS)}")
        sys.exit(1)

    print(f"Analyzing {video_path} as {exercise_type}...")
    result = ANALYZERS[exercise_type](video_path)
    print(json.dumps(result, indent=2))

    output = video_path.rsplit(".", 1)[0] + "_annotated.mp4"
    shutil.move(annotate_video(video_path, result), output)
    print(f"Annotated video: {output}")