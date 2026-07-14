import os
import subprocess
import pytest
from pathlib import Path

def test_youtube_translation(tmp_path):
    video_url = "https://www.youtube.com/watch?v=jNQXAC9IVRw" # "Me at the zoo" (very short, 18 seconds)
    
    # Use yt-dlp to download the video in the lowest quality to speed up test
    download_cmd = [
        "yt-dlp",
        "-f", "worstvideo[ext=mp4]+worstaudio[ext=m4a]/mp4",
        "-o", str(tmp_path / "test_video.%(ext)s"),
        video_url
    ]
    
    print(f"Downloading video: {' '.join(download_cmd)}")
    subprocess.run(download_cmd, check=True)
    
    video_path = tmp_path / "test_video.mp4"
    assert video_path.exists(), "Video was not downloaded successfully"
    
    # Run main.py
    # python main.py <video_path> -s en -t es -w tiny -tr m2m100_418M --no-rvc
    main_py_path = Path(__file__).parent / "main.py"
    
    import sys

    translation_cmd = [
        sys.executable,
        str(main_py_path),
        str(video_path),
        "-s", "en",
        "-t", "es",
        "-w", "tiny", # Use the smallest whisper model for fast testing
        "-tr", "m2m100_418M", # Use smallest translation model
        "--no-rvc" # Disable RVC for tests to avoid missing models
    ]
    
    print(f"Running translation: {' '.join(translation_cmd)}")
    result = subprocess.run(translation_cmd, capture_output=True, text=True)
    
    print("STDOUT:", result.stdout)
    if result.returncode != 0:
        print("STDERR:", result.stderr)
        
    assert result.returncode == 0, "Translation script failed"
    
    # Check if the output file was generated
    # The output is placed in output/test_video/test_video_dubbed.mp4
    output_dir = Path("output") / "test_video"
    final_output = output_dir / "test_video_dubbed.mp4"
    
    assert final_output.exists(), f"Final output video not found at {final_output}"
    assert final_output.stat().st_size > 0, "Final output video is empty"
    
    print("Test passed successfully!")
