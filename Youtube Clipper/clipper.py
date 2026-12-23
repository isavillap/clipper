import os
import json
import subprocess
from pathlib import Path
from google import genai

SEARCH_QUERY = os.getenv("SEARCH_QUERY", "fintech macro podcast full episode")
CLIP_COUNT = int(os.getenv("CLIP_COUNT", "3"))
OUT_DIR = Path("output_clips")
OUT_DIR.mkdir(exist_ok=True)
HISTORY_FILE = Path("processed_ids.json")


def run(cmd):
    print(f"Running: {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def load_history():
    if HISTORY_FILE.exists():
        return set(json.loads(HISTORY_FILE.read_text()))
    return set()


def save_history(seen):
    HISTORY_FILE.write_text(json.dumps(sorted(list(seen)), indent=2))


def main():
    seen = load_history()

    # 1. Search YouTube for long-form episodes (15–60 min)
    search_cmd = (
        f'yt-dlp "ytsearch10:{SEARCH_QUERY}" '
        f'--match-filter "duration > 900 & duration < 3600" '
        f'--print "%(id)s|||%(webpage_url)s" --no-playlist --flat-playlist'
    )
    lines = subprocess.check_output(search_cmd, shell=True, text=True).strip().splitlines()
    target = None
    for line in lines:
        if "|||" not in line:
            continue
        vid_id, url = line.split("|||", 1)
        if vid_id not in seen:
            target = (vid_id, url)
            break

    if not target:
        print("No new unclipped videos found.")
        return

    vid_id, video_url = target
    print(f"Processing new video: {vid_id} ({video_url})")

    # 2. Download video & extract 16kHz mono audio
    run(f'yt-dlp -f "bestvideo[height<=720]+bestaudio/best" --merge-output-format mp4 -o "source.mp4" "{video_url}"')
    run('ffmpeg -y -i source.mp4 -vn -acodec pcm_s16le -ar 16000 -ac 1 audio.wav')

    # 3. Transcribe with faster-whisper
    run('faster-whisper audio.wav --model base --word_timestamps True --output_format srt --output_dir .')
    srt_text = Path("audio.srt").read_text(encoding="utf-8")

    # 4. Ask Gemini for top viral clip timestamps + captions
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""
You are a viral short-form video editor. Analyze this SRT transcript and pick the top {CLIP_COUNT} standalone clips (25 to 60 seconds each).
Prioritize: strong hooks in the first 3 seconds, complete thoughts, hot takes, or concrete numbers.
Return ONLY valid JSON matching this schema (no markdown fences):
{{"clips": [{{"title": "short catchy title", "start_time": "00:04:12.000", "end_time": "00:04:58.000", "caption": "2-sentence caption with 3 hashtags"}}]}}

TRANSCRIPT:
{srt_text[:120000]}
"""
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    raw = resp.text.replace("```json", "").replace("```", "").strip()
    data = json.loads(raw)

    # 5. Cut, crop 9:16 & burn captions
    for idx, clip in enumerate(data["clips"], start=1):
        out_mp4 = OUT_DIR / f"{vid_id}_clip_{idx}.mp4"
        ffmpeg_cmd = (
            f'ffmpeg -y -ss {clip["start_time"]} -to {clip["end_time"]} -i source.mp4 '
            f'-vf "crop=ih*9/16:ih,scale=1080:1920,subtitles=audio.srt:force_style='
            f'\'Alignment=2,FontName=Arial,FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,MarginV=120\'" '
            f'-c:v libx264 -preset fast -crf 23 -c:a aac -b:a 128k "{out_mp4}"'
        )
        run(ffmpeg_cmd)

    (OUT_DIR / f"{vid_id}_metadata.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    # 6. Mark video as processed
    seen.add(vid_id)
    save_history(seen)
    print(f"Done! {len(data['clips'])} clips saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()