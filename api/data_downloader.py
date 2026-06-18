import os
import requests
from config import OUTPUT_BASE_PATH, STEAM_IMAGE_URL
import yt_dlp


IMAGE_FOLDER = os.path.join(OUTPUT_BASE_PATH, "images")
AUDIO_FOLDER = os.path.join(OUTPUT_BASE_PATH, "audios")

MIN_DURATION = 80
MAX_DURATION = 1200
CLIP_START = 10
CLIP_DURATION = 60


# ----------------------------------------------------
# 이미지
# ----------------------------------------------------

def create_folders():
    """이미지, 오디오 폴더 생성"""
    os.makedirs(IMAGE_FOLDER, exist_ok=True)
    os.makedirs(AUDIO_FOLDER, exist_ok=True)

def is_already_downloaded(appid: int) -> bool:
    """appid로 이미 다운로드된 파일인지 확인"""
    file_path = os.path.join(IMAGE_FOLDER, f"{appid}.jpg")
    return os.path.exists(file_path)

def build_image_url(appid: int) -> str:
    """appid → header.jpg URL 반환"""
    return STEAM_IMAGE_URL.format(appid=appid)

def get_image(appid: int) -> bytes | None:
    """이미지 유효성 확인 + 데이터 반환 (요청 1번)"""
    url = build_image_url(appid)
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            return response.content
        return None
    except requests.RequestException:
        return None

def save_image(image_data: bytes, appid: int) -> bool:
    """이미지 데이터를 파일로 저장"""
    save_path = os.path.join(IMAGE_FOLDER, f"{appid}.jpg")
    try:
        with open(save_path, "wb") as f:
            f.write(image_data)
        return True
    except OSError as e:
        print(f"이미지 저장 실패 ({appid}): {e}")
        return False
    
# ----------------------------------------------------
# 오디오
# ----------------------------------------------------

def search_music(game_name: str) -> str | None:
    """유튜브 검색만 하고 URL 반환 (다운로드 X)"""

    query = f"ytsearch3:{game_name} game Main Theme"  # 3개 검색

    search_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
    }

    try:
        with yt_dlp.YoutubeDL(search_opts) as ydl:
            result = ydl.extract_info(query, download=False) # 다운로드하지 않고 음원만 탐색

            if not result:
                print(f"{game_name} 검색 결과 없음 -> Skip")
                return None

            entries = result.get("entries", [])
            if not entries:
                print(f"{game_name} 검색 결과 없음 -> Skip")
                return None

            # 3개 중 연령 제한 없고 길이 적합한 것 선택
            for entry in entries:
                if entry is None:
                    continue

                duration = entry.get("duration", 0)
                if duration is None:
                    duration = 0
                age_limit = entry.get("age_limit", 0)

                if age_limit > 0:
                    print(f"연령 제한 영상 -> Skip")
                    continue

                if duration < MIN_DURATION:
                    print(f"영상이 최소 길이보다 짧음: ({duration}초) -> Skip")
                    continue

                if duration > MAX_DURATION:
                    print(f"영상 너무 김(플레이 영상 의심)({duration}초) -> 다음으로")
                    continue

                print(f"{game_name} -> {entry.get('title', '')} ({duration}초)")
                return entry.get("url", None)

            print(f"{game_name} 적합한 영상 없음")
            return None

    except yt_dlp.utils.DownloadError as e:
        print(f"검색 실패 ({game_name}): {e}")
        return None
    
def download_music(appid: int, game_name: str, video_url: str) -> bool:
    """유튜브 동영상 주소를 입력받아 음원 데이터 다운로드"""
    save_path = os.path.join(AUDIO_FOLDER, f"{appid}.mp3")

    download_opts = {
        "format": "bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "ffmpeg_location": r"C:\ffmpeg\bin",
        "outtmpl": save_path.replace(".mp3", ".%(ext)s"),
        "cookiesfrombrowser": ("chrome",),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "postprocessor_args": {
            "ffmpeg": [
                "-ss", str(CLIP_START),
                "-t", str(CLIP_DURATION)
                ]
        },
    }

    try:
        with yt_dlp.YoutubeDL(download_opts) as ydl:
            ydl.download([video_url])
            print(f"{game_name} 음악 저장: {appid}.mp3")
            return True

    except yt_dlp.utils.DownloadError as e:
        print(f"다운로드 실패 ({game_name}): {e}")
        return False