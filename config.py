import os
from dotenv import load_dotenv

# API 설정
STEAM_SEARCH_URL = "https://store.steampowered.com/api/storesearch/"
STEAM_IMAGE_URL = "https://cdn.akamai.steamstatic.com/steam/apps/{appid}/header.jpg"

# 장르 설정
GENRES = {
    "Action":     19,
    "RPG":       122,
    "Strategy":    9,
    "Sports":     701,
    "Horror":   1667,
    "Puzzle":   1664,
    "Adventure":  21,
    "Simulation": 599,
}

# 크롤러 설정
IMAGES_PER_GENRE = 2000     
REQUEST_INTERVAL = 1.5

STEAMAPI_REQUEST_INTERVAL = 1.5      # Steam API
STEAMSPY_REQUEST_INTERVAL = 1.0     # SteamSpy API
IMAGE_DOWNLOAD_INTERVAL = 0.5        # 이미지 다운로드

# 데이터 저장 경로 설정
load_dotenv()
OUTPUT_BASE_PATH = os.getenv("OUTPUT_PATH")