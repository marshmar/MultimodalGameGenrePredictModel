# api/steam_api.py
import time
import re   # 문자열 전용 탐지 모듈
import requests
from config import STEAM_IMAGE_URL
from bs4 import BeautifulSoup

STEAM_SEARCH_URL = "https://store.steampowered.com/search/results/"
STEAM_APPDETAIL_URL = "https://store.steampowered.com/api/appdetails/"

# 특정 태그(장르)에 해당하는 게임들을 찾아서, 그 게임들의 고유 번호(appid)를 특정 개수만큼 가져오는 함수
def get_appids_by_genre(tag_id: int, count: int, start: int = 0) -> list[int]:
    """특정 태그(장르)에 해당하는 게임들을 찾아서, 그 게임들의 고유 번호(appid)를 특정 개수만큼 가져오는 함수"""

    appids = []
    max_retries = 3

    # 스팀 서버 요청용 파라미터
    params = {
        "tags": tag_id,     # 검색할 장르 고유 태그 ID
        "start": start,     # 검색 시작 인덱스
        "count": count,     # 한 번에 가져올 게임 개수
        "json": 1,          # JSON 응답 형태 요구
    }
    

    for attempt in range(max_retries):
        try:
            response = requests.get(STEAM_SEARCH_URL, params=params, timeout=10)

            # 429 처리(서버 차단 발생 시 대기 시간을 늘려가며 시도)
            if response.status_code == 429:
                wait_time = 60 * (attempt + 1)  # 60초, 120초, 180초
                print(f"429 에러-> {wait_time}초 대기 후 재시도 ({attempt + 1}/{max_retries})")
                time.sleep(wait_time)
                continue

            response.raise_for_status()
            data = response.json()

            items = data.get("items", [])
            for item in items:
                logo_url = item.get("logo", "")
                appid = extract_appid(logo_url)
                if appid:
                    appids.append(appid)

            return appids

        except requests.RequestException as e:
            print(f"API 호출 실패 (시도 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(10)

    print(f"최대 재시도 횟수 초과 (start {start})")
    return appids


def extract_appid(logo_url: str) -> int | None:
    """로고 URL에서 appid 추출"""
    match = re.search(r"/apps/(\d+)/", logo_url)
    if match:
        return int(match.group(1))
    return None


def build_image_url(appid: int) -> str:
    """appid → header.jpg URL 반환"""
    return STEAM_IMAGE_URL.format(appid=appid)


def validate_image_url(url: str) -> bool:
    """이미지 URL이 유효한지 확인 (404 체크)"""
    try:
        response = requests.head(url, timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False



def get_app_info(appid: int) -> dict | None:
    """appid로 게임 정보 가져오기 (Steam Store 파싱)"""
    max_retries = 3

    for attempt in range(max_retries):
        try:
            # Steam appdetails로 타입, 게임명 확인
            response = requests.get(
                STEAM_APPDETAIL_URL,
                params={"appids": appid, "filters": "basic"},
                timeout=10
            )

            if response.status_code == 429:
                wait_time = 60 * (attempt + 1)
                print(f"429 에러 -> {wait_time}초 대기 후 재시도 ({attempt + 1}/{max_retries})")
                time.sleep(wait_time)
                continue

            response.raise_for_status()
            data = response.json()
            app_data = data.get(str(appid), {}).get("data", {})

            # DLC, 사운드트랙 등 필터링
            if app_data.get("type", "") != "game":
                print(f"{appid} 게임 아님 -> Skip ({app_data.get('type', 'unknown')})")
                return None

            name = app_data.get("name", "")

            # Steam Store 페이지 파싱으로 태그 가져오기
            store_response = requests.get(
                f"https://store.steampowered.com/app/{appid}/",
                headers={"User-Agent": "Mozilla/5.0"},
                cookies={"birthtime": "0", "lastagecheckage": "1-0-2000"},
                timeout=10
            )

            soup = BeautifulSoup(store_response.text, "html.parser")
            tag_elements = soup.find_all("a", class_="app_tag")
            tags = [tag.text.strip() for tag in tag_elements]

            if not tags:
                print(f"{appid} 태그 정보 없음 -> Skip")
                return None

            return {
                "appid": appid,
                "name": name,
                "genres": tags,
            }

        except requests.RequestException as e:
            print(f"호출 실패 ({appid}): {e}")
            if attempt < max_retries - 1:
                time.sleep(10)

    return None