import os
import time
import pandas as pd

from config import OUTPUT_BASE_PATH, REQUEST_INTERVAL
from api.steam_api import get_app_info
from api.data_downloader import search_music, download_music


AUDIO_FOLDER = os.path.join(OUTPUT_BASE_PATH, "audios")
LABEL_CSV_PATH = os.path.join(OUTPUT_BASE_PATH, "labels.csv")


def main():
    print("오디오 데이터 재수집 시작\n")

    os.makedirs(AUDIO_FOLDER, exist_ok=True)

    if not os.path.exists(LABEL_CSV_PATH):
        print(f"labels.csv 없음: {LABEL_CSV_PATH}")
        return

    df = pd.read_csv(LABEL_CSV_PATH)

    if "appid" not in df.columns:
        print("labels.csv에 appid 컬럼이 없습니다.")
        return

    appids = df["appid"].drop_duplicates().tolist()

    success_count = 0
    fail_count = 0

    for idx, appid in enumerate(appids, start=1):
        print("\n" + "=" * 80)
        print(f"[{idx}/{len(appids)}] appid: {appid}")
        print("=" * 80)

        try:
            app_info = get_app_info(int(appid))

            if app_info is None:
                print(f"{appid} 게임 정보 없음 -> Skip")
                fail_count += 1
                continue

            game_name = app_info["name"]
            print(f"게임 이름: {game_name}")

            # 새 검색 조건으로 음악 검색
            video_url = search_music(game_name)

            if not video_url:
                print(f"{game_name} 음악 검색 실패 -> Skip")
                fail_count += 1
                continue

            # 오디오 다운로드
            music_success = download_music(int(appid), game_name, video_url)

            if music_success:
                success_count += 1
                print(f"성공: {game_name} / {appid}")
            else:
                fail_count += 1
                print(f"실패: {game_name} / {appid}")

        except Exception as e:
            fail_count += 1
            print(f"예외 발생: {appid} / {e}")

        finally:
            time.sleep(REQUEST_INTERVAL)

    print("\n전체 완료")
    print(f"성공: {success_count}")
    print(f"실패: {fail_count}")


if __name__ == "__main__":
    main()