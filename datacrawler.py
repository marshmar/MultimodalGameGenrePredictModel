# main.py
import time
import csv
import os
from config import GENRES, IMAGES_PER_GENRE, OUTPUT_BASE_PATH, REQUEST_INTERVAL
from api.steam_api import get_appids_by_genre, get_app_info
from api.data_downloader import create_folders, is_already_downloaded, get_image, search_music, save_image, download_music


def main():
    print("데이터 크롤링 시작\n")

    create_folders()
    csv_path = os.path.join(OUTPUT_BASE_PATH, "labels.csv")
    genre_names = list(GENRES.keys())

    file_exists = os.path.exists(csv_path)

    # with open을 통해 파일을 항상 열어두고, 게임을 하나씩 성공적으로 다운로드할 때마다
    # 실시간으로 한 줄씩 엑셀에 바로바로 데이터 저장
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["appid"] + genre_names)

        if not file_exists:
            writer.writeheader()

        results = {}

        for genre, tag_id in GENRES.items():
            print(f"\n[{genre}] 시작 (목표: {IMAGES_PER_GENRE}장)\n")

            saved_count = 0
            start = 0
            batch_size = 25

            while saved_count < IMAGES_PER_GENRE:
                appids = get_appids_by_genre(tag_id, batch_size, start=start)

                if not appids:
                    print(f"{genre}장르에서 더 이상 가져올 게임이 없음")
                    break
                    
                for appid in appids:
                    # 목표 개수를 다 채우면 건너뛰기
                    if saved_count >= IMAGES_PER_GENRE:
                        break

                    # 이미 다운로드 받은 데이터면 건너뛰기
                    # 이미지만 확인해도 됨 -> 이미지가 있다는 건 오디도 데이터도 있다는 사실이 자명함
                    if is_already_downloaded(appid):
                        print(f"{appid} 게임 이미 존재")
                        saved_count += 1
                        continue

                    try:
                        # appid에 대하여 게임 정보 가져오기
                        app_info = get_app_info(appid)
                        if app_info is None:             # 정보가 없을 경우 건너뛰기
                            continue

                        # 이미지 데이터 가져오기
                        image_data = get_image(appid)
                        if not image_data:               # 게임 표지가 없을 경우 건너뛰기
                            print(f"{app_info["name"]} 게임 이미지 없음 -> Skip")
                            continue

                        # 음악 검색
                        video_url = search_music(app_info["name"])
                        if not video_url:                # 음악이 없을 경우 건너뛰기
                            print(f"{app_info["name"]} 게임 음악 없음 -> Skip")
                            continue

                        # 이미지 저장
                        if not save_image(image_data, appid):
                            continue

                        # 음악 다운로드
                        music_success = download_music(appid, app_info["name"], video_url)
                        if not music_success:
                            os.remove(os.path.join(OUTPUT_BASE_PATH, "images", f"{appid}.jpg"))
                            continue

                        saved_count += 1
                        print(f"{genre}: {app_info["name"]}, {appid} was saved ({saved_count}/{IMAGES_PER_GENRE})")

                        # CSV 저장
                        encoded = {g: int(g in app_info["genres"]) for g in genre_names}
                        writer.writerow({"appid": appid, **encoded})
                        f.flush()

                    finally:
                        time.sleep(REQUEST_INTERVAL)
                
                start += batch_size

            results[genre] = saved_count
            print(f"다음 장르까지 5초 대기...")
            time.sleep(5)

    print("\n전체 완료 요약\n")
    for genre, count in results.items():
        status = "Success" if count >= IMAGES_PER_GENRE else "Fail"
        print(f"{status} {genre}: {count}장")
    print(f"\n총 저장: {sum(results.values())}장")
    print(f"라벨 저장 → {csv_path}")

if __name__ == "__main__":
    main()