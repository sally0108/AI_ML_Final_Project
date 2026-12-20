"""홈트 MP4 → MediaPipe 3D 좌표. 수업 p2가 읽는 (T*33, 6) 형식을 유지한다."""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLASSES = ("lunge", "pushup", "squat")
VIS = 0.5
MAX_GAP = 3


def repair_short_gaps(xyz, visible):
    """양끝이 잘 보이는 1~3프레임의 가림만 관절별로 직선 보간한다."""
    result = xyz.copy()
    repaired = np.zeros(visible.shape, dtype=bool)
    for joint in range(33):
        good = np.flatnonzero(visible[:, joint] >= VIS)
        gaps = np.diff(good) - 1
        for i in np.flatnonzero((gaps > 0) & (gaps <= MAX_GAP)):
            a, b = good[i], good[i + 1]
            for t in range(a + 1, b):
                weight = (t - a) / (b - a)
                result[t, joint] = (1 - weight) * xyz[a, joint] + weight * xyz[b, joint]
                repaired[t, joint] = True
    return result, repaired


def upright(frame, path):
    if path.stem.startswith('KakaoTalk_20261220_') and path.parent.name in ('lunge', 'squat') and frame.shape[1]>frame.shape[0]:
        return cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE)
    return frame


def extract_3d_keypoints(video_path, dir_path, name, threshold=0.5):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없습니다. {video_path}")
    frames = []
    try:
        # 영상 사이에 추적 상태가 이어지지 않게 매번 초기화한다.
        with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                    smooth_landmarks=True, enable_segmentation=False,
                                    min_detection_confidence=threshold, min_tracking_confidence=threshold) as pose:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not 1 <= fps <= 240:
                raise ValueError(f"Invalid FPS: {video_path}")
            index = -1
            while True:
                target = round(len(frames) * fps / 30)
                while index < target:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    index += 1
                if not ok:
                    break
                result = pose.process(cv2.cvtColor(upright(frame, Path(video_path)), cv2.COLOR_BGR2RGB))
                points = np.full((33, 4), np.nan)
                if result.pose_world_landmarks:
                    points[:] = [(p.x, -p.y, p.z, p.visibility)
                                 for p in result.pose_world_landmarks.landmark]
                frames.append(points)
    finally:
        cap.release()
    if len(frames) < 30:
        raise ValueError(f"30프레임 미만입니다. {video_path}")
    raw = np.asarray(frames)
    detected = np.isfinite(raw[:,:,0]).all(1)
    offset = 0
    if not detected.all() and threshold == 0.25 and detected.any():
        offset = int(np.flatnonzero(detected)[0])
        raw = raw[offset:np.flatnonzero(detected)[-1]+1]
        if len(raw)<30:
            raise ValueError(f"Too few usable frames: {video_path}")
    vis = np.nan_to_num(raw[:, :, 3], nan=0.0)
    xyz, repaired = repair_short_gaps(raw[:, :, :3], vis)
    if not np.isfinite(xyz).all() and threshold == 0.25:
        # A complete pose dropout can have low-visibility neighbours.
        valid = np.isfinite(raw[:,:,0]).astype(float)
        fallback, mask = repair_short_gaps(raw[:,:,:3], valid)
        missing = mask & ~np.isfinite(xyz).all(2)
        xyz[missing] = fallback[missing]
        repaired |= missing
    # 긴 전신 미검출을 삭제해 서로 다른 시점을 이어 붙이지 않는다.
    if not np.isfinite(xyz).all():
        if threshold == 0.5:
            return extract_3d_keypoints(video_path, dir_path, name, 0.25)
        print("Missing:",np.where(~np.isfinite(xyz).all(axis=(1,2)))[0])
        raise ValueError(f"전신 미검출 구간이 남았습니다. 해당 부분을 잘라내고 재실행하세요. {video_path}")
    rows = np.empty((len(raw), 33, 6))
    rows[:, :, 0] = np.arange(len(raw))[:, None]
    rows[:, :, 1] = np.arange(33)
    rows[:, :, 2:5] = xyz
    rows[:, :, 5] = vis
    path = Path(dir_path) / f"{name}.npz"
    np.savez_compressed(path, data=rows.reshape(-1, 6), raw=raw, repaired=repaired,offset=offset,threshold=threshold)
    print(f"{path.name}: frames={len(raw)}, low={int((vis < VIS).sum())}/{vis.size}, repaired={repaired.sum()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="별도 테스트 영상만 추출")
    args = parser.parse_args()
    source = DATA / ("test_videos" if args.test else "raw_videos")
    target = DATA / ("test_keypoints" if args.test else "raw_keypoints")
    if not any(source.glob('*/*.mp4')):
        print("No local videos. Use the included keypoints with scripts/compare.py or scripts/p3_train_mlp.py --test.")
        return
    for label in CLASSES:
        (source / label).mkdir(parents=True, exist_ok=True)
        (target / label).mkdir(parents=True, exist_ok=True)
    jobs = []
    for label in CLASSES:
        videos = sorted((source / label).glob("*.mp4"))
        print(f"{source / label}: {len(videos)} MP4")
        stale = {p.stem for p in (target / label).glob("*.npz")} - {p.stem for p in videos}
        if stale:
            raise ValueError(f"원본이 없는 기존 NPZ를 폴더 밖으로 옮겨 주세요. {label} {sorted(stale)}")
        jobs.extend((v, target / label) for v in videos)
    for i, (video, out) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {video.name}", flush=True)
        extract_3d_keypoints(video, out, video.stem)
    if not jobs:
        print("각 동작 폴더에 MP4를 넣어 주세요. 아직 추출한 홈트 영상은 없습니다.")


if __name__ == "__main__":
    main()

