"""Fetch selected public exercise examples for local processing only."""
import csv
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pytubefix import YouTube
import cv2

ROOT = Path(__file__).resolve().parents[1]
with (ROOT/'sources.csv').open(encoding='utf-8-sig') as f:
    rows = {int(row['file'].split('_')[0]): row for row in csv.DictReader(f)}


def fetch(n):
    row = rows[n]
    label = ('lunge', 'pushup', 'squat')[int(row['label'])]
    dest = ROOT/'data'/'sources'/label
    dest.mkdir(exist_ok=True, parents=True)
    name = Path(row['file']).with_suffix('.mp4').name
    path = dest/name
    try:
        if not path.exists():
            y = YouTube(row['url'])
            streams = [s for s in y.streams.filter(file_extension='mp4') if s.resolution and 'avc' in str(s.video_codec)]
            stream = min(streams, key=lambda s: abs(int(s.resolution[:-1])-360))
            stream.download(output_path=str(dest), filename=name+'.part',skip_existing=False,timeout=20,max_retries=1)
            (dest/(name+'.part')).rename(path)
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(5)
        length = cap.get(7)/fps
        assert cap.read()[0]
        cap.release()
        print(n,round(length,2),round(fps,2),flush=True)
    except Exception as e:
        raise RuntimeError(f'Failed to retrieve source {n}') from e


if __name__ == '__main__':
    ids = list(map(int,sys.argv[1:]))
    if not ids or set(ids)-rows.keys():
        sys.exit(f"Select file numbers from sources.csv: {sorted(rows)}")
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,ids))
