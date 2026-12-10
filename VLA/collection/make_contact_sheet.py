"""Robot-agnostic 3-frame contact-sheet generator for LeRobotDataset v3.0 visual L4 review.

Exports compact episode grids (start frame, mid-episode grasp/progress frame, and end frame)
for rapid visual inspection of semantic failures that numeric kinematics cannot catch
(slipped objects, wrong target bin, stray human hands, framing clipping, glare).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw


def _decode_frame_at_time(mp4_path: Path, target_sec: float) -> Image.Image:
    """Decode the closest RGB frame at `target_sec` via PyAV (handles AV1/H.264) or OpenCV fallback."""
    target_sec = max(0.0, float(target_sec))
    try:
        import av

        with av.open(str(mp4_path)) as container:
            stream = container.streams.video[0]
            if stream.time_base is not None:
                pts = int(target_sec / float(stream.time_base))
                try:
                    container.seek(max(0, pts), stream=stream, backward=True)
                except Exception:
                    pass
            last_img = None
            for frame in container.decode(stream):
                ts = float(frame.pts * stream.time_base) if (frame.pts is not None and stream.time_base) else 0.0
                img = frame.to_image()
                last_img = img
                if ts + 1e-3 >= target_sec:
                    return img
            if last_img is not None:
                return last_img
    except Exception:
        pass

    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, target_sec * 1000.0)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Failed to decode frame from {mp4_path}")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def _video_path_for_episode(root: Path, camera: str, row: dict) -> Path:
    chunk = int(row.get(f"videos/{camera}/chunk_index", 0))
    file_idx = int(row.get(f"videos/{camera}/file_index", 0))
    cand = root / "videos" / camera / f"chunk-{chunk:03d}" / f"file-{file_idx:03d}.mp4"
    if cand.is_file():
        return cand
    mp4s = sorted((root / "videos" / camera).rglob("*.mp4"))
    if not mp4s:
        raise FileNotFoundError(f"No video files found for camera {camera!r} under {root / 'videos'}")
    return mp4s[min(file_idx, len(mp4s) - 1)]


def _render_grid(
    tiles: list[tuple[str, Image.Image]],
    *,
    cols: int = 5,
    tile_w: int = 320,
    tile_h: int = 240,
    title: str = "",
) -> Image.Image:
    if not tiles:
        raise ValueError("Cannot render empty contact sheet")
    cols = max(1, min(int(cols), len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    header_h = 36 if title else 8
    pad = 8
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = header_h + rows * (tile_h + 24) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad, 10), title, fill=(242, 244, 248))

    for i, (label, img) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = header_h + pad + r * (tile_h + 24 + pad)
        resized = img.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x, y))
        draw.rectangle([x, y + tile_h, x + tile_w, y + tile_h + 22], fill=(38, 42, 50))
        draw.text((x + 6, y + tile_h + 4), label, fill=(235, 240, 248))
    return canvas


def build_contact_sheets(
    root: Path,
    out_dir: Path,
    *,
    overview_camera: str | None = None,
    detail_camera: str | None = None,
    mid_fraction: float = 0.48,
    cols: int = 5,
    tile_w: int = 320,
    tile_h: int = 240,
) -> dict[str, str]:
    """Generate start, mid-progress, and end contact sheets for all episodes in a v3.0 dataset."""
    if not (0.0 <= float(mid_fraction) <= 1.0):
        raise ValueError(f"mid_fraction must be within [0.0, 1.0], got {mid_fraction!r}")
    root = Path(root).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    video_cams = [k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"]
    if not video_cams:
        raise ValueError(f"Dataset has no video camera features: {root}")

    ov_cam = overview_camera or (
        "observation.images.top" if "observation.images.top" in video_cams else video_cams[0]
    )
    dt_cam = detail_camera or (
        "observation.images.wrist" if "observation.images.wrist" in video_cams else ov_cam
    )
    if ov_cam not in video_cams or dt_cam not in video_cams:
        raise ValueError(f"Requested camera not in dataset video features {video_cams}")

    ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"Missing meta/episodes parquet files in {root}")
    ep_df = pd.concat([pq.read_table(p).to_pandas() for p in ep_files], ignore_index=True)
    ep_df = ep_df.sort_values("episode_index").reset_index(drop=True)
    fps = float(info.get("fps") or 30.0)

    start_tiles: list[tuple[str, Image.Image]] = []
    mid_tiles: list[tuple[str, Image.Image]] = []
    end_tiles: list[tuple[str, Image.Image]] = []

    for _, row in ep_df.iterrows():
        row_d = row.to_dict()
        ep = int(row_d["episode_index"])
        length = int(row_d.get("length", 1))
        dur_s = length / fps

        ov_from = float(row_d.get(f"videos/{ov_cam}/from_timestamp", 0.0))
        ov_to = float(row_d.get(f"videos/{ov_cam}/to_timestamp", ov_from + dur_s))
        dt_from = float(row_d.get(f"videos/{dt_cam}/from_timestamp", 0.0))
        dt_to = float(row_d.get(f"videos/{dt_cam}/to_timestamp", dt_from + dur_s))

        ov_mp4 = _video_path_for_episode(root, ov_cam, row_d)
        dt_mp4 = _video_path_for_episode(root, dt_cam, row_d)

        label = f"ep{ep} ({dur_s:.1f}s / {length}f)"
        start_tiles.append((label, _decode_frame_at_time(ov_mp4, min(ov_from + 0.05, ov_to))))
        mid_ts = dt_from + max(0.0, dt_to - dt_from) * float(mid_fraction)
        mid_tiles.append((label, _decode_frame_at_time(dt_mp4, mid_ts)))
        end_tiles.append((label, _decode_frame_at_time(ov_mp4, max(ov_from, ov_to - 1.5 / fps))))

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "start": out_dir / "contact_sheet_start.jpg",
        "mid": out_dir / "contact_sheet_mid.jpg",
        "end": out_dir / "contact_sheet_end.jpg",
    }
    _render_grid(
        start_tiles, cols=cols, tile_w=tile_w, tile_h=tile_h, title=f"{root.name} — Start frames ({ov_cam})"
    ).save(outputs["start"], quality=90)
    _render_grid(
        mid_tiles,
        cols=cols,
        tile_w=tile_w,
        tile_h=tile_h,
        title=f"{root.name} — {int(round(mid_fraction * 100))}% mid frames ({dt_cam})",
    ).save(outputs["mid"], quality=90)
    _render_grid(
        end_tiles, cols=cols, tile_w=tile_w, tile_h=tile_h, title=f"{root.name} — End frames ({ov_cam})"
    ).save(outputs["end"], quality=90)
    return {k: str(v) for k, v in outputs.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Local LeRobotDataset v3.0 directory")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for the 3 contact sheets")
    p.add_argument("--overview-camera", default=None, help="Camera key for start/end sheets (default: top or first)")
    p.add_argument("--detail-camera", default=None, help="Camera key for mid-progress sheet (default: wrist or overview)")
    p.add_argument("--mid-fraction", type=float, default=0.48, help="Relative timestamp fraction for mid sheet (0..1)")
    p.add_argument("--cols", type=int, default=5, help="Grid columns per sheet")
    args = p.parse_args()
    written = build_contact_sheets(
        args.root,
        args.out_dir,
        overview_camera=args.overview_camera,
        detail_camera=args.detail_camera,
        mid_fraction=args.mid_fraction,
        cols=args.cols,
    )
    print(json.dumps(written, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
