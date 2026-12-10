"""Pure-CPU unit tests for trim_idle_frames.py, audit_dataset.py --protocol generic, and make_contact_sheet.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_dataset
import make_contact_sheet
import trim_idle_frames


def _build_synthetic_v3_dataset(
    root: Path,
    *,
    episodes_data: list[tuple[np.ndarray, np.ndarray, int]],
    task_map: dict[int, str],
    joint_names: list[str],
    fps: int = 30,
    extra_cols: dict[str, tuple[pa.DataType, object]] | None = None,
    with_videos: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)

    dim = len(joint_names)
    features: dict[str, dict] = {
        "observation.state": {"dtype": "float32", "shape": [dim], "names": joint_names},
        "action": {"dtype": "float32", "shape": [dim], "names": joint_names},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    if with_videos:
        features["observation.images.top"] = {
            "dtype": "video",
            "shape": [120, 160, 3],
            "names": ["height", "width", "channels"],
        }

    all_rows: dict[str, list] = {
        "observation.state": [],
        "action": [],
        "timestamp": [],
        "frame_index": [],
        "episode_index": [],
        "index": [],
        "task_index": [],
    }
    for col_name in (extra_cols or {}):
        all_rows[col_name] = []

    ep_rows: list[dict] = []
    global_idx = 0
    for ep_idx, (states, actions, t_idx) in enumerate(episodes_data):
        n = len(states)
        for fi in range(n):
            all_rows["observation.state"].append(states[fi].astype(np.float32))
            all_rows["action"].append(actions[fi].astype(np.float32))
            all_rows["timestamp"].append(np.float32(fi / float(fps)))
            all_rows["frame_index"].append(fi)
            all_rows["episode_index"].append(ep_idx)
            all_rows["index"].append(global_idx + fi)
            all_rows["task_index"].append(t_idx)
            for col_name, (_, val_fn) in (extra_cols or {}).items():
                all_rows[col_name].append(val_fn(ep_idx, fi))

        ep_entry: dict = {
            "episode_index": ep_idx,
            "tasks": [task_map[t_idx]],
            "length": n,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": global_idx,
            "dataset_to_index": global_idx + n,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        if with_videos:
            ep_entry["videos/observation.images.top/chunk_index"] = 0
            ep_entry["videos/observation.images.top/file_index"] = 0
            ep_entry["videos/observation.images.top/from_timestamp"] = global_idx / float(fps)
            ep_entry["videos/observation.images.top/to_timestamp"] = (global_idx + n) / float(fps)
        ep_rows.append(ep_entry)
        global_idx += n

    fields = [
        pa.field("observation.state", pa.list_(pa.float32(), dim)),
        pa.field("action", pa.list_(pa.float32(), dim)),
        pa.field("timestamp", pa.float32()),
        pa.field("frame_index", pa.int64()),
        pa.field("episode_index", pa.int64()),
        pa.field("index", pa.int64()),
        pa.field("task_index", pa.int64()),
    ]
    for col_name, (pa_type, _) in (extra_cols or {}).items():
        fields.append(pa.field(col_name, pa_type))
    schema = pa.schema(fields)

    arrays = []
    for field in schema:
        col = field.name
        if col in ("observation.state", "action"):
            mat = np.stack(all_rows[col]).astype(np.float32)
            arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(mat.reshape(-1), type=pa.float32()), dim))
        else:
            arrays.append(pa.array(all_rows[col], type=field.type))
    pq.write_table(pa.Table.from_arrays(arrays, schema=schema), root / "data" / "chunk-000" / "file-000.parquet")

    ep_table = pa.Table.from_pandas(pd.DataFrame(ep_rows), preserve_index=False)
    pq.write_table(ep_table, root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    ordered_indices = sorted(task_map)
    tasks_df = pd.DataFrame({"task_index": ordered_indices}, index=[task_map[i] for i in ordered_indices])
    tasks_df.to_parquet(root / "meta" / "tasks.parquet")

    all_st = np.vstack([ep[0] for ep in episodes_data]).astype(np.float64)
    all_ac = np.vstack([ep[1] for ep in episodes_data]).astype(np.float64)
    stats_json = {}
    for key, arr in (("observation.state", all_st), ("action", all_ac)):
        s = trim_idle_frames._compute_array_stats(arr)
        stats_json[key] = {k: v.tolist() for k, v in s.items()}
    (root / "meta" / "stats.json").write_text(json.dumps(stats_json, indent=2) + "\n", encoding="utf-8")

    info = {
        "codebase_version": "v3.0",
        "robot_type": "generic_arm",
        "total_episodes": len(episodes_data),
        "total_frames": global_idx,
        "total_tasks": len(task_map),
        "fps": fps,
        "splits": {"train": f"0:{len(episodes_data)}"},
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    if with_videos:
        import av

        vid_path = root / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4"
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(vid_path), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=fps)
            stream.width = 160
            stream.height = 120
            stream.pix_fmt = "yuv420p"
            for i in range(global_idx):
                rgb = np.full((120, 160, 3), (40 + (i * 3) % 140, 90, 120), dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)

    return root


class TestTrimIdleFramesAndGenericTools(unittest.TestCase):
    def test_fail_closed_when_dst_exists_and_overlapping_paths(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            st = np.zeros((30, 6), dtype=np.float32)
            st[12:22, 0] = np.linspace(0.0, 20.0, 10)
            src = _build_synthetic_v3_dataset(
                base / "src",
                episodes_data=[(st, st, 0)],
                task_map={0: "Put the yellow twist snack into the right box."},
                joint_names=audit_dataset.EXPECTED_JOINTS,
            )
            dst = base / "existing_dst"
            dst.mkdir()
            sentinel = dst / "keep_me.txt"
            sentinel.write_text("do not delete", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                trim_idle_frames.trim_dataset(src, dst, verify_loader=False)
            self.assertTrue(sentinel.is_file(), "Existing destination contents must never be deleted")

            with self.assertRaises(ValueError):
                trim_idle_frames.trim_dataset(src, src, verify_loader=False)
            with self.assertRaises(ValueError):
                trim_idle_frames.trim_dataset(src, src / "nested", verify_loader=False)

    def test_true_global_quantiles_schema_fidelity_and_timestamp_shift(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Two episodes at opposite ends of shoulder_pan (-40 deg vs +40 deg) so weighted-mean
            # per-episode quantiles would shrink badly while true global quantiles capture [-40, +40].
            ep0 = np.zeros((50, 6), dtype=np.float32)
            ep0[:20, 0] = -40.0
            ep0[20:35, 0] = np.linspace(-40.0, -30.0, 15)
            ep0[35:, 0] = -30.0

            ep1 = np.zeros((50, 6), dtype=np.float32)
            ep1[:18, 0] = 40.0
            ep1[18:33, 0] = np.linspace(40.0, 30.0, 15)
            ep1[33:, 0] = 30.0

            extra = {
                "next.done": (pa.bool_(), lambda _e, fi: fi == 49),
                "score": (pa.float32(), lambda e, fi: float(e + 0.25 * fi)),
                "tag": (pa.string(), lambda e, _fi: f"ep_{e}"),
            }
            src = _build_synthetic_v3_dataset(
                base / "src",
                episodes_data=[(ep0, ep0, 0), (ep1, ep1, 1)],
                task_map={0: "Task left", 1: "Task right"},
                joint_names=audit_dataset.EXPECTED_JOINTS,
                extra_cols=extra,
                with_videos=True,
            )
            dst = base / "trimmed"
            receipt = trim_idle_frames.trim_dataset(
                src, dst, keep_lead=5, keep_trail=5, verify_loader=False
            )
            self.assertTrue(receipt["true_global_quantiles"])
            self.assertGreater(receipt["removed_idle_frames"], 0)
            self.assertEqual(receipt["episodes"], 2)

            # Arrow schema fidelity: extra bool/float32/string columns keep exact original types.
            out_table = pq.read_table(dst / "data" / "chunk-000" / "file-000.parquet")
            self.assertEqual(out_table.schema.field("next.done").type, pa.bool_())
            self.assertEqual(out_table.schema.field("score").type, pa.float32())
            self.assertEqual(out_table.schema.field("tag").type, pa.string())

            # True global quantiles match exact concatenated trimmed frames (no weighted-mean shrinkage).
            all_st = np.stack(out_table["observation.state"].to_pylist()).astype(np.float64)
            stats = json.loads((dst / "meta" / "stats.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(stats["observation.state"]["q01"][0], float(np.percentile(all_st[:, 0], 1.0)), places=5)
            self.assertAlmostEqual(stats["observation.state"]["q99"][0], float(np.percentile(all_st[:, 0], 99.0)), places=5)
            self.assertLess(stats["observation.state"]["q01"][0], -35.0)
            self.assertGreater(stats["observation.state"]["q99"][0], 35.0)

            # Video from_timestamp shifted forward by cut_front / fps AND non-homing trailing idle trimmed.
            ep_meta = pq.read_table(dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pandas()
            cut0 = receipt["per_episode"][0]["cut_front"]
            cut_back0 = receipt["per_episode"][0]["cut_back"]
            self.assertGreater(cut0, 0)
            self.assertGreater(cut_back0, 0, "Non-homing trailing idle frames at terminal pose must be trimmed")
            self.assertAlmostEqual(
                float(ep_meta.loc[0, "videos/observation.images.top/from_timestamp"]),
                cut0 / 30.0,
                places=5,
            )

    def test_cli_accepts_src_root_dst_root_aliases_and_verify_loader_on_video(self):
        import subprocess

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ep = np.zeros((45, 6), dtype=np.float32)
            ep[:15, 0] = -10.0
            ep[15:30, 0] = np.linspace(-10.0, 25.0, 15)
            ep[30:, 0] = 25.0
            src = _build_synthetic_v3_dataset(
                base / "cli_src",
                episodes_data=[(ep, ep, 0)],
                task_map={0: "Put snack in bin."},
                joint_names=audit_dataset.EXPECTED_JOINTS,
                with_videos=True,
            )
            dst = base / "cli_dst"
            res = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "trim_idle_frames.py"),
                    "--src-root",
                    str(src),
                    "--dst-root",
                    str(dst),
                    "--units",
                    "deg",
                    "--keep-lead",
                    "5",
                    "--keep-tail",
                    "5",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"CLI failed: {res.stderr}\n{res.stdout}")
            receipt = json.loads((dst / "meta" / "trim_receipt.json").read_text(encoding="utf-8"))
            self.assertGreater(receipt["per_episode"][0]["cut_front"], 0)
            self.assertGreater(receipt["per_episode"][0]["cut_back"], 0)

    def test_generic_7dof_radians_trim_and_generic_audit(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # 7-DoF robot in radians at 20 FPS
            ep = np.zeros((40, 7), dtype=np.float32)
            ep[15:28, 2] = np.linspace(0.0, 0.8, 13)
            ep[28:, 2] = 0.8
            joints_7 = [f"j{i}" for i in range(7)]
            src = _build_synthetic_v3_dataset(
                base / "arm7",
                episodes_data=[(ep, ep, 0)],
                task_map={0: "Open the drawer"},
                joint_names=joints_7,
                fps=20,
            )
            dst = base / "arm7_trimmed"
            receipt = trim_idle_frames.trim_dataset(
                src, dst, keep_lead=4, keep_trail=4, arm_dims="0,1,2,3,4,5", units="rad", verify_loader=False
            )
            self.assertEqual(receipt["arm_dims"], [0, 1, 2, 3, 4, 5])
            self.assertEqual(receipt["units"], "rad")
            self.assertGreater(receipt["removed_idle_frames"], 0)

            # Generic protocol audit on non-SO101 7-DoF 20 FPS dataset
            report = audit_dataset.audit_dataset(
                dst,
                protocol="generic",
                rest_vel_threshold_deg=0.0105,
                rest_pose_radius_deg=0.07,
                target_policy="smolvla-and-groot",
            )
            self.assertEqual(report["gates"]["4_schema_and_tasks"]["status"], "PASS")
            self.assertEqual(report["gates"]["3_wrist_roll_unimodality"]["status"], "SKIP")
            self.assertEqual(report["gates"]["6_quantile_and_extreme_drift"]["status"], "PASS")
            self.assertEqual(report["overall_status"], "PASS")

            # Custom units without explicit thresholds must fail closed
            with self.assertRaises(ValueError):
                trim_idle_frames.trim_dataset(src, base / "bad_custom", units="custom", verify_loader=False)
            with self.assertRaises(ValueError):
                trim_idle_frames.trim_dataset(src, base / "bad_dims", arm_dims="0,99", verify_loader=False)

    def test_contact_sheet_generation_on_synthetic_video(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ep = np.zeros((20, 6), dtype=np.float32)
            ep[5:15, 0] = np.linspace(0.0, 10.0, 10)
            src = _build_synthetic_v3_dataset(
                base / "vid_ds",
                episodes_data=[(ep, ep, 0), (ep, ep, 0)],
                task_map={0: "Sort object"},
                joint_names=audit_dataset.EXPECTED_JOINTS,
                with_videos=True,
            )
            sheets = make_contact_sheet.build_contact_sheets(src, base / "sheets", cols=2, tile_w=160, tile_h=120)
            self.assertEqual(set(sheets.keys()), {"start", "mid", "end"})
            for p_str in sheets.values():
                p = Path(p_str)
                self.assertTrue(p.is_file())
                with Image.open(p) as im:
                    self.assertEqual(im.mode, "RGB")
                    self.assertGreater(im.width, 300)
                    self.assertGreater(im.height, 150)
            with self.assertRaises(ValueError):
                make_contact_sheet.build_contact_sheets(src, base / "bad_sheets", mid_fraction=1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
