"""Render an evidence-based timeline; never infer physical success from target arrival."""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from urllib.parse import quote

from .evidence import atomic_json, sha256


def generate(run_dir: Path, output_root: Path):
    run_dir = run_dir.resolve()
    metadata = json.loads((run_dir / "metadata.json").read_text())
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise ValueError("stop and close the recording before exporting a report")
    summary = json.loads(summary_path.read_text())
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines() if line.strip()]
    destination = output_root / metadata["run_id"]
    destination.mkdir(parents=True, exist_ok=False)  # Never overwrite an earlier report.
    assets = destination / "assets"
    assets.mkdir()
    copied = {}
    def copy_asset(path):
        source = Path(path).resolve()
        if not source.is_relative_to(run_dir) or not source.is_file():
            raise ValueError("evidence asset missing or outside run directory")
        relative = Path("assets") / source.relative_to(run_dir)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[relative.as_posix()] = {"source_sha256": sha256(source), "copy_sha256": sha256(target)}
        return relative.as_posix()

    mode_label = "离线工具链验证，未进行真实抓放" if metadata["mode"] == "offline" else "真机试验记录，结果按现场复核分别报告"
    if metadata["mode"] == "sim":
        mode_label = "刚性薄袋物理仿真，未进行真实抓放；现场复核不适用"
    md = ["# SO-101 视觉抓放实验记录", "", mode_label, "",
          "## 实验条件", "", f"- 开始时间：{metadata['created_at']}",
          f"- 决策来源：当前 Codex 会话；模型标签：{metadata.get('model_label') or '未知'}。",
          f"- 模型标签来源：{metadata.get('model_label_source', 'unknown')}；服务端修订版本未知。",
          "- 未加载 ACT、VLA 或其他动作策略；动作由会话通过受限工具提出。",
          "- 几何模型、标定与执行器属于事先提供的条件，不计作模型自行学到的能力。",
          ("- 三路图像使用同一物理状态快照；仿真时刻与主机接收时刻分别记录。无硬件曝光时间。" if metadata["mode"] == "sim" else
           "- 时间来自主机采集／接收记录；硬件曝光时间和双相机同步未知。"), "",
          "## 尝试与结果", "", "| 回合 | 起点 | 动作数 | 模型判断 | 现场复核 |", "|---|---|---:|---|---|"]
    for episode in summary.get("episodes", []):
        md.append(f"| {episode['kind']} | {episode['start_id']} | {episode['moves']} | {episode['model_outcome']} | {episode['operator_outcome']} |")
    if metadata["mode"] == "sim":
        md.append("\n仿真没有现场人员复核；表中 unknown 表示不适用。独立物理评估见后文。")
    evaluation = [e for e in summary.get("episodes", []) if e["kind"] == "evaluation"]
    confirmed = sum(e["operator_outcome"] == "success" for e in evaluation)
    evaluation_text = (f"现场确认成功 {confirmed}/{len(evaluation)}；未知和失败均留在分母。" if evaluation
                       else "尚无正式评价试次，未计算成功率。")
    if metadata["mode"] == "sim" and evaluation:
        confirmed = sum(e.get("simulation_outcome") == "success" and e["model_outcome"] == "success" for e in evaluation)
        evaluation_text = f"模型判断与物理评估均成功 {confirmed}/{len(evaluation)}；未知和失败均留在分母。"
    md += ["", "正式评价：" + evaluation_text,
           "这属于当前会话内的描述性结果，不证明跨会话保持或参数训练。", "", "## 操作时间线", ""]
    sections = []
    for event in events:
        kind = event["kind"]
        if kind == "observation":
            pictures = []
            md += [f"### 观察 {event['observation_id'][:8]}", "", event["wall_time"], ""]
            for role, item in event["images"].items():
                relative = copy_asset(item["path"])
                md.append(f"![{role}，{event['mode']}]({(destination / relative).as_posix()})")
                pictures.append(f'<figure><img src="{quote(relative)}" alt="{html.escape(role)}"><figcaption>{html.escape(role)} · {html.escape(event["mode"])}</figcaption></figure>')
                if item.get("annotated_path"):
                    copy_asset(item["annotated_path"])
            md.append("")
            sections.append(f'<section><h3>观察 {html.escape(event["observation_id"][:8])}</h3><p>{html.escape(event["wall_time"])}</p><div class="images">{"".join(pictures)}</div></section>')
        elif kind in ("checked", "move_started", "move_finished", "rejected", "note", "controller_fault", "episode_result"):
            # These are the observable decision summaries, not hidden model reasoning.
            details = json.dumps({k: v for k, v in event.items() if k not in ("kind", "monotonic_s")}, ensure_ascii=False, indent=2)
            md += [f"### {kind}", "", "```json", details, "```", ""]
            sections.append(f'<section><h3>{html.escape(kind)}</h3><pre>{html.escape(details)}</pre></section>')
    if metadata["mode"] == "sim":
        results = [{"episode_id": e["episode_id"], "model_outcome": e["model_outcome"],
                    "simulation_evaluation": e.get("simulation_evaluation")} for e in summary.get("episodes", [])]
        md += ["## 仿真独立评估", "", "```json", json.dumps(results, ensure_ascii=False, indent=2), "```", ""]
        sections.append('<section><h3>仿真独立评估</h3><pre>' + html.escape(json.dumps(results,ensure_ascii=False,indent=2)) + '</pre></section>')
    videos = []
    for path in sorted((run_dir / "videos").glob("*.avi")):
        relative = copy_asset(path)
        status_path = path.with_suffix(".json")
        status = json.loads(status_path.read_text()) if status_path.exists() else {"verified": False}
        for sidecar in (status_path, path.with_suffix(".frames.jsonl")):
            if sidecar.is_file():
                copy_asset(sidecar)
        videos.append({"path": relative, "status": status})
        md += [f"[录像分段：{path.stem}]({(destination / relative).as_posix()})；读回核验：{status.get('verified', False)}。", ""]
    md += ["## 方法形成与限制", "",
           "时间线保留了动作依据、预期结果、实际反馈、拒绝与修正。需要结合这些记录逐项说明哪些规律被支持、哪些猜测被推翻。",
           "这份自动导出是证据时间线；尚未发生的实验、未填写的现场复核和没有对照的经验收益不自动变成结论。",
           f"运行故障：{summary.get('fault') or '未记录故障'}。", ""]
    (destination / "report.md").write_text("\n".join(md), encoding="utf-8")
    links = "".join(f'<p><a href="{quote(v["path"])}">AVI 录像分段</a> · 读回核验 {v["status"].get("verified", False)}</p>' for v in videos)
    # AVI remains the unmodified evidence. Browsers use the still-image timeline;
    # a local media player can open the download, without silently transcoding it.
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<title>SO-101 视觉抓放时间线</title><style>body{max-width:1100px;margin:2rem auto;padding:0 1rem;font:17px/1.7 system-ui;color:#17212a;background:#f6f7f8}section{margin:2rem 0;border-top:1px solid #bcc5cc}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:1rem}.images{display:flex;flex-wrap:wrap;gap:1rem}figure{margin:0;flex:1;min-width:260px}img{max-width:100%;height:auto}a{color:#175b9a}</style>'
            f'<h1>SO-101 视觉抓放时间线</h1><p>{html.escape(mode_label)}</p>'
            f'<p>模型：{html.escape(metadata.get("model_label") or "未知")} · 来源：{html.escape(metadata.get("model_label_source", "unknown"))} · 服务端修订未知。</p>'
            f'<p>{html.escape(evaluation_text)} 动作到达不等于抓放成功。</p>' + links + "".join(sections) + '</html>')
    (destination / "timeline.html").write_text(page, encoding="utf-8")
    atomic_json(destination / "asset-manifest.json", copied)
    shutil.copy2(run_dir / "metadata.json", destination / "metadata.json")
    shutil.copy2(summary_path, destination / "summary.json")
    shutil.copy2(run_dir / "sources.json", destination / "sources.json")
    return {"report": str(destination / "report.md"), "timeline": str(destination / "timeline.html"),
            "assets": len(copied), "physical_acceptance": "unverified"}
