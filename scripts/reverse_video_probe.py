#!/usr/bin/env python3
"""
Zero-dependency Video Reverse-Engineering & Prompt-Extraction Probe Tool
Inspired by JuneYaooo/rea-video (Apache-2.0) and the open VIDEO.md format.

Uses only system Python 3 + ffmpeg / ffprobe (no pip packages required) to:
1. Extract exact video/audio container metadata, FPS, codec, encoder, AIGC/transcode hints
2. Detect scene cuts / shot boundaries (with automatic fallback for one-take clips)
3. Extract per-shot 3-frame contact strips (first / mid / last) into shots/shot_XXX.jpg
4. Render a full-video grid overview contact sheet (storyboard.jpg)
5. Measure audio loudness (mean/max dB) and silence intervals
6. Generate an open-standard VIDEO.md starter scaffold + shots_manifest.json
   ready for GPT, Claude, or Gemini multimodal agents to inspect & reverse-engineer prompts!
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile


def run_cmd(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def parse_frac(s: str) -> float:
    if not s or s == "0/0":
        return 0.0
    if "/" in s:
        a, b = s.split("/", 1)
        b_f = float(b)
        return float(a) / b_f if b_f else 0.0
    return float(s)


def probe_media(video_path: str) -> dict:
    code, out, err = run_cmd([
        "ffprobe", "-v", "error",
        "-show_format", "-show_streams",
        "-of", "json",
        video_path,
    ])
    if code != 0:
        raise RuntimeError(f"ffprobe failed: {err}")
    data = json.loads(out)
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    fps = parse_frac(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1")
    if fps <= 0:
        fps = 30.0

    # Inspect metadata tags for platform transcoding or AIGC markers
    all_tags = {}
    all_tags.update(fmt.get("tags") or {})
    all_tags.update(v_stream.get("tags") or {})
    tag_blob = json.dumps(all_tags, ensure_ascii=False)
    transcoded_hints = [m for m in ["Tencent CAPD MTS", "Wxmm_", "vid:v", "TikTok", "Douyin"] if m.lower() in tag_blob.lower()]
    aigc_hints = [k for k, v in all_tags.items() if "aigc" in k.lower() or "aigc" in str(v).lower()]

    return {
        "file": os.path.abspath(video_path),
        "duration": round(duration, 3),
        "size_bytes": int(fmt.get("size") or 0),
        "bitrate_kbps": round(int(fmt.get("bit_rate") or 0) / 1000, 1),
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "fps": round(fps, 3),
        "total_frames_est": int(round(duration * fps)),
        "video_codec": v_stream.get("codec_name") or "unknown",
        "pix_fmt": v_stream.get("pix_fmt") or "unknown",
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "audio_sample_rate": int(a_stream.get("sample_rate")) if a_stream and a_stream.get("sample_rate") else None,
        "audio_channels": int(a_stream.get("channels")) if a_stream and a_stream.get("channels") else None,
        "encoder": all_tags.get("encoder") or "",
        "transcoded_hints": transcoded_hints,
        "aigc_hints": aigc_hints,
        "tags": all_tags,
    }


def probe_audio_stats(video_path: str) -> dict:
    stats = {"mean_volume_db": None, "max_volume_db": None, "silences": []}
    _, _, err = run_cmd([
        "ffmpeg", "-v", "info", "-i", video_path,
        "-af", "volumedetect,silencedetect=noise=-35dB:d=0.45",
        "-f", "null", "-",
    ])
    m_mean = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", err)
    m_max = re.search(r"max_volume:\s*([-\d.]+)\s*dB", err)
    if m_mean:
        stats["mean_volume_db"] = float(m_mean.group(1))
    if m_max:
        stats["max_volume_db"] = float(m_max.group(1))

    cur_start = None
    for line in err.splitlines():
        ms = re.search(r"silence_start:\s*([\d.]+)", line)
        me = re.search(r"silence_end:\s*([\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)", line)
        if ms:
            cur_start = float(ms.group(1))
        elif me:
            end_t = float(me.group(1))
            dur_t = float(me.group(2))
            stats["silences"].append({
                "start": round(cur_start if cur_start is not None else max(0.0, end_t - dur_t), 2),
                "end": round(end_t, 2),
                "duration": round(dur_t, 2),
            })
            cur_start = None
    return stats


def detect_cuts(video_path: str, duration: float, threshold: float = 0.30, min_shot_sec: float = 0.35) -> list:
    _, _, err = run_cmd([
        "ffmpeg", "-i", video_path,
        "-filter:v", f"select='gt(scene,{threshold})',showinfo",
        "-f", "null", "-",
    ])
    raw_times = []
    for m in re.finditer(r"pts_time:([\d.]+)", err):
        t = float(m.group(1))
        if min_shot_sec <= t <= max(0.0, duration - min_shot_sec):
            raw_times.append(t)

    # Deduplicate cuts closer than min_shot_sec
    cuts = []
    for t in sorted(raw_times):
        if not cuts or (t - cuts[-1]) >= min_shot_sec:
            cuts.append(round(t, 3))

    # The cut filter already applies min_shot_sec. Keep every positive interval.
    points = [0.0] + cuts + [round(duration, 3)]
    shots = []
    for idx in range(len(points) - 1):
        s, e = points[idx], points[idx + 1]
        if e <= s:
            continue
        shots.append({"index": len(shots) + 1, "start": round(s, 3), "end": round(e, 3), "duration": round(e - s, 3)})

    if not shots and duration > 0:
        shots.append({"index": 1, "start": 0.0, "end": round(duration, 3), "duration": round(duration, 3)})
    return shots


def render_image(args, out_jpg: str):
    """Only replace a previous image if this run produced a new one."""
    with tempfile.TemporaryDirectory(dir=os.path.dirname(out_jpg)) as tmp:
        image = os.path.join(tmp, "frame.jpg")
        code, _, err = run_cmd([
            "ffmpeg", "-y", "-v", "error", *args, "-frames:v", "1", "-q:v", "3", image,
        ])
        if code or not os.path.isfile(image) or not os.path.getsize(image):
            raise RuntimeError(f"无法生成 {out_jpg}，请检查视频和抽帧时间范围。{err.strip()}")
        os.replace(image, out_jpg)


def extract_shot_strip(video_path: str, shot: dict, out_jpg: str, fps: float = 30.0):
    """Extract 3 keyframes (first / mid / last) horizontally tiled into a single inspection contact sheet."""
    s = shot["start"]
    e = shot["end"]
    margin = min(0.12, (e - s) * 0.12)
    # Cuts are rounded to milliseconds. Shift both bounds back by half a ms.
    start = max(0.0, s - 0.0005)
    end = e - 0.0005
    # -ss seeks forward, so leave at least one frame before the next cut.
    last = max(start, end - 1 / fps)
    inputs = []
    filters = []
    for i, target in enumerate((s + margin, (s + e) / 2, e - margin)):
        ts = min(target, last)
        inputs.extend(["-ss", f"{ts:.6f}", "-i", video_path])
        # Trim before stacking so a gap in a variable-rate stream cannot leak the next shot.
        filters.append(f"[{i}:v]trim=end={end - ts:.6f},setpts=PTS-STARTPTS,scale=480:-2[v{i}]")
    filters.append("[v0][v1][v2]hstack=inputs=3")
    try:
        render_image([*inputs, "-filter_complex", ";".join(filters)], out_jpg)
    except RuntimeError:
        # A variable-rate recording can hold the last frame past the final seek.
        # Decode just this shot and hold its last frame through the end sample.
        duration = e - s
        render_image([
            "-ss", f"{start:.6f}", "-i", video_path,
            "-vf", f"trim=end={end - start:.6f},setpts=PTS-STARTPTS,"
                   f"tpad=stop_mode=clone:stop_duration={duration},fps=2/{duration}:round=up,"
                   "scale=480:-2,tile=3x1",
        ], out_jpg)


def render_storyboard(video_path: str, duration: float, out_jpg: str, max_frames: int = 20):
    """Render an overview grid storyboard across the entire video."""
    n = min(max_frames, max(6, int(math.ceil(duration / 1.5))))
    cols = 4
    rows = int(math.ceil(n / cols))
    fps_sample = f"{n}/{duration}" if duration > 0 else "1"
    render_image([
        "-i", video_path,
        "-vf", f"fps={fps_sample},scale=420:-2,tile={cols}x{rows}",
    ], out_jpg)


def render_dense_tiles(video_path: str, start_s: float, end_s: float, every_s: float, out_jpg: str):
    """Dense frame contact sheet for inspecting fast transitions, VFX, or magic/reveal moments."""
    dur = max(0.1, end_s - start_s)
    count = max(1, int(math.ceil(dur / max(0.03, every_s))))
    cols = min(5, count)
    rows = int(math.ceil(count / cols))
    fps_val = 1.0 / max(0.03, every_s)
    render_image([
        "-ss", f"{start_s:.3f}", "-t", f"{dur:.3f}", "-i", video_path,
        "-vf", f"fps={fps_val:.4f},scale=384:-2,tile={cols}x{rows}",
    ], out_jpg)


def fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:05.2f}"


def write_videomd(out_dir: str, meta: dict, audio: dict, shots: list):
    fps = meta["fps"]
    hints = []
    if meta["transcoded_hints"]:
        hints.append(f"检测到平台转码痕迹: {', '.join(meta['transcoded_hints'])}（噪声证据失效，请以帧率规律与看图为准）")
    if meta["aigc_hints"]:
        hints.append(f"检测到 AIGC 元数据标签: {', '.join(meta['aigc_hints'])}")
    if fps >= 48:
        hints.append(f"高帧率 ({fps}fps)：若为实拍多为手机/相机原生，若为纯代码动画则呈现极低像素噪声与锐利边缘")
    elif abs(fps - 24.0) < 0.6:
        hints.append("24fps 源帧率：常见于 AI 视频模型、3D 渲染或电影/动画素材")

    lines = [
        "---",
        f"source_file: {os.path.basename(meta['file'])}",
        f"duration_sec: {meta['duration']}",
        f"resolution: {meta['width']}x{meta['height']}",
        f"fps: {meta['fps']}",
        f"shots_detected: {len(shots)}",
        f"has_audio: {str(meta['has_audio']).lower()}",
        f"audio_mean_db: {audio['mean_volume_db']}",
        "review_status: pending_visual_review",
        "---",
        "",
        f"# VIDEO.md — `{os.path.basename(meta['file'])}` 逆向拆解与提示词反推包",
        "",
        "> **说明**：本文件由 `scripts/reverse_video_probe.py` 自动生成确定性测量骨架。请由具备看图能力的 **GPT / Claude / Gemini** 依次查看 `storyboard.jpg` 与 `shots/shot_XXX.jpg`，对照 `references/11-video-reverse-workflow.md` 与 `references/12-visual-taxonomy-and-audio.md` 补全制作方式判定与反推提示词。",
        "",
        "## 一、技术参数与确定性线索",
        "",
        f"- **分辨率 / 帧率 / 时长**：`{meta['width']}×{meta['height']}` @ `{meta['fps']} fps`，总时长 `{meta['duration']}s`（约 `{meta['total_frames_est']}` 帧）",
        f"- **视频编码 / 码率**：`{meta['video_codec']}` (`{meta['pix_fmt']}`)，`{meta['bitrate_kbps']} kbps`",
        f"- **音频轨**：`{'有 (' + str(meta['audio_codec']) + ', ' + str(meta['audio_sample_rate']) + 'Hz, ' + str(meta['audio_channels']) + 'ch)' if meta['has_audio'] else '无音频'}`"
        + (f"，平均响度 `{audio['mean_volume_db']} dB` / 峰值 `{audio['max_volume_db']} dB`" if audio["mean_volume_db"] is not None else ""),
        f"- **静音/呼吸停顿段**：共检测到 `{len(audio['silences'])}` 处",
    ]
    for h in hints:
        lines.append(f"- **自动线索**：{h}")

    lines.extend([
        "",
        "## 二、拆片包文件地图（逐层读取省 Token）",
        "",
        "| 路径 | 内容 | 什么时候看 |",
        "|---|---|---|",
        "| `storyboard.jpg` | 全片均匀网格故事板 | 第一步先看，建立整体画风与结构直觉 |",
        "| `shots/shot_XXX.jpg` | 每镜首 / 中 / 尾三联关键帧 | 逐镜判定 11 类画面、运镜、文字与反推提示词 |",
        "| `shots_manifest.json` | 精确切点、帧号 `@N`、响度与静音段 JSON | 写纯代码复刻或按帧对轨时读取 |",
        "",
        "## 三、全片视觉资产锁定（待看图填写 `cast`）",
        "",
        "- **角色（Characters）**：`<待看图填写：编号、年龄/发型/服饰配色、辨识特征>`",
        "- **场景（Settings）**：`<待看图填写：地点、时段、主色调、氛围光源>`",
        "- **核心道具 / 真实素材（Props & Real Materials）**：`<区分参考图 vs 必须用户提供的真实像素>`",
        "- **整体视觉风格（Visual Style）**：`<一句话定调：画风、调色、材质、镜头语言>`",
        "",
        "## 四、逐镜时间线与反推提示词骨架",
        "",
        "| # | 起止时间（帧号） | 时长 | 关键帧图 | 制作方式~（11选1） | 画面所见与运镜 | 反推提示词摘要（Image / Video / Code） |",
        "|---:|---|---:|---|---|---|---|",
    ])

    for sh in shots:
        f_start = int(round(sh["start"] * fps))
        f_end = int(round(sh["end"] * fps))
        img_rel = f"shots/shot_{sh['index']:03d}.jpg"
        lines.append(
            f"| {sh['index']} | {fmt_ts(sh['start'])}–{fmt_ts(sh['end'])} (`@{f_start}–@{f_end}`) | {sh['duration']:.2f}s | `{img_rel}` | `<待看图>` | `<待看图>` | `<待反推>` |"
        )

    lines.extend([
        "",
        "## 五、逐镜提示词反推详表（供 AI 生成 / 纯代码复刻直接复制）",
        "",
    ])
    for sh in shots:
        f_start = int(round(sh["start"] * fps))
        f_end = int(round(sh["end"] * fps))
        lines.extend([
            f"### Shot #{sh['index']:02d}（{fmt_ts(sh['start'])}–{fmt_ts(sh['end'])} / `@{f_start}–@{f_end}` / {sh['duration']:.2f}s）",
            f"- **参考三联图**：`shots/shot_{sh['index']:03d}.jpg`",
            "- **制作方式判定**：`<11类之一 + 置信度 + 视觉证据>`",
            "- **叙事作用（story）**：`<抓注意 / 交代背景 / 补信息 / 给证据 / 转折 / 高潮 / 结论>`",
            "- **首帧图提示词（`image_prompt`）**：`<待看图反推>`",
            "- **动态视频提示词（`video_prompt`）**：`<待看图反推：运镜、动作、可见表情、物理反馈、音效>`",
            "- **English Video Prompt（`video_prompt_en`）**：`<待看图反推>`",
            "- **纯代码复刻规格（`code_spec`，代码/2D 动画类填写）**：`<引擎、配色Hex、元素层级、@帧号关键帧缓动>`",
            "",
        ])

    with open(os.path.join(out_dir, "VIDEO.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description="零依赖视频逆向拆解与提示词反推探针（输出 storyboard、逐镜三联帧与 VIDEO.md 骨架）")
    p.add_argument("video", help="输入参考视频路径（MP4 / MOV / MKV 等）")
    p.add_argument("-o", "--output", default="out/video_reverse", help="输出拆片包目录")
    p.add_argument("--scene-threshold", type=float, default=0.30, help="ffmpeg 切镜敏感度阈值（0.15–0.45，默认 0.30）")
    p.add_argument("--min-shot", type=float, default=0.35, help="最短镜头时长（秒，默认 0.35）")
    p.add_argument("--tiles-start", type=float, default=None, help="可选：高密抽帧起点（秒）")
    p.add_argument("--tiles-end", type=float, default=None, help="可选：高密抽帧终点（秒）")
    p.add_argument("--tiles-every", type=float, default=0.1, help="可选：高密抽帧间隔（秒，默认 0.1）")
    args = p.parse_args()

    if not os.path.exists(args.video):
        print(f"错误：找不到输入视频文件: {args.video}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)
    if args.tiles_start is not None and args.tiles_end is not None:
        tile_out = os.path.join(args.output, f"tiles_{args.tiles_start:.1f}_{args.tiles_end:.1f}.jpg")
        render_dense_tiles(args.video, args.tiles_start, args.tiles_end, args.tiles_every, tile_out)
        print(f"已输出高密抽帧图: {tile_out}")
        return

    shots_dir = os.path.join(args.output, "shots")
    os.makedirs(shots_dir, exist_ok=True)

    meta = probe_media(args.video)
    audio = probe_audio_stats(args.video) if meta["has_audio"] else {"mean_volume_db": None, "max_volume_db": None, "silences": []}
    shots = detect_cuts(args.video, meta["duration"], threshold=args.scene_threshold, min_shot_sec=args.min_shot)

    render_storyboard(args.video, meta["duration"], os.path.join(args.output, "storyboard.jpg"))
    for sh in shots:
        extract_shot_strip(args.video, sh, os.path.join(shots_dir, f"shot_{sh['index']:03d}.jpg"), meta["fps"])

    manifest = {"metadata": meta, "audio": audio, "shots": shots}
    with open(os.path.join(args.output, "shots_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    write_videomd(args.output, meta, audio, shots)
    print(f"逆向探测完成！目录: {os.path.abspath(args.output)}")
    print(f"  - 分辨率/帧率/时长: {meta['width']}x{meta['height']} @ {meta['fps']}fps, {meta['duration']}s")
    print(f"  - 检出镜头数: {len(shots)}（每镜首中尾三联图已保存至 shots/）")
    print(f"  - 总览故事板: {os.path.join(args.output, 'storyboard.jpg')}")
    print(f"  - VIDEO.md 骨架: {os.path.join(args.output, 'VIDEO.md')}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        sys.exit(f"错误：{exc}")
