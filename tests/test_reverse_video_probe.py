import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROBE = Path(__file__).resolve().parents[1] / "scripts" / "reverse_video_probe.py"


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.video = self.out / "sample.mp4"

    def make_clip(self, fps, duration, white, *options):
        source = f"color=black:s=64x64:r={fps}:d={duration},drawbox=color=white:t=fill:enable='{white}'"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source,
                        *options, "-c:v", "mpeg4", str(self.video)], check=True)

    def probe(self, *args, check=True):
        result = subprocess.run([sys.executable, str(PROBE), str(self.video), "-o", str(self.out), *args],
                                capture_output=True, text=True)
        if check:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def cells(self, image, cols, rows):
        # Reduce each tile to a single grayscale pixel.
        pixels = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(self.out / image),
            "-vf", f"scale={cols}:{rows}:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-",
        ])
        return "".join("W" if p > 128 else "B" for p in pixels)

    def test_storyboard_covers_all_five_minutes(self):
        self.make_clip(2, 300, "gte(t,210)")
        self.probe()
        self.assertEqual(self.cells("storyboard.jpg", 4, 5), "B" * 14 + "W" * 6)

    def test_strip_stays_within_each_shot(self):
        self.make_clip(20, 0.7, "gte(t,0.35)")
        self.probe()
        for i, expected in enumerate(("BBB", "WWW"), 1):
            image = f"shots/shot_{i:03}.jpg"
            width = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=width",
                                             "-of", "csv=p=0", str(self.out / image)])
            self.assertEqual(int(width), 3 * 480)
            self.assertEqual(self.cells(image, 3, 1), expected)

    def test_held_frame_before_cut(self):
        self.make_clip(30, 2, "lt(t,1)", "-vf", "select='not(between(n,23,29))'", "-fps_mode", "vfr")
        self.probe()
        self.assertEqual(self.cells("shots/shot_001.jpg", 3, 1), "WWW")
        self.assertEqual(self.cells("shots/shot_002.jpg", 3, 1), "BBB")

    def test_short_shot_keeps_timeline_contiguous(self):
        self.make_clip(40, 2.05, "gte(t,1)*lt(t,1.05)")
        self.probe("--min-shot", "0.05")
        shots = json.loads((self.out / "shots_manifest.json").read_text())["shots"]
        self.assertEqual([(s["start"], s["end"]) for s in shots], [(0, 1), (1, 1.05), (1.05, 2.05)])

    def test_empty_window_does_not_report_an_old_image_as_success(self):
        self.make_clip(20, 2, "gte(t,1)")
        image = self.out / "tiles_12.0_13.5.jpg"
        image.write_bytes(b"old")
        result = self.probe("--tiles-start", "12", "--tiles-end", "13.5", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("已输出", result.stdout)
        self.assertEqual(image.read_bytes(), b"old")
