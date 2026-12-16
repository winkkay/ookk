import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reverse_video_probe import detect_cuts, extract_shot_strip, render_storyboard, run_cmd


def yavg(path: str, crop: tuple[int, int, int, int]) -> float:
    w, h, x, y = crop
    code, _, err = run_cmd([
        "ffmpeg", "-i", path,
        "-vf", f"crop={w}:{h}:{x}:{y},signalstats,metadata=print",
        "-frames:v", "1", "-f", "null", "-",
    ])
    assert code == 0, err
    match = re.search(r"lavfi\.signalstats\.YAVG=([\d.]+)", err)
    assert match, err
    return float(match.group(1))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tmp = self.dir.name

    def tearDown(self):
        self.dir.cleanup()

    def video(self, name: str, duration: float, fps: float, source: str) -> str:
        path = os.path.join(self.tmp, name)
        code, _, err = run_cmd([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", source,
            "-c:v", "mpeg4", path,
        ])
        self.assertEqual(code, 0, err)
        return path

    def test_storyboard_samples_the_end_of_a_long_video(self):
        path = self.video(
            "long.mp4", 300, 2,
            "color=black:s=64x64:r=2:d=300,drawbox=color=white:t=fill:enable='gte(t,210)'",
        )
        out = os.path.join(self.tmp, "storyboard.jpg")
        render_storyboard(path, 300.0, out)
        for cell in range(14, 20):
            yavg_value = yavg(out, (420, 420, (cell % 4) * 420, (cell // 4) * 420))
            self.assertGreater(yavg_value, 200, f"cell {cell}")

    def test_a_short_shots_last_frame_stays_inside_that_shot(self):
        path = self.video(
            "flash.mp4", 5, 20,
            "color=black:s=64x64:r=20:d=5,geq=lum='if(lt(mod(T,0.7),0.35),235,16)':cb=128:cr=128",
        )
        shots = detect_cuts(path, 5.0)
        first, second = os.path.join(self.tmp, "first.jpg"), os.path.join(self.tmp, "second.jpg")
        extract_shot_strip(path, shots[0], first, 20.0)
        extract_shot_strip(path, shots[1], second, 20.0)
        self.assertGreater(yavg(first, (480, 480, 960, 0)), 200)
        self.assertLess(yavg(second, (480, 480, 960, 0)), 50)


if __name__ == "__main__":
    unittest.main()
