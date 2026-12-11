import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import util_liveact


def test_add_audio_to_video_propagates_ffmpeg_failure(monkeypatch):
    def fail(cmd):
        raise subprocess.CalledProcessError(
            1, cmd, output=b"ffmpeg: Invalid data found when processing input"
        )

    monkeypatch.setattr(util_liveact, "exec_cmd", fail)

    with pytest.raises(subprocess.CalledProcessError):
        util_liveact.add_audio_to_video("silent.mp4", "audio.wav", "out.mp4")


def test_add_audio_to_video_success_still_muxes(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(util_liveact, "exec_cmd", lambda cmd: calls.append(list(cmd)))

    util_liveact.add_audio_to_video("silent.mp4", "audio.wav", "out.mp4")

    assert calls == [[
        'ffmpeg', '-y', '-i', 'silent.mp4', '-i', 'audio.wav',
        '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-shortest', 'out.mp4',
    ]]
    assert "Video with audio generated successfully: out.mp4" in capsys.readouterr().out
