"""Offline tests for the SpeechFake downloader, using synthetic data only."""
import csv
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile

import fetch_speechfake as sf


def wav_bytes():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\x01\x00" * 800)
    return buf.getvalue()


def fixture():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("CommonVoice/ko/a.wav", wav_bytes())
    return buffer.getvalue()


class DownloaderTests(unittest.TestCase):
    def test_zip64_extra(self):
        extra = struct.pack("<HH2sHHQ", 1_000, 2, b"aa", 1, 8, 2**35)
        self.assertEqual(sf.zip64_offset(extra), 2**35)
        with self.assertRaises(ValueError):
            sf.zip64_offset(extra[:6])

    def test_real_zip_and_corrupt_cache(self):
        data = fixture()
        header = data[data.index(b"PK\x01\x02"):data.index(b"PK\x05\x06")]
        row = {"path": "Real/CommonVoice/ko/a.wav"}
        entry = sf.index(header, "Real", [row])[row["path"]]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch.object(sf, "fetch", return_value=data) as mock:
                record = sf.acquire(out, row, entry)
                self.assertEqual(record["sha256"], sf.digest(wav_bytes()))
                self.assertEqual(record, sf.acquire(out, row, entry))
                self.assertEqual(mock.call_count, 1)
                (out / row["path"]).write_bytes(b"RIFF-truncated")
                with self.assertRaises(ValueError):
                    sf.acquire(out, row, entry)

    def test_selection_order_and_bad_source(self):
        def metadata(paths):
            csvfile = io.StringIO()
            writer = csv.writer(csvfile)
            writer.writerow(["file", "label", "generator", "model", "language"])
            for path in paths:
                writer.writerow([path, "spoof", "TTS", "MeloTTS", "ko"])
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("metadata/experiments/cross_lingual/test_ko.csv", csvfile.getvalue())
            return buffer.getvalue()

        files = [f"MD/MeloTTS/ko/{i}.wav" for i in range(30)]
        with patch.object(sf, "COUNTS", {"MeloTTS": len(files)}):
            chosen = sf.select(metadata(files))
            self.assertEqual(len(chosen), 20)
            self.assertEqual(chosen, sf.select(metadata(reversed(files))))
            with self.assertRaises(ValueError):
                sf.select(metadata(files[:-1]+[files[0]]))
            with self.assertRaises(ValueError):
                sf.select(metadata(files[:-1]+["MD/MeloTTS/ko/../malformed.wav"]))


if __name__ == "__main__":
    unittest.main()
