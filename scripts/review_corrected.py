"""Retrieve only the three study days from the maintainers' public ZIPs using HTTP ranges."""

from pathlib import Path
import io
import re
import struct
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor


class RemoteArchive(io.RawIOBase):
    def __init__(self, url):
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=30
        ) as reply:
            self.url = reply.url
            self.length = int(reply.headers["Content-Range"].split("/")[-1])
        self.start = self.position = 0
        self.block = b""

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = [0, self.position, self.length][whence] + offset
        return self.position

    def seekable(self):
        return True

    def read(self, n=-1):
        n = min(self.length - self.position, n if n >= 0 else self.length)
        if n <= 0:
            return b""
        if not (self.start <= self.position and self.position + n <= self.start + len(self.block)):
            self.start = self.position
            end = min(self.length, self.start + max(n, 65536)) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.start}-{end}"})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=60) as reply:
                        if reply.status != 206:
                            raise ValueError("Server must support partial content")
                        self.block = reply.read()
                        if len(self.block) != end - self.start + 1:
                            raise IOError("Truncated download")
                    break
                except OSError:
                    if attempt == 2:
                        raise
        offset = self.position - self.start
        self.position += n
        return self.block[offset : offset + n]


def fetch():
    dest = Path("data/corrected")
    dest.mkdir(exist_ok=True)
    base = "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/"
    mirror = RemoteArchive(
        "https://www.kaggle.com/api/v1/datasets/download/ernie55ernie/improved-cicids2017-and-csecicids2018"
    )
    jobs = []
    with zipfile.ZipFile(mirror) as z:
        index = {Path(m.filename).name: m for m in z.infolist()}
    for archive, pattern, count in [
        ("CICIDS2017_improved", "Wednesday", 1),
        ("CSECICIDS2018_improved", "15-02-2018|16-02-2018", 2),
    ]:
        with zipfile.ZipFile(RemoteArchive(base + archive + ".zip")) as z:
            members = [
                m
                for m in z.infolist()
                if m.filename.lower().endswith(".csv")
                and re.search(pattern, m.filename, re.I)
                and "__MACOSX" not in m.filename
            ]
            if len(members) != count:
                raise ValueError(z.namelist()[:100])
            for m in members:
                target = dest / Path(m.filename).name
                if target.exists():
                    checksum = 0
                    with target.open("rb") as existing:
                        while block := existing.read(4 * 1024 * 1024):
                            checksum = zlib.crc32(block, checksum)
                    if target.stat().st_size == m.file_size and checksum == m.CRC:
                        continue
                    raise ValueError(f"Cached file differs from primary archive: {target}")
                member = index[target.name]
                if (member.CRC, member.file_size) != (
                    m.CRC,
                    m.file_size,
                ) or member.compress_type != zipfile.ZIP_DEFLATED:
                    raise ValueError("Mirror differs from primary archive")
                mirror.seek(member.header_offset)
                header = mirror.read(30)
                name_len, extra_len = struct.unpack("<HH", header[-4:])
                start = member.header_offset + 30 + name_len + extra_len
                jobs.append((mirror.url, target, member, start))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download_member, jobs))


def download_member(job):
    url, target, member, start = job
    end = start + member.compress_size - 1
    stream = zlib.decompressobj(-15)
    checksum = 0
    partial = target.with_suffix(".download")
    print(target.name, member.compress_size, flush=True)
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as response, partial.open("wb") as f:
        if response.status != 206:
            raise ValueError("Expected partial response")
        while block := response.read(1024 * 1024):
            data = stream.decompress(block)
            checksum = zlib.crc32(data, checksum)
            f.write(data)
    if not stream.eof or partial.stat().st_size != member.file_size or checksum != member.CRC:
        raise ValueError("CRC/length mismatch")
    partial.replace(target)
    print("Verified", target.name, flush=True)


if __name__ == "__main__":
    fetch()
