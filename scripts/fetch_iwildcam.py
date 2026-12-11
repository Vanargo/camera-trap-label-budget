"""Download and verify the official, labeled iWildCam v2 archive."""

import argparse
import hashlib
import re
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


REVISION = '78b5e7d858adb01cb5661c7b5f8666a4e91be2cb'
BASE_URL = f'https://huggingface.co/datasets/pangwei/wilds-iwildcam/resolve/{REVISION}/'
NAME = 'iwildcam_v2.0.tar.gz'
ARCHIVE_SIZE = 11_957_415_473
CHUNK_SIZE = 16 * 1024**2
BUFFER_SIZE = 1024**2


def reference_checksum():
    with urllib.request.urlopen(BASE_URL + 'SHA256SUMS', timeout=30) as response:
        checksums = response.read().decode('ascii')
    pattern = rf'([a-f0-9]{{64}})\s+\*?{re.escape(NAME)}'
    for line in checksums.splitlines():
        match = re.fullmatch(pattern, line.strip())
        if match:
            return match[1]
    raise ValueError(f'No valid published SHA-256 for {NAME}')


def download_chunk(folder, start):
    end = min(start + CHUNK_SIZE, ARCHIVE_SIZE) - 1
    completed = folder / f'{start:011d}.chunk'
    if completed.is_file() and completed.stat().st_size == end - start + 1:
        return completed
    partial = completed.with_suffix('.partial')
    expected_range = f'bytes {start}-{end}/{ARCHIVE_SIZE}'
    request = urllib.request.Request(
        BASE_URL + NAME + '?download=true',
        headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                if response.status != 206 or response.headers.get('Content-Range') != expected_range:
                    raise OSError(f'Unexpected HTTP range for byte {start}: {response.status}')
                with partial.open('wb') as output:
                    shutil.copyfileobj(response, output, BUFFER_SIZE)
            if partial.stat().st_size != end - start + 1:
                raise OSError(f'Incomplete download for byte {start}')
            partial.replace(completed)
            return completed
        except OSError as error:
            if attempt == 4:
                raise
            print(f'Retrying range starting at {start:,}: {error}', flush=True)
            time.sleep(2 ** (attempt + 1))


def join_and_verify(chunks, archive, expected_hash):
    candidate = archive.with_suffix('.assembling')
    digest = hashlib.sha256()
    with candidate.open('wb') as output:
        for chunk in sorted(chunks):
            with chunk.open('rb') as source:
                while block := source.read(BUFFER_SIZE):
                    output.write(block)
                    digest.update(block)
    if candidate.stat().st_size != ARCHIVE_SIZE or digest.hexdigest() != expected_hash:
        raise ValueError('Assembled archive does not match the official size and SHA-256')
    candidate.rename(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    archive = args.directory / NAME
    expected_hash = reference_checksum()
    if archive.is_file():
        with archive.open('rb') as source:
            actual_hash = hashlib.file_digest(source, 'sha256').hexdigest()
        if archive.stat().st_size != ARCHIVE_SIZE or actual_hash != expected_hash:
            raise ValueError('Existing archive does not match the official size and SHA-256')
    else:
        cache = args.directory / 'chunks'
        cache.mkdir(exist_ok=True)
        offsets = range(0, ARCHIVE_SIZE, CHUNK_SIZE)
        print(f'Downloading {ARCHIVE_SIZE:,} bytes in {len(offsets)} ranges', flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(download_chunk, cache, start) for start in offsets]
            chunks = []
            for future in as_completed(futures):
                chunks.append(future.result())
                if len(chunks) % 32 == 0 or len(chunks) == len(futures):
                    print(f'Completed {len(chunks):,} of {len(futures):,} ranges', flush=True)
        print('Assembling the archive and checking SHA-256', flush=True)
        join_and_verify(chunks, archive, expected_hash)
    print(f'Verified {archive.resolve()}\nSHA-256 {expected_hash}', flush=True)


if __name__ == '__main__':
    main()
