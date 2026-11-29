#!/usr/bin/env python3
"""Build a PDF-ROM from the trusted, checked-in source and pinned evidence."""
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import fitz

ROOT = pathlib.Path(__file__).resolve().parent
NAMES = ('hyper.cpp', 'pdf_loader.py', 'hyper_checkpoint.bin', 'hyper_trace.csv', 'hyper_output.ppm', 'selftest.txt', 'run.txt')

def main():
    output = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'hypergeometry.pdf').resolve()
    manifest = (ROOT / 'manifest.json').read_bytes()
    expected = json.loads(manifest)['sha256']
    if set(expected) != set(NAMES):
        raise ValueError('unexpected manifest entries')
    with tempfile.TemporaryDirectory() as td:
        w = pathlib.Path(td)
        for name in NAMES[:2]:
            data = (ROOT / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected[name]:
                raise ValueError('source hash mismatch: ' + name)
            (w / name).write_bytes(data)
        exe = w / 'hyper'
        subprocess.run(['g++', '-O3', '-std=c++17', str(w / 'hyper.cpp'), '-o', str(exe)], check=True, timeout=90)
        for name, args in [('selftest.txt', ['--selftest']), ('run.txt', [])]:
            result = subprocess.run([str(exe), *args], cwd=w, check=True, capture_output=True, timeout=90)
            (w / name).write_bytes(result.stdout)
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((54, 64), 'JARVIS-X Hypergeometry ANN PDF-ROM', fontsize=19)
            page.insert_textbox(fitz.Rect(54, 95, 540, 500), 'Reproducible operational container.\nVirtual domain: (10^12)^(10^24) locations; symbolic addressing only.\nFour sparse banks; local 1024^3 bit geometry.\n1000 synthetic OLED frame transactions.\nExtract and verify using the trusted repository loader.\nNot a native executable or physical OLED driver.\n\nAll seven payload hashes match the pinned manifest.', fontsize=12)
            for name in NAMES:
                data = (w / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected[name]:
                    raise ValueError('reproduction hash mismatch: ' + name)
                doc.embfile_add(name, data, filename=name)
            doc.embfile_add('manifest.json', manifest, filename='manifest.json')
            doc.save(output, deflate=True)
        subprocess.run([sys.executable, str(ROOT / 'pdf_loader.py'), str(output), str(w / 'extracted'), '--run'], check=True, timeout=300)
    print('PDF-ROM built and replay verified:', output)

if __name__ == '__main__':
    main()
