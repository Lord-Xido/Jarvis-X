# JARVIS-X Omega3: deterministic hour-video renderer

This bounded C++17 reference pipeline generates procedural 3D wireframe RGB frames, losslessly RLE-encodes and decodes **each frame**, compares the reconstruction byte-for-byte, and writes raw RGB24 to stdout for FFmpeg. The codec is an integrity roundtrip, not the MP4 compression algorithm.

## Compile and preview

```bash
g++ -std=c++17 -O2 -Wall -Wextra tools/hour_video.cpp -o hour_video
./hour_video --frames 120 | ffmpeg -y -f rawvideo -pixel_format rgb24 -video_size 320x180 -framerate 60 -i pipe:0 -c:v libx264 -pix_fmt yuv420p preview.mp4
```

## One-hour rendering

```bash
./hour_video --frames 216000 | ffmpeg -y -f rawvideo -pixel_format rgb24 -video_size 320x180 -framerate 60 -i pipe:0 -c:v libx264 -pix_fmt yuv420p -movflags +faststart hour.mp4
ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames,r_frame_rate,duration -of default=noprint_wrappers=1 hour.mp4
```

216,000 frames at 60 fps = 3,600 seconds. Unlike the previously described 120-frame repeated-clip demonstration, this command individually evaluates the procedural scene at each of the 216,000 timestamps. It does **not** generate semantic cinematic content or a trained neural model.

## Constraints and verification

* Frame size: 320x180 RGB24; raw output is 172,800 bytes/frame (~37.3 GB for one hour).
* Each frame is checked by byte-for-byte RLE roundtrip before writing to the encoder.
* ffprobe is the independent check for encoded frame count, rate and duration.
* A successful source commit or pull request is **not** evidence of successful CI, full-hour encoding, or benchmark performance.
* FFmpeg and libx264 must be installed separately.

## Integration status

This contribution is isolated under `tools/` and `docs/` to avoid changing existing JARVIS-X runtime entrypoints. It is a reproducible reference implementation, not a production 4K video generator.
