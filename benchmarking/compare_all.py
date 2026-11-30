"""Run every codec in this project on the same clip and compare them on one RD plot.

Run from the FP folder:

    python -m benchmarking.compare_all input/foreman_qcif.y --frames 30
    python -m benchmarking.compare_all input/foreman_qcif.y --codecs bvc-hybrid en424-hybrid --anchor bvc-hybrid

Every codec sees the same frames, block size and motion search range. Rate is
8 x the complete compressed stream (headers and side information included);
PSNR is the mean of per-frame luma PSNRs. BD-rate / BD-PSNR are computed with
one implementation (en424.metrics) for every pair, so the numbers are comparable.

FFmpeg codecs are included by default; --no-ffmpeg leaves them all out. They
need ffmpeg on PATH (skipped otherwise). They use --ffmpeg-preset
(default medium) with the encoder's own GOP and B-frame defaults, and their
rate is the raw elementary stream (.264/.265/.mjpg, no MP4 container). libx264 and
MJPEG cannot take 8-bit gray here, so they code flat 128 chroma planes as well
(a few bits per block); x265 codes true 4:0:0. PSNR is measured on luma only.

Codecs (name: what it is, what its sweep values mean):
    bvc-intra     bvc's DCT.py JPEG-style intra anchor      --qualities (JPEG quality)
    bvc-hybrid    bvc ME/MC + DCT hybrid coder             --steps     (Q step)
    en424-intra   en424 with --intra-only                  --steps     (Q step)
    en424-hybrid  en424 hybrid (half-pel ME, skip, v2)     --steps     (Q step)
    ffmpeg-x264   FFmpeg libx264 H.264, constant QP        --x264-qps  (H.264 QP)
    ffmpeg-x265   FFmpeg libx265 HEVC, constant QP         --x265-qps  (HEVC QP)
    ffmpeg-mjpeg  FFmpeg Motion JPEG (intra only)          --mjpeg-q   (JPEG q, 2 = best)
    instructor    instructor's iteration-0 reference points; only with exactly
                  100 QCIF frames (PSNR aggregation of those points is unspecified)
"""
import argparse
import csv
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

import bvc.codec as bvc
from en424.benchmark import plot_rd
from en424.codec import Config as En424Config, decode as en424_decode, encode as en424_encode
from en424.metrics import bd_psnr, bd_rate, frame_psnr

# Instructor iteration-0 curve for Foreman QCIF frames 0-99: (quality, bpp, PSNR dB)
INSTRUCTOR = [(10, .38, 29.12), (30, .61, 31.27), (50, .80, 32.64), (70, 1.07, 34.10), (90, 1.93, 38.78)]
CODECS = ['bvc-intra', 'bvc-hybrid', 'en424-intra', 'en424-hybrid',
          'ffmpeg-x264', 'ffmpeg-x265', 'ffmpeg-mjpeg', 'instructor']


def bvc_intra(frames, q, args):
    return bvc.intra_point(list(frames.astype(np.float64)), q)


def bvc_hybrid(frames, step, args):
    h, w = frames.shape[1:]
    cfg = bvc.Config(h, w, step, args.block_size, args.search_range)
    return bvc.hybrid_point(list(frames.astype(np.float64)), cfg)


def en424_point(frames, step, args, intra):
    cfg = En424Config(qstep=step, intra_only=intra, block_size=args.block_size,
                      search_radius=args.search_range, gop=0, fps=args.fps, compact=True)
    data, recon, _ = en424_encode(frames, cfg)
    decoded, _ = en424_decode(data)
    if not np.array_equal(recon, decoded):
        raise RuntimeError(f'en424 encoder/decoder drift at step {step}')
    return 8 * len(data), frame_psnr(frames, decoded)


# FFmpeg encoder settings per codec: (encoder, rate-control args for value v, elementary format, ext)
FFMPEG = {
    'ffmpeg-x264': ('libx264', lambda v, a: ['-qp', str(v), '-preset', a.ffmpeg_preset], 'h264', '264'),
    'ffmpeg-x265': ('libx265', lambda v, a: ['-preset', a.ffmpeg_preset,
                                              '-x265-params', f'qp={v}:log-level=error'], 'hevc', '265'),
    'ffmpeg-mjpeg': ('mjpeg', lambda v, a: ['-q:v', str(v)], 'mjpeg', 'mjpg'),
}


def ffmpeg_point(frames, value, args, name):
    """Encode the gray clip with FFmpeg, decode it back, return (stream bits, mean frame PSNR)."""
    encoder, rate_args, fmt, ext = FFMPEG[name]
    n, h, w = frames.shape
    with tempfile.TemporaryDirectory() as tmp:
        stream = Path(tmp) / f'clip.{ext}'
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                        '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{w}x{h}', '-r', f'{args.fps:g}',
                        '-i', '-', '-c:v', encoder, *rate_args(value, args), '-f', fmt, str(stream)],
                       input=frames.tobytes(), check=True)
        bits = 8 * stream.stat().st_size
        out = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', str(stream),
                              '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                             capture_output=True, check=True).stdout
    decoded = np.frombuffer(out, dtype=np.uint8)
    if decoded.size != frames.size:
        raise RuntimeError(f'{name} decoded {decoded.size // (h * w)} frames, expected {n}')
    return bits, frame_psnr(frames, decoded.reshape(frames.shape))


# name: (runner(frames, value, args) -> (bits, PSNR), args attribute with the sweep, label)
RUNNERS = {
    'bvc-intra': (bvc_intra, 'qualities', 'quality'),
    'bvc-hybrid': (bvc_hybrid, 'steps', 'step'),
    'en424-intra': (lambda f, s, a: en424_point(f, s, a, True), 'steps', 'step'),
    'en424-hybrid': (lambda f, s, a: en424_point(f, s, a, False), 'steps', 'step'),
    'ffmpeg-x264': (lambda f, v, a: ffmpeg_point(f, v, a, 'ffmpeg-x264'), 'x264_qps', 'QP'),
    'ffmpeg-x265': (lambda f, v, a: ffmpeg_point(f, v, a, 'ffmpeg-x265'), 'x265_qps', 'QP'),
    'ffmpeg-mjpeg': (lambda f, v, a: ffmpeg_point(f, v, a, 'ffmpeg-mjpeg'), 'mjpeg_q', 'q'),
}


def safe(fn, *pts):
    try:
        return fn(*pts)
    except ValueError:
        return None


def run(args):
    frame_size = args.width * args.height
    raw = np.fromfile(args.input, dtype=np.uint8)
    n = min(args.frames, raw.size // frame_size)
    if n < 1:
        raise SystemExit(f'{args.input} holds no complete {args.width}x{args.height} frames')
    frames = raw[:n * frame_size].reshape(n, args.height, args.width)
    print(f'{args.input}: {n} frames of {args.width}x{args.height}, '
          f'block {args.block_size}, search range {args.search_range}\n', flush=True)

    if not args.ffmpeg:
        args.codecs = [c for c in args.codecs if not c.startswith('ffmpeg-')]
    curves, rows = {}, []
    for name in args.codecs:
        if name == 'instructor':
            if n != 100 or (args.width, args.height) != (176, 144):
                print('instructor: skipped (reference points need exactly 100 QCIF frames)\n')
                continue
            curves[name] = [(bpp * frame_size * args.fps / 1000, p) for _, bpp, p in INSTRUCTOR]
            rows += [dict(codec=name, setting=q, kbps=r, bpp=bpp, psnr_db=p, seconds='')
                     for (q, bpp, p), (r, _) in zip(INSTRUCTOR, curves[name])]
            continue
        if name.startswith('ffmpeg-') and shutil.which('ffmpeg') is None:
            print(f'{name}: skipped (ffmpeg not found on PATH)\n')
            continue
        runner, sweep, label = RUNNERS[name]
        curves[name] = []
        for value in getattr(args, sweep):
            start = time.perf_counter()
            bits, p = runner(frames, value, args)
            seconds = time.perf_counter() - start
            kbps = bits / n * args.fps / 1000
            curves[name].append((kbps, p))
            rows.append(dict(codec=name, setting=value, kbps=kbps, bpp=bits / (n * frame_size),
                             psnr_db=p, seconds=seconds))
            print(f'{name:13s} {label:>7s} {value:3d}: '
                  f'{kbps:8.1f} kbps  {p:6.2f} dB  ({seconds:.1f} s)', flush=True)
        print(flush=True)

    names = list(curves)
    anchor = args.anchor if args.anchor in curves else names[0]
    table = {name: dict(bd_rate_percent=safe(bd_rate, curves[anchor], curves[name]),
                        bd_psnr_db=safe(bd_psnr, curves[anchor], curves[name]))
             for name in names if name != anchor}
    print(f'BD vs anchor {anchor} (negative BD-rate / positive BD-PSNR = better than anchor)')
    for name, bd in table.items():
        r, p = bd['bd_rate_percent'], bd['bd_psnr_db']
        print(f'  {name:13s} BD-rate {"n/a" if r is None else f"{r:+7.2f} %"}   '
              f'BD-PSNR {"n/a" if p is None else f"{p:+6.2f} dB"}')

    # Pairwise BD-rate: row codec measured against column codec as anchor
    matrix = {row: {col: (0.0 if row == col else safe(bd_rate, curves[col], curves[row]))
                    for col in names} for row in names}
    width = max(map(len, names)) + 2
    print('\nPairwise BD-rate % (row vs column anchor; n/a = no shared PSNR range)')
    print(' ' * width + ''.join(f'{c:>{width}}' for c in names))
    for row in names:
        cells = ''.join(f'{"n/a" if v is None else f"{v:+.1f}":>{width}}' for v in matrix[row].values())
        print(f'{row:<{width}}' + cells)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'compare_all.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(input=str(Path(args.input).resolve()), frames=n, width=args.width,
                   height=args.height, fps=args.fps, block_size=args.block_size,
                   search_range=args.search_range, anchor=anchor, rd=curves,
                   bd_vs_anchor=table, pairwise_bd_rate_percent=matrix)
    (out / 'compare_all.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print(f'\nSaved {out / "compare_all.csv"} and {out / "compare_all.json"}')
    if args.plot:
        plot_rd({k: sorted(v) for k, v in curves.items()}, None, None, n, args.fps,
                str(out / 'compare_all_rd.png'), args.show, title='All codecs, rate–distortion')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m benchmarking.compare_all',
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', help='raw 8-bit luma (.y) file')
    parser.add_argument('--height', type=int, default=144)
    parser.add_argument('--width', type=int, default=176)
    parser.add_argument('--frames', type=int, default=30)
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--codecs', nargs='+', choices=CODECS, default=CODECS)
    parser.add_argument('--ffmpeg', action=argparse.BooleanOptionalAction, default=True,
                        help='include the FFmpeg codecs (default); --no-ffmpeg leaves them out')
    parser.add_argument('--anchor', choices=CODECS, default='bvc-intra')
    parser.add_argument('--steps', type=int, nargs='+', default=[48, 32, 20, 12, 8],
                        help='Q steps for bvc-hybrid, en424-intra and en424-hybrid')
    parser.add_argument('--qualities', type=int, nargs='+', default=[10, 25, 50, 75, 90],
                        help='JPEG qualities for bvc-intra')
    parser.add_argument('--x264-qps', type=int, nargs='+', default=[38, 34, 30, 26, 22],
                        help='constant QPs for ffmpeg-x264')
    parser.add_argument('--x265-qps', type=int, nargs='+', default=[38, 34, 30, 26, 22],
                        help='constant QPs for ffmpeg-x265')
    parser.add_argument('--mjpeg-q', type=int, nargs='+', default=[20, 10, 6, 4, 2],
                        help='q:v values for ffmpeg-mjpeg (2 = best, 31 = worst)')
    parser.add_argument('--ffmpeg-preset', default='medium', help='x264/x265 preset')
    parser.add_argument('--block-size', type=int, default=16, choices=[8, 16, 32])
    parser.add_argument('--search-range', type=int, default=7, help='motion search range for both hybrids')
    parser.add_argument('--output', default='output/compare_all')
    parser.add_argument('--no-plot', dest='plot', action='store_false')
    parser.add_argument('--show', action='store_true', help='also display the plot')
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
