"""BD-rate / BD-PSNR benchmark for en424, same layout as `python -m bvc benchmark`.

    python -m en424 benchmark input/foreman_qcif.y --frames 30

Codes the clip intra-only (anchor) and hybrid (test) at each Q step, checks that
every decoded stream equals the encoder's reconstruction, prints BD-rate and
BD-PSNR and saves an RD plot. Rate = 8 x the complete .e424 stream; PSNR is the
mean of per-frame luma PSNRs, as in bvc, so the numbers line up with bvc's.
"""
import os

import numpy as np

from .codec import Config, decode, encode
from .media import load
from .metrics import bd_psnr, bd_rate, frame_psnr

ANCHOR, TEST = 'en424 intra (anchor)', 'en424 hybrid ME/MC + DCT'


def to_kbps(bits, n_frames, fps):
    return bits / n_frames * fps / 1000


def rd_point(frames, config):
    """One RD point: (total bits, mean frame PSNR, stream bytes). Raises on decoder drift."""
    data, recon, _ = encode(frames, config)
    decoded, _ = decode(data)
    if not np.array_equal(recon, decoded):
        raise RuntimeError(f'Encoder/decoder drift at qstep {config.qstep}')
    return 8 * len(data), frame_psnr(frames, decoded), data


def config_for(args, step, intra):
    """Raw .y defaults from `en424 encode`: one initial I-frame, compact v2 syntax, skip on."""
    return Config(qstep=step, intra_only=intra, block_size=args.block_size,
                  search_radius=args.search_radius, gop=args.gop, fps=args.fps,
                  compact=True, skip=not args.no_skip)


def run_benchmark(args):
    frames, _ = load(args.input, args.frames, width=args.width, height=args.height)
    n = len(frames)
    rd = {ANCHOR: [], TEST: []}
    for label, steps, intra in [(ANCHOR, args.intra_steps, True), (TEST, args.steps, False)]:
        for s in steps:
            bits, p, _ = rd_point(frames, config_for(args, s, intra))
            rd[label].append((to_kbps(bits, n, args.fps), p))
            name = 'intra ' if intra else 'hybrid'
            print(f'{name} step {s:3d}: {rd[label][-1][0]:8.1f} kbps  {p:6.2f} dB', flush=True)

    rate = bd_rate(rd[ANCHOR], rd[TEST])
    psnr = bd_psnr(rd[ANCHOR], rd[TEST])
    print(f'\nBD-rate : {rate:+.2f} %   (negative = hybrid needs fewer bits for the same PSNR)')
    print(f'BD-PSNR : {psnr:+.2f} dB  (positive = hybrid is better at the same rate)')
    if args.plot:
        plot_rd({k: sorted(v) for k, v in rd.items()}, rate, psnr, n, args.fps,
                args.plot, args.show)
    return dict(frames=n, rd=rd, bd_rate_percent=rate, bd_psnr_db=psnr)


def plot_rd(curves, rate, psnr, n, fps, path, show, title='en424 rate–distortion'):
    """RD curves for any number of codecs, linear rate axis (same style as bvc's plot)."""
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    palette = ['#2a78d6', '#eb6834', '#2e9e5b', '#8a5cc2', '#c2a01e', '#52514e',
               '#d6457a', '#1fa3a3', '#8c6d3f', '#7a7a7a']
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', '<']
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.set_facecolor('#fcfcfb'); fig.patch.set_facecolor('#fcfcfb')
    top = 0
    for i, (label, pts) in enumerate(curves.items()):   # cycle so no curve is ever dropped
        c, mk = palette[i % len(palette)], markers[i % len(markers)]
        r, p = np.array(pts).T
        top = max(top, r.max())
        ax.plot(r, p, color=c, lw=2, marker=mk, ms=7, mec='#fcfcfb', mew=1.5, label=label, zorder=3)
    ax.set_xlabel(f'Bitrate (kbps @ {fps:g} fps)', color='#52514e')
    ax.set_ylabel('Average Y-PSNR (dB)', color='#52514e')
    sub = f'BD-rate {rate:+.1f} %   ·   BD-PSNR {psnr:+.2f} dB' if rate is not None else ''
    ax.set_title(f'{title} ({n} frames)\n{sub}', loc='left', fontsize=11, color='#0b0b0b')
    ax.grid(True, color='#e6e5e1', lw=0.6)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']: ax.spines[s].set_color('#c3c2b7')
    ax.tick_params(colors='#52514e')
    ax.legend(frameon=False, loc='lower right', fontsize=9)
    ax.set_xlim(0, top * 1.1)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    plt.savefig(path, dpi=150)
    print('Saved ' + path)
    if show:
        plt.show()
    else:
        plt.close(fig)


def add_arguments(bench):
    bench.add_argument('input', help='raw 8-bit luma (.y) file')
    bench.add_argument('--height', type=int, default=144)
    bench.add_argument('--width', type=int, default=176)
    bench.add_argument('--frames', type=int, default=30, help='frames per rate point')
    bench.add_argument('--fps', type=float, default=30)
    bench.add_argument('--intra-steps', type=int, nargs='+', default=[48, 32, 20, 12, 8],
                       help='Q steps for the intra-only anchor')
    bench.add_argument('--steps', type=int, nargs='+', default=[48, 32, 20, 12, 8],
                       help='Q steps for the hybrid coder')
    bench.add_argument('--block-size', type=int, default=16, choices=[8, 16, 32])
    bench.add_argument('--search-radius', type=int, default=4)
    bench.add_argument('--gop', type=int, default=0, help='I-frame interval (0 = first frame only)')
    bench.add_argument('--no-skip', action='store_true')
    bench.add_argument('--plot', default='output/en424_bd_rd_curve.png', help="RD plot ('' = none)")
    bench.add_argument('--show', action='store_true', help='also display the plot')
