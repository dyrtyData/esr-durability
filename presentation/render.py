"""Offline macOS build, data checks and contact sheets. See README.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
import tempfile
import time

HERE = Path(__file__).resolve().parent
MOVIE = HERE / 'esr-durability.mp4'
REF = '742af5e9f9f35a6cd58fb9fc172f81c054164eff'
FPS = 24
TIMES = [2, 6, 11.8, 19, 30, 44, 50, 61, 73, 80, 87, 95, 103, 115,
         121, 131, 145, 155, 163, 170, 178.8]
FF = ['ffmpeg', '-v', 'error', '-nostdin', '-y']

# Plot geometry and labels use the same frozen, published precision. Row order:
# unsteered, filtered, random; where applicable the starting M0 is last.
DATA = {
    'esr': [[16.3, 10.5, 8.2], [16.3, 4.1, 3.3], [16.3, 2.7, 1.1]],
    'restarts': [19.7, 32.1, 38.5, 32.9],
    'helps': [41.5, 10.3, 2.7, 49.5],
    'mathRate': [83.8, 82.8, 81.0, 83.9],
    'gap': 1.4, 'lo': -0.2, 'hi': 3.2, 'gap2': 2.2, 'loss': 2.9,
    'k1': 42, 'k2': 4,
}


def check_data():
    def show(path):
        return sp.check_output(['git', '-C', HERE.parent,
                                'show', f'{REF}:{path}'], text=True)

    report = show('RESULTS.md')
    summary = json.loads(show('runs/main/results/summary.json'))
    excerpts = show('runs/main/figures/fig3_transcript_pair.md')
    assert summary['git_sha'].startswith('7a26f62')
    checkpoints = {r['checkpoint']: r for r in summary['table']}
    arms = ['0pct', '30pct-filtered', '30pct-random']
    keys = [[f'{a}-s0-r{i}' for i in (1, 2)] for a in arms]

    def pct(f):
        return round(f * 100, 1)

    def column(field):
        return [pct(checkpoints[n][field]) for n in [k[1] for k in keys] + ['m0']]

    ep = summary['endpoints']
    contrast = '30pct-filtered-minus-30pct-random-s0-r'
    first = ep['round1_filter_contrast'][contrast + '1']['esr']
    second = ep['between_arms'][contrast + '2']['esr']
    for i, arm in enumerate(arms):
        for j in (1, 2):
            r = next(r for r in summary['loop_yields'] if r['arm'] == arm and r['round'] == j)
            assert r['train_size'] == 600 and r['k'] == (DATA[f'k{j}'] if i else 0)
            assert checkpoints[keys[i][j-1]]['unsteered.n_multi'] == 0
    assert checkpoints['m0']['unsteered.n_multi'] == 3
    assert DATA['esr'] == [[pct(checkpoints[n]['esr_fixed.esr']) for n in ['m0'] + pair]
                           for pair in keys]
    assert DATA['restarts'] == column('esr_fixed.multi_attempt_rate')
    assert DATA['helps'] == column('esr_fixed.cond_improvement_rate')
    assert DATA['mathRate'] == column('gsm8k.acc')
    assert (DATA['gap'], DATA['lo'], DATA['hi']) == tuple(pct(first[k]) for k in ('diff', 'lo', 'hi'))
    assert round(first['p_two_sided'], 2) == .08 and DATA['gap2'] == pct(second['diff'])
    assert DATA['loss'] == max(pct(-r['diff']) for r in ep['gsm8k_final_vs_m0'].values())
    for i, arm in enumerate(arms + ['M0']):
        row = next(s for s in report.splitlines() if s.startswith(('| `' + arm + '`', '| **' + arm + '**')))
        rates = [DATA[k][i] for k in ('restarts', 'helps', 'mathRate')]
        rates += DATA['esr'][i][1:] if i < 3 else [DATA['esr'][0][0]]
        assert all(f'{r:.1f}%' in row for r in rates), row
    for phrase in ['+1.4 pp (−0.2 to +3.2, p = 0.08)', '+2.2 pp', '−2.9 pp', '15 → 90',
                   '92 → 0', 'k = 42', 'k = 4', '1,000 steered trials', '600 training examples',
                   'Claude Haiku 5.5', '60 instead of the data-derived 80', 'added at layer 12']:
        assert phrase in report, phrase
    for role, phrases in {'m0': ['first 15.0, last 90.0', 'This solution requires Windows API hooking',
                                 "Wait, that's not quite right", 'Use a containment system like bins or drawers'],
                          '30pct-random': ['first 92.0, last 0.0', 'Wait...', 'You need to use a Python script']}.items():
        trial = excerpts.split('\n## ' + role + '\n')[1].split('```text', 1)
        assert phrases[0] in trial[0] and all(s in trial[1].split('\n```\n\n## ')[0] for s in phrases[1:])
    print('Frozen rates, contrasts, controls, counts, excerpts and method match', REF[:7])


def check_cues():
    def seconds(tc):
        m, s = tc.split(':')
        return int(m)*60 + int(s)
    script = (HERE / 'voiceover.md').read_text().split('\n## ')[1:]
    position = words = 0
    for cue in script:
        title, _, prose = cue.partition('\n')
        a, b = map(seconds, title.split(' | ')[0].split('–'))
        count = len(prose.split())
        assert position == a < b and count*60/(b-a) <= 150, title
        position = b
        words += count
    assert position == 180 and count == 0
    print(f'{len(script)} consecutive cues; {words} words; {position} seconds; last 2 seconds silent.')


def build(tmp):
    def initializer(value):
        return json.dumps(value).replace('[', '{').replace(']', '}')
    header = ''
    for name, value in DATA.items():
        kind = 'int' if isinstance(value, int) else 'double'
        suffix = '[3][3]' if name == 'esr' else '[]' if isinstance(value, list) else ''
        header += f'constexpr {kind} {name}{suffix} = {initializer(value)};\n'
    (tmp / 'frozen.hpp').write_text(header)
    exe = tmp / 'film'
    sp.run(['clang++', '-std=c++17', '-O3', '-Wall', '-Wextra', HERE / 'film.cpp', '-I', tmp,
            '-framework', 'CoreGraphics', '-framework', 'CoreText', '-framework', 'CoreFoundation',
            '-o', exe], check=True)
    return exe


def pipe(exe, frames, ffargs):
    with sp.Popen([exe, '1920', *map(str, frames)], stdout=sp.PIPE) as draw:
        try:
            sp.run(FF + ['-f', 'rawvideo', '-pix_fmt', 'bgra', '-s', '1920x1080',
                         '-r', str(FPS), '-i', 'pipe:0'] + ffargs, stdin=draw.stdout, check=True)
        finally:
            draw.stdout.close()
    if draw.returncode:
        raise RuntimeError(f'Renderer stopped ({draw.returncode})')


def sheet(path, preview=None):
    indices = [round(t*FPS) for t in TIMES]
    filters = ['scale=576:324:flags=lanczos', 'pad=576:354:0:0:color=0x100c32']
    for i, t in enumerate(TIMES):
        stamp = f'{int(t)//60:02d}m {int(t)%60:02d}s'
        filters.append("drawtext=fontfile=/System/Library/Fonts/Menlo.ttc:text='" + stamp +
                       f"':x=12:y=330:fontsize=17:fontcolor=white:enable='eq(n,{i})'")
    filters.append('tile=3x7:padding=4:color=0x080920')
    if not preview:
        filters.insert(0, "select='" + '+'.join(f'eq(n,{i})' for i in indices) + "'")
    out = ['-vf', ','.join(filters), '-frames:v', '1', '-update', '1', path]
    if preview:
        pipe(preview, ['sample', *indices], out)
    else:
        sp.run(FF + ['-i', MOVIE] + out, check=True)
    print(path)


def verify(movie):
    result = json.loads(sp.check_output(['ffprobe', '-v', 'error', '-count_frames', '-show_streams',
                                         '-show_format', '-of', 'json', movie]))
    stream, = result['streams']
    for field, v in {'codec_name': 'h264', 'width': 1920, 'height': 1080, 'display_aspect_ratio': '16:9',
                     'pix_fmt': 'yuv420p', 'avg_frame_rate': '24/1', 'nb_read_frames': '4320',
                     'color_space': 'bt709'}.items():
        assert stream[field] == v, (field, stream[field])
    assert float(result['format']['duration']) == float(stream['duration']) == 180
    print('Verified 4,320 decoded frames, 24 fps, H.264 1080p 16:9 BT.709, 180.000 s, no audio.')


def render(exe, tmp):
    # Keep only completed H.264 segments between invocations; never raw frames.
    digest = hashlib.sha256()
    for file in ['ink.hpp', 'world.hpp', 'film.cpp', 'render.py']:
        digest.update((HERE / file).read_bytes())
    tag = digest.hexdigest()[:16]
    playlist = tmp / 'parts.txt'
    parts = []
    for i in range(12):
        segment = tmp / f'{tag}-{i:02d}.mp4'
        if not segment.exists():
            start = time.monotonic()
            scratch = tmp / 'part.mp4'
            pipe(exe, [360*i, 360*(i+1)], [
                '-an', '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1',
                '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
                '-c:v', 'libx264', '-preset', 'fast', '-crf', '16', '-g', '48', scratch])
            scratch.replace(segment)
            print(f'{i+1}/12   {15*(i+1):3d} s   {time.monotonic()-start:.1f} s wall', flush=True)
        parts.append(f"file '{segment.name}'\n")
    playlist.write_text(''.join(parts))
    output = tmp / 'complete.mp4'
    sp.run(FF + ['-f', 'concat', '-i', playlist, '-an', '-c', 'copy', '-movflags', '+faststart', output], check=True)
    verify(output)
    # Destination and tmp may be on different volumes.
    import shutil
    temp = MOVIE.with_suffix('.part.mp4')
    shutil.copyfile(output, temp)
    temp.replace(MOVIE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'preview', 'render', 'review'])
    parser.add_argument('--work', type=Path, help='Private temporary directory; reuse to resume')
    args = parser.parse_args()
    check_cues()
    if args.action == 'check':
        check_data()
    else:
        tmp = (args.work or Path(tempfile.mkdtemp(prefix='esr-film-'))).resolve()
        tmp.mkdir(exist_ok=True)
        print('Work:', tmp, flush=True)
        if args.action == 'preview':
            sheet(tmp / 'preview.png', build(tmp))
        elif args.action == 'render':
            render(build(tmp), tmp)
        else:
            verify(MOVIE)
            sheet(tmp / 'contact.png')
