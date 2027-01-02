'''Detects typical source issues in a clip and suggests generic fixes.

Every check returns a JSON-serialisable dict: {'check', 'status', 'reason', 'frames', 'findings': [...]}.
All measurements are frame properties of core or plugin functions; Python only reads properties (no numpy).
The module loads no plugins; a check whose plugin is missing reports status 'unavailable'.

Command line: python detectissues.py <script.vpy> <request.json>, one stdout line "DETECT <json>" per message
(type: loaded, progress, check, done, failed).
'''
import json
import math
import os
import runpy
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import vapoursynth as vs

core = vs.core

VERSION = '1.15'
PREFIX = 'DETECT '
PROGRESS_INTERVAL = 0.5

# Thresholds in 8-bit units unless noted; every one is overridable per call.
CROP_BLACK_THRESHOLD = 16
CROP_PERCENTILE = 0.25
DIRTY_DEVIATION = 6.0
DIRTY_CLEAN = 4.0
DIRTY_SHARE = 0.80
DIRTY_PERSISTENCE = 0.75
CAMBI_THRESHOLD = 5.0
HDR_THRESHOLD = 5.0
BLOCK_CONTRAST = 1.3
BLOCK_SHARE = 0.3
LEVEL_SHARE = 0.001
SMALL_WIDTH = 256
SMALL_HEIGHT = 144

Progress = Optional[Callable[[str, int, int], None]]


class DetectError(Exception):
    pass


# ---------------------------------------------------------------- helpers

def _has(namespace: str, function: Optional[str] = None) -> bool:
    if not hasattr(core, namespace):
        return False
    return function is None or hasattr(getattr(core, namespace), function)


def _result(check: str, status: str = 'ok', reason: str = '', frames: int = 0,
            findings: Optional[List[Dict[str, Any]]] = None, **extra: Any) -> Dict[str, Any]:
    result = {'check': check, 'status': status, 'reason': reason, 'frames': frames, 'findings': findings or []}
    result.update(extra)
    return result


def _unavailable(check: str, *plugins: str) -> Dict[str, Any]:
    return _result(check, 'unavailable', 'missing plugin: ' + ', '.join(plugins))


def _finding(issue: str, severity: float, ranges: List[List[int]], examples: Sequence[int], value: float,
             evidence: str, region: Optional[Dict[str, Any]] = None, fix: Optional[Dict[str, Any]] = None,
             **extra: Any) -> Dict[str, Any]:
    finding = {'issue': issue, 'severity': round(max(0.0, min(1.0, severity)), 3), 'ranges': ranges,
               'examples': [int(n) for n in list(examples)[:5]], 'value': round(float(value), 6),
               'evidence': evidence}
    if region:
        finding['region'] = region
    if fix:
        finding['fix'] = fix
    finding.update(extra)
    return finding


def _prepare(clip: vs.VideoNode) -> vs.VideoNode:
    if clip.format is None or clip.width == 0 or clip.height == 0:
        raise DetectError('clip with variable format or size')
    if clip.format.color_family == vs.RGB:
        return core.resize.Bicubic(clip, format=vs.YUV444PS, matrix_s='709')
    return clip


def _peak(clip: vs.VideoNode) -> float:
    fmt = clip.format
    return 1.0 if fmt.sample_type == vs.FLOAT else float((1 << fmt.bits_per_sample) - 1)


def _raw(clip: vs.VideoNode, plane: int = 0) -> vs.VideoNode:
    '''One plane as GRAYS holding the code value divided by the peak (no range conversion).'''
    if clip.format.color_family == vs.GRAY and plane == 0:
        single = clip
    else:
        single = core.std.ShufflePlanes(clip, plane, vs.GRAY)
    if clip.format.sample_type == vs.FLOAT:
        return single if plane == 0 else core.std.Expr(single, 'x 0.5 +')
    return core.std.Expr(single, 'x %g /' % _peak(clip), format=vs.GRAYS)


def _unit(value8: float, clip: vs.VideoNode) -> float:
    '''An 8-bit code value or difference as raw float of the clip.'''
    if clip.format.sample_type == vs.FLOAT:
        return value8 / 255.0
    bits = clip.format.bits_per_sample
    return value8 * (1 << (bits - 8)) / _peak(clip) if bits >= 8 else value8 / 255.0


def _props(clip: vs.VideoNode, n: int = 0) -> Dict[str, Any]:
    with clip.get_frame(min(n, clip.num_frames - 1)) as frame:
        return dict(frame.props)


def _limited(clip: vs.VideoNode) -> bool:
    props = _props(clip)
    if '_Range' in props:
        return int(props['_Range']) != int(vs.RANGE_FULL)
    if '_ColorRange' in props:
        return int(props['_ColorRange']) == 1
    return clip.format.color_family != vs.RGB


def _levels(clip: vs.VideoNode, limited: bool) -> Dict[str, float]:
    if not limited:
        return {'black': 0.0, 'white': 1.0, 'cmin': 0.0, 'cmax': 1.0}
    return {'black': _unit(16, clip), 'white': _unit(235, clip), 'cmin': _unit(16, clip), 'cmax': _unit(240, clip)}


def _hdr(clip: vs.VideoNode) -> bool:
    return int(_props(clip).get('_Transfer', 2)) in (16, 18)


def _next(clip: vs.VideoNode) -> vs.VideoNode:
    return clip if clip.num_frames < 2 else clip[1:] + clip[-1]


def _prev(clip: vs.VideoNode) -> vs.VideoNode:
    return clip if clip.num_frames < 2 else clip[0] + clip[:-1]


def _small(y: vs.VideoNode, width: int = SMALL_WIDTH, height: int = SMALL_HEIGHT) -> vs.VideoNode:
    return core.resize.Bilinear(y, width, height)


def _crop(clip: vs.VideoNode, crop: Optional[Sequence[int]]) -> vs.VideoNode:
    if not crop:
        return clip
    left, top, right, bottom = [int(v) for v in crop]
    if left + right >= clip.width - 16 or top + bottom >= clip.height - 16:
        return clip
    return core.std.Crop(clip, left, right, top, bottom)


def _grid_crop(clip: vs.VideoNode, crop: Optional[Sequence[int]]) -> Optional[List[int]]:
    '''The crop rounded up to the chroma subsampling, so that luma and chroma stay aligned.'''
    if not crop:
        return None
    sw, sh = clip.format.subsampling_w, clip.format.subsampling_h
    steps = [max(2, 1 << sw), max(2, 1 << sh), max(2, 1 << sw), max(2, 1 << sh)]
    return [-(-int(v) // step) * step for v, step in zip(crop, steps)]


def _plane_crop(clip: vs.VideoNode, plane: int, crop: Optional[Sequence[int]]) -> Optional[List[int]]:
    if not crop or plane == 0:
        return list(crop) if crop else None
    sw, sh = clip.format.subsampling_w, clip.format.subsampling_h
    left, top, right, bottom = [int(v) for v in crop]
    return [-(-left >> sw), -(-top >> sh), -(-right >> sw), -(-bottom >> sh)]


class _Reporter:
    def __init__(self, progress: Progress, phase: str, total: int):
        self.progress, self.phase, self.total, self.last = progress, phase, total, 0.0

    def __call__(self, done: int, force: bool = False) -> None:
        if not self.progress:
            return
        now = time.perf_counter()
        if force or now - self.last >= PROGRESS_INTERVAL:
            self.last = now
            self.progress(self.phase, done, self.total)


def _collect(length: int, stats: Sequence[Tuple[vs.VideoNode, Sequence[str]]], progress: Progress = None,
             phase: str = '') -> List[Optional[Dict[str, float]]]:
    '''Reads the named properties of all stat clips in one pass; None for frames that fail to decode.'''
    base = core.std.BlankClip(width=1, height=1, format=vs.GRAY8, length=length, keep=True)
    names: List[str] = []
    for stat, props in stats:
        base = core.std.CopyFrameProps(base, stat, props=list(props))
        names.extend(props)
    results: List[Optional[Dict[str, float]]] = [None] * length
    report = _Reporter(progress, phase, length)
    start = 0
    while start < length:
        index = start
        try:
            for frame in base[start:].frames(close=True):
                props = frame.props
                results[index] = {name: float(props[name]) for name in names if name in props}
                index += 1
                report(index)
            break
        except vs.Error:
            results[index] = None
            start = index + 1
    report(length, True)
    return results


def _splice(clip: vs.VideoNode, frames: Sequence[int]) -> vs.VideoNode:
    if len(frames) == clip.num_frames:
        return clip
    return core.std.Splice([clip[n] for n in frames], mismatch=True)


def sample_frames(clip: vs.VideoNode, samples: int = 120, skip: float = 0.03) -> List[int]:
    '''Evenly spread frames without the first and last skip share; black or cut frames move a few frames on.'''
    total = clip.num_frames
    if total <= samples:
        return list(range(total))
    first = int(total * skip)
    last = max(first + 1, total - int(total * skip))
    candidates = sorted({first + (last - first) * i // samples for i in range(samples)})
    y = _small(_raw(_prepare(clip)), 64, 36)
    shifted = sorted({min(total - 1, n + 4) for n in candidates})
    probe = sorted(set(candidates) | set(shifted))
    stat = core.std.PlaneStats(y, _prev(y), prop='S')
    values = _collect(len(probe), [(_splice(stat, probe), ['SAverage', 'SMax', 'SDiff'])])
    by_frame = dict(zip(probe, values))
    black = _unit(20, clip) if _limited(clip) else _unit(4, clip)

    def usable(n: int) -> bool:
        v = by_frame.get(n)
        return bool(v) and v['SMax'] > black and v['SDiff'] < 0.12

    chosen = []
    for n in candidates:
        alternative = min(total - 1, n + 4)
        chosen.append(n if usable(n) or not usable(alternative) else alternative)
    return sorted(set(chosen))


def _percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, max(0, int(round(share * (len(ordered) - 1)))))]


def _runs(samples: Sequence[int], hits: Sequence[bool], total: int) -> List[List[int]]:
    '''Frame ranges covered by consecutive hit samples.'''
    if samples and all(hits):
        return [[0, total - 1]]
    ranges: List[List[int]] = []
    for n, hit in zip(samples, hits):
        if not hit:
            continue
        if ranges and ranges[-1][2] == samples.index(n) - 1:
            ranges[-1][1] = n
            ranges[-1][2] += 1
        else:
            ranges.append([n, n, samples.index(n)])
    return [[a, b] for a, b, _ in ranges]


def _merge(frames: Sequence[int], gap: int = 1) -> List[List[int]]:
    ranges: List[List[int]] = []
    for n in sorted(frames):
        if ranges and n - ranges[-1][1] <= gap:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])
    return ranges


def _frames(clip: vs.VideoNode, frames: Optional[Sequence[int]], samples: int, skip: float) -> List[int]:
    if frames:
        return sorted({int(n) for n in frames if 0 <= int(n) < clip.num_frames})
    return sample_frames(clip, samples, skip)


def _strip(clip: vs.VideoNode, side: str, depth: int, margin: float = 0.0) -> vs.VideoNode:
    '''A one pixel line at depth from the side, without margin share of its length at both ends.'''
    if side in ('top', 'bottom'):
        cut = int(clip.width * margin)
        y = depth if side == 'top' else clip.height - 1 - depth
        return core.std.CropAbs(clip, clip.width - 2 * cut, 1, cut, y)
    cut = int(clip.height * margin)
    x = depth if side == 'left' else clip.width - 1 - depth
    return core.std.CropAbs(clip, 1, clip.height - 2 * cut, x, cut)


SIDES = ('left', 'top', 'right', 'bottom')


# ---------------------------------------------------------------- d: crop

def _border(single: vs.VideoNode, side: str, limit_value: float) -> int:
    limit = (single.height if side in ('top', 'bottom') else single.width) // 3

    def black(depth: int) -> bool:
        line = _strip(single, side, depth)
        if _has('vszip', 'PlaneMinMax'):
            return _props(core.vszip.PlaneMinMax(line, maxthr=0.002, prop='B'))['BMax'] <= limit_value
        return _props(core.std.PlaneStats(line, prop='B'))['BMax'] <= limit_value

    if not black(0):
        return 0
    low, high = 0, limit
    while low < high:
        middle = (low + high + 1) // 2
        if black(middle):
            low = middle
        else:
            high = middle - 1
    return low + 1


def check_crop(clip: vs.VideoNode, crop: Optional[Sequence[int]] = None, frames: Optional[Sequence[int]] = None,
               samples: int = 48, skip: float = 0.03, threshold: float = CROP_BLACK_THRESHOLD,
               progress: Progress = None) -> Dict[str, Any]:
    '''Measures black borders per side; with crop, checks it for leftover borders, cut picture and grid.'''
    clip = _prepare(clip)
    picked = _frames(clip, frames, min(samples, 48), skip)
    y = _raw(clip)
    levels = _levels(clip, _limited(clip))
    limit_value = levels['black'] + _unit(threshold, clip)
    centre = core.std.CropAbs(y, max(16, y.width // 2), max(16, y.height // 2), y.width // 4, y.height // 4)
    centre_stats = _collect(len(picked), [(core.std.PlaneStats(_splice(centre, picked), prop='C'), ['CAverage'])])
    bright = [n for n, v in zip(picked, centre_stats) if v and v['CAverage'] > levels['black'] + _unit(12, clip)]
    if len(bright) < max(3, len(picked) // 6):
        bright = [n for n, v in zip(picked, centre_stats) if v]
    measured: Dict[str, List[int]] = {side: [] for side in SIDES}
    report = _Reporter(progress, 'crop', len(bright))
    for index, n in enumerate(bright):
        single = y[n]
        for side in SIDES:
            measured[side].append(_border(single, side, limit_value))
        report(index + 1)
    if not bright:
        return _result('crop', 'failed', 'no decodable frame')
    borders = {side: int(_percentile(values, CROP_PERCENTILE)) for side, values in measured.items()}
    findings: List[Dict[str, Any]] = []
    stable = {side: sum(1 for v in values if abs(v - borders[side]) <= 2) / len(values) for side, values in measured.items()}
    unstable = [side for side, share in stable.items() if share < 0.6 and max(measured[side]) > borders[side] + 4]
    if any(borders.values()) and not unstable:
        findings.append(_finding('borders', 0.5, [[0, clip.num_frames - 1]], bright[:5],
                                 sum(borders.values()), 'black borders %s in %d frames' % (borders, len(bright)),
                                 region=dict(borders), fix={'kind': 'crop', 'args': dict(borders)},
                                 stability={k: round(v, 2) for k, v in stable.items()}))
    if unstable:
        findings.append(_finding('variableBorders', 0.3, [[0, clip.num_frames - 1]], bright[:5],
                                 min(stable[s] for s in unstable),
                                 'border width changes on %s (stable in %s)' % (', '.join(unstable),
                                                                             {s: round(stable[s], 2) for s in unstable})))
    bottom = measured['bottom']
    content = [n for n, v in zip(bright, bottom) if borders['bottom'] > 8 and v < borders['bottom'] - 8]
    if content and len(content) <= len(bottom) * 0.3 and min(measured['top']) >= borders['top'] - 2:
        findings.append(_finding('subtitlesInBorder', 0.2, _merge(content, 1000), content, len(content) / len(bottom),
                                 'picture content inside the bottom border in %d of %d frames' % (len(content), len(bottom))))
    if crop:
        given = dict(zip(SIDES, [int(v) for v in crop]))
        under = {s: borders[s] - given[s] for s in SIDES if borders[s] - given[s] >= 2}
        over = {s: given[s] - borders[s] for s in SIDES if given[s] - borders[s] >= 2}
        if under:
            findings.append(_finding('underCrop', 0.5, [[0, clip.num_frames - 1]], bright[:5], max(under.values()),
                                     'black lines left after the crop: %s' % under, region=under,
                                     fix={'kind': 'crop', 'args': dict(borders)}))
        if over:
            findings.append(_finding('overCrop', 0.6, [[0, clip.num_frames - 1]], bright[:5], max(over.values()),
                                     'the crop removes picture: %s' % over, region=over,
                                     fix={'kind': 'crop', 'args': dict(borders)}))
        sw, sh = clip.format.subsampling_w, clip.format.subsampling_h
        odd = [s for s in SIDES if given[s] % (1 << (sw if s in ('left', 'right') else sh))]
        if odd:
            findings.append(_finding('cropGrid', 0.4, [[0, clip.num_frames - 1]], [], len(odd),
                                     'crop values on %s do not fit the chroma subsampling' % ', '.join(odd)))
    return _result('crop', frames=len(bright), findings=findings, borders=borders)


# ---------------------------------------------------------------- a: dirty edges

def detect_dirty_edges(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 120,
                       skip: float = 0.03, crop: Optional[Sequence[int]] = None, max_width: int = 4,
                       planes: Sequence[int] = (0, 1, 2), deviation: float = DIRTY_DEVIATION,
                       clean: float = DIRTY_CLEAN, share: float = DIRTY_SHARE, progress: Progress = None) -> Dict[str, Any]:
    '''Finds edge lines (1..max_width px) that are consistently brighter or darker than the picture next to them.'''
    clip = _prepare(clip)
    picked = _frames(clip, frames, samples, skip)
    if crop is None:
        crop = [check_crop(clip, frames=picked)['borders'].get(s, 0) for s in SIDES]
    planes = [p for p in planes if p < clip.format.num_planes]
    levels = _levels(clip, _limited(clip))
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    dev, cln = _unit(deviation, clip), _unit(clean, clip)
    sampled = _splice(clip, picked)
    for plane in planes:
        source = _crop(_raw(sampled, plane), _plane_crop(clip, plane, crop))
        for side in SIDES:
            lines = [_strip(source, side, k, 0.1) for k in range(max_width + 2)]
            for k, line in enumerate(lines):
                key = 'D%d%s%d' % (plane, side[0], k)
                stats.append((core.std.PlaneStats(line, prop=key), [key + 'Average']))
            for k in range(max_width):
                key = 'D%d%s%d' % (plane, side[0], k)
                above = core.std.Expr([lines[k], lines[k + 1]], 'x y - %g > 1 0 ?' % dev)
                below = core.std.Expr([lines[k], lines[k + 1]], 'y x - %g > 1 0 ?' % dev)
                stats.append((core.std.PlaneStats(above, prop=key + 'P'), [key + 'PAverage']))
                stats.append((core.std.PlaneStats(below, prop=key + 'N'), [key + 'NAverage']))
    values = _collect(len(picked), stats, progress, 'dirtyEdges')
    findings: List[Dict[str, Any]] = []
    for plane in planes:
        for side in SIDES:
            widths: List[int] = []
            offsets: List[float] = []
            for v in values:
                if not v:
                    widths.append(-1)
                    continue
                key = lambda k: 'D%d%s%d' % (plane, side[0], k)
                if plane == 0 and v[key(0) + 'Average'] < levels['black'] + _unit(2, clip):
                    widths.append(-1)
                    continue
                width = 0
                for k in range(max_width - 1, -1, -1):
                    hit = max(v[key(k) + 'PAverage'], v[key(k) + 'NAverage']) >= share
                    calm = abs(v[key(k + 1) + 'Average'] - v[key(k + 2) + 'Average']) < cln
                    if hit and calm:
                        width = k + 1
                        offsets.append(v[key(0) + 'Average'] - v[key(width) + 'Average'])
                        break
                widths.append(width)
            counted = [w for w in widths if w >= 0]
            if not counted:
                continue
            hits = [w > 0 for w in widths]
            persistence = sum(1 for w in counted if w > 0) / len(counted)
            if persistence < 0.3:
                continue
            width = statistics.mode([w for w in counted if w > 0])
            offset = statistics.median(offsets) if offsets else 0.0
            steady = len(offsets) > 2 and statistics.pstdev(offsets) < abs(offset) * 0.5
            kind = 'bbmod' if steady else 'fillborders'
            ranges = [[0, clip.num_frames - 1]] if persistence >= DIRTY_PERSISTENCE else _runs(picked, hits, clip.num_frames)
            examples = [n for n, hit in zip(picked, hits) if hit]
            args: Dict[str, Any] = {side: width, 'planes': [plane]}
            if kind == 'fillborders':
                args['mode'] = 'fixborders'
            findings.append(_finding('dirtyEdges', 0.4 + 0.5 * persistence, ranges, examples, offset,
                                     '%s %d px on plane %d %s in %d%% of the samples' %
                                     (side, width, plane, 'darker' if offset < 0 else 'brighter', round(persistence * 100)),
                                     region={'side': side, 'width': width, 'plane': plane},
                                     fix={'kind': kind, 'args': args}))
    worst = max((abs(f['value']) for f in findings), default=0.0)
    return _result('dirtyEdges', frames=len(picked), findings=findings, crop=list(crop), measures={'edgeOffset': round(worst * 255, 3)})


# ---------------------------------------------------------------- g: levels

def scan_invalid_levels(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 120,
                        skip: float = 0.03, crop: Optional[Sequence[int]] = None, full: bool = False,
                        share: float = LEVEL_SHARE, progress: Progress = None) -> Dict[str, Any]:
    '''Values outside the nominal range, range flags that do not fit the content, clipped blacks and whites.'''
    clip = _prepare(clip)
    picked = list(range(clip.num_frames)) if full else _frames(clip, frames, samples, skip)
    limited = _limited(clip)
    nominal = _levels(clip, True)
    planes = range(clip.format.num_planes)
    floating = clip.format.sample_type == vs.FLOAT
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    sampled = clip if full else _splice(clip, picked)
    for plane in planes:
        source = _crop(_raw(sampled, plane), _plane_crop(clip, plane, crop))
        low = nominal['black'] if plane == 0 else nominal['cmin']
        high = nominal['white'] if plane == 0 else nominal['cmax']
        if floating:
            low, high = 0.0, 1.0
        key = 'L%d' % plane
        tiny = _unit(0.5, clip)
        stats.append((core.std.PlaneStats(core.std.Expr(source, 'x %g < 1 0 ?' % (low - tiny)), prop=key + 'lo'), [key + 'loAverage']))
        stats.append((core.std.PlaneStats(core.std.Expr(source, 'x %g > 1 0 ?' % (high + tiny)), prop=key + 'hi'), [key + 'hiAverage']))
        if plane == 0:
            black_level, white_level = (low, high) if limited or floating else (0.0, 1.0)
            near = _unit(3, clip)
            for key2, level, sign in (('Lblk', black_level, 1), ('Lwht', white_level, -1)):
                at = 'x %g - abs %g < 1 0 ?' % (level, tiny)
                band = 'x %g - %g * dup %g > swap %g <= and 1 0 ?' % (level, sign, tiny, near)
                stats.append((core.std.PlaneStats(core.std.Expr(source, at), prop=key2), [key2 + 'Average']))
                stats.append((core.std.PlaneStats(core.std.Expr(source, band), prop=key2 + 'n'), [key2 + 'nAverage']))
            stats.append((core.std.PlaneStats(source, prop='Lavg'), ['LavgAverage']))
        if _has('vszip', 'PlaneMinMax'):
            stats.append((core.vszip.PlaneMinMax(source, minthr=0.0001, maxthr=0.0001, prop=key), [key + 'Min', key + 'Max']))
        else:
            stats.append((core.std.PlaneStats(source, prop=key), [key + 'Min', key + 'Max']))
    pairs = [(n, v) for n, v in zip(picked, _collect(len(picked), stats, progress, 'levels')) if v]
    valid = [n for n, _ in pairs]
    values = [v for _, v in pairs]
    if not values:
        return _result('levels', 'failed', 'no decodable frame')
    findings: List[Dict[str, Any]] = []
    count = len(values)
    if limited or floating:
        for plane in planes:
            key = 'L%d' % plane
            out_frames = [n for n, v in zip(valid, values) if v[key + 'loAverage'] > share or v[key + 'hiAverage'] > share]
            if out_frames:
                worst = max(max(v[key + 'loAverage'], v[key + 'hiAverage']) for v in values)
                findings.append(_finding('outOfRange', min(0.8, 0.1 + worst * 15), _merge(out_frames, 50), out_frames, worst,
                                         'plane %d outside the nominal range in %d of %d frames (up to %.2f%% of the pixels)' %
                                         (plane, len(out_frames), count, worst * 100),
                                         region={'plane': plane}, fix={'kind': 'limiter', 'args': {'planes': [plane]}}))
    if not floating:
        low_full = sum(1 for v in values if v['L0loAverage'] > 0.01)
        high_full = sum(1 for v in values if v['L0hiAverage'] > 0.01)
        heavy = sum(1 for v in values if max(v['L0loAverage'], v['L0hiAverage']) > 0.1)
        if limited and (low_full > count * 0.2 and high_full > count * 0.2 or heavy > count * 0.2):
            findings.append(_finding('rangeMismatch', 0.7, [[0, clip.num_frames - 1]], [], (low_full + high_full) / (2 * count),
                                     'flagged limited, but %d/%d frames have more than 1%% of the luma below 16/above 235, '
                                     '%d frames more than 10%%' % (low_full, high_full, heavy),
                                     fix={'kind': 'setRange', 'args': {'range': 'full'}}))
        if not limited:
            lo = min(v['L0Min'] for v in values)
            hi = max(v['L0Max'] for v in values)
            span = max(v['L0Max'] - v['L0Min'] for v in values)
            if lo >= _unit(14, clip) and hi <= _unit(237, clip) and span > _unit(100, clip):
                findings.append(_finding('rangeMismatch', 0.6, [[0, clip.num_frames - 1]], [], hi - lo,
                                         'flagged full, but all frames stay within 16..235',
                                         fix={'kind': 'setRange', 'args': {'range': 'limited'}}))
        for name, key in (('whites', 'Lwht'), ('blacks', 'Lblk')):
            # a pile-up exactly at the level, much higher than just inside it, in frames that are not mostly black
            clipped = [n for n, v in zip(valid, values) if v[key + 'Average'] > 0.02
                       and v[key + 'Average'] > 5 * v[key + 'nAverage'] + 0.005
                       and (name == 'whites' or v['LavgAverage'] > nominal['black'] + _unit(24, clip))]
            if len(clipped) > count * 0.1:
                findings.append(_finding('clipped', 0.3, _merge(clipped, 50), clipped, len(clipped) / count,
                                         'more than 2%% of the pixels pile up at the %s level in %d of %d frames' %
                                         (name[:-1], len(clipped), count), region={'level': name}))
    return _result('levels', frames=count, findings=findings, limited=limited)


# ---------------------------------------------------------------- e: broken frames (full scan)

FREEZE_DIFF = 0.0005
MOTION_DIFF = 0.003
FLASH_DIFF = 0.08
CUT_DIFF = 0.08


def scan_broken_frames(clip: vs.VideoNode, start: int = 0, end: Optional[int] = None, seams: Sequence[int] = (),
                       progress: Progress = None, keep_series: bool = False) -> Dict[str, Any]:
    '''Every frame on a small copy: decode errors, freezes, duplicates, flashes, short black runs, garbage and partial frames.'''
    clip = _prepare(clip)
    end = clip.num_frames - 1 if end is None else min(int(end), clip.num_frames - 1)
    part = clip[start:end + 1]
    ys = _small(_raw(part))
    stats: List[Tuple[vs.VideoNode, List[str]]] = [
        (core.std.PlaneStats(ys, _prev(ys), prop='S'), ['SAverage', 'SMin', 'SMax', 'SDiff']),
        (core.std.PlaneStats(ys, _next(ys), prop='N'), ['NDiff']),
        (core.std.PlaneStats(_prev(ys), _next(ys), prop='O'), ['ODiff'])]
    stripe = SMALL_HEIGHT // 4
    for i in range(4):
        band = core.std.CropAbs(ys, SMALL_WIDTH, stripe, 0, i * stripe)
        stats.append((core.std.PlaneStats(band, _prev(band), prop='T%d' % i), ['T%dDiff' % i, 'T%dMin' % i, 'T%dMax' % i]))
    for gy in range(4):
        for gx in range(4):
            cell = core.std.CropAbs(ys, SMALL_WIDTH // 4, stripe, gx * SMALL_WIDTH // 4, gy * stripe)
            stats.append((core.std.PlaneStats(cell, prop='G%d%d' % (gy, gx)), ['G%d%dAverage' % (gy, gx)]))
    chroma = part.format.color_family == vs.YUV
    if chroma:
        for plane, key in ((1, 'U'), (2, 'V')):
            small = _small(_raw(part, plane), SMALL_WIDTH // 2, SMALL_HEIGHT // 2)
            stats.append((core.std.PlaneStats(small, prop=key), [key + 'Average', key + 'Min', key + 'Max']))
    values = _collect(part.num_frames, stats, progress, 'brokenFrames')
    black = _levels(clip, _limited(clip))['black']
    black_max = black + _unit(12, clip)
    fps = float(clip.fps) if clip.fps_num else 25.0
    short = max(3, int(round(fps * 0.2)))
    total = len(values)
    findings: List[Dict[str, Any]] = []
    is_black = [bool(v) and v['SMax'] < black_max and v['SAverage'] < black + _unit(4, clip) for v in values]
    diffs = [v['SDiff'] if v else 1.0 for v in values]

    def add(issue: str, hit: List[int], severity: float, evidence: str, fix: Optional[Dict[str, Any]] = None,
            gap: int = 1) -> None:
        if hit:
            absolute = [start + n for n in hit]
            findings.append(_finding(issue, severity, _merge(absolute, gap), absolute, len(absolute),
                                     evidence % len(absolute), fix=fix))

    add('decodeError', [n for n, v in enumerate(values) if v is None], 0.9, '%d frames fail to decode',
        {'kind': 'replaceFrames', 'args': {}})
    freeze: List[int] = []
    duplicate: List[int] = []
    local = _local_motion(diffs)
    still = [n > 0 and bool(values[n]) and _still(diffs[n], local[n]) for n in range(total)]
    n = 1
    while n < total:
        v = values[n]
        if still[n] and not is_black[n] and v['SMax'] - v['SMin'] > _unit(16, clip):
            run_start = n
            while n < total and still[n]:
                n += 1
            length = n - run_start
            before = diffs[run_start - 1] if run_start > 1 else 0.0
            after = diffs[n] if n < total else 0.0
            if length >= short and (before > MOTION_DIFF or after > MOTION_DIFF):
                freeze.extend(range(run_start, n))
            elif length <= 2 and before > MOTION_DIFF and after > MOTION_DIFF:
                duplicate.extend(range(run_start, n))
            continue
        n += 1
    add('freeze', freeze, 0.25, '%d frames frozen (no change for at least 0.2 s inside motion; may be an intended still)',
        {'kind': 'fillDuplicates', 'args': {}}, gap=2)
    add('duplicate', duplicate, 0.4, '%d single repeated frames inside motion', {'kind': 'fillDuplicates', 'args': {}})
    flash = [n for n, v in enumerate(values) if v and not is_black[n] and v['SDiff'] > FLASH_DIFF
             and v['NDiff'] > FLASH_DIFF and v['ODiff'] < 0.3 * min(v['SDiff'], v['NDiff'])]
    add('flash', flash, 0.6, '%d single frames that differ from both neighbours', {'kind': 'replaceFrames', 'args': {}})
    black_run: List[int] = []
    n = 0
    while n < total:
        if is_black[n]:
            run_start = n
            while n < total and is_black[n]:
                n += 1
            if run_start > 0 and n < total and n - run_start <= short:
                black_run.extend(range(run_start, n))
            continue
        n += 1
    add('blackRun', black_run, 0.4, '%d frames in short black runs between content', {'kind': 'replaceFrames', 'args': {}})
    garbage: List[int] = []
    partial: List[int] = []
    flat = _unit(2, clip)
    if chroma:
        for n, v in enumerate(values):
            if not v or is_black[n]:
                continue
            u_flat = v['UMax'] - v['UMin'] < flat and v['VMax'] - v['VMin'] < flat
            green = u_flat and v['UAverage'] < 0.1 and v['VAverage'] < 0.1
            gray = u_flat and v['SMax'] - v['SMin'] < _unit(4, clip)
            neighbours = [values[k] for k in (n - 1, n + 1) if 0 <= k < total and values[k]]
            isolated = bool(neighbours) and all(w['UMax'] - w['UMin'] >= flat for w in neighbours)
            if (green or gray) and isolated:
                garbage.append(n)
    for n, v in enumerate(values):
        if not v or n == 0 or is_black[n] or not values[n - 1]:
            continue
        top_moves = v['T0Diff'] > 0.01 and v['T1Diff'] > 0.01
        bottom_still = v['T3Diff'] < FREEZE_DIFF
        bottom_flat = v['T3Max'] - v['T3Min'] < flat and values[n - 1]['T3Max'] - values[n - 1]['T3Min'] >= _unit(8, clip)
        if top_moves and (bottom_still or bottom_flat):
            partial.append(n)
    add('garbageFrame', garbage, 0.8, '%d isolated flat green or gray frames', {'kind': 'replaceFrames', 'args': {}})
    add('partialFrame', partial, 0.7, '%d frames whose lower part is frozen or flat while the top moves',
        {'kind': 'replaceFrames', 'args': {}})
    jumps = []
    for seam in seams:
        k = int(seam) - start
        if 0 < k < total and values[k]:
            around = sorted(diffs[max(1, k - 10):k] + diffs[k + 1:k + 11])
            local = around[len(around) // 2] if around else 0.0
            if diffs[k] > 0.11 and diffs[k] > 3 * local:
                jumps.append(k)
    add('seamJump', jumps, 0.5, '%d hard picture jumps at chapter or playlist joins')
    extra: Dict[str, Any] = {'start': start, 'end': end}
    if keep_series:
        extra['series'] = [None if v is None else
                           {'avg': v['SAverage'], 'diff': v['SDiff'],
                            'grid': [v['G%d%dAverage' % (gy, gx)] for gy in range(4) for gx in range(4)]}
                           for v in values]
    return _result('brokenFrames', frames=total, findings=findings, **extra)


def _local_motion(diffs: Sequence[float], radius: int = 6) -> List[float]:
    '''Median frame difference around each frame, without the frame itself.'''
    out = []
    for n in range(len(diffs)):
        around = sorted(diffs[max(1, n - radius):n] + diffs[n + 1:n + radius + 1])
        out.append(around[len(around) // 2] if around else 0.0)
    return out


def _still(diff: float, local: float) -> bool:
    '''No change, or only coding noise while the frames around move.'''
    return diff < FREEZE_DIFF or (local > MOTION_DIFF and diff < min(0.002, 0.25 * local))


def _series(clip: vs.VideoNode, scan: Optional[Dict[str, Any]], progress: Progress) -> Tuple[List[Any], int]:
    if not scan or 'series' not in scan:
        scan = scan_broken_frames(clip, progress=progress, keep_series=True)
    return scan['series'], int(scan.get('start', 0))


# ---------------------------------------------------------------- i: cadence

def detect_cadence(clip: vs.VideoNode, scan: Optional[Dict[str, Any]] = None, window: int = 600,
                   progress: Progress = None) -> Dict[str, Any]:
    '''Periodic repeated frames: pulldown leftovers (5), 25 to 30 conversions (6), doubled frame rate (2).'''
    series, start = _series(clip, scan, progress)
    diffs = [s['diff'] if s else 1.0 for s in series]
    total = len(diffs)
    local = _local_motion(diffs)
    dup = [n > 0 and local[n] > MOTION_DIFF and _still(diffs[n], local[n]) for n in range(total)]
    findings: List[Dict[str, Any]] = []
    hits: Dict[int, List[List[int]]] = {}
    for w0 in range(0, total, window):
        size = min(window, total - w0)
        idx = [n for n in range(w0, w0 + size) if dup[n]]
        if len(idx) < 6:
            continue
        best = None
        for period in range(2, 11):
            residues: Dict[int, int] = {}
            for n in idx:
                residues[n % period] = residues.get(n % period, 0) + 1
            count = max(residues.values())
            coverage = count / (size / period)
            if coverage > 0.5 and count / len(idx) > 0.7 and (best is None or coverage > best[1] + 0.1):
                best = (period, coverage)
        if best:
            hits.setdefault(best[0], []).append([start + w0, start + w0 + size - 1])
    for period, ranges in hits.items():
        meaning = {2: 'every frame twice (doubled frame rate)', 5: 'one repeated frame in 5 (pulldown leftover)',
                   6: 'one repeated frame in 6 (25 to 30 fps conversion)'}.get(period, 'one repeated frame in %d' % period)
        covered = sum(b - a + 1 for a, b in ranges)
        findings.append(_finding('cadence', min(0.8, 0.3 + covered / max(1, total)), _merge([r[0] for r in ranges], window),
                                 [r[0] for r in ranges], period, meaning + ' in %d of %d frames' % (covered, total),
                                 period=period, fix={'kind': 'decimate', 'args': {'cycle': period}}))
        findings[-1]['ranges'] = [[a, b] for a, b in ranges]
    return _result('cadence', frames=total, findings=findings)


# ---------------------------------------------------------------- o: flicker

FLICKER_AMPLITUDE = 0.6


def detect_flicker(clip: vs.VideoNode, scan: Optional[Dict[str, Any]] = None, amplitude: float = FLICKER_AMPLITUDE,
                   progress: Progress = None) -> Dict[str, Any]:
    '''Brightness that jumps from frame to frame inside a scene, over the whole frame or in parts of it.'''
    clip = _prepare(clip)
    series, start = _series(clip, scan, progress)
    fps = float(clip.fps) if clip.fps_num else 25.0
    radius = max(2, int(round(fps / 4)))
    total = len(series)
    limit = _unit(amplitude, clip)
    cut = [bool(s) and s['diff'] > CUT_DIFF for s in series] + [False]

    def residual(values: List[Optional[float]]) -> List[Optional[float]]:
        out: List[Optional[float]] = [None] * total
        for n in range(total):
            if values[n] is None:
                continue
            lo, hi = n, n
            while lo > max(0, n - radius) and not cut[lo]:
                lo -= 1
            while hi < min(total - 1, n + radius) and not cut[hi + 1]:
                hi += 1
            window = [values[k] for k in range(lo, hi + 1) if values[k] is not None]
            if len(window) >= 5:
                out[n] = values[n] - sorted(window)[len(window) // 2]
        return out

    whole = residual([s['avg'] if s else None for s in series])
    block = max(int(fps * 2), 25)
    flicker_frames: List[int] = []
    for b0 in range(0, total, block):
        part = [abs(r) for r in whole[b0:b0 + block] if r is not None]
        if len(part) >= block // 2 and statistics.median(part) > limit:
            flicker_frames.extend(range(b0, min(total, b0 + block)))
    findings: List[Dict[str, Any]] = []
    measured = [abs(r) for r in whole if r is not None]
    value = statistics.median(measured) / max(_unit(1, clip), 1e-9) if measured else 0.0
    if flicker_frames:
        absolute = [start + n for n in flicker_frames]
        findings.append(_finding('flicker', min(0.8, 0.3 + len(flicker_frames) / total), _merge(absolute, block),
                                 absolute[::block], value,
                                 'frame brightness jumps by more than %.1f (8 bit) in %d of %d frames' %
                                 (amplitude, len(flicker_frames), total), fix={'kind': 'deflicker', 'args': {}}))
    else:
        cells = []
        for cell in range(16):
            values = residual([s['grid'][cell] if s else None for s in series])
            part = [abs(r) for r in values if r is not None]
            if part and statistics.median(part) > 2 * limit:
                cells.append(cell)
        if 0 < len(cells) <= 8:
            findings.append(_finding('localFlicker', 0.4, [[start, start + total - 1]], [], len(cells),
                                     'brightness flickers in %d of 16 picture areas' % len(cells),
                                     region={'cells': cells}, fix={'kind': 'deflicker', 'args': {'local': True}}))
    return _result('flicker', frames=total, findings=findings, median=round(value, 3))


# ---------------------------------------------------------------- f: blocking

def _renamed(clip: vs.VideoNode, names: Dict[str, str]) -> vs.VideoNode:
    '''The frames of clip with the properties renamed old -> new (several BlockDetect calls write the same names).'''
    def rename(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        out = f.copy()
        for old, new in names.items():
            if old in f.props:
                out.props[new] = f.props[old]
        return out
    return core.std.ModifyFrame(clip, clip, rename)


def _block_node(y: vs.VideoNode, key: str, **args: Any) -> Tuple[vs.VideoNode, List[str]]:
    '''BlockDetect with offset search on a gray clip; properties prefixed with key.'''
    names = {'%s_%s' % (stem, d): '%s%s_%s' % (key, stem, d)
             for d in 'hv' for stem in ('blockiness_y', 'block_period_y', 'block_offset_y', 'block_contrast_y')}
    return _renamed(core.blockdetect.BlockDetect(y, offsets=True, **args), names), list(names.values())


def _block_grid(v: Dict[str, float], key: str, d: str) -> Tuple[float, int, int, float]:
    '''Ratio, period, offset and contrast of the best grid of direction d.'''
    get = lambda stem: v[key + stem + '_' + d]
    return get('blockiness_y'), int(get('block_period_y')), int(get('block_offset_y')), get('block_contrast_y')


def _mode(values: Sequence[int]) -> int:
    values = list(values)
    return max(sorted(set(values)), key=values.count)


def scan_blocking(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 120, skip: float = 0.03,
                  crop: Optional[Sequence[int]] = None, full: bool = False, contrast: float = BLOCK_CONTRAST,
                  progress: Progress = None) -> Dict[str, Any]:
    '''Block grid in the luma via blockdetect.BlockDetect, strength from AutoDeblock-style tiers; offset: borders at x % 8 == (7 + offset) % 8.'''
    if not _has('blockdetect', 'BlockDetect'):
        return _unavailable('blocking', 'blockdetect')
    clip = _prepare(clip)
    picked = list(range(clip.num_frames)) if full else _frames(clip, frames, samples, skip)
    luma = clip if clip.format.color_family == vs.GRAY else core.std.ShufflePlanes(clip, 0, vs.GRAY)
    y = _splice(_crop(luma, crop), picked)
    stats = [_block_node(y, 'G', mode=1, period_min=8, period_max=8),
             _block_node(y, 'O', mode=0, period_min=8, period_max=8),
             _block_node(y, 'A', mode=0, period_min=3, period_max=24)]
    y_full = _crop(_raw(clip), crop)
    edges = core.std.Prewitt(y_full)
    edges = core.std.Expr(edges, 'x %g >= 1 x ?' % _unit(24, clip))
    smoothed = core.std.Median(core.std.Median(edges))
    stats.append((core.std.PlaneStats(_splice(edges, picked), _splice(smoothed, picked), prop='AO'), ['AODiff']))
    stats.append((core.std.PlaneStats(_splice(y_full, picked), _splice(_next(y_full), picked), prop='AN'), ['ANDiff']))
    values = _collect(len(picked), stats, progress, 'blocking')
    tiers = ('none', 'weak', 'medium', 'strong')
    measured = [(n, v) for n, v in zip(picked, values) if v]
    blocky = {n: max(_block_grid(v, 'G', 'h')[3], _block_grid(v, 'G', 'v')[3]) >= contrast for n, v in measured}
    frame_tiers: Dict[int, int] = {}
    for n, v in measured:
        orig, nxt = v['AODiff'] * 255, v['ANDiff'] * 255
        frame_tiers[n] = 3 if orig > 8 and nxt > 11 else 2 if orig > 4 and nxt > 7 else 1 if orig > 3 and nxt > 2 else 0
    ratios = {n: max(_block_grid(v, 'G', 'h')[0], _block_grid(v, 'G', 'v')[0]) for n, v in measured}
    contrasts = [max(_block_grid(v, 'G', 'h')[3], _block_grid(v, 'G', 'v')[3]) for _, v in measured]
    grid_contrast = statistics.median(contrasts) if contrasts else 0.0
    count = sum(blocky.values())
    grid8 = count >= max(2, len(picked) * BLOCK_SHARE) and grid_contrast >= contrast
    period, hits, offsets = 0, {}, {'h': 0, 'v': 0}
    if grid8:
        period, hits = 8, blocky
        basis = [v for n, v in measured if blocky[n]]
        offsets = {d: (-_mode(_block_grid(v, 'O', d)[2] for v in basis)) % 8 for d in 'hv'}
    elif measured:
        ph, pv = (_mode(_block_grid(v, 'A', d)[1] for _, v in measured) for d in 'hv')
        ch, cv = (statistics.median(_block_grid(v, 'A', d)[3] for _, v in measured) for d in 'hv')
        if ph and pv and (ph % pv == 0 or pv % ph == 0) and min(ch, cv) >= contrast:
            period = max(ph, pv)

            def on_grid(v: Dict[str, float]) -> bool:
                found = [_block_grid(v, 'A', d) for d in 'hv']
                return all(p and period % p == 0 and c >= contrast for _, p, _, c in found)

            hits = {n: on_grid(v) for n, v in measured}
            basis = [v for n, v in measured if hits[n]] or [v for _, v in measured]
            offsets = {d: (-_mode(_block_grid(v, 'A', d)[2] for v in basis)) % 8 for d in 'hv'}
    findings: List[Dict[str, Any]] = []
    count = sum(hits.values())
    if period and count >= max(2, len(picked) * BLOCK_SHARE):
        hit_tiers = [frame_tiers[n] for n, h in hits.items() if h and frame_tiers[n]]
        tier = max(set(hit_tiers), key=hit_tiers.count) if hit_tiers else 1
        value = statistics.median([ratios[n] for n, h in hits.items() if h])
        flags = [hits.get(n, False) for n in picked]
        examples = [n for n in picked if hits.get(n)]
        if period % 8 == 0:
            evidence = 'block edges %.2f x stronger than inside the blocks in %d of %d samples, %d pixel grid, offset %s' % (
                value, count, len(picked), period, offsets)
            fix: Optional[Dict[str, Any]] = {'kind': 'deblock', 'args': {'tier': tiers[tier], 'period': period}}
        else:
            evidence = 'block grid of %d pixels in %d of %d samples: source was resized after encoding' % (
                period, count, len(picked))
            fix = None
        findings.append(_finding('blocking', min(0.9, 0.3 + 0.2 * tier + count / len(picked) * 0.2),
                                 _runs(picked, flags, clip.num_frames), examples, value, evidence, fix=fix,
                                 offset=offsets, period=period, tier=tiers[tier]))
    else:
        loud = [n for n in picked if frame_tiers.get(n, 0) >= 2]
        if len(loud) >= len(picked) * 0.5:
            findings.append(_finding('fineDetailOrNoise', 0.15,
                                     _runs(picked, [frame_tiers.get(n, 0) >= 2 for n in picked], clip.num_frames),
                                     loud, len(loud) / len(picked),
                                     'strong thin structures without a block grid in %d of %d samples' % (len(loud), len(picked))))
    median = round(statistics.median(ratios.values()), 3) if ratios else None
    return _result('blocking', frames=len(picked), findings=findings, offset=offsets, period=period, median=median,
                   measures={'blockRatio': median, 'blockContrast': round(grid_contrast, 3)})


# ---------------------------------------------------------------- b: banding

def _cambi_size(width: int, height: int) -> Optional[Tuple[int, int]]:
    '''The measuring size akarin.Cambi accepts without crashing, None if there is none.'''
    if width > 3840:
        height = max(2, int(round(height * 3840 / width / 2)) * 2)
        width = 3840
    if width < 320 or width > 4 * height:
        return None
    # arm64 builds crash on many widths that are no multiple of 16 (706-718, 868, 1060, ...)
    return max(320, int(round(width / 16)) * 16), height


def detect_banding(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 120, skip: float = 0.03,
                   crop: Optional[Sequence[int]] = None, threshold: float = CAMBI_THRESHOLD,
                   hdr_threshold: float = HDR_THRESHOLD, progress: Progress = None) -> Dict[str, Any]:
    '''Steps in flat gradients via akarin.Cambi on the luma code values (HDR without tonemapping).'''
    if not _has('akarin', 'Cambi'):
        return _unavailable('banding', 'akarin')
    clip = _prepare(clip)
    picked = _frames(clip, frames, samples, skip)
    y = _crop(_raw(clip), crop)
    size = _cambi_size(y.width, y.height)
    if not size:
        return _result('banding', 'skipped', 'akarin.Cambi cannot measure %dx%d' % (y.width, y.height))
    if (y.width, y.height) != size:
        y = core.resize.Bilinear(y, size[0], size[1])
    hdr = _hdr(clip)
    limit = hdr_threshold if hdr else threshold
    cambi = core.akarin.Cambi(core.std.Expr(y, 'x 1023 *', format=vs.GRAY10))
    values = _collect(len(picked), [(_splice(cambi, picked), ['CAMBI'])], progress, 'banding')
    scores = {n: v['CAMBI'] for n, v in zip(picked, values) if v}
    seeds = [n for n, score in scores.items() if score >= limit]
    near = sorted({k for n in seeds for k in range(max(0, n - 5), min(clip.num_frames, n + 6))} - set(scores))
    if near:
        for n, v in zip(near, _collect(len(near), [(_splice(cambi, near), ['CAMBI'])])):
            if v:
                scores[n] = v['CAMBI']
    hits = sorted(n for n, score in scores.items() if score >= limit)
    findings: List[Dict[str, Any]] = []
    if hits:
        worst = sorted(hits, key=lambda n: -scores[n])
        value = statistics.median([scores[n] for n in hits])
        strength = 'weak' if value < 8 else 'medium' if value < 15 else 'strong'
        spacing = max(1, clip.num_frames // max(1, len(picked)))
        sample_hits = [n for n in picked if scores.get(n, 0) >= limit]
        finding = _finding('banding', min(1.0, value / 24 + len(sample_hits) / max(1, len(picked)) * 0.3),
                           _merge(hits, spacing), worst, value,
                           'CAMBI %.1f (threshold %.1f) in %d of %d samples' % (value, limit, len(sample_hits), len(picked)),
                           fix={'kind': 'deband', 'args': {'strength': strength}})
        if hdr:
            finding['calibrated'] = False
        findings.append(finding)
    sampled = [scores[n] for n in picked if n in scores]
    median = round(statistics.median(sampled), 3) if sampled else None
    return _result('banding', frames=len(picked), findings=findings, hdr=hdr, median=median, measures={'cambi': median})


# ---------------------------------------------------------------- h: combing

COMB_SHARE = 0.03


def _gray8(y: vs.VideoNode) -> vs.VideoNode:
    return core.std.Expr(y, 'x 255 *', format=vs.GRAY8)


def detect_combing(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 120, skip: float = 0.03,
                   crop: Optional[Sequence[int]] = None, filtered: bool = False, scantype: Optional[str] = None,
                   share: float = COMB_SHARE, progress: Progress = None) -> Dict[str, Any]:
    '''Combed frames in the source (not deinterlaced) or in a filter result (deinterlacer leftovers).'''
    if not (_has('vszip', 'CombMask') or _has('iscombed', 'IsCombed')):
        return _unavailable('combing', 'vszip', 'iscombed')
    clip = _prepare(clip)
    picked = _frames(clip, frames, samples, skip)
    y8 = _splice(_gray8(_crop(_raw(clip), crop)), picked)
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    if _has('vszip', 'CombMask'):
        stats.append((core.std.PlaneStats(core.vszip.CombMask(y8), prop='CM'), ['CMAverage']))
    if _has('iscombed', 'IsCombed'):
        stats.append((core.iscombed.IsCombed(y8), ['_Combed']))
    values = _collect(len(picked), stats, progress, 'combing')
    # IsCombed separates progressive and interlaced samples; the CombMask share only without it
    combed = [bool(v) and (v['_Combed'] > 0 if '_Combed' in v else v.get('CMAverage', 0.0) > share) for v in values]
    part = sum(combed) / max(1, len(picked))
    findings: List[Dict[str, Any]] = []
    interlaced = (scantype or '').lower() in ('interlaced', 'tff', 'bff', 'telecine', 'mixed')
    if part >= 0.1 and not (interlaced and not filtered):
        issue = 'residualCombing' if filtered else 'combed'
        findings.append(_finding(issue, min(0.9, 0.3 + part), _runs(picked, combed, clip.num_frames),
                                 [n for n, c in zip(picked, combed) if c], part,
                                 '%d of %d samples are combed' % (sum(combed), len(picked)),
                                 fix={'kind': 'deinterlace' if not filtered else 'deinterlaceStronger', 'args': {}}))
    return _result('combing', frames=len(picked), findings=findings, combed=round(part, 3),
                   combedFrames=[n for n, c in zip(picked, combed) if c], measures={'combedShare': round(part, 3)})


# ---------------------------------------------------------------- shared masks

def _edges(y: vs.VideoNode, threshold: float) -> vs.VideoNode:
    return core.std.Expr(core.std.Sobel(y), 'x %g > 1 0 ?' % threshold)


def _masked(value: vs.VideoNode, mask: vs.VideoNode, key: str) -> List[Tuple[vs.VideoNode, List[str]]]:
    '''Stats for avg(value * mask) and avg(mask); their ratio is the mean of value inside the mask.'''
    product = core.std.Expr([value, mask], 'x y *')
    return [(core.std.PlaneStats(product, prop=key + 'v'), [key + 'vAverage']),
            (core.std.PlaneStats(mask, prop=key + 'm'), [key + 'mAverage'])]


def _mean(v: Dict[str, float], key: str) -> Optional[float]:
    weight = v[key + 'mAverage']
    return v[key + 'vAverage'] / weight if weight > 1e-5 else None


def _without(frames: Sequence[int], exclude: Sequence[int]) -> List[int]:
    excluded = set(exclude)
    kept = [n for n in frames if n not in excluded]
    return kept if len(kept) >= max(3, len(frames) // 5) else list(frames)


# ---------------------------------------------------------------- c: aliasing

ALIAS_RATIO = 1.7


def detect_aliasing(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                    crop: Optional[Sequence[int]] = None, exclude: Sequence[int] = (), ratio: float = ALIAS_RATIO,
                    progress: Progress = None) -> Dict[str, Any]:
    '''Stair-stepped edges: how much nnedi3 changes edges when it rebuilds every other line, against the same on its own result.'''
    if not _has('znedi3', 'nnedi3'):
        return _unavailable('aliasing', 'znedi3')
    clip = _prepare(clip)
    picked = _without(_frames(clip, frames, samples, skip), exclude)
    y = _splice(_crop(_raw(clip), crop), picked)
    # nnedi3 rebuilds every other line and needs an even line count in both orientations
    y = core.std.Crop(y, right=y.width % 2, bottom=y.height % 2)
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    for orientation in ('h', 'v'):
        src = y if orientation == 'h' else core.std.Transpose(y)
        mask = _edges(src, 0.15)
        rebuilt = core.znedi3.nnedi3(src, field=0)
        again = core.znedi3.nnedi3(rebuilt, field=1)
        residual = core.std.Expr([src, rebuilt], 'x y - abs')
        reference = core.std.Expr([rebuilt, again], 'x y - abs')
        stats.extend(_masked(residual, mask, 'A%s' % orientation))
        stats.extend(_masked(reference, mask, 'R%s' % orientation))
    values = _collect(len(picked), stats, progress, 'aliasing')
    measured: Dict[str, List[float]] = {'h': [], 'v': []}
    hits: List[bool] = []
    for v in values:
        hit = False
        if v:
            for orientation in ('h', 'v'):
                a, r = _mean(v, 'A' + orientation), _mean(v, 'R' + orientation)
                if a is not None and r:
                    measured[orientation].append(a / r)
                    hit = hit or a / r >= ratio
        hits.append(hit)
    findings: List[Dict[str, Any]] = []
    medians = {k: statistics.median(m) for k, m in measured.items() if m}
    if sum(hits) >= max(2, len(picked) * 0.3):
        direction = max(medians, key=medians.get) if medians else 'h'
        value = medians.get(direction, 0.0)
        findings.append(_finding('aliasing', min(0.8, 0.2 + (value - 1) * 0.3), _runs(picked, hits, clip.num_frames),
                                 [n for n, h in zip(picked, hits) if h], value,
                                 'edges change %.2f x more under line rebuilding than a clean reference in %d of %d samples' %
                                 (value, sum(hits), len(picked)), fix={'kind': 'antialias', 'args': {'direction': direction}}))
    return _result('aliasing', frames=len(picked), findings=findings, median={k: round(m, 3) for k, m in medians.items()},
                   measures={'aliasRatio': round(max(medians.values()), 3) if medians else None})


# ---------------------------------------------------------------- l: chroma shift

def detect_chroma_shift(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                        crop: Optional[Sequence[int]] = None, progress: Progress = None) -> Dict[str, Any]:
    '''Offset of the U/V edges against the luma edges, in quarter chroma pixels from -2 to 2.'''
    clip = _prepare(clip)
    if clip.format.color_family != vs.YUV:
        return _result('chromaShift', 'skipped', 'no chroma planes')
    picked = _frames(clip, frames, samples, skip)
    sampled = _splice(clip, picked)
    u0 = _crop(_raw(sampled, 1), _plane_crop(clip, 1, crop))
    # the luma as the chroma samples see it: left sited chroma sits half a luma pixel left of the centre of its pair
    props = sampled.get_frame(0).props
    location = int(props.get('_ChromaLocation', 0))
    sw, sh = clip.format.subsampling_w, clip.format.subsampling_h
    left = -0.5 if sw and location in (0, 2, 4) else 0.0
    top = (-0.5 if location in (2, 3) else 0.5 if location in (4, 5) else 0.0) if sh else 0.0
    y = core.resize.Bicubic(_crop(_raw(sampled), crop), u0.width, u0.height, src_left=left, src_top=top)
    # the fields of vertically subsampled interlaced chroma sit at their own heights: no vertical answer there
    measured = 'h' if sh and int(props.get('_FieldBased', 0)) in (1, 2) else 'hv'
    ey = core.std.Sobel(y)
    shifts = [s / 2.0 for s in range(-4, 5)]
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    for plane in (1, 2):
        c = _crop(_raw(sampled, plane), _plane_crop(clip, plane, crop))
        for axis in measured:
            for i, s in enumerate(shifts):
                moved = core.resize.Bicubic(c, src_left=s) if axis == 'h' else core.resize.Bicubic(c, src_top=s)
                ec = core.std.Sobel(moved)
                key = 'C%d%s%d' % (plane, axis, i)
                stats.append((core.std.PlaneStats(core.std.Expr([ey, ec], 'x y *'), prop=key + 'x'), [key + 'xAverage']))
                stats.append((core.std.PlaneStats(core.std.Expr(ec, 'x x *'), prop=key + 'e'), [key + 'eAverage']))
    values = [v for v in _collect(len(picked), stats, progress, 'chromaShift') if v]
    findings: List[Dict[str, Any]] = []
    found: Dict[str, Dict[str, float]] = {}
    zero = shifts.index(0.0)
    # one correlation curve over all samples per plane and axis: its peak counts when it beats no shift by 3 %
    for plane in (1, 2):
        for axis in measured:
            corr = []
            for i in range(len(shifts)):
                key = 'C%d%s%d' % (plane, axis, i)
                energy = sum(v[key + 'eAverage'] for v in values)
                corr.append(sum(v[key + 'xAverage'] for v in values) / math.sqrt(energy) if energy > 1e-9 else 0.0)
            if not values or corr[zero] <= 1e-9:
                continue
            best = max(range(len(shifts)), key=lambda i: corr[i])
            if best != zero and corr[best] / corr[zero] > 1.03:
                found.setdefault('uv'[plane - 1], {})[axis] = shifts[best]
    if found:
        luma = {p: {a: s * (1 << (sw if a == 'h' else sh)) for a, s in axes.items()} for p, axes in found.items()}
        findings.append(_finding('chromaShift', 0.6, [[0, clip.num_frames - 1]], picked[:5],
                                 max(abs(s) for axes in luma.values() for s in axes.values()),
                                 'chroma edges sit off the luma edges (luma pixels, as source offset): %s' % luma,
                                 region={'chroma': found, 'luma': luma}, fix={'kind': 'chromaShift', 'args': luma}))
    return _result('chromaShift', frames=len(values), findings=findings)


# ---------------------------------------------------------------- m: halos and ringing

HALO_RATIO = 2.8
RING_RATIO = 0.0


def detect_halos(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                 crop: Optional[Sequence[int]] = None, progress: Progress = None) -> Dict[str, Any]:
    '''Local variation 2..5 px beside strong edges against 8..12 px away (halos), fine oscillation right next to them (ringing).'''
    clip = _prepare(clip)
    picked = _frames(clip, frames, samples, skip)
    y = _splice(_crop(_raw(clip), crop), picked)
    edge = _edges(y, 0.3)

    def grow(mask: vs.VideoNode, steps: int) -> vs.VideoNode:
        for _ in range(steps):
            mask = core.std.Maximum(mask)
        return mask

    near1, near5, near8, near12 = grow(edge, 1), grow(edge, 5), grow(edge, 8), grow(edge, 12)
    ring_close = core.std.Expr([grow(edge, 3), edge], 'x y -')
    ring_halo = core.std.Expr([near5, near1], 'x y -')
    ring_far = core.std.Expr([near12, near8], 'x y -')
    smooth = core.std.Expr([y, core.std.BoxBlur(y, hradius=2, vradius=2)], 'x y - abs')
    fine = core.std.Expr([y, core.std.Median(y)], 'x y - abs')
    stats = (_masked(smooth, ring_halo, 'Hh') + _masked(smooth, ring_far, 'Hf') +
             _masked(fine, ring_close, 'Rc') + _masked(fine, ring_far, 'Rf'))
    values = _collect(len(picked), stats, progress, 'halos')
    halo_values, ring_values, halo_hits, ring_hits = [], [], [], []
    for v in values:
        h = r = None
        if v:
            hh, hf, rc, rf = _mean(v, 'Hh'), _mean(v, 'Hf'), _mean(v, 'Rc'), _mean(v, 'Rf')
            h = hh / hf if hh is not None and hf else None
            r = rc / rf if rc is not None and rf else None
        halo_values += [h] if h else []
        ring_values += [r] if r else []
        halo_hits.append(bool(h) and h >= HALO_RATIO)
        ring_hits.append(bool(r) and r >= RING_RATIO)
    findings: List[Dict[str, Any]] = []
    # ringing: no finding until a measure separates it from clean edges
    for issue, hits, measured, kind in (('halo', halo_hits, halo_values, 'dehalo'),):
        if measured and sum(hits) >= max(2, len(picked) * 0.4):
            value = statistics.median(measured)
            findings.append(_finding(issue, min(0.7, 0.2 + (value - 1) * 0.3), _runs(picked, hits, clip.num_frames),
                                     [n for n, h in zip(picked, hits) if h], value,
                                     'variation beside strong edges %.2f x the one farther away in %d of %d samples' %
                                     (value, sum(hits), len(picked)), fix={'kind': kind, 'args': {}}))
    median = {'halo': round(statistics.median(halo_values), 3) if halo_values else None,
              'ringing': round(statistics.median(ring_values), 3) if ring_values else None}
    return _result('halos', frames=len(picked), findings=findings, median=median, measures=dict(median))


# ---------------------------------------------------------------- n: noise

NOISE_SIGMA = 2.5
NOISE_AREA = 0.01


def estimate_noise(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                   crop: Optional[Sequence[int]] = None, sigma: float = NOISE_SIGMA, scantype: Optional[str] = None,
                   progress: Progress = None) -> Dict[str, Any]:
    '''Noise in flat areas per brightness band (spatial), and frame to frame in flat static areas (temporal).

    An interlaced source (scantype tff or bff) is measured behind a bob: a deinterlacer removes part of the noise, and
    only what is left behind it is there to denoise. The first field of each frame is measured.
    '''
    clip = _prepare(clip)
    picked = _frames(clip, frames, samples, skip)
    bobbed = _interlaced(scantype)
    measured_clip = core.resize.Bob(clip, tff=scantype != 'bff') if bobbed else clip
    positions = [2 * n for n in picked] if bobbed else picked
    y_full = _crop(_raw(measured_clip), crop)
    y = _splice(y_full, positions)
    flat = core.std.Expr(core.std.Sobel(core.std.BoxBlur(y, hradius=1, vradius=1)), 'x 0.03 < 1 0 ?')
    if _has('zsmooth', 'RemoveGrain'):
        smoothed = core.zsmooth.RemoveGrain(y, mode=20)
    else:
        smoothed = core.std.BoxBlur(y, hradius=1, vradius=1)
    residual = core.std.Expr([y, smoothed], 'x y - abs')
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    bands = {'dark': 'x 0.3 < 1 0 ?', 'mid': 'x 0.3 >= x 0.7 <= and 1 0 ?', 'bright': 'x 0.7 > 1 0 ?'}
    for name, expr in bands.items():
        mask = core.std.Expr([flat, core.std.Expr(y, expr)], 'x y *')
        stats.extend(_masked(residual, mask, 'N' + name[0]))
    # behind a bob the field of the same parity is two frames back; the other one sits half a line off
    prev_full = _prev(_prev(y_full)) if bobbed else _prev(y_full)
    static = core.std.Expr([core.std.BoxBlur(y_full, hradius=2, vradius=2), core.std.BoxBlur(prev_full, hradius=2, vradius=2)],
                           'x y - abs %g < 1 0 ?' % _unit(1.5, clip))
    t_mask = core.std.Expr([flat, _splice(static, positions)], 'x y *')
    t_diff = core.std.Expr([y, _splice(prev_full, positions)], 'x y - abs')
    stats.extend(_masked(t_diff, t_mask, 'Nt'))
    values = [v for v in _collect(len(picked), stats, progress, 'noise') if v]
    scale = 255.0 * 1.25
    found: Dict[str, float] = {}
    for key, name in (('Nd', 'dark'), ('Nm', 'mid'), ('Nb', 'bright'), ('Nt', 'temporal')):
        # a band counts in the frames where it covers enough of the picture: a few pixels say nothing about the clip
        measured = [m for m in (_mean(v, key) for v in values if v[key + 'mAverage'] >= NOISE_AREA) if m is not None]
        if measured:
            found[name] = round(statistics.median(measured) * scale / (math.sqrt(2) if key == 'Nt' else 1.0), 3)
    findings: List[Dict[str, Any]] = []
    spatial = [found[k] for k in ('dark', 'mid', 'bright') if k in found]
    level = max(spatial) if spatial else 0.0
    if level >= sigma:
        findings.append(_finding('noise', min(0.6, level / 12), [[0, clip.num_frames - 1]], picked[:5], level,
                                 'noise sigma (8 bit) per band %s%s' % (found, ', measured behind a bob deinterlace' if bobbed else ''),
                                 region={'sigma': found},
                                 fix={'kind': 'denoise', 'args': {'sigma': round(level, 2)}}))
    return _result('noise', frames=len(values), findings=findings, sigma=found, deinterlaced=bobbed,
                   measures={'noiseSigma': level if spatial else None, 'noiseTemporal': found.get('temporal')})


# ---------------------------------------------------------------- j: blended frames

BLEND_RATIO = 0.55


def detect_blended_fields(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 120, skip: float = 0.03,
                          crop: Optional[Sequence[int]] = None, scantype: Optional[str] = None,
                          progress: Progress = None) -> Dict[str, Any]:
    '''Frames (and fields of interlaced sources) that look like a mix of their neighbours.'''
    clip = _prepare(clip)
    picked = _frames(clip, frames, samples, skip)
    y = _crop(_raw(clip), crop)
    width = min(y.width, 512)
    sources = {'frames': core.resize.Bilinear(y, width, max(2, int(y.height * width / y.width) // 2 * 2))}
    if (scantype or '').lower() in ('interlaced', 'tff', 'bff', 'mixed'):
        tff = (scantype or '').lower() != 'bff'
        fields = core.std.SeparateFields(core.std.SetFieldBased(y, 2 if tff else 1))
        sources['fields'] = core.resize.Bilinear(fields, width, max(2, int(fields.height * width / fields.width) // 2 * 2))
    findings: List[Dict[str, Any]] = []
    shares: Dict[str, float] = {}
    for name, s in sources.items():
        ratio = s.num_frames // clip.num_frames
        positions = [n * ratio + k for n in picked for k in range(ratio)]
        # fields: neighbours of the same parity, two fields away
        before = _prev(_prev(s)) if name == 'fields' else _prev(s)
        after = _next(_next(s)) if name == 'fields' else _next(s)
        mix = core.std.Merge(before, after)
        stats = [(core.std.PlaneStats(s, before, prop='P'), ['PDiff']), (core.std.PlaneStats(s, after, prop='X'), ['XDiff']),
                 (core.std.PlaneStats(before, after, prop='O'), ['ODiff']), (core.std.PlaneStats(s, mix, prop='B'), ['BDiff'])]
        values = _collect(len(positions), [(_splice(c, positions), p) for c, p in stats], progress, 'blends')
        hits = []
        for v in values:
            hits.append(bool(v) and v['ODiff'] > 0.01 and min(v['PDiff'], v['XDiff']) > MOTION_DIFF
                        and v['BDiff'] < BLEND_RATIO * min(v['PDiff'], v['XDiff']))
        frame_hits = [any(hits[i * ratio:(i + 1) * ratio]) for i in range(len(picked))]
        shares[name] = round(sum(frame_hits) / max(1, len(picked)), 3)
        if sum(frame_hits) >= max(3, len(picked) * 0.15):
            findings.append(_finding('blendedFrames', min(0.8, 0.3 + shares[name]), _runs(picked, frame_hits, clip.num_frames),
                                     [n for n, h in zip(picked, frame_hits) if h], shares[name],
                                     '%d of %d sampled %s look like a mix of their neighbours' %
                                     (sum(frame_hits), len(picked), name), region={'unit': name},
                                     fix={'kind': 'unblend', 'args': {'fields': name == 'fields'}}))
            break
    return _result('blends', frames=len(picked), findings=findings, share=shares)


# ---------------------------------------------------------------- k: native resolution

# (name, function suffix of descale, arguments shared by the descaler and its upscaler)
KERNELS = [('bilinear', 'Bilinear', {}),
           ('bicubic 1/3', 'Bicubic', {'b': 1 / 3, 'c': 1 / 3}),
           ('bicubic 0/0.5', 'Bicubic', {'b': 0, 'c': 0.5}),
           ('bicubic 0/0', 'Bicubic', {'b': 0, 'c': 0}),
           ('bicubic 0/0.6', 'Bicubic', {'b': 0, 'c': 0.6}),
           ('bicubic 0.262/0.369', 'Bicubic', {'b': 0.262, 'c': 0.369}),
           ('lanczos2', 'Lanczos', {'taps': 2}),
           ('lanczos3', 'Lanczos', {'taps': 3}),
           ('lanczos4', 'Lanczos', {'taps': 4}),
           ('spline16', 'Spline16', {}),
           ('spline36', 'Spline36', {}),
           ('spline64', 'Spline64', {})]
NATIVE_SCAN = (0, 7)  # bilinear and lanczos3: a soft and a sharp kernel locate the height
NATIVE_OFF = 8
NATIVE_VALLEY = 0.5
NATIVE_WEAK = 0.75
NATIVE_CANDIDATES = 3
NATIVE_STEPS = 8      # fractional heights in steps of 1/8 line, up to one line around the integer height
NATIVE_GAIN = 0.1     # a fractional height must lower the error by this share against the integer height


Height = Union[int, Tuple[float, int]]  # an integer height, or a fractional one centred in a frame of the given height


def _roundtrip(clip: vs.VideoNode, kernel: int, width: int, height: Height) -> vs.VideoNode:
    '''Descale and back; a fractional height is the centred window of its frame height.'''
    _, func, args = KERNELS[kernel]
    args = dict(args)
    frame = height
    if isinstance(height, tuple):
        size, frame = height
        args.update(src_top=(frame - size) / 2, src_height=size)
    small = getattr(core.descale, 'De' + func.lower())(clip, width, frame, **args)
    return getattr(core.descale, func)(small, clip.width, clip.height, **args)


def _descale_errors(clip: vs.VideoNode, combos: Sequence[Tuple[int, int, Height]], length: int, progress: Progress = None,
                    phase: str = '', area: Optional[Sequence[int]] = None) -> List[Dict[Tuple[int, int, Height], float]]:
    '''Round-trip error per (kernel, width, height) for each decodable frame; the whole frame is descaled, area (left, top,
    right, bottom) only leaves borders out of the error.'''
    keys = {(k, w, h): ('K%d_%d_' % (k, w) + ('%gf%d' % h if isinstance(h, tuple) else '%d' % h)).replace('.', 'p')
            for k, w, h in combos}
    inner = _crop(clip, area)
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    for (k, w, h), key in keys.items():
        stats.append((core.std.PlaneStats(inner, _crop(_roundtrip(clip, k, w, h), area), prop=key), [key + 'Diff']))
    rows = _collect(length, stats, progress, phase)
    return [{c: row[key + 'Diff'] for c, key in keys.items()} for row in rows if row]


def _fraction(clip: vs.VideoNode, rows: List[Dict[Tuple[int, int, Height], float]], kernel: int, height: int,
              length: int, area: Optional[Sequence[int]] = None) -> Tuple[Height, int, List[Dict[Tuple[int, int, Height], float]]]:
    '''The fractional height around height whose error is clearly below the integer one, with its best kernel.

    Both frame heights above a fractional size are tried: they differ in the phase of the native pixel grid.'''
    width = clip.width
    steps: List[Height] = [(t, f) for t in (height + i / NATIVE_STEPS for i in range(-NATIVE_STEPS, NATIVE_STEPS + 1)
                                            if i % NATIVE_STEPS) for f in (int(math.ceil(t)), int(math.ceil(t)) + 1)]
    fine = _descale_errors(clip, [(kernel, width, t) for t in steps], length, area=area)
    if not fine or len(fine) != len(rows):
        return height, kernel, rows
    best = min(steps, key=lambda t: statistics.median(row[(kernel, width, t)] for row in fine))
    if statistics.median(row[(kernel, width, best)] for row in fine) > \
            (1 - NATIVE_GAIN) * statistics.median(row[(kernel, width, height)] for row in rows):
        return height, kernel, rows
    at = _descale_errors(clip, [(k, width, best) for k in range(len(KERNELS))], length, area=area)
    if not at or len(at) != len(rows):
        return height, kernel, rows
    merged = [{**row, **extra} for row, extra in zip(rows, at)]
    k = min(range(len(KERNELS)), key=lambda k: statistics.median(row[(k, width, best)] for row in merged))
    return best, k, merged


def _valley(row: Dict[Tuple[int, int, int], float], k: int, w: int, size: int, step: int) -> float:
    '''Error at size against the lower error step lines below or above it.'''
    return row[(k, w, size)] / max(min(row[(k, w, size - step)], row[(k, w, size + step)]), 1e-12)


def _kernel_args(k: int) -> Dict[str, Any]:
    _, func, args = KERNELS[k]
    out: Dict[str, Any] = {'kernel': func.lower()}
    out.update({key: round(value, 4) for key, value in args.items()})
    return out


def detect_native_resolution(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 30, skip: float = 0.03,
                             crop: Optional[Sequence[int]] = None, valley: float = NATIVE_VALLEY,
                             progress: Progress = None) -> Dict[str, Any]:
    '''Upscaled sources: a height whose descale round trip error is far below the error 8 lines above and below.

    Every height is scanned vertically with two kernels; the candidate heights get the kernel with the lowest error and a
    fractional height when one is clearly better, then the width with that kernel horizontally around the width of the
    aspect ratio (none: the descale keeps the width).'''
    if not _has('descale'):
        return _unavailable('nativeResolution', 'descale')
    clip = _prepare(clip)
    # the Descale step works on the whole frame: heights refer to it, a crop only keeps borders out of the error
    y = _raw(clip)
    area = [int(v) for v in crop] if crop and _crop(y, crop) is not y else None
    width, height = y.width, y.height
    lo, hi = int(height * 0.4), int(height * 0.95) - NATIVE_OFF
    if hi <= lo:
        return _result('nativeResolution', 'skipped', 'too small: %dx%d' % (width, height))
    candidates = _frames(clip, frames, samples, skip)
    detail = _collect(len(candidates), [(core.std.PlaneStats(core.std.Sobel(_crop(_splice(y, candidates), area)), prop='E'), ['EAverage'])])
    ranked = sorted((v['EAverage'], n) for n, v in zip(candidates, detail) if v)
    picked = sorted(n for _, n in ranked[-5:])
    ys = _splice(y, picked)
    scan = [(k, width, h) for k in NATIVE_SCAN for h in range(lo - NATIVE_OFF, hi + NATIVE_OFF + 1)]
    rows = _descale_errors(ys, scan, len(picked), progress, 'nativeResolution', area)
    if not rows:
        return _result('nativeResolution', 'failed', 'no decodable frame')
    votes = [min((_valley(row, k, width, h, NATIVE_OFF), h) for k in NATIVE_SCAN for h in range(lo, hi + 1)) for row in rows]
    heights = sorted({h for _, h in votes}, key=lambda h: (-sum(1 for _, v in votes if v == h), min(r for r, v in votes if v == h)))
    heights = heights[:NATIVE_CANDIDATES]
    near = sorted({(k, width, t) for h in heights for k in range(len(KERNELS)) for t in (h - NATIVE_OFF, h, h + NATIVE_OFF)})
    rows = _descale_errors(ys, near, len(picked), area=area)
    if not rows:
        return _result('nativeResolution', 'failed', 'no decodable frame')
    yt = core.std.Transpose(ys)
    area_t = [area[1], area[0], area[3], area[2]] if area else None  # columns become rows
    found: List[Dict[str, Any]] = []
    for h in heights:
        errors = sorted((statistics.median(row[(k, width, h)] for row in rows), k) for k in range(len(KERNELS)))
        hf, k, scored = _fraction(ys, rows, errors[0][1], h, len(picked), area)
        errors = sorted((statistics.median(row[(j, width, hf)] for row in scored), j) for j in range(len(KERNELS)))
        depth = statistics.median(row[(k, width, hf)] / max(min(row[(k, width, h - NATIVE_OFF)], row[(k, width, h + NATIVE_OFF)]), 1e-12)
                                  for row in scored)
        count = sum(1 for _, v in votes if v == h)
        grade = 'clear' if depth < valley and count >= max(3, len(rows) - 1) else 'weak' if depth < NATIVE_WEAK else 'none'
        native_height = hf[0] if isinstance(hf, tuple) else hf
        aspect = int(round(native_height * width / height / 2)) * 2
        widths = [w for w in range(aspect - NATIVE_OFF, aspect + NATIVE_OFF + 1, 2) if 2 * NATIVE_OFF < w < width - 2 * NATIVE_OFF]
        native_width, width_depth = width, None
        if widths:
            cols = _descale_errors(yt, sorted({(k, height, t) for w in widths for t in (w - 2 * NATIVE_OFF, w, w + 2 * NATIVE_OFF)}),
                                   len(picked), area=area_t)
            if cols:
                best_width = min(widths, key=lambda w: statistics.median(col[(k, height, w)] for col in cols))
                width_depth = statistics.median(_valley(col, k, height, best_width, 2 * NATIVE_OFF) for col in cols)
                if width_depth < NATIVE_WEAK:
                    native_width = best_width
        entry = {'width': native_width, 'height': round(native_height, 3) if isinstance(hf, tuple) else h, 'depth': round(depth, 3),
                 'votes': count, 'frames': len(rows), 'grade': grade,
                 'next': KERNELS[errors[1][1]][0], 'margin': round(errors[1][0] / max(errors[0][0], 1e-12) - 1, 3)}
        entry.update(_kernel_args(k))
        entry['name'] = KERNELS[k][0]
        if isinstance(hf, tuple):
            entry['baseHeight'] = hf[1]
        if width_depth is not None:
            entry['widthDepth'] = round(width_depth, 3)
        found.append(entry)
    found.sort(key=lambda c: ({'clear': 0, 'weak': 1, 'none': 2}[c['grade']], c['depth']))
    findings: List[Dict[str, Any]] = []
    best = found[0] if found else None
    if best and best['grade'] == 'clear':
        args = {key: best[key] for key in ('width', 'height', 'baseHeight', 'kernel', 'b', 'c', 'taps') if key in best}
        size = '%dx%g' % (best['width'], best['height']) if best['width'] != width else 'height %g' % best['height']
        findings.append(_finding('upscaled', 0.5, [[0, clip.num_frames - 1]], picked, best['depth'],
                                 'descale to %s with %s leaves %.0f%% of the error 8 lines off in %d of %d frames; %s is %.0f%% worse' %
                                 (size, best['name'], best['depth'] * 100, best['votes'], best['frames'], best['next'], best['margin'] * 100),
                                 region={'width': best['width'], 'height': best['height'], 'kernel': best['name']},
                                 fix={'kind': 'descale', 'args': args}))
    return _result('nativeResolution', frames=len(rows), findings=findings, candidates=[c for c in found if c['grade'] != 'none'],
                   sampled=picked)


# ---------------------------------------------------------------- p: static overlays

OVERLAY_SHARE = 0.025


def detect_static_overlay(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, groups: int = 6, skip: float = 0.03,
                          crop: Optional[Sequence[int]] = None, samples: int = 24,
                          progress: Progress = None) -> Dict[str, Any]:
    '''Edges that stay over 16 frames in most moving scenes, per cell of a 3x3 grid (logos, fixed overlays).'''
    clip = _prepare(clip)
    y = _crop(_raw(clip), crop)
    span = 45
    if clip.num_frames < span + 1:
        return _result('staticOverlay', 'skipped', 'clip shorter than %d frames' % (span + 1))
    starts = [n for n in _frames(clip, frames, max(samples, groups * 4), skip) if n + span < clip.num_frames]
    starts = starts[::max(1, len(starts) // groups)][:groups]
    letters = ['x', 'y', 'z'] + [chr(c) for c in range(ord('a'), ord('w'))]
    expr_min = ' '.join(letters[:16][:2]) + ' min ' + ' '.join('%s min' % l for l in letters[2:16])
    masks = []
    for start in starts:
        inputs = [y[start + 3 * k] for k in range(16)]
        if _props(core.std.PlaneStats(inputs[0], inputs[-1], prop='M'))['MDiff'] < 0.02:
            continue
        # edges present in all 16 frames: translucent logos change their values, not their outline
        masks.append(core.std.Expr([_edges(c, 0.1) for c in inputs], expr_min))
        if progress:
            progress('staticOverlay', len(masks), len(starts))
    findings: List[Dict[str, Any]] = []
    if len(masks) < 3:
        return _result('staticOverlay', 'skipped', 'fewer than 3 moving scenes', frames=len(masks) * 16)
    # a pixel counts when it is a still edge in most scenes; still backgrounds change between scenes, overlays do not
    need = max(2, int(math.ceil(len(masks) * 0.6)))
    total = masks[0]
    for mask in masks[1:]:
        total = core.std.Expr([total, mask], 'x y +')
    steady = core.std.Expr(total, 'x %d >= 1 0 ?' % need)
    width, height = y.width // 3, y.height // 3
    for cell in range(9):
        cx, cy = cell % 3, cell // 3
        share = _props(core.std.PlaneStats(core.std.CropAbs(steady, width, height, cx * width, cy * height), prop='S'))['SAverage']
        if cell != 4 and share > OVERLAY_SHARE:
            region = {'left': cx * width + (int(crop[0]) if crop else 0), 'top': cy * height + (int(crop[1]) if crop else 0),
                      'width': width, 'height': height, 'cell': cell}
            findings.append(_finding('staticOverlay', 0.4, [[0, clip.num_frames - 1]], starts[:5], share,
                                     'still edges in grid cell %d in at least %d of %d moving scenes (%.2f%% of the cell)' %
                                     (cell, need, len(masks), share * 100), region=region,
                                     fix={'kind': 'delogo', 'args': {'region': region}}))
    return _result('staticOverlay', frames=len(masks) * 16, findings=findings)


# ---------------------------------------------------------------- q: rainbows and dot crawl

RAINBOW_LEVEL = 1.8
DOTCRAWL_RATIO = 6.0


def detect_rainbow_dotcrawl(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                            crop: Optional[Sequence[int]] = None, progress: Progress = None) -> Dict[str, Any]:
    '''Composite artefacts: chroma that changes at static luma edges (rainbows), luma checkerboard at chroma edges (dot crawl).'''
    clip = _prepare(clip)
    if clip.format.color_family != vs.YUV:
        return _result('rainbowDotCrawl', 'skipped', 'no chroma planes')
    if clip.height > 576:
        return _result('rainbowDotCrawl', 'skipped', 'only for SD sources')
    if not _has('akarin', 'Expr'):
        return _unavailable('rainbowDotCrawl', 'akarin')
    picked = _frames(clip, frames, samples, skip)
    u = _crop(_raw(clip, 1), _plane_crop(clip, 1, crop))
    v = _crop(_raw(clip, 2), _plane_crop(clip, 2, crop))
    y = _crop(_raw(clip), crop)
    yc = core.resize.Bicubic(y, u.width, u.height)
    later = lambda c: c[2:] + c[-1] + c[-1] if c.num_frames > 2 else c
    static = core.std.Expr([yc, later(yc)], 'x y - abs %g < 1 0 ?' % _unit(2, clip))
    luma_edge = _edges(yc, 0.1)
    flat = core.std.Expr(core.std.Sobel(yc), 'x 0.03 < 1 0 ?')
    change = core.std.Expr([u, later(u), v, later(v)], 'x y - abs z a - abs +')
    at_edges = core.std.Expr([luma_edge, static], 'x y *')
    in_flat = core.std.Expr([flat, static], 'x y *')
    moved = core.std.Expr([y, _next(y)], 'x y -')
    checker = core.akarin.Expr(moved, 'x x[1,0] - x[0,1] - x[1,1] + abs')
    still = core.std.Expr([core.std.BoxBlur(y, hradius=2, vradius=2), core.std.BoxBlur(_next(y), hradius=2, vradius=2)],
                          'x y - abs %g < 1 0 ?' % _unit(1.5, clip))
    chroma_edge = core.resize.Bilinear(_edges(u, 0.05), y.width, y.height)
    other = core.std.Expr([still, chroma_edge], 'y 0.5 < x and 1 0 ?')
    chroma_edge = core.std.Expr([still, chroma_edge], 'y 0.5 > x and 1 0 ?')
    stats = [(_splice(c, picked), p) for c, p in
             _masked(change, at_edges, 'Qr') + _masked(change, in_flat, 'Qf') +
             _masked(checker, chroma_edge, 'Qd') + _masked(checker, other, 'Qo')]
    values = [x for x in _collect(len(picked), stats, progress, 'rainbowDotCrawl') if x]
    rainbow, dots = [], []
    for x in values:
        r, f = _mean(x, 'Qr'), _mean(x, 'Qf')
        d, o = _mean(x, 'Qd'), _mean(x, 'Qo')
        if r is not None and f is not None:
            rainbow.append((r * 255, r / max(f, 1e-6)))
        if d is not None and o:
            dots.append(d / o)
    findings: List[Dict[str, Any]] = []
    rainbow_hits = [level >= RAINBOW_LEVEL for level, _ in rainbow]
    if rainbow and sum(rainbow_hits) >= len(rainbow) * 0.3:
        level = statistics.median(l for l, _ in rainbow)
        findings.append(_finding('rainbow', min(0.7, level / 10), [[0, clip.num_frames - 1]], picked[:5], level,
                                 'chroma at still luma edges changes by %.1f (8 bit) in %d of %d samples' %
                                 (level, sum(rainbow_hits), len(rainbow)), fix={'kind': 'derainbow', 'args': {}}))
    # dot crawl: only strong checkerboards separate from clean sources (clean SD reaches 4.3)
    dot_hits = [DOTCRAWL_RATIO > 0 and d >= DOTCRAWL_RATIO for d in dots]
    if dots and sum(dot_hits) >= len(dots) * 0.3:
        value = statistics.median(dots)
        findings.append(_finding('dotCrawl', min(0.7, 0.2 + (value - 1) * 0.2), [[0, clip.num_frames - 1]], picked[:5], value,
                                 'luma checkerboard at chroma edges %.2f x elsewhere in %d of %d samples' %
                                 (value, sum(dot_hits), len(dots)), fix={'kind': 'dedot', 'args': {}}))
    median = {'rainbow': round(statistics.median(l for l, _ in rainbow), 3) if rainbow else None,
              'dotCrawl': round(statistics.median(dots), 3) if dots else None}
    return _result('rainbowDotCrawl', frames=len(values), findings=findings, median=median, measures=dict(median))


# ---------------------------------------------------------------- r: scratches and dirt

DIRT_SHARE = 1e-4
DIRT_STEP = 14
DIRT_AGREE = 5
SCRATCH_COLUMNS = 0.0


def _compensated_specks(y8: vs.VideoNode) -> vs.VideoNode:
    '''Pixels (255) that leave both motion compensated neighbours in the same direction while those agree; smoothed, so fine noise does not count.'''
    sup = core.mv.Super(y8, pel=2, sharp=1)
    vectors = [core.mv.Analyse(sup, isb=backward, delta=1, blksize=16, overlap=8, truemotion=True) for backward in (False, True)]
    planes = [core.std.BoxBlur(c, hradius=1, vradius=1) for c in [y8] + [core.mv.Compensate(y8, sup, v) for v in vectors]]
    spot = core.akarin.Expr(planes, 'x y - x z - * 0 > x y - abs %d > and x z - abs %d > and y z - abs %d < and 255 0 ?' %
                            (DIRT_STEP, DIRT_STEP, DIRT_AGREE))
    return core.std.Median(spot)


def detect_scratches_dirt(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 60, skip: float = 0.03,
                          crop: Optional[Sequence[int]] = None, exclude: Sequence[int] = (), compensated: bool = False,
                          progress: Progress = None) -> Dict[str, Any]:
    '''Vertical lines that stand out of the column profile (scratches), specks on single frames only (dirt).

    compensated: also 'dirtCompensated', the specks against motion compensated neighbours (needs mvtools). Motion does
    not count there, so the value follows what a spot filter removes. Combed frames are left out as for the plain
    specks; a clip whose samples are mostly combed gets no value and the note to deinterlace it first.'''
    if not _has('akarin', 'Expr'):
        return _unavailable('scratchesDirt', 'akarin')
    clip = _prepare(clip)
    picked = _frames(clip, frames, samples, skip)
    interlaced = len(set(exclude) & set(picked)) >= len(picked) * 0.5
    picked = _without(picked, exclude)
    y_full = _crop(_raw(clip), crop)
    y = _splice(y_full, picked)
    high = core.std.Expr([y, core.std.BoxBlur(y, hradius=3, vradius=0)], 'x y -')
    column = core.std.BoxBlur(high, hradius=0, vradius=min(y.height // 2 - 1, 255), vpasses=1)
    row = core.std.CropAbs(column, y.width, 1, 0, y.height // 2)
    deviation = core.std.PlaneStats(core.akarin.Expr(row, 'x x[-3,0] x[3,0] + 2 / - abs'), prop='R')
    lines = core.akarin.Expr(deviation, 'x x.RAverage 8 * > x %g > and 1 0 ?' % _unit(1.5, clip))
    spot = core.akarin.Expr([y_full, _prev(y_full), _next(y_full)],
                            'x y - x z - * 0 > x y - abs %g > and x z - abs %g > and y z - abs %g < and 1 0 ?' %
                            (_unit(20, clip), _unit(20, clip), _unit(5, clip)))
    spot = core.std.Median(spot)
    stats = [(core.std.PlaneStats(lines, prop='S'), ['SAverage']),
             (core.std.PlaneStats(_splice(spot, picked), prop='D'), ['DAverage'])]
    values = _collect(len(picked), stats, progress, 'scratchesDirt')
    findings: List[Dict[str, Any]] = []
    scratch_hits = [bool(v) and v['SAverage'] * y.width >= 1 for v in values]
    dirt_hits = [bool(v) and v['DAverage'] > DIRT_SHARE for v in values]
    measured = [v for v in values if v]
    # scratches: no finding until a measure separates them from clean sources
    if SCRATCH_COLUMNS > 0 and sum(scratch_hits) >= max(3, len(picked) * 0.3):
        value = statistics.median(v['SAverage'] * y.width for v in measured)
        findings.append(_finding('scratches', min(0.7, 0.2 + value * 0.05), _runs(picked, scratch_hits, clip.num_frames),
                                 [n for n, h in zip(picked, scratch_hits) if h], value,
                                 '%.1f columns stand out as vertical lines in %d of %d samples' % (value, sum(scratch_hits), len(picked)),
                                 fix={'kind': 'descratch', 'args': {}}))
    # moving fields of combed frames look like specks
    if not interlaced and sum(dirt_hits) >= max(3, len(picked) * 0.2):
        value = statistics.median(v['DAverage'] for v in measured)
        findings.append(_finding('dirt', min(0.7, 0.2 + sum(dirt_hits) / len(picked)), _runs(picked, dirt_hits, clip.num_frames),
                                 [n for n, h in zip(picked, dirt_hits) if h], value,
                                 'single-frame specks in %d of %d samples' % (sum(dirt_hits), len(picked)),
                                 fix={'kind': 'despot', 'args': {}}))
    measures = {'dirtSpecks': round(statistics.mean(v['DAverage'] for v in measured) * 1e4, 4) if measured else None,
                'scratchColumns': round(statistics.mean(v['SAverage'] * y.width for v in measured), 3) if measured else None}
    note = ''
    if compensated and interlaced:
        note = 'the sampled frames are combed: deinterlace the source first'
    elif compensated and _has('mv', 'Super'):
        moved = core.std.PlaneStats(_splice(_compensated_specks(_gray8(y_full)), picked), prop='M')
        shares = [v['MAverage'] for v in _collect(len(picked), [(moved, ['MAverage'])], progress, 'scratchesDirt') if v]
        measures['dirtCompensated'] = round(statistics.mean(shares) * 1e4, 4) if shares else None
    result = _result('scratchesDirt', frames=len(measured), findings=findings,
                     median={'columns': round(statistics.median(v['SAverage'] * y.width for v in measured), 3) if measured else None,
                             'specks': round(statistics.median(v['DAverage'] for v in measured), 7) if measured else None},
                     measures=measures)
    if note:
        result['note'] = note
    return result


# ---------------------------------------------------------------- s: horizontal luma lines

LINE_DEVIATION = 2.0
LINE_PERSISTENCE = 0.3
LINE_ROWS = 0.04


def _shifted(clip: vs.VideoNode, rows: int) -> vs.VideoNode:
    '''The clip moved down (rows > 0) or up by whole rows, the edge row repeated.'''
    if rows > 0:
        edge = core.std.Crop(clip, bottom=clip.height - 1)
        return core.std.StackVertical([edge] * rows + [core.std.Crop(clip, bottom=rows)])
    edge = core.std.Crop(clip, top=clip.height - 1)
    return core.std.StackVertical([core.std.Crop(clip, top=-rows)] + [edge] * (-rows))


def _row_line(columns: vs.VideoNode, distance: int) -> vs.VideoNode:
    '''Per strip the signed amount by which a row stands out from both rows at the distance; 0 at step edges.'''
    above, below = _shifted(columns, distance), _shifted(columns, -distance)
    return core.std.Expr([columns, above, below], 'x y - x z - * 0 > x y - abs x z - abs min x y - 0 > 1 -1 ? * 0 ?')


def detect_luma_lines(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 120, skip: float = 0.03,
                      crop: Optional[Sequence[int]] = None, exclude: Sequence[int] = (), deviation: float = LINE_DEVIATION,
                      progress: Progress = None) -> Dict[str, Any]:
    '''Single rows (one or two lines thick) that stand out from their neighbours over the whole width.'''
    clip = _prepare(clip)
    picked = _without(_frames(clip, frames, samples, skip), exclude)
    y = _splice(_crop(_raw(clip), crop), picked)
    columns = core.resize.Bilinear(y, width=4, height=y.height)
    strips = []
    for distance in (1, 2):
        line = _row_line(columns, distance)
        strips.append([core.std.Crop(line, left=i, right=3 - i) for i in range(4)])
    # a line row: all four strips stand out the same way; the weaker of the two thicknesses that hold counts
    whole = [core.std.Expr(parts, 'x y * 0 > y z * 0 > and z a * 0 > and x abs y abs min z abs min a abs min 0 ?') for parts in strips]
    line = core.std.Crop(core.std.Expr(whole, 'x y max'), top=3, bottom=3)
    hit = core.std.Expr(line, 'x %g > 1 0 ?' % _unit(deviation, clip))
    stats = [(core.std.PlaneStats(line, prop='LL'), ['LLMax']), (core.std.PlaneStats(hit, prop='LH'), ['LHAverage'])]
    values = _collect(len(picked), stats, progress, 'lumaLines')
    rows = line.height
    hits: List[bool] = []
    strength: List[float] = []
    counts: List[float] = []
    for v in values:
        count = v['LHAverage'] * rows if v else 0.0
        # many rows are texture or combing, not lines
        good = bool(v) and 0.5 <= count <= max(3.0, LINE_ROWS * rows)
        hits.append(good)
        if good:
            strength.append(v['LLMax'] / max(_unit(1, clip), 1e-9))
            counts.append(count)
    findings: List[Dict[str, Any]] = []
    measured = [v for v in values if v]
    share = len(strength) / len(measured) if measured else 0.0
    if share >= LINE_PERSISTENCE and strength:
        value = statistics.median(strength)
        findings.append(_finding('lumaLines', min(0.7, 0.2 + share * 0.5), _runs(picked, hits, clip.num_frames),
                                 [n for n, h in zip(picked, hits) if h], value,
                                 'single rows stand out by %.1f (8 bit) over the whole width in %d of %d samples, about %.0f rows each'
                                 % (value, len(strength), len(measured), statistics.median(counts)),
                                 region={'rows': round(statistics.median(counts), 1)}, fix={'kind': 'lineDeflicker', 'args': {}}))
    return _result('lumaLines', frames=len(measured), findings=findings, share=round(share, 3),
                   measures={'lineStrength': round(sum(strength) / len(measured), 3) if measured else None})


# ---------------------------------------------------------------- t: chroma bleeding

BLEED_RATIO = 0.75


def detect_chroma_bleeding(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                           crop: Optional[Sequence[int]] = None, ratio: float = BLEED_RATIO, progress: Progress = None) -> Dict[str, Any]:
    '''Chroma transitions wider than the luma edges they belong to: chroma gradient beside the luma edges against at them.'''
    clip = _prepare(clip)
    if clip.format.color_family != vs.YUV or clip.format.subsampling_w > 1:
        return _result('chromaBleeding', 'skipped', 'no chroma planes at least half the luma width')
    picked = _frames(clip, frames, samples, skip)
    u = _splice(_crop(_raw(clip, 1), _plane_crop(clip, 1, crop)), picked)
    v = _splice(_crop(_raw(clip, 2), _plane_crop(clip, 2, crop)), picked)
    y = core.resize.Bilinear(_splice(_crop(_raw(clip), crop), picked), u.width, u.height)
    edges = _edges(y, 0.08)
    near = edges
    for _ in range(4):
        near = core.std.Maximum(near, coordinates=[0, 0, 0, 1, 1, 0, 0, 0])
    band = core.std.Expr([near, edges], 'x y -')
    gradient = core.std.Expr([core.std.Sobel(u), core.std.Sobel(v)], 'x y +')
    stats = _masked(gradient, edges, 'Ce') + _masked(gradient, band, 'Cb')
    values = [v for v in _collect(len(picked), stats, progress, 'chromaBleeding') if v]
    ratios: List[float] = []
    for row in values:
        at, beside = _mean(row, 'Ce'), _mean(row, 'Cb')
        if at is not None and beside is not None and at > _unit(4, clip):
            ratios.append(beside / at)
    findings: List[Dict[str, Any]] = []
    value = statistics.median(ratios) if ratios else 0.0
    if len(ratios) >= max(3, len(values) // 3) and value >= ratio:
        findings.append(_finding('chromaBleeding', min(0.6, value / 2), [[0, clip.num_frames - 1]], picked[:5], value,
                                 'chroma gradient beside luma edges is %.2f of the gradient at them' % value,
                                 fix={'kind': 'chromaSharpen', 'args': {}}))
    return _result('chromaBleeding', frames=len(ratios), findings=findings, ratio=round(value, 3),
                   measures={'bleedRatio': round(value, 3) if ratios else None})


# ---------------------------------------------------------------- u: chroma noise

CHROMA_NOISE_SIGMA = 2.0


def estimate_chroma_noise(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                          crop: Optional[Sequence[int]] = None, sigma: float = CHROMA_NOISE_SIGMA,
                          progress: Progress = None) -> Dict[str, Any]:
    '''Noise of the chroma planes in areas that are flat in luma and chroma.'''
    clip = _prepare(clip)
    if clip.format.color_family != vs.YUV:
        return _result('chromaNoise', 'skipped', 'no chroma planes')
    picked = _frames(clip, frames, samples, skip)
    planes = [_splice(_crop(_raw(clip, p), _plane_crop(clip, p, crop)), picked) for p in (1, 2)]
    y = core.resize.Bilinear(_splice(_crop(_raw(clip), crop), picked), planes[0].width, planes[0].height)
    flat = core.std.Expr(core.std.Sobel(core.std.BoxBlur(y, hradius=1, vradius=1)), 'x 0.03 < 1 0 ?')
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    for key, plane in zip(('Hu', 'Hv'), planes):
        smoothed = core.zsmooth.RemoveGrain(plane, mode=20) if _has('zsmooth', 'RemoveGrain') else core.std.BoxBlur(plane, hradius=1, vradius=1)
        quiet = core.std.Expr([flat, core.std.Sobel(core.std.BoxBlur(plane, hradius=1, vradius=1))], 'x y 0.03 < 1 0 ? *')
        stats.extend(_masked(core.std.Expr([plane, smoothed], 'x y - abs'), quiet, key))
    values = [v for v in _collect(len(picked), stats, progress, 'chromaNoise') if v]
    scale = 255.0 * 1.25
    found: Dict[str, float] = {}
    for key, name in (('Hu', 'u'), ('Hv', 'v')):
        measured = [m for m in (_mean(v, key) for v in values) if m is not None]
        if measured:
            found[name] = round(statistics.median(measured) * scale, 3)
    level = max(found.values()) if found else 0.0
    findings: List[Dict[str, Any]] = []
    if level >= sigma:
        findings.append(_finding('chromaNoise', min(0.5, level / 10), [[0, clip.num_frames - 1]], picked[:5], level,
                                 'chroma noise sigma (8 bit) %s' % found, region={'sigma': found},
                                 fix={'kind': 'chromaDenoise', 'args': {'sigma': round(level, 2)}}))
    return _result('chromaNoise', frames=len(values), findings=findings, sigma=found,
                   measures={'chromaSigma': level if found else None})


# ---------------------------------------------------------------- v: chroma flicker

CHROMA_FLICKER_AMPLITUDE = 0.6
CHROMA_FLICKER_WINDOWS = 6


def detect_chroma_flicker(clip: vs.VideoNode, skip: float = 0.03, crop: Optional[Sequence[int]] = None,
                          amplitude: float = CHROMA_FLICKER_AMPLITUDE, progress: Progress = None) -> Dict[str, Any]:
    '''Average U or V that jumps from frame to frame inside a scene, in runs of consecutive frames.'''
    clip = _prepare(clip)
    if clip.format.color_family != vs.YUV:
        return _result('chromaFlicker', 'skipped', 'no chroma planes')
    fps = float(clip.fps) if clip.fps_num else 25.0
    length = max(25, int(fps * 2))
    first, last = int(clip.num_frames * skip), int(clip.num_frames * (1 - skip)) - length
    if last <= first:
        first, last = 0, max(0, clip.num_frames - length)
    count = max(1, min(CHROMA_FLICKER_WINDOWS, (last - first) // length + 1))
    starts = sorted({first + (last - first) * i // max(1, count - 1) for i in range(count)}) if count > 1 else [first]
    picked = [n for s in starts for n in range(s, min(clip.num_frames, s + length))]
    y = _splice(_crop(_raw(clip), crop), picked)
    stats: List[Tuple[vs.VideoNode, List[str]]] = [(core.std.PlaneStats(y, _splice(_prev(_crop(_raw(clip), crop)), picked), prop='VY'),
                                                     ['VYAverage', 'VYDiff'])]
    for key, p in (('VU', 1), ('VV', 2)):
        stats.append((core.std.PlaneStats(_splice(_crop(_raw(clip, p), _plane_crop(clip, p, crop)), picked), prop=key), [key + 'Average']))
    values = _collect(len(picked), stats, progress, 'chromaFlicker')
    radius = max(2, int(round(fps / 4)))
    unit = max(_unit(1, clip), 1e-9)
    residuals: Dict[str, List[float]] = {'u': [], 'v': [], 'y': []}
    flicker_frames: List[int] = []
    for w, start in enumerate(starts):
        part = values[w * length:(w + 1) * length]
        cut = [bool(s) and s['VYDiff'] > CUT_DIFF for s in part]
        window_res: Dict[str, List[float]] = {'u': [], 'v': [], 'y': []}
        for n in range(len(part)):
            if not part[n]:
                continue
            lo, hi = n, n
            while lo > max(0, n - radius) and not cut[lo]:
                lo -= 1
            while hi < min(len(part) - 1, n + radius) and not cut[hi + 1]:
                hi += 1
            near = [part[k] for k in range(lo, hi + 1) if part[k]]
            if len(near) < 5:
                continue
            for name, key in (('u', 'VUAverage'), ('v', 'VVAverage'), ('y', 'VYAverage')):
                window_res[name].append(abs(part[n][key] - sorted(s[key] for s in near)[len(near) // 2]) / unit)
        for name in residuals:
            residuals[name].extend(window_res[name])
        chroma = max((statistics.median(window_res[n]) for n in ('u', 'v') if window_res[n]), default=0.0)
        if chroma > amplitude and window_res['y'] and chroma > statistics.median(window_res['y']):
            flicker_frames.extend(range(start, min(clip.num_frames, start + length)))
    medians = {name: round(statistics.median(r), 3) for name, r in residuals.items() if r}
    findings: List[Dict[str, Any]] = []
    if flicker_frames:
        value = max(medians.get('u', 0.0), medians.get('v', 0.0))
        findings.append(_finding('chromaFlicker', min(0.6, 0.2 + len(flicker_frames) / len(picked) * 0.4), _merge(flicker_frames, length),
                                 flicker_frames[::length], value,
                                 'average chroma jumps by %.2f (8 bit) from frame to frame, luma by %.2f' % (value, medians.get('y', 0.0)),
                                 region={'median': medians}, fix={'kind': 'chromaDeflicker', 'args': {}}))
    return _result('chromaFlicker', frames=len(picked), findings=findings, median=medians)


# ---------------------------------------------------------------- w: head switching

HEAD_RATIO = 2.5
HEAD_BANDS = (2, 4, 8, 12, 16)


def detect_head_switching(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 60, skip: float = 0.03,
                          crop: Optional[Sequence[int]] = None, ratio: float = HEAD_RATIO, progress: Progress = None) -> Dict[str, Any]:
    '''Bottom rows that do not continue the picture above them (VHS head switching): line to line change at the bottom against above.'''
    clip = _prepare(clip)
    picked = _frames(clip, frames, samples, skip)
    y = _splice(_crop(_raw(clip), crop), picked)
    height = y.height
    # band sizes grow with the height: captures are often upscaled
    factor = max(1.0, height / 576.0)
    bands = [max(1, int(round(b * factor))) for b in HEAD_BANDS]
    change = core.std.Expr([y, _shifted(y, 1)], 'x y - abs')
    ref_top = height - 3 * bands[-1]
    if ref_top < height // 2:
        return _result('headSwitching', 'skipped', 'picture too low')
    stats = [(core.std.PlaneStats(core.std.Crop(change, top=ref_top, bottom=2 * bands[-1]), prop='Wr'), ['WrAverage'])]
    for band in bands:
        stats.append((core.std.PlaneStats(core.std.Crop(change, top=height - band), prop='W%d' % band), ['W%dAverage' % band]))
    values = [v for v in _collect(len(picked), stats, progress, 'headSwitching') if v]
    rows = 0
    share = 0.0
    value = 0.0
    for band in bands:
        ratios = [v['W%dAverage' % band] / v['WrAverage'] for v in values if v['WrAverage'] > 1e-6]
        hits = sum(1 for r in ratios if r >= ratio)
        if ratios and hits >= len(ratios) * 0.5:
            rows, share, value = band, hits / len(ratios), statistics.median(ratios)
    findings: List[Dict[str, Any]] = []
    if rows:
        findings.append(_finding('headSwitching', min(0.6, 0.2 + share * 0.4), [[0, clip.num_frames - 1]], picked[:5], value,
                                 'the bottom %d rows change %.1f x more from line to line than the picture above in %.0f %% of the samples'
                                 % (rows, value, share * 100), region={'side': 'bottom', 'width': rows},
                                 fix={'kind': 'crop', 'args': {'bottom': rows}}))
    return _result('headSwitching', frames=len(values), findings=findings, rows=rows)


# ---------------------------------------------------------------- x: timebase jitter

JITTER_RATIO = 1.8
# a field has half the lines: clean SD fields reach 2.9
JITTER_RATIO_FIELD = 3.2
VLINE_PERSISTENCE = 0.6


def _field(clip: vs.VideoNode, interlaced: bool) -> vs.VideoNode:
    '''Of an interlaced picture the first field: its comb lines are not mistaken for tape errors; progressive pictures stay whole.'''
    return core.std.SelectEvery(core.std.SeparateFields(clip, tff=True), 2, 0) if interlaced else clip


def _shifted_h(clip: vs.VideoNode, columns: int) -> vs.VideoNode:
    '''The clip moved right (columns > 0) or left by whole columns, the edge column repeated.'''
    if columns > 0:
        edge = core.std.Crop(clip, right=clip.width - 1)
        return core.std.StackHorizontal([edge] * columns + [core.std.Crop(clip, right=columns)])
    edge = core.std.Crop(clip, left=clip.width - 1)
    return core.std.StackHorizontal([core.std.Crop(clip, left=-columns)] + [edge] * (-columns))


def detect_jitter(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                  crop: Optional[Sequence[int]] = None, exclude: Sequence[int] = (), ratio: float = JITTER_RATIO,
                  interlaced: bool = False, progress: Progress = None) -> Dict[str, Any]:
    '''Vertical edges that wobble from line to line (timebase errors): change of the horizontal gradient between rows at them.'''
    clip = _prepare(clip)
    picked = _without(_frames(clip, frames, samples, skip), exclude)
    y = core.std.BoxBlur(_field(_splice(_crop(_raw(clip), crop), picked), interlaced), hradius=1, vradius=0)
    gx = core.std.Expr([_shifted_h(y, -1), _shifted_h(y, 1)], 'x y - abs')
    gy = core.std.Expr([_shifted(y, -1), _shifted(y, 1)], 'x y - abs')
    # vertical edges: strong across, weak along
    mask = core.std.Expr([gx, gy], 'x 0.08 > x y 3 * > and 1 0 ?')
    wobble = core.std.Expr([gx, _shifted(gx, 1), _shifted(gx, -1)], 'x y - abs x z - abs + 2 /')
    stats = _masked(wobble, mask, 'Jw') + _masked(gx, mask, 'Jg')
    values = [v for v in _collect(len(picked), stats, progress, 'jitter') if v]
    ratios = []
    for v in values:
        w, g = _mean(v, 'Jw'), _mean(v, 'Jg')
        if w is not None and g:
            ratios.append(w / g * 10)
    value = statistics.median(ratios) if ratios else 0.0
    findings: List[Dict[str, Any]] = []
    if len(ratios) >= max(3, len(values) // 3) and value >= (max(ratio, JITTER_RATIO_FIELD) if interlaced else ratio):
        findings.append(_finding('jitter', min(0.5, value / 5), [[0, clip.num_frames - 1]], picked[:5], value,
                                 'vertical edges change %.2f (per 10 of their strength) from line to line' % value,
                                 fix={'kind': 'tbc', 'args': {}}))
    return _result('jitter', frames=len(ratios), findings=findings, ratio=round(value, 3))


# ---------------------------------------------------------------- y: chroma combing

CHROMA_COMB_SHARE = 0.02


def _comb(plane: vs.VideoNode, threshold: float) -> vs.VideoNode:
    return core.std.Expr([plane, _shifted(plane, 1), _shifted(plane, -1)], 'x y - x z - * 0 > x y - abs x z - abs min %g > and 1 0 ?' % threshold)


def detect_chroma_combing(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                          crop: Optional[Sequence[int]] = None, share: float = CHROMA_COMB_SHARE, progress: Progress = None) -> Dict[str, Any]:
    '''Comb lines in the chroma planes while the luma is not combed (chroma upsampling error, fields mixed in the chroma).'''
    clip = _prepare(clip)
    if clip.format.color_family != vs.YUV:
        return _result('chromaCombing', 'skipped', 'no chroma planes')
    picked = _frames(clip, frames, samples, skip)
    limit = _unit(6, clip)
    stats = [(core.std.PlaneStats(_comb(_splice(_crop(_raw(clip), crop), picked), limit), prop='Ky'), ['KyAverage'])]
    for key, p in (('Ku', 1), ('Kv', 2)):
        plane = _splice(_crop(_raw(clip, p), _plane_crop(clip, p, crop)), picked)
        stats.append((core.std.PlaneStats(_comb(plane, limit), prop=key), [key + 'Average']))
    values = [v for v in _collect(len(picked), stats, progress, 'chromaCombing') if v]
    hits = []
    shares = []
    for v in values:
        chroma = max(v['KuAverage'], v['KvAverage'])
        shares.append(chroma)
        hits.append(chroma >= share and chroma >= 3 * v['KyAverage'])
    findings: List[Dict[str, Any]] = []
    part = sum(hits) / len(hits) if hits else 0.0
    if part >= 0.3:
        value = statistics.median([s for s, h in zip(shares, hits) if h])
        findings.append(_finding('chromaCombing', min(0.6, 0.2 + part * 0.4), [[0, clip.num_frames - 1]], picked[:5], value,
                                 '%.1f %% of the chroma pixels are combed while the luma is not, in %d of %d samples' % (value * 100, sum(hits), len(hits)),
                                 fix={'kind': 'chromaDeinterlace', 'args': {}}))
    return _result('chromaCombing', frames=len(values), findings=findings, share=round(statistics.median(shares), 4) if shares else 0.0)


# ---------------------------------------------------------------- z: vertical lines and bands

def detect_vertical_lines(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 120, skip: float = 0.03,
                          crop: Optional[Sequence[int]] = None, deviation: float = LINE_DEVIATION, progress: Progress = None) -> Dict[str, Any]:
    '''Single columns or narrow bands that stand out from their neighbours over the whole height (CCD stripes, scanner lines).'''
    clip = _prepare(clip)
    picked = _frames(clip, frames, samples, skip)
    y = core.std.Transpose(_splice(_crop(_raw(clip), crop), picked))
    columns = core.resize.Bilinear(y, width=4, height=y.height)
    strips = []
    for distance in (1, 2, 6):
        line = _row_line(columns, distance)
        strips.append([core.std.Crop(line, left=i, right=3 - i) for i in range(4)])
    whole = [core.std.Expr(parts, 'x y * 0 > y z * 0 > and z a * 0 > and x abs y abs min z abs min a abs min 0 ?') for parts in strips]
    line = core.std.Crop(core.std.Expr(whole, 'x y max z max'), top=7, bottom=7)
    hit = core.std.Expr(line, 'x %g > 1 0 ?' % _unit(deviation, clip))
    stats = [(core.std.PlaneStats(line, prop='ZL'), ['ZLMax']), (core.std.PlaneStats(hit, prop='ZH'), ['ZHAverage'])]
    values = _collect(len(picked), stats, progress, 'verticalLines')
    width = line.height
    hits: List[bool] = []
    strength: List[float] = []
    counts: List[float] = []
    for v in values:
        count = v['ZHAverage'] * width if v else 0.0
        good = bool(v) and 0.5 <= count <= max(3.0, LINE_ROWS * width)
        hits.append(good)
        if good:
            strength.append(v['ZLMax'] / max(_unit(1, clip), 1e-9))
            counts.append(count)
    measured = [v for v in values if v]
    part = len(strength) / len(measured) if measured else 0.0
    findings: List[Dict[str, Any]] = []
    # vertical content edges stand out in up to half of the samples of clean sources
    if part >= VLINE_PERSISTENCE and strength:
        value = statistics.median(strength)
        findings.append(_finding('verticalLines', min(0.7, 0.2 + part * 0.5), _runs(picked, hits, clip.num_frames),
                                 [n for n, h in zip(picked, hits) if h], value,
                                 'single columns or bands stand out by %.1f (8 bit) over the whole height in %d of %d samples, about %.0f columns'
                                 % (value, len(strength), len(measured), statistics.median(counts)),
                                 region={'columns': round(statistics.median(counts), 1)}, fix={'kind': 'descratch', 'args': {}}))
    return _result('verticalLines', frames=len(measured), findings=findings, share=round(part, 3),
                   measures={'columnStrength': round(sum(strength) / len(measured), 3) if measured else None})


# ---------------------------------------------------------------- comets: tape dropouts

COMET_LEVEL = 25
COMET_PIXELS = 20
# thin details of clean SD fields give up to 3 frames
COMET_FRAMES_FIELD = 5


def detect_comets(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 120, skip: float = 0.03,
                  crop: Optional[Sequence[int]] = None, exclude: Sequence[int] = (), interlaced: bool = False,
                  progress: Progress = None) -> Dict[str, Any]:
    '''Short bright horizontal streaks that exist in one frame only (tape dropouts, comets).'''
    clip = _prepare(clip)
    picked = _without(_frames(clip, frames, samples, skip), exclude)
    full = _crop(_raw(clip), crop)
    y = _field(_splice(full, picked), interlaced)
    level = _unit(COMET_LEVEL, clip)
    rows = core.std.Expr([y, _shifted(y, 1), _shifted(y, -1)], 'x y - x z - min')
    times = core.std.Expr([y, _field(_splice(_prev(full), picked), interlaced), _field(_splice(_next(full), picked), interlaced)], 'x y - x z - min')
    streak = core.std.Expr([rows, times], 'x %g > y %g > and 1 0 ?' % (level, level))
    # runs of at least 7 pixels in a row
    for _ in range(3):
        streak = core.std.Minimum(streak, coordinates=[0, 0, 0, 1, 1, 0, 0, 0])
    stats = [(core.std.PlaneStats(streak, prop='Ec'), ['EcAverage'])]
    values = _collect(len(picked), stats, progress, 'comets')
    area = y.width * y.height
    hit_frames = [n for n, v in zip(picked, values) if v and v['EcAverage'] * area >= COMET_PIXELS]
    findings: List[Dict[str, Any]] = []
    if len(hit_frames) >= (COMET_FRAMES_FIELD if interlaced else 2):
        findings.append(_finding('comets', min(0.6, 0.2 + len(hit_frames) / len(picked)), _merge(hit_frames, 1), hit_frames, len(hit_frames),
                                 'short bright streaks in single frames in %d of %d samples' % (len(hit_frames), len(picked)),
                                 fix={'kind': 'despot', 'args': {}}))
    seen = [v['EcAverage'] * area for v in values if v]
    return _result('comets', frames=len(seen), findings=findings, hits=len(hit_frames),
                   measures={'cometPixels': round(statistics.mean(seen), 3) if seen else None})


# ---------------------------------------------------------------- colour cast

CAST_LEVEL = 6.0


def detect_color_cast(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                      crop: Optional[Sequence[int]] = None, level: float = CAST_LEVEL, progress: Progress = None) -> Dict[str, Any]:
    '''A tint of bright, nearly gray areas (white balance): average U and V there against neutral.'''
    clip = _prepare(clip)
    if clip.format.color_family != vs.YUV:
        return _result('colorCast', 'skipped', 'no chroma planes')
    picked = _frames(clip, frames, samples, skip)
    neutral = 0.5 if clip.format.sample_type == vs.FLOAT else float(1 << (clip.format.bits_per_sample - 1)) / _peak(clip)
    u = core.std.Expr(_splice(_crop(_raw(clip, 1), _plane_crop(clip, 1, crop)), picked), 'x %g -' % neutral)
    v = core.std.Expr(_splice(_crop(_raw(clip, 2), _plane_crop(clip, 2, crop)), picked), 'x %g -' % neutral)
    y = core.resize.Bilinear(_splice(_crop(_raw(clip), crop), picked), u.width, u.height)
    gray = core.std.Expr([y, u, v], 'x 0.45 > y abs z abs + %g < and 1 0 ?' % _unit(15, clip))
    stats = _masked(u, gray, 'Gu') + _masked(v, gray, 'Gv')
    values = [x for x in _collect(len(picked), stats, progress, 'colorCast') if x]
    unit = max(_unit(1, clip), 1e-9)
    tints = []
    for x in values:
        du, dv = _mean(x, 'Gu'), _mean(x, 'Gv')
        if du is not None and dv is not None and x['GumAverage'] >= 0.01:
            tints.append((du / unit, dv / unit))
    findings: List[Dict[str, Any]] = []
    du = statistics.median(t[0] for t in tints) if tints else 0.0
    dv = statistics.median(t[1] for t in tints) if tints else 0.0
    value = math.hypot(du, dv)
    if len(tints) >= max(3, len(values) // 3) and value >= level:
        # graded films tint gray areas as much as a wrong white balance does: not calibrated
        findings.append(_finding('colorCast', min(0.5, value / 20), [[0, clip.num_frames - 1]], picked[:5], value,
                                 'bright gray areas are tinted by U %+.1f, V %+.1f (8 bit)' % (du, dv),
                                 region={'u': round(du, 2), 'v': round(dv, 2)}, fix={'kind': 'whiteBalance', 'args': {}}, calibrated=False))
    return _result('colorCast', frames=len(tints), findings=findings, tint={'u': round(du, 3), 'v': round(dv, 3)})


# ---------------------------------------------------------------- field order

FIELD_ORDER_RATIO = 1.25


def _field_ratio(y: vs.VideoNode, tff: bool, picked: Sequence[int]) -> Tuple[vs.VideoNode, vs.VideoNode]:
    '''Stat clips of the change within each frame (first to second field) and across to the next frame, in this field order.'''
    # the field order flag of the source would win over tff
    fields = core.std.SeparateFields(core.std.RemoveFrameProps(y, '_FieldBased'), tff=tff)
    first = core.std.SelectEvery(fields, 2, 0)
    second = core.std.SelectEvery(fields, 2, 1)
    following = first[1:] + first[-1]
    within = core.std.PlaneStats(_splice(first, picked), _splice(second, picked), prop='F%sw' % ('t' if tff else 'b'))
    across = core.std.PlaneStats(_splice(second, picked), _splice(following, picked), prop='F%sa' % ('t' if tff else 'b'))
    return within, across


def detect_field_order(clip: vs.VideoNode, frames: Optional[Sequence[int]] = None, samples: int = 40, skip: float = 0.03,
                       crop: Optional[Sequence[int]] = None, scantype: Optional[str] = None, ratio: float = FIELD_ORDER_RATIO,
                       progress: Progress = None) -> Dict[str, Any]:
    '''The field order that gives even motion: with the wrong order the change across frames is much larger than within them.'''
    clip = _prepare(clip)
    if scantype not in ('tff', 'bff'):
        return _result('fieldOrder', 'skipped', 'not interlaced')
    picked = [n for n in _frames(clip, frames, samples, skip) if n < clip.num_frames - 1]
    y = _crop(_raw(clip), crop)
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    for tff in (True, False):
        within, across = _field_ratio(y, tff, picked)
        key = 't' if tff else 'b'
        stats += [(within, ['F%swDiff' % key]), (across, ['F%saDiff' % key])]
    values = [x for x in _collect(len(picked), stats, progress, 'fieldOrder') if x]
    ratios: Dict[str, List[float]] = {'tff': [], 'bff': []}
    for x in values:
        for key, name in (('t', 'tff'), ('b', 'bff')):
            within = x['F%swDiff' % key]
            # still frames tell nothing about the order
            if within > _unit(1, clip):
                ratios[name].append(x['F%saDiff' % key] / within)
    medians = {name: round(statistics.median(r), 3) for name, r in ratios.items() if r}
    findings: List[Dict[str, Any]] = []
    other = 'bff' if scantype == 'tff' else 'tff'
    if len(ratios[scantype]) >= 5 and other in medians and medians[scantype] >= ratio and medians[other] < medians[scantype] / ratio:
        findings.append(_finding('wrongFieldOrder', 0.7, [[0, clip.num_frames - 1]], picked[:5], medians[scantype],
                                 'with %s first the change across frames is %.2f x the change within them, with %s first %.2f x'
                                 % (scantype.upper(), medians[scantype], other.upper(), medians[other]),
                                 region={'order': other}, fix={'kind': 'fieldOrder', 'args': {'order': other}}))
    return _result('fieldOrder', frames=len(values), findings=findings, ratio=medians)


def _interlaced(scantype: Optional[str]) -> bool:
    '''Interlaced by the scan type, given or found by the combing check; a field order flag alone is often set on progressive content.'''
    return scantype in ('tff', 'bff')


def _deinterlaced(clip: vs.VideoNode, scantype: Optional[str]) -> vs.VideoNode:
    '''Same-rate deinterlace for the checks that need whole pictures: Bwdif with nnedi3 for the spatial part, else the first field resized.'''
    tff = scantype != 'bff'
    clip = core.std.SetFieldBased(clip, 2 if tff else 1)
    if hasattr(core, 'bwdif'):
        edeint = core.znedi3.nnedi3(clip, field=1 if tff else 0) if hasattr(core, 'znedi3') else None
        result = core.bwdif.Bwdif(clip, field=1 if tff else 0, edeint=edeint)
    else:
        result = core.resize.Bob(clip, tff=tff)[::2]
    return core.std.SetFieldBased(result, 0)


# ---------------------------------------------------------------- all checks

# checks that only look at single frames: they share one node of the sample frames
SPATIAL = ('d', 'a', 'g', 'h', 'b', 'c', 'l', 'm', 's', 't', 'u', 'w', 'x', 'y', 'z')

# checks that read the fields themselves or the frames as stored; the others measure an interlaced clip deinterlaced
FIELD_CHECKS = ('d', 'g', 'e', 'i', 'o', 'h', 'n', 'j', 'r', 's', 'v', 'x', 'y', 'comets', 'fieldOrder')


def _sample_clip(clip: vs.VideoNode, picked: Sequence[int]) -> vs.VideoNode:
    '''The sample frames as one node for all single-frame checks: the core cache then serves the checks after the first one.'''
    return _splice(clip, picked)


def _remap(result: Dict[str, Any], picked: Sequence[int], total: int) -> Dict[str, Any]:
    '''Frame numbers of a check run on the sample clip back to the source.'''
    last = len(picked) - 1

    def frame(i: int) -> int:
        return picked[min(max(int(i), 0), last)]

    for finding in result.get('findings', []):
        finding['examples'] = [frame(i) for i in finding.get('examples', [])]
        ranges = []
        for first, end in finding.get('ranges', []):
            ranges.append([0, total - 1] if first <= 0 and end >= last else [frame(first), frame(end)])
        finding['ranges'] = ranges
    if 'combedFrames' in result:
        result['combedFrames'] = [frame(i) for i in result['combedFrames']]
    return result

CHECKS = [('d', 'crop'), ('a', 'dirtyEdges'), ('g', 'levels'), ('e', 'brokenFrames'), ('i', 'cadence'), ('o', 'flicker'),
          ('h', 'combing'), ('f', 'blocking'), ('b', 'banding'), ('c', 'aliasing'), ('l', 'chromaShift'), ('m', 'halos'),
          ('n', 'noise'), ('j', 'blends'), ('k', 'nativeResolution'), ('p', 'staticOverlay'), ('q', 'rainbowDotCrawl'),
          ('r', 'scratchesDirt'), ('s', 'lumaLines'), ('t', 'chromaBleeding'), ('u', 'chromaNoise'), ('v', 'chromaFlicker'),
          ('w', 'headSwitching'), ('x', 'jitter'), ('y', 'chromaCombing'), ('z', 'verticalLines'), ('comets', 'comets'),
          ('colorCast', 'colorCast'), ('fieldOrder', 'fieldOrder')]


def detect_issues(clip: vs.VideoNode, checks: Optional[Sequence[str]] = None, frames: Optional[Sequence[int]] = None,
                  samples: int = 120, skip: float = 0.03, crop: Optional[Sequence[int]] = None, seams: Sequence[int] = (),
                  scantype: Optional[str] = None, filtered: bool = False, params: Optional[Dict[str, Dict[str, Any]]] = None,
                  progress: Progress = None, emit: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    '''Runs the chosen checks (letters or names, all by default) and returns {'version', 'results'}.'''
    clip = _prepare(clip)
    wanted = [(key, name) for key, name in CHECKS if checks is None or key in checks or name in checks]
    params = params or {}
    picked = _frames(clip, frames, samples, skip)
    results: List[Dict[str, Any]] = []
    keys = [key for key, _ in wanted]
    sampled = _sample_clip(clip, picked) if sum(1 for k in keys if k in SPATIAL) > 1 else None
    indices = list(range(len(picked)))
    views: Dict[bool, Tuple[vs.VideoNode, Optional[vs.VideoNode]]] = {False: (clip, sampled)}

    def deinterlaced(key: str) -> bool:
        return key not in FIELD_CHECKS and _interlaced(scantype)

    def view(key: str) -> Tuple[vs.VideoNode, Optional[vs.VideoNode]]:
        # an interlaced clip is deinterlaced once, for the first check that needs whole pictures
        if not deinterlaced(key):
            return views[False]
        if True not in views:
            whole = _deinterlaced(clip, scantype)
            views[True] = (whole, _sample_clip(whole, picked) if sampled is not None else None)
        return views[True]

    def run(key: str, name: str, function: Callable[..., Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
        kwargs.update(params.get(key, {}))
        kwargs.update(params.get(name, {}))
        whole, shared_clip = view(key)
        if deinterlaced(key):
            kwargs.pop('exclude', None)
        shared = shared_clip is not None and key in SPATIAL and kwargs.get('frames') == picked
        try:
            if shared:
                kwargs['frames'] = indices
                if 'exclude' in kwargs:
                    position = {n: i for i, n in enumerate(picked)}
                    kwargs['exclude'] = [position[n] for n in kwargs['exclude'] if n in position]
                result = _remap(function(shared_clip, progress=progress, **kwargs), picked, clip.num_frames)
            else:
                result = function(whole, progress=progress, **kwargs)
            if deinterlaced(key):
                result['deinterlaced'] = True
        except Exception as error:
            text = str(error).strip().splitlines()
            result = _result(name, 'failed', text[-1] if text else type(error).__name__)
        public = {k: v for k, v in result.items() if k != 'series'}
        results.append(public)
        if emit:
            emit(public)
        return result

    if crop is None and (any(k in keys for k in 'abcfglmnpqrstuvwxyz') or any(k in keys for k in ('comets', 'colorCast', 'fieldOrder'))):
        if 'd' in keys:
            crop_result = run('d', 'crop', check_crop, frames=picked)
        elif sampled is not None:
            crop_result = check_crop(sampled, frames=indices)
        else:
            crop_result = check_crop(clip, frames=picked)
        borders = crop_result.get('borders') or {}
        variable = any(f['issue'] == 'variableBorders' for f in crop_result.get('findings', []))
        crop = None if variable or not borders else [borders.get(s, 0) for s in SIDES]
    elif 'd' in keys:
        run('d', 'crop', check_crop, crop=crop, frames=picked)
    crop = _grid_crop(clip, crop)
    sample_args = {'frames': picked, 'crop': crop}
    scan = None
    combed: List[int] = []
    if 'h' not in keys and (any(k in keys for k in 'cfrjsxn') or 'comets' in keys or 'fieldOrder' in keys):
        # combed frames would pass for aliasing, blocks or specks
        try:
            if sampled is not None:
                comb = _remap(detect_combing(sampled, frames=indices, crop=crop, scantype=scantype), picked, clip.num_frames)
            else:
                comb = detect_combing(clip, frames=picked, crop=crop, scantype=scantype)
            combed = comb.get('combedFrames', [])
            if scantype is None and comb.get('combed', 0) >= 0.5:
                scantype = 'bff' if int(_props(clip).get('_FieldBased', 2)) == 1 else 'tff'
        except Exception:
            combed = []
    for key, name in wanted:
        if key == 'd':
            continue
        if key == 'a':
            run(key, name, detect_dirty_edges, **sample_args)
        elif key == 'g':
            run(key, name, scan_invalid_levels, **sample_args)
        elif key == 'e':
            scan = run(key, name, scan_broken_frames, seams=seams, keep_series='i' in keys or 'o' in keys)
        elif key in ('i', 'o'):
            if scan is None:
                scan = scan_broken_frames(clip, seams=seams, keep_series=True, progress=progress)
            run(key, name, detect_cadence if key == 'i' else detect_flicker, scan=scan)
        elif key == 'h':
            comb = run(key, name, detect_combing, filtered=filtered, scantype=scantype, **sample_args)
            combed = comb.get('combedFrames', [])
            if scantype is None and comb.get('combed', 0) >= 0.5:
                order = int(_props(clip).get('_FieldBased', 2))
                scantype = 'bff' if order == 1 else 'tff'
        elif key == 'f':
            run(key, name, scan_blocking, frames=picked if deinterlaced(key) else _without(picked, combed), crop=crop)
        elif key == 'b':
            run(key, name, detect_banding, **sample_args)
        elif key == 'c':
            run(key, name, detect_aliasing, exclude=combed, **sample_args)
        elif key == 'l':
            run(key, name, detect_chroma_shift, **sample_args)
        elif key == 'm':
            run(key, name, detect_halos, **sample_args)
        elif key == 'n':
            # a job result is measured as it is: its filters have dealt with the fields
            run(key, name, estimate_noise, scantype=None if filtered else scantype, **sample_args)
        elif key == 'j':
            run(key, name, detect_blended_fields, scantype=scantype, **sample_args)
        elif key == 'k':
            run(key, name, detect_native_resolution, crop=crop)
        elif key == 'p':
            run(key, name, detect_static_overlay, crop=crop)
        elif key == 'q':
            run(key, name, detect_rainbow_dotcrawl, **sample_args)
        elif key == 'r':
            run(key, name, detect_scratches_dirt, exclude=combed, **sample_args)
        elif key == 's':
            run(key, name, detect_luma_lines, exclude=combed, **sample_args)
        elif key == 't':
            run(key, name, detect_chroma_bleeding, **sample_args)
        elif key == 'u':
            run(key, name, estimate_chroma_noise, **sample_args)
        elif key == 'v':
            run(key, name, detect_chroma_flicker, crop=crop)
        elif key == 'w':
            run(key, name, detect_head_switching, **sample_args)
        elif key == 'x':
            run(key, name, detect_jitter, exclude=combed, interlaced=_interlaced(scantype), **sample_args)
        elif key == 'y':
            run(key, name, detect_chroma_combing, **sample_args)
        elif key == 'z':
            run(key, name, detect_vertical_lines, **sample_args)
        elif key == 'comets':
            run(key, name, detect_comets, exclude=combed, interlaced=_interlaced(scantype), **sample_args)
        elif key == 'colorCast':
            run(key, name, detect_color_cast, **sample_args)
        elif key == 'fieldOrder':
            run(key, name, detect_field_order, scantype=scantype, crop=crop)
    return {'version': VERSION, 'crop': crop, 'samples': len(picked), 'results': results}


# ---------------------------------------------------------------- quality guard

def _rgb(clip: vs.VideoNode) -> vs.VideoNode:
    if clip.format.color_family == vs.RGB:
        return core.resize.Point(clip, format=vs.RGBS)
    matrix = int(_props(clip).get('_Matrix', 2))
    if matrix in (2, 0):
        matrix = 1 if clip.height > 576 else 6
    return core.resize.Bicubic(clip, format=vs.RGBS, matrix_in=matrix)


def _scaled(frames: Sequence[int], source: int, length: int) -> List[int]:
    '''Frame numbers of a clip with 'source' frames on one with 'length' frames (a job that bobs or decimates).'''
    if source <= 0 or length <= 0 or source == length:
        return [int(n) for n in frames]
    return sorted({min(length - 1, int(n) * length // source) for n in frames})


def quality_guard(result: vs.VideoNode, original: vs.VideoNode, frames: Sequence[int],
                  crop: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    '''SSIMULACRA2 of a filter result against the original on the given frames (100 = identical, below 70 visible losses).

    crop (left, top, right, bottom): lines left out of the comparison, each side rounded up to an even count - the
    edge lines a border fix is meant to change. Only where result and original have the same size.
    '''
    if not _has('vszip', 'SSIMULACRA2'):
        return {'status': 'unavailable', 'reason': 'missing plugin: vszip'}
    if (result.width, result.height) != (original.width, original.height):
        original = core.resize.Bicubic(original, result.width, result.height)
    elif crop and any(crop):
        left, top, right, bottom = [int(c) + int(c) % 2 for c in crop]
        if left + right < result.width and top + bottom < result.height:
            result = core.std.Crop(result, left, right, top, bottom)
            original = core.std.Crop(original, left, right, top, bottom)
    frames = [n for n in frames if 0 <= n < result.num_frames][:30]
    if not frames:
        return {'status': 'skipped', 'reason': 'no frames'}
    # a result of another length (bob, decimation) is compared with the original frame at the same time
    originals = [min(original.num_frames - 1, n * original.num_frames // result.num_frames) for n in frames]
    score = core.vszip.SSIMULACRA2(_splice(_rgb(original), originals), _splice(_rgb(result), frames))
    values = [v['SSIMULACRA2'] for v in _collect(len(frames), [(score, ['SSIMULACRA2'])]) if v]
    if not values:
        return {'status': 'failed', 'reason': 'no decodable frame'}
    return {'status': 'ok', 'ssimulacra2': round(statistics.median(values), 3), 'minimum': round(min(values), 3),
            'frames': len(values)}


# ---------------------------------------------------------------- comparison measures

TEXTURED_EDGE = 0.08
FLAT_EDGE = 0.03
TUNE_METRICS = ('ssimulacra2', 'detail', 'fine', 'flat', 'textured', 'temporal', 'shift', 'blockStep', 'chromaDetail', 'chromaChange', 'overshoot', 'flicker', 'collateral')
CHROMA_EDGE = 0.04


def _ratio(values: Sequence[Dict[str, float]], after: str, before: str) -> Optional[float]:
    pairs = [(_mean(v, after), _mean(v, before)) for v in values]
    got = [a / b for a, b in pairs if a is not None and b]
    return round(statistics.median(got), 4) if got else None


def _block_step(result: vs.VideoNode, reference: vs.VideoNode, flat: float, offsets: Dict[str, int]) -> Dict[str, Optional[float]]:
    '''Step at the block boundaries above the step inside the blocks (8 bit), where the reference is flat on both sides.'''
    steps: Dict[str, Optional[float]] = {}
    for direction, name in (('h', 'blockStepH'), ('v', 'blockStepV')):
        pos, nb, back, ahead, ynb = (('X', 'x[1,0]', 'y[-1,0]', 'y[2,0]', 'y[1,0]') if direction == 'h'
                                     else ('Y', 'x[0,1]', 'y[0,-1]', 'y[0,2]', 'y[0,1]'))
        sides = 'y %s - abs %g < %s %s - abs %g < and' % (back, flat, ahead, ynb, flat)
        stats: List[Tuple[vs.VideoNode, List[str]]] = []
        for key, slot in (('b', 7), ('i', 3)):
            where = '%s 8 + %d - 8 %% %d =' % (pos, int(offsets.get(direction, 0)), slot)
            value = core.akarin.Expr([result, reference], '%s %s %s x - abs 0 ? 0 ?' % (where, sides, nb))
            count = core.akarin.Expr([result, reference], '%s %s 1 0 ? 0 ?' % (where, sides))
            stats.append((core.std.PlaneStats(value, prop='S' + key), ['S%sAverage' % key]))
            stats.append((core.std.PlaneStats(count, prop='C' + key), ['C%sAverage' % key]))
        got = [(v['SbAverage'] / v['CbAverage'] - v['SiAverage'] / v['CiAverage']) * 255
               for v in _collect(result.num_frames, stats) if v and v['CbAverage'] > 1e-4 and v['CiAverage'] > 1e-4]
        steps[name] = round(statistics.median(got), 3) if got else None
    return steps


def common_format(result: vs.VideoNode, reference: vs.VideoNode) -> Tuple[vs.VideoNode, vs.VideoNode]:
    '''Both clips in the reference's format, as 16 bit unless it is float: a filter that works in another format or range
    (float for a limited range source, say) would else differ from its input by the conversion alone.'''
    fmt = reference.format
    if fmt.sample_type == vs.INTEGER and fmt.bits_per_sample < 16:
        fmt = core.query_video_format(fmt.color_family, vs.INTEGER, 16, fmt.subsampling_w, fmt.subsampling_h)

    def convert(clip: vs.VideoNode) -> vs.VideoNode:
        if clip.format.id == fmt.id:
            return clip
        arguments: Dict[str, Any] = {}
        if clip.format.color_family == vs.RGB and fmt.color_family == vs.YUV:
            matrix = int(_props(reference).get('_Matrix', 2))
            arguments['matrix'] = matrix if matrix not in (0, 2) else (1 if reference.height > 576 else 6)
        return core.resize.Bicubic(clip, format=fmt.id, **arguments)

    return convert(result), convert(reference)


def tune_metrics(result: vs.VideoNode, reference: vs.VideoNode, frames: Sequence[int],
                 metrics: Optional[Sequence[str]] = None, offset: Optional[Dict[str, int]] = None,
                 crop: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    '''What a filter changed: its result against its input on the given frames, luma only, frame properties only.

    ssimulacra2 (and ssimulacra2Minimum): overall similarity, 100 = identical.
    detail: edge strength behind / before the filter in textured areas (edges of the smoothed input), 1 = kept.
    fine: fine structure behind / before in textured areas; above 1 means grain was added.
    flat, textured: mean change in flat and in textured areas (8 bit).
    temporal: frame to frame difference behind / before in static areas; below 1 = calmer, above 1 = dynamic grain.
    shift: change of the mean luma (8 bit).
    blockStep: blockStepH, blockStepV and blockOffset - the step at the 8x8 block boundaries above the step inside
        the blocks (8 bit), grid offset from the input (or `offset`); the input against itself gives the value before.
    chromaDetail: edge strength of the chroma planes behind / before at the input's chroma edges, the lower of U and V.
    chromaChange: mean change of the chroma planes (8 bit), the higher of U and V. Both only for YUV.
    overshoot: how far the result leaves the value range of its 5x5 neighbourhood in the input, in textured areas
        (8 bit) - the halos a sharpener adds.
    flicker: how far the mean luma of a frame of the result stands off the mean of its two neighbours (8 bit) - the
        brightness that jumps from frame to frame; the input against itself gives the value before.
    collateral: mean change (8 bit) away from the specks of the input (its motion compensated specks, widened by
        three pixels) - what a spot filter changes besides the spots; needs mvtools.
    crop (left, top, right, bottom): lines left out of the comparison, each side rounded up to an even count - the
        edge lines a border filter is meant to change.
    '''
    wanted = list(metrics) if metrics else list(TUNE_METRICS)
    unknown = [m for m in wanted if m not in TUNE_METRICS]
    if unknown:
        return {'status': 'failed', 'reason': 'unknown metric: ' + ', '.join(unknown)}
    result, reference = _prepare(result), _prepare(reference)
    if (result.width, result.height, result.num_frames) != (reference.width, reference.height, reference.num_frames):
        return {'status': 'skipped', 'reason': 'the filter changes the size or the number of frames'}
    result, reference = common_format(result, reference)
    if crop and any(crop):
        left, top, right, bottom = [int(c) + int(c) % 2 for c in crop]
        if left + right >= result.width or top + bottom >= result.height:
            return {'status': 'skipped', 'reason': 'the crop leaves no picture'}
        result = core.std.Crop(result, left, right, top, bottom)
        reference = core.std.Crop(reference, left, right, top, bottom)
    frames = [int(n) for n in frames if 0 <= int(n) < result.num_frames]
    if not frames:
        return {'status': 'skipped', 'reason': 'no frames'}
    found: Dict[str, Any] = {'status': 'ok', 'frames': len(frames)}
    notes: List[str] = []
    if 'ssimulacra2' in wanted:
        guard = quality_guard(result, reference, frames)
        if guard.get('status') == 'ok':
            found['ssimulacra2'], found['ssimulacra2Minimum'] = guard['ssimulacra2'], guard['minimum']
        else:
            notes.append('ssimulacra2: ' + guard.get('reason', guard.get('status', '')))
    after_full, before_full = _raw(result), _raw(reference)
    after, before = _splice(after_full, frames), _splice(before_full, frames)
    smooth = core.std.Sobel(core.std.BoxBlur(before, hradius=1, vradius=1))
    textured = core.std.Expr(smooth, 'x %g > 1 0 ?' % TEXTURED_EDGE)
    flat = core.std.Expr(smooth, 'x %g < 1 0 ?' % FLAT_EDGE)
    stats: List[Tuple[vs.VideoNode, List[str]]] = []
    if 'detail' in wanted:
        stats += _masked(core.std.Sobel(after), textured, 'Da') + _masked(core.std.Sobel(before), textured, 'Db')
    if 'fine' in wanted:
        for clip, key in ((after, 'Fa'), (before, 'Fb')):
            stats += _masked(core.std.Expr([clip, core.std.BoxBlur(clip, hradius=1, vradius=1)], 'x y - abs'), textured, key)
    if 'flat' in wanted or 'textured' in wanted:
        change = core.std.Expr([after, before], 'x y - abs')
        stats += _masked(change, flat, 'Cf') + _masked(change, textured, 'Ct')
    if 'temporal' in wanted:
        previous = _prev(before_full)
        static = core.std.Expr([core.std.BoxBlur(before_full, hradius=2, vradius=2), core.std.BoxBlur(previous, hradius=2, vradius=2)],
                               'x y - abs %g < 1 0 ?' % _unit(1.5, reference))
        static = _splice(static, frames)
        stats += _masked(core.std.Expr([after, _splice(_prev(after_full), frames)], 'x y - abs'), static, 'Ta')
        stats += _masked(core.std.Expr([before, _splice(previous, frames)], 'x y - abs'), static, 'Tb')
    if 'shift' in wanted:
        stats += [(core.std.PlaneStats(after, prop='Ma'), ['MaAverage']), (core.std.PlaneStats(before, prop='Mb'), ['MbAverage'])]
    if 'flicker' in wanted:
        for key, clip in (('Lp', _prev(after_full)), ('Lc', after_full), ('Ln', _next(after_full))):
            stats.append((core.std.PlaneStats(_splice(clip, frames), prop=key), [key + 'Average']))
    if 'collateral' in wanted and _has('mv', 'Super'):
        near = core.std.Maximum(core.std.Maximum(core.std.Maximum(_compensated_specks(_gray8(before_full)))))
        away = core.std.Expr(_splice(near, frames), 'x 0 = 1 0 ?', format=before.format.id)
        stats += _masked(core.std.Expr([after, before], 'x y - abs'), away, 'Ka')
    elif 'collateral' in wanted:
        notes.append('collateral: missing plugin mvtools')
    if 'overshoot' in wanted:
        highest = core.std.Maximum(core.std.Maximum(before))
        lowest = core.std.Minimum(core.std.Minimum(before))
        stats += _masked(core.std.Expr([after, highest, lowest], 'x y - 0 max z x - 0 max +'), textured, 'Oa')
    chroma = reference.format.color_family == vs.YUV and ('chromaDetail' in wanted or 'chromaChange' in wanted)
    for plane, key in ((1, 'u'), (2, 'v')) if chroma else ():
        c_after, c_before = _splice(_raw(result, plane), frames), _splice(_raw(reference, plane), frames)
        c_edges = core.std.Expr(core.std.Sobel(core.std.BoxBlur(c_before, hradius=1, vradius=1)), 'x %g > 1 0 ?' % CHROMA_EDGE)
        stats += _masked(core.std.Sobel(c_after), c_edges, 'Ea' + key) + _masked(core.std.Sobel(c_before), c_edges, 'Eb' + key)
        stats.append((core.std.PlaneStats(core.std.Expr([c_after, c_before], 'x y - abs'), prop='X' + key), ['X%sAverage' % key]))
    values = [v for v in _collect(len(frames), stats) if v] if stats else []
    if stats and not values:
        return {'status': 'failed', 'reason': 'no decodable frame'}

    def changed(key: str) -> Optional[float]:
        got = [m for m in (_mean(v, key) for v in values) if m is not None]
        return round(statistics.median(got) * 255, 3) if got else None

    if 'detail' in wanted:
        found['detail'] = _ratio(values, 'Da', 'Db')
    if 'fine' in wanted:
        found['fine'] = _ratio(values, 'Fa', 'Fb')
    if 'collateral' in wanted and _has('mv', 'Super'):
        found['collateral'] = changed('Ka')
    if 'flat' in wanted:
        found['flat'] = changed('Cf')
    if 'textured' in wanted:
        found['textured'] = changed('Ct')
    if 'temporal' in wanted:
        found['temporal'] = _ratio(values, 'Ta', 'Tb')
    if 'overshoot' in wanted:
        found['overshoot'] = changed('Oa')
    if 'flicker' in wanted:
        found['flicker'] = round(statistics.mean(abs(v['LcAverage'] - (v['LpAverage'] + v['LnAverage']) / 2) for v in values) * 255, 3)
    if 'shift' in wanted:
        found['shift'] = round(statistics.median([abs(v['MaAverage'] - v['MbAverage']) for v in values]) * 255, 3)
    if chroma and 'chromaDetail' in wanted:
        kept = [r for r in (_ratio(values, 'Ea' + key, 'Eb' + key) for key in 'uv') if r is not None]
        found['chromaDetail'] = min(kept) if kept else None
    if chroma and 'chromaChange' in wanted:
        found['chromaChange'] = round(max(statistics.median([v['X%sAverage' % key] for v in values]) for key in 'uv') * 255, 3)
    if 'blockStep' in wanted:
        if not _has('akarin', 'Expr'):
            notes.append('blockStep: missing plugin: akarin')
        else:
            offsets = dict(offset) if offset else scan_blocking(reference, frames=frames).get('offset') or {'h': 0, 'v': 0}
            found.update(_block_step(after, before, _unit(3, reference), offsets))
            found['blockOffset'] = offsets
    if notes:
        found['notes'] = notes
    return found


# ---------------------------------------------------------------- command line

def _emit(message: Dict[str, Any]) -> None:
    print(PREFIX + json.dumps(message), flush=True)


def main(argv: List[str]) -> int:
    started = time.perf_counter()
    try:
        if len(argv) < 3:
            raise DetectError('usage: detectissues.py <script.vpy> <request.json>')
        with open(argv[2], 'r', encoding='utf-8') as handle:
            request: Dict[str, Any] = json.load(handle)
        runpy.run_path(argv[1], run_name='__vapoursynth__')
        outputs = vs.get_outputs()
        index = int(request.get('output', 0))
        if index not in outputs:
            raise DetectError('the script sets no output %d' % index)
        node = getattr(outputs[index], 'clip', outputs[index])
        if not isinstance(node, vs.VideoNode) or node.format is None:
            raise DetectError('output %d is no video clip with a fixed format' % index)
        _emit({'type': 'loaded', 'version': VERSION, 'width': node.width, 'height': node.height,
               'format': node.format.name, 'frames': node.num_frames, 'fpsNum': node.fps.numerator,
               'fpsDen': node.fps.denominator, 'limited': _limited(node), 'hdr': _hdr(node)})
        last = [0.0]

        def progress(phase: str, done: int, total: int) -> None:
            now = time.perf_counter()
            if now - last[0] >= PROGRESS_INTERVAL or done >= total:
                last[0] = now
                _emit({'type': 'progress', 'phase': phase, 'done': done, 'total': total})

        frames = request.get('frames')
        if frames:
            frames = _scaled(frames, int(request.get('sourceFrames', 0) or 0), node.num_frames)
        measured = node
        reference_index = int(request.get('referenceOutput', 1))
        if request.get('metrics') and reference_index in outputs:
            # the checks measure the result in the reference's format too, so that their values compare with those of the reference
            reference = _prepare(getattr(outputs[reference_index], 'clip', outputs[reference_index]))
            if (node.width, node.height) == (reference.width, reference.height):
                measured = common_format(_prepare(node), reference)[0]
        result = detect_issues(measured, checks=request.get('checks'), frames=frames,
                               samples=int(request.get('samples', 120)), skip=float(request.get('skip', 0.03)),
                               crop=request.get('crop'), seams=request.get('seams') or (),
                               scantype=request.get('scantype'), filtered=bool(request.get('filtered', False)),
                               params=request.get('params'), progress=progress,
                               emit=lambda r: _emit({'type': 'check', 'result': r}))
        if request.get('guard'):
            original_index = int(request.get('guardOutput', 1))
            result_index = int(request.get('guardResult', index))
            if original_index in outputs and result_index in outputs:
                original = getattr(outputs[original_index], 'clip', outputs[original_index])
                compared = getattr(outputs[result_index], 'clip', outputs[result_index])
                guard_frames = _scaled(frames or sample_frames(node, 30), node.num_frames, compared.num_frames)
                _emit({'type': 'guard', 'guard': quality_guard(compared, original, guard_frames, request.get('metricsCrop'))})
            else:
                _emit({'type': 'guard', 'guard': {'status': 'skipped', 'reason': 'the script sets no output %d' % original_index}})
        if request.get('metrics'):
            wanted = request['metrics'] if isinstance(request['metrics'], list) else None
            if reference_index in outputs:
                reference = getattr(outputs[reference_index], 'clip', outputs[reference_index])
                _emit({'type': 'metrics', 'metrics': tune_metrics(node, reference, frames or sample_frames(node, 24), wanted,
                                                                    request.get('blockOffset'), request.get('metricsCrop'))})
            else:
                _emit({'type': 'metrics', 'metrics': {'status': 'skipped', 'reason': 'the script sets no output %d' % reference_index}})
        _emit({'type': 'done', 'crop': result['crop'], 'samples': result['samples'],
               'seconds': round(time.perf_counter() - started, 2)})
        return 0
    except BaseException as error:
        text = str(error).strip().splitlines()
        _emit({'type': 'failed', 'reason': text[-1] if text else type(error).__name__})
        return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
