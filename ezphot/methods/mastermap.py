"""
Master frames from a master map: a JSON table (format 'master_selection v1') that gives each telescope unit, for every
night, one master bias, one master dark ('dark_100s') and one master flat per filter, plus the intervals in which frames
are not processed ('excluded', including 'waiting: ...' ones). Times are UTC; an interval includes its start and excludes
its end; edges are at 16:00 UTC, so a frame is placed directly by its DATE-OBS.

ImageMethod.correct_bdf / correct_bias / correct_dark / correct_flat / get_masterframe, the propagated error maps and
Preprocess.generate_masterframe take the masters they are not given from the map: config CALIBDATA_MASTERMAP, or the
master_map= argument. Masters and the map are only read.

    read_master_map(path)        -> (map, md5)          parsed once per file state
    lookup(map, unit, date_obs, filt, gain, xbinning, ccd_temp, cam_id, kinds, check_files)
                                 -> result dict         pure: status 'ok' | 'excluded' | 'waiting' | 'error'
    lookup_inputs(target_img)    -> lookup arguments read from the image header
    masters_from_map(target_img, kinds, master_map, arg_names, map_arg)
                                 -> ({kind: MasterImage}, header cards); MasterMapError unless 'ok'
"""
import hashlib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

KINDS = ('bias', 'dark', 'flat')
MAP_FORMAT = 'master_selection v1'
# Header cards of a map lookup (Preprocess.correct_bdf drops the ones its run does not write)
MASTERMAP_CARDS = ('MMAPFILE', 'MMAPMD5', 'BIASDAYS', 'DARKDAYS', 'FLATDAYS', 'DARKFLAG', 'FLATFLAG', 'MCAMERA')
_DIRECT_ARGS = dict(bias = 'bias_image', dark = 'dark_image', flat = 'flat_image')

# Parsed master maps: {path: ((inode, size, mtime_ns), map, md5)}
_MAP_CACHE = {}


class MasterMapError(ValueError):
    """The master map gives no masters for this frame.

    status : 'excluded' (the map does not process it), 'waiting' (not decided yet; process again after the map is
        updated) or 'error' (a master file changed or is missing, or the header CAM_ID differs from the map's camera).
    reasons : list of the map's reasons.
    kind : master type(s) asked for that the map did not give: 'bias', 'dark', 'flat', or several joined by '/'
        when a frame rule stops all of them.
    str(e) = '<status>: <reasons joined by "; ">' followed by the map file and, when the caller takes masters directly,
    the argument(s) to pass them.
    """

    def __init__(self, status, reasons, kind, hint = ''):
        self.status = status
        self.reasons = list(reasons)
        self.kind = kind
        self.hint = hint
        super().__init__(f"{status}: {'; '.join(self.reasons)}" + (f" ({hint})" if hint else ''))

    def __reduce__(self):
        # picklable across process pools (the default would call __init__ with the message only)
        return (type(self), (self.status, self.reasons, self.kind, self.hint))


def read_master_map(path):
    """(map, md5) of the master map JSON at path.

    Parsed once per file state (inode, size, mtime_ns taken before the read): the map is rewritten in place when it is
    updated, so a changed file is read again on the next call. md5 is that of the bytes parsed. The map is shared by
    the callers of this process: do not modify it. ValueError when its 'format' is not 'master_selection v1'.
    """
    path = str(path)
    st = os.stat(path)
    stamp = (st.st_ino, st.st_size, st.st_mtime_ns)
    cached = _MAP_CACHE.get(path)
    if cached is None or cached[0] != stamp:
        raw = Path(path).read_bytes()
        J = json.loads(raw)
        if J.get('format') != MAP_FORMAT:
            raise ValueError(f"{path}: master map format {J.get('format')!r}, expected {MAP_FORMAT!r}")
        cached = (stamp, J, hashlib.md5(raw).hexdigest())
        _MAP_CACHE[path] = cached
    return cached[1], cached[2]


def _group(groups, t):
    for g in groups:
        if (g['start'] is None or g['start'] <= t) and (g['end'] is None or t < g['end']):
            return g
    return None


def _concerns(entry, kinds):
    """Whether an excluded interval stops a lookup of these kinds: by its 'kind' when it has one ('all' always, 'flat'
    only when a flat is asked for); without a kind, one with a filter (a flat-list rule) only when a flat is asked for,
    one without a filter always."""
    kind = entry.get('kind')
    if kind is None:
        return entry['filter'] is None or 'flat' in kinds
    return kind == 'all' or kind in kinds


def _kinds(kinds):
    """kinds lower-cased in the order of KINDS; ValueError when empty or not among KINDS."""
    asked = {str(k).lower() for k in kinds}
    if not asked or not asked <= set(KINDS):
        raise ValueError(f"kinds must be among {KINDS}, got {kinds!r}")
    return tuple(k for k in KINDS if k in asked)


def lookup(master_map: dict,
           unit: str,
           date_obs: str,
           filt: str,
           gain: float,
           xbinning: int,
           ccd_temp: float,
           cam_id: int = None,
           kinds: tuple = KINDS,
           check_files: bool = True):
    """
    Masters of one frame in the master map (no image is opened).

    With all three kinds this gives the result of the map's reference lookup. With fewer kinds only the rules of those
    kinds apply: the flat list of the filter and the excluded intervals of kind 'flat' (without a kind: those with a
    filter) only when a flat is asked for; the frame rules (GAIN 2750 1x1, CCD-TEMP -10 +- 2 C) and the other excluded
    intervals always.

    Parameters
    ----------
    master_map : dict
        The parsed map (read_master_map).
    unit : str
        Header TELESCOP (ezphot telname), e.g. '7DT08'.
    date_obs : str
        Header DATE-OBS in UTC; the first 19 characters 'YYYY-MM-DDTHH:MM:SS' are compared with the map's times.
    filt, gain, xbinning, ccd_temp : header FILTER, GAIN, XBINNING, CCD-TEMP (ccd_temp None = missing).
    cam_id : int, optional
        Header CAM_ID; when given it must equal the map's camera (C<id>), else status 'error'.
    kinds : tuple
        Master types to find, among 'bias', 'dark', 'flat' (case-insensitive; ValueError when empty or unknown).
    check_files : bool
        Compare each master file's size and mtime_ns with the map ('error' when they differ or the file is missing).

    Returns
    -------
    result : dict
        status 'ok': night (frame night = date of DATE-OBS - 16 h) and, per kind asked for, dict(path, days = master
        night - frame night, flag, camera). Otherwise status, reasons and night; a failure of one kind also has 'kind'.
    """
    kinds = _kinds(kinds)
    J = master_map
    t = str(date_obs)[:19]
    night = (datetime.fromisoformat(t) - timedelta(hours = 16)).strftime('%Y-%m-%d')
    U = J['units'].get(unit)
    if U is None:
        return dict(status = 'excluded', reasons = ['telescope not in the map'], night = night)
    why = []
    if not (gain == 2750 and xbinning == 1):
        why.append('not GAIN 2750 1x1')
    if ccd_temp is None or abs(float(ccd_temp) + 10) > 2:
        why.append('frame sensor not -10 +- 2 C')
    if 'flat' in kinds and filt not in U['flat']:
        why.append('no flat list')
    ex = [e for e in J['excluded'] if e['unit'] == unit and e['filter'] in (None, filt)
          and (e['start'] is None or e['start'] <= t) and (e['end'] is None or t < e['end']) and _concerns(e, kinds)]
    why += [e['reason'] for e in ex if not e['reason'].startswith('waiting')]
    if why:
        return dict(status = 'excluded', reasons = why, night = night)
    wait = [e['reason'] for e in ex if e['reason'].startswith('waiting')]
    if wait:
        return dict(status = 'waiting', reasons = wait, night = night)
    out = dict(status = 'ok', night = night)
    for kind in KINDS:
        if kind not in kinds:
            continue
        groups = U['bias'] if kind == 'bias' else U['dark_100s'] if kind == 'dark' else U['flat'][filt]
        g = _group(groups, t)
        if g is None or g['path'] is None:              # not in a consistent map (such intervals are excluded)
            return dict(status = 'excluded', reasons = [f'no {kind} in the map'], night = night, kind = kind)
        if check_files:
            try:
                st = os.stat(g['path'])
            except FileNotFoundError:
                return dict(status = 'error', reasons = [f'{kind} master file missing: {g["path"]}'], night = night, kind = kind)
            if (st.st_size, st.st_mtime_ns) != (g['size'], g['mtime_ns']):
                return dict(status = 'error', reasons = [f'{kind} master changed after the map was built: {g["path"]}'], night = night, kind = kind)
        if cam_id is not None and f'C{int(cam_id)}' != g['camera']:
            return dict(status = 'error', reasons = [f'header CAM_ID {cam_id} differs from the {kind} camera {g["camera"]}'], night = night, kind = kind)
        days = (datetime.fromisoformat(g['master_night']) - datetime.fromisoformat(night)).days
        out[kind] = dict(path = g['path'], days = days, flag = g.get('flag', ''), camera = g['camera'])
    return out


def lookup_inputs(target_img):
    """lookup arguments of an image, read as the ezphot image attributes read the header: unit = telname (TELESCOP),
    date_obs = obsdate (Time(DATE-OBS).isot; ValueError when the header has no DATE-OBS, so that the time is never
    taken from JD, MJD or the file name), filt = filter, gain, xbinning = binning (BINNING / XBINNING),
    ccd_temp = ccdtemp (CCDTEMP / CCD-TEMP), cam_id = int(CAM_ID) (None when missing or not a number, as in the
    linearity step of Preprocess.correct_bdf)."""
    header = target_img.header
    if 'DATE-OBS' not in header:
        raise ValueError(f"{target_img.path}: no DATE-OBS in the header (the master map is looked up by DATE-OBS); "
                         f"pass the masters directly")
    try:
        cam_id = int(str(header['CAM_ID']).strip())
    except (KeyError, ValueError):
        cam_id = None
    return dict(unit = target_img.telname, date_obs = target_img.obsdate, filt = target_img.filter,
                gain = target_img.gain, xbinning = target_img.binning, ccd_temp = target_img.ccdtemp, cam_id = cam_id)


def masters_from_map(target_img, kinds: tuple = KINDS, master_map = None, arg_names: dict = None, map_arg: bool = True):
    """
    Masters of an image from the master map, found before any image data is read.

    Parameters
    ----------
    target_img : ScienceImage or CalibrationImage
        The image (only its header is read).
    kinds : tuple
        Master types to find, among 'bias', 'dark', 'flat' (case-insensitive; checked by lookup).
    master_map : str or Path, optional
        The map JSON. None = config CALIBDATA_MASTERMAP (ValueError when the key is not set).
    arg_names : dict, optional
        {kind: argument name} by which the caller takes a master directly, named in the error messages
        (None = bias_image, dark_image, flat_image; {} = the caller takes no master).
    map_arg : bool
        Whether the caller takes master_map= (named in the message when the config key is not set).

    Returns
    -------
    images : dict
        {kind: MasterImage} opened at the map's absolute 'path' (header only).
    cards : dict
        Header cards: MMAPFILE (map file name), MMAPMD5 (md5 of the map read), <KIND>DAYS (master night - frame night),
        DARKFLAG / FLATFLAG (the map's flag, '' if none), MCAMERA (the map's camera, e.g. 'C31091').

    Raises
    ------
    MasterMapError
        Status not 'ok'.
    """
    from ezphot.imageobjects import MasterImage
    names = _DIRECT_ARGS if arg_names is None else arg_names
    if master_map is None:
        master_map = target_img.config.get('CALIBDATA_MASTERMAP')
        if not master_map:
            ways = [f"set CALIBDATA_MASTERMAP in {Path(target_img.path_config_global) / 'calibdata.config'}"]
            if map_arg:
                ways.append("pass master_map=<path>")
            direct = [names[k] + '=' for k in _kinds(kinds) if k in names]
            if direct:
                ways.append(f"pass the masters ({', '.join(direct)})")
            raise ValueError("No master map: " + ' or '.join(ways))
    table, md5 = read_master_map(master_map)
    result = lookup(table, **lookup_inputs(target_img), kinds = kinds)
    kinds = _kinds(kinds)   # as lookup read them
    if result['status'] != 'ok':
        failed = (result['kind'],) if 'kind' in result else kinds
        hint = f"{'/'.join(kinds)} from the master map {Path(master_map).name}"
        direct = [names[k] + '=' for k in failed if k in names]
        if direct:
            hint += f"; pass {', '.join(direct)} to use other masters"
        raise MasterMapError(result['status'], result['reasons'], '/'.join(failed), hint)
    images = {k: MasterImage(result[k]['path']) for k in kinds}
    cards = dict(MMAPFILE = Path(master_map).name, MMAPMD5 = md5, MCAMERA = result[kinds[0]]['camera'])
    for k in kinds:
        cards[f'{k.upper()}DAYS'] = result[k]['days']
        if k != 'bias':
            cards[f'{k.upper()}FLAG'] = result[k]['flag']
    return images, cards
