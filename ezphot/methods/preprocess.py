

#%%
import inspect
import hashlib
import re
from pathlib import Path
from typing import List, Union
from functools import reduce
import gc

import numpy as np
import astropy.units as u
from astropy.time import Time
from astropy.io import ascii
from tqdm import tqdm
import ccdproc
from ccdproc import CCDData

from ezphot.helper import Helper
from ezphot.imageobjects import ScienceImage, CalibrationImage, MasterImage
from ezphot.methods import Stack
from ezphot.methods.mastermap import MASTERMAP_CARDS, masters_from_map

# 7DT linearity function r(L) per camera (CAM_ID), r = recorded / linear signal at the level L = raw - bias [ADU]:
# package copy of the final smoothed table (cam, logL = log10 L 0.0..4.6 step 0.1, r, ...; measured at GAIN 2750, 1x1).
# Read and sha256-checked once per process (_linearity_table); used by correct_bdf with linearity = 'calibration'.
_LINEARITY_PATH = Path(__file__).resolve().parent / 'data' / 'linearity_function_FINAL_smooth.csv'
_LINEARITY_SHA256 = 'e065e390f75ff30c8dcadb4c674b81daa2e8bf97a5e3bbca0ce5ea26b4d4c9e6'
_LINEARITY_CACHE = None

# LAST linearity function (one for every camera; used by correct_bdf with linearity = 'last'): package copy of the digitised Fig. 12 of
# Ofek et al. 2023 (adu_dark_subtracted = L [ADU], correction_factor = r), unchanged. Read, sha256-checked,
# smoothed, continued and normalised once per process (_last_function).
_LAST_PATH = Path(__file__).resolve().parent / 'data' / 'last_fig12_digitized.csv'
_LAST_SHA256 = 'bcaab4b3b25b5c8ce9d98d0b34ade1d405a6bfdea58cd255b587a0610a260c7f'
_LAST_CACHE = None

# Common 7DT linearity function (one function for the cameras in _COMMON_CAMERAS; the correct_bdf default): package copy of
# the 2026-12-28 table (logL = log10 L 0.00..4.80 step 0.02 ascending, L_adu, r, r_err, basis; GAIN 2750, 1x1), unchanged.
# Read and sha256-checked once per process (_common_function); used as it is (no smoothing, continuation or normalisation).
_COMMON_PATH = Path(__file__).resolve().parent / 'data' / 'linearity_function_7DT_20261228.csv'
_COMMON_SHA256 = '7ba2162c46bd437f781ef960b180163f7522675ef575ed7f8ea9b30141fb38b3'
_COMMON_CACHE = None
# Cameras (CAM_ID) the common function is applied to (the scope it was delivered for); other cameras are not corrected
_COMMON_CAMERAS = frozenset({31090, 31091, 31093, 31102, 31116, 31145, 31164, 31165,
                             31166, 31167, 31204, 31232, 31234, 31235, 31241, 31243})


def _linearity_table():
    """{camera ID: (log10 L, r)} of the package linearity table. ValueError if its sha256 is not the expected one."""
    global _LINEARITY_CACHE
    if _LINEARITY_CACHE is None:
        content = _LINEARITY_PATH.read_bytes()
        sha256 = hashlib.sha256(content).hexdigest()
        if sha256 != _LINEARITY_SHA256:
            raise ValueError(f"Linearity table {_LINEARITY_PATH} has sha256 {sha256}, expected {_LINEARITY_SHA256}")
        tbl = ascii.read(content.decode(), format='csv')
        cams = np.asarray(tbl['cam'], dtype=int)
        logL = np.asarray(tbl['logL'], dtype=float)
        r = np.asarray(tbl['r'], dtype=float)
        table = {}
        for cam in np.unique(cams):
            order = np.argsort(logL[cams == cam])
            table[int(cam)] = (logL[cams == cam][order], r[cams == cam][order])
        _LINEARITY_CACHE = table
    return _LINEARITY_CACHE


def _last_function():
    """(log10 L, r, slope) of the LAST function. ValueError if the sha256 of its points is not the expected one.

    The digitised points in file order (ascending L; points of equal L stay in file order), smoothed by a Savitzky-Golay
    filter of order 1 and length 5 (a straight line through the 5 points around each point, by point index; the first and
    last two points use the 5 points at that end). slope = d r / d log10 L of the first two smoothed points, to continue the
    function below the first point (25.7 ADU); above the last point it is held. r and slope are divided by the mean of r
    over 30 log-spaced levels 1000-5000 ADU (a constant factor, absorbed by the ZP).
    """
    global _LAST_CACHE
    if _LAST_CACHE is None:
        content = _LAST_PATH.read_bytes()
        sha256 = hashlib.sha256(content).hexdigest()
        if sha256 != _LAST_SHA256:
            raise ValueError(f"LAST linearity points {_LAST_PATH} have sha256 {sha256}, expected {_LAST_SHA256}")
        tbl = ascii.read(content.decode(), format='csv')
        L = np.asarray(tbl['adu_dark_subtracted'], dtype=float)
        c = np.asarray(tbl['correction_factor'], dtype=float)
        order = np.argsort(L, kind='stable')
        L, c = L[order], c[order]
        smooth = np.empty(len(c))
        for i in range(len(c)):
            j0 = min(max(i - 2, 0), len(c) - 5)
            smooth[i] = np.polyval(np.polyfit(np.arange(j0, j0 + 5) - i, c[j0:j0 + 5], 1), 0.0)
        logL = np.log10(L)
        slope = (smooth[1] - smooth[0]) / (logL[1] - logL[0])
        norm = float(np.mean(np.interp(np.log10(np.geomspace(1000, 5000, 30)), logL, smooth)))
        _LAST_CACHE = (logL, smooth / norm, slope / norm)
    return _LAST_CACHE


def _common_function():
    """(log10 L, r) of the common 7DT function: the logL and r columns of its table in file order (ascending log10 L;
    r_err, empty from 3162 ADU up, is not read). ValueError if the sha256 of the table is not the expected one."""
    global _COMMON_CACHE
    if _COMMON_CACHE is None:
        content = _COMMON_PATH.read_bytes()
        sha256 = hashlib.sha256(content).hexdigest()
        if sha256 != _COMMON_SHA256:
            raise ValueError(f"Common linearity table {_COMMON_PATH} has sha256 {sha256}, expected {_COMMON_SHA256}")
        tbl = ascii.read(content.decode(), format='csv')
        _COMMON_CACHE = (np.asarray(tbl['logL'], dtype=float), np.asarray(tbl['r'], dtype=float))
    return _COMMON_CACHE


def _linearity_ratio(L, logL, r, slope: float = None, nrows: int = 512):
    """r(L) as float32: interpolated in log10 L, L < 1 ADU -> 1 ADU, end values beyond the table, NaN stays NaN.
    With slope: below the first point a straight line in log10 L of that slope through the first point (instead of its value).
    In blocks of nrows rows (np.interp returns float64: no full-size float64 array)."""
    ratio = np.empty(L.shape, dtype=np.float32)
    for i in range(0, L.shape[0], nrows):
        x = np.log10(np.maximum(L[i:i + nrows], 1.0))
        block = np.interp(x, logL, r)
        if slope is not None:
            below = x < logL[0]   # False for NaN
            block[below] = r[0] + slope * (x[below] - logL[0])
        ratio[i:i + nrows] = block
    return ratio


#%%
class Preprocess:
    """
    Preprocess the image.
    
    This class provides methods 
    
    1. Get master frame from the image.
    
    2. Correct bias, dark, and flat.
    
    3. Correct bias and dark.
    
    4. Correct flat.
    
    """
    
    def __init__(self):
        self.helper = Helper()

    def __repr__(self):
        return f"Method class: {self.__class__.__name__}\n For help, use 'help(self)' or `self.help()`."

    def help(self):
        # Get all public methods from the class, excluding `help`
        methods = [
            (name, obj)
            for name, obj in inspect.getmembers(self.__class__, inspect.isfunction)
            if not name.startswith("_") and name != "help"
        ]

        # Build plain text list with parameters
        lines = []
        for name, func in methods:
            sig = inspect.signature(func)
            params = [str(p) for p in sig.parameters.values() if p.name != "self"]
            sig_str = f"({', '.join(params)})" if params else "()"
            lines.append(f"- {name}{sig_str}")

        # Final plain text output
        help_text = ""
        self.helper.print(f"Help for {self.__class__.__name__}\n{help_text}\nPublic methods:\n" + "\n".join(lines), True)

    def get_masterframe_from_image(self,
                                   target_img: ScienceImage or CalibrationImage,
                                   imagetyp: str = 'BIAS',
                                   *,
                                   master_map: Union[str, Path] = None):
        """
        Get master frame from the image.
        
        The master is taken from the master map (ezphot.methods.mastermap), by the image header
        (TELESCOP, DATE-OBS, FILTER, GAIN, XBINNING, CCD-TEMP, CAM_ID).
        
        Parameters
        ----------
        target_img : ScienceImage or CalibrationImage
            The target image to get the master frame from.
        imagetyp : str, optional
            The type of master frame: BIAS, DARK or FLAT (case-insensitive).
        master_map : str or Path, optional
            The master map JSON. None = config CALIBDATA_MASTERMAP.
            
        Returns
        -------
        master_img : MasterImage
            The master frame image (header loaded).

        Raises
        ------
        MasterMapError
            The map gives no master of this type for the image (status 'excluded', 'waiting' or 'error').
        """
        if not target_img.is_header_loaded:
            target_img.header
        kind = imagetyp.lower()
        images, _ = masters_from_map(target_img, kinds = (kind,), master_map = master_map, arg_names = {})
        return images[kind]

    def correct_bdf(self, 
                    target_img: ScienceImage, 
                    bias_image: Union[CalibrationImage, MasterImage], 
                    dark_image: Union[CalibrationImage, MasterImage], 
                    flat_image: Union[CalibrationImage, MasterImage],
                    save : bool = False,
                    verbose: bool = True,
                    linearity: Union[bool, str] = True,
                    master_cards: dict = None,
                    **kwargs
                    ):
        """
        Correct bias, dark, and flat.
        
        Parameters
        ----------
        target_img : ScienceImage
            The target image to correct bias, dark, and flat.
        bias_image : CalibrationImage or MasterImage
            The bias image to correct bias, dark, and flat.
        dark_image : CalibrationImage or MasterImage
            The dark image to correct bias, dark, and flat.
        flat_image : CalibrationImage or MasterImage
            The flat image to correct bias, dark, and flat.
        save : bool, optional
            Whether to save the corrected image.
        linearity : bool or str, optional
            7DT linearity correction: True or 'common' (default) = the common 7DT function, 'last' = the LAST function,
            'calibration' = the per-camera table, False = off; any other value raises ValueError. Between the dark
            subtraction and the flat division the image is divided by r(L), L = raw - bias per pixel [ADU] (dark included,
            before the flat), so the result is the uncorrected image / r(L). Applied only to 7DT frames with GAIN 2750 and binning 1.
            'common': one function for the cameras 31090, 31091, 31093, 31102, 31116, 31145, 31164, 31165, 31166, 31167,
            31204, 31232, 31234, 31235, 31241, 31243, the table ezphot/methods/data/linearity_function_7DT_20261228.csv as
            it is (log10 L 0-4.8, step 0.02), interpolated in log10 L, L < 1 ADU -> 1 ADU, held above its last point
            (63 096 ADU); frames of other cameras or without a camera ID are not corrected.
            'last': one function for every camera, ezphot/methods/data/last_fig12_digitized.csv (digitised Fig. 12 of
            Ofek et al. 2023) smoothed (Savitzky-Golay order 1, length 5), interpolated in log10 L, below its first point
            (25.7 ADU) continued with the slope of its first two smoothed points, held above its last point, L < 1 ADU -> 1 ADU,
            normalised to mean 1 over 1000-5000 ADU; applied with or without a camera ID.
            'calibration': the function of the camera from the package table
            ezphot/methods/data/linearity_function_FINAL_smooth.csv; only cameras in the table.
            Camera = the raw header CAM_ID, else the _C<id> of the bias file name (if both exist and differ, CAM_ID with a warning).
            Other frames, or False, give the same image as without it. A frame whose header has LINCOR = T is not corrected again.
            Header: LINCOR (applied), LINCAM (camera, when found), LINSRC ('CAM_ID' or 'BIASPATH'), LINBCAM (bias-name camera,
            only when it differs from CAM_ID), LINFUNC ('common', 'last' or 'calibration', applied only), LINTAB (sha256 of the function's
            file, applied only), LINWHY (reason, not applied only).
        master_cards : dict, optional
            Header cards of the master-map lookup of the masters not passed directly (mastermap.masters_from_map, as
            ImageMethod.correct_bdf does): MMAPFILE, MMAPMD5, <KIND>DAYS, DARKFLAG / FLATFLAG, MCAMERA. None = every master
            was passed directly: MMAPFILE and MMAPMD5 empty. Map cards of an earlier run that this run does not write are removed.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        calib_image : ScienceImage
            The corrected image.
        """
        #     target_img.logger.warning(f"BIAS correction already applied to {target_img.path}. BIAS correction is not applied.")
        #     raise RuntimeError(f"BIAS correction already applied to {target_img.path}")
        #     target_img.logger.warning(f"DARK correction already applied to {target_img.path}. BIAS correction is not applied.")
        #     raise RuntimeError(f"DARK correction already applied to {target_img.path}")
        #     target_img.logger.warning(f"FLAT correction already applied to {target_img.path}. BIAS correction is not applied.")
        #     raise RuntimeError(f"FLAT correction already applied to {target_img.path}")

        # Convert input images to CCDData
        if target_img.data is None:
            target_img.load_data()
        if bias_image.data is None:
            bias_image.load_data()
        if dark_image.data is None:
            dark_image.load_data()
        if flat_image.data is None:
            flat_image.load_data()
        sci_ccddata = ccdproc.CCDData(data = target_img.data, meta = target_img.header, unit = 'adu')
        bias_ccddata = ccdproc.CCDData(data = bias_image.data, meta = bias_image.header, unit = 'adu')
        dark_ccddata = ccdproc.CCDData(data = dark_image.data, meta = dark_image.header, unit = 'adu')
        flat_ccddata = ccdproc.CCDData(data = flat_image.data, meta = flat_image.header, unit = 'adu')

        # 7DT linearity: (log10 L, r[, slope]) of the function or None, and its header cards (None = keep the cards of an earlier correction)
        linearity_xy, linearity_cards = self._linearity_setup(target_img = target_img, bias_image = bias_image, linearity = linearity)

        # Perform bias, dark, flat correction
        calib_data = self._correct_bdf(tgt_data = sci_ccddata, bias_data = bias_ccddata, dark_data = dark_ccddata, flat_data = flat_ccddata,
                                       linearity_xy = linearity_xy)

        # Determine data types and convert to selected data type
        tgt_dtype = target_img.data.dtype
        bias_dtype = bias_image.data.dtype
        dark_dtype = dark_image.data.dtype
        flat_dtype = flat_image.data.dtype
        selected_dtype = reduce(np.promote_types, [tgt_dtype, bias_dtype, dark_dtype, flat_dtype])
        calib_data.data = calib_data.data.astype(selected_dtype)
        
        # Add metadata
        update_header_kwargs = dict(
            BIASCOR = True,
            BCORTIME = Time.now().isot,
            BIASPATH = str(bias_image.path),
            DARKCOR = True, 
            DCORTIME = Time.now().isot,
            DARKPATH = str(dark_image.path),
            FLATCOR = True,
            FCORTIME = Time.now().isot,
            FLATPATH = str(flat_image.path),
        )
        # Master-map cards of this run only (MMAPFILE / MMAPMD5 empty when every master was passed directly)
        mastermap_cards = dict(MMAPFILE = '', MMAPMD5 = '') if master_cards is None else master_cards
        for key in MASTERMAP_CARDS:
            if key not in mastermap_cards and key in calib_data.header:
                del calib_data.header[key]
        update_header_kwargs.update(mastermap_cards)
        if linearity_cards is not None:
            # Only this run's linearity cards: drop the ones an earlier run left that this run does not write
            for key in ('LINCAM', 'LINSRC', 'LINBCAM', 'LINFUNC', 'LINTAB', 'LINWHY'):
                if key not in linearity_cards and key in calib_data.header:
                    del calib_data.header[key]
            update_header_kwargs.update(linearity_cards)
        
        
        calib_data.header.update(update_header_kwargs)

        # Create new image object
        calib_image = type(target_img)(path  = target_img.path, telinfo = target_img.telinfo, load = False)
        calib_image.savedir = getattr(target_img, '_savedir', None)  # keep a custom savedir (None = archive layout)
        
        calib_image.data = calib_data.data
        calib_image.header = calib_data.header
        # calib_image.logger.info(f"BIAS correction applied with {bias_image.savepath.savepath}")
        # calib_image.logger.info(f"DARK correction applied with {dark_image.savepath.savepath}")
        # calib_image.logger.info(f"FLAT correction applied with {flat_image.savepath.savepath}")
        # bias_image.logger.info(f"Used for BIAS correction: FILEPATH = {calib_image.savepath.savepath}")
        # dark_image.logger.info(f"Used for DARK correction: FILEPATH = {calib_image.savepath.savepath}")
        # flat_image.logger.info(f"Used for FLAT correction: FILEPATH = {calib_image.savepath.savepath}")
        if save:
            calib_image.write(verbose = verbose)
        return calib_image
    
    def _correct_bdf(self, tgt_data : CCDData, bias_data : CCDData, dark_data : CCDData, flat_data : CCDData, linearity_xy : tuple = None):
        bcalib_data = self._correct_bias(tgt_data = tgt_data, bias_data = bias_data)
        dbcalib_data = self._correct_dark(tgt_data = bcalib_data, dark_data = dark_data)
        if linearity_xy is not None:
            # Linearity: divide by r(L), L = raw - bias (= bcalib_data: dark included, before the flat). The flat division
            # is linear, so the result is the uncorrected image / r(L). In place on ccdproc's new result array (not the raw).
            dbcalib_data.data /= _linearity_ratio(bcalib_data.data, *linearity_xy)
        fdbcalib_data = self._correct_flat(tgt_data = dbcalib_data, flat_data = flat_data)
        return fdbcalib_data

    def _linearity_setup(self, target_img, bias_image, linearity: Union[bool, str]):
        """Linearity step of correct_bdf: ((log10 L, r) of the common function ('common') or of the camera ('calibration'),
        or (log10 L, r, slope) of the LAST function ('last'), or None) and the header cards. ValueError for a linearity
        that is not True, False, 'common', 'last' or 'calibration'.

        Cards None (nothing written) for a frame whose header already has LINCOR = T: it is not corrected again.
        Not applied: LINCOR = F and the reason in LINWHY. A warning only for 7DT GAIN 2750 1x1 frames that are not corrected
        ('common', 'calibration': no camera ID, camera not in the table) and for a CAM_ID that differs from the camera of the bias file name.
        """
        if isinstance(linearity, (bool, np.bool_)):
            function = 'common' if linearity else None
        elif isinstance(linearity, str) and linearity in ('common', 'last', 'calibration'):
            function = linearity
        else:
            raise ValueError(f"linearity must be True, False, 'common', 'last' or 'calibration', not {linearity!r}")
        name = target_img.path.name
        header = target_img.header
        if header.get('LINCOR') is True:
            if function is not None:
                # no LINFUNC: corrected before the LAST function existed, when the per-camera table was the only one
                earlier = header.get('LINFUNC') or ('calibration' if header.get('LINTAB') == _LINEARITY_SHA256
                                                    else f"LINTAB {header.get('LINTAB')}")
                print(f"[WARNING] {name}: linearity correction already applied (LINCOR = T, function {earlier}); not applied again")
            return None, None
        if function is None:
            return None, dict(LINCOR = False, LINWHY = 'off')
        if target_img.observatory != '7DT':
            return None, dict(LINCOR = False, LINWHY = 'not 7DT')
        gain, binning = target_img.gain, target_img.binning
        if gain != 2750:
            return None, dict(LINCOR = False, LINWHY = f'GAIN {gain} (table: 2750)')
        if binning != 1:
            return None, dict(LINCOR = False, LINWHY = f'binning {binning} (table: 1)')

        # Camera: raw header CAM_ID ('31204', padded; not in 2025 raw headers), else the _C<id> of the master bias file name
        # (masters have no CAM_ID). The master map checks CAM_ID against its camera, but a bias passed directly can be of another camera.
        try:
            cam_raw = int(str(header['CAM_ID']).strip())
        except (KeyError, ValueError):
            cam_raw = None
        bias_name = Path(bias_image.path).name
        match = re.search(r'_C(\d+)\.fits$', bias_name)
        cam_bias = int(match.group(1)) if match else None
        cam = cam_raw if cam_raw is not None else cam_bias
        if cam is None:
            if function in ('common', 'calibration'):
                print(f"[WARNING] {name}: no camera ID (no CAM_ID in the header, no _C<id> in {bias_name}); linearity correction not applied")
                return None, dict(LINCOR = False, LINWHY = 'no camera ID')
            cards = {}   # 'last' needs no camera
        else:
            cards = dict(LINCAM = cam, LINSRC = 'CAM_ID' if cam_raw is not None else 'BIASPATH')
        if cam_raw is not None and cam_bias is not None and cam_raw != cam_bias:
            if function == 'calibration':
                print(f"[WARNING] {name}: CAM_ID {cam_raw} differs from the camera {cam_bias} of the master bias {bias_name}; "
                      f"linearity function of {cam_raw} used")
            else:
                print(f"[WARNING] {name}: CAM_ID {cam_raw} differs from the camera {cam_bias} of the master bias {bias_name}")
            cards['LINBCAM'] = cam_bias
        if function == 'last':
            return _last_function(), dict(LINCOR = True, **cards, LINFUNC = 'last', LINTAB = _LAST_SHA256)
        if function == 'common':
            if cam not in _COMMON_CAMERAS:
                print(f"[WARNING] {name}: camera {cam} not in the linearity table; linearity correction not applied")
                return None, dict(LINCOR = False, **cards, LINWHY = f'camera {cam} not in table')
            return _common_function(), dict(LINCOR = True, **cards, LINFUNC = 'common', LINTAB = _COMMON_SHA256)
        table = _linearity_table()
        if cam not in table:
            print(f"[WARNING] {name}: camera {cam} not in the linearity table; linearity correction not applied")
            return None, dict(LINCOR = False, **cards, LINWHY = f'camera {cam} not in table')
        return table[cam], dict(LINCOR = True, **cards, LINFUNC = 'calibration', LINTAB = _LINEARITY_SHA256)
    
    def correct_bd(self, target_img: ScienceImage, 
                   bias_image: Union[CalibrationImage, MasterImage], 
                   dark_image: Union[CalibrationImage, MasterImage], 
                   save : bool = False,
                   verbose: bool = True,
                   **kwargs
                   ):
        """
        Correct bias and dark.
        
        Parameters
        ----------
        target_img : ScienceImage   
            The target image to correct bias and dark.
        bias_image : CalibrationImage or MasterImage
            The bias image to correct bias and dark.
        dark_image : CalibrationImage or MasterImage
            The dark image to correct bias and dark.
        save : bool, optional
            Whether to save the corrected image.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        calib_image : ScienceImage
            The corrected image.
        """

        # Convert input images to CCDData
        if target_img.data is None:
            target_img.load_data()
        if bias_image.data is None:
            bias_image.load_data()
        if dark_image.data is None:
            dark_image.load_data()
        sci_ccddata = ccdproc.CCDData(data = target_img.data, meta = target_img.header, unit = 'adu')
        bias_ccddata = ccdproc.CCDData(data = bias_image.data, meta = bias_image.header, unit = 'adu')
        dark_ccddata = ccdproc.CCDData(data = dark_image.data, meta = dark_image.header, unit = 'adu')

        # Perform bias, dark correction
        calib_data = self._correct_bd(tgt_data = sci_ccddata, bias_data = bias_ccddata, dark_data = dark_ccddata)

        # Determine data types and convert to selected data type
        tgt_dtype = target_img.data.dtype
        bias_dtype = bias_image.data.dtype
        dark_dtype = dark_image.data.dtype
        selected_dtype = reduce(np.promote_types, [tgt_dtype, bias_dtype, dark_dtype])
        #selected_dtype = np.promote_types(tgt_dtype, bias_dtype, dark_dtype)
        calib_data.data = calib_data.data.astype(selected_dtype)
        
        # Add metadata
        update_header_kwargs = dict(
            BIASCOR = True,
            BCORTIME = Time.now().isot,
            BIASPATH = str(bias_image.path),
            DARKCOR = True, 
            DCORTIME = Time.now().isot,
            DARKPATH = str(dark_image.path),
        )
        
        calib_data.header.update(update_header_kwargs)

        # Create new image object
        calib_image = type(target_img)(path  = target_img.path, telinfo = target_img.telinfo, load = False)
        calib_image.savedir = getattr(target_img, '_savedir', None)  # keep a custom savedir (None = archive layout)
        calib_image.data = calib_data.data
        calib_image.header = calib_data.header
        # calib_image.logger.info(f"BIAS correction applied with {bias_image.savepath.savepath}")
        # calib_image.logger.info(f"DARK correction applied with {dark_image.savepath.savepath}")
        # bias_image.logger.info(f"Used for BIAS correction: FILEPATH = {calib_image.savepath.savepath}")
        # dark_image.logger.info(f"Used for DARK correction: FILEPATH = {calib_image.savepath.savepath}")
        if save:
            calib_image.write(verbose = verbose)
        
        return calib_image
    
    def _correct_bd(self, tgt_data : CCDData, bias_data : CCDData, dark_data : CCDData):
        bcalib_data = self._correct_bias(tgt_data = tgt_data, bias_data = bias_data)
        dbcalib_data = self._correct_dark(tgt_data = bcalib_data, dark_data = dark_data)
        return dbcalib_data
        
    def correct_bias(self, target_img: ScienceImage or CalibrationImage, 
                     bias_image: Union[CalibrationImage, MasterImage],
                     save : bool = False,
                     verbose: bool = True,
                     master_cards: dict = None,
                     **kwargs
                     ):
        """
        Correct bias in the image.
        
        Parameters
        ----------
        target_img : ScienceImage or CalibrationImage
            The target image to correct bias.
        bias_image : CalibrationImage or MasterImage
            The bias image to correct bias.
        save : bool, optional
            Whether to save the corrected image.
        master_cards : dict, optional
            Header cards of the master-map lookup of bias_image (mastermap.masters_from_map), added to the header.
            None = bias_image passed directly: no map cards are added.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        calib_image : ScienceImage
            The corrected image.
        """
        #     target_img.logger.warning(f"BIAS correction already applied to {target_img.path}. BIAS correction is not applied.")
        #     raise RuntimeError(f"BIAS correction already applied to {target_img.path}")
        
        # Convert input images to CCDData
        if target_img.data is None:
            target_img.load_data()
        if bias_image.data is None:
            bias_image.load_data()
        sci_ccddata = ccdproc.CCDData(data = target_img.data, meta = target_img.header, unit = 'adu')
        bias_ccddata = ccdproc.CCDData(data = bias_image.data, meta = bias_image.header, unit = 'adu')
        
        # Perform bias correction
        calib_data = self._correct_bias(tgt_data = sci_ccddata, bias_data = bias_ccddata)
        
        # Determine data types and convert to selected data type
        tgt_dtype = target_img.data.dtype
        bias_dtype = bias_image.data.dtype
        selected_dtype = np.promote_types(tgt_dtype, bias_dtype)
        calib_data.data = calib_data.data.astype(selected_dtype)

        # Update header
        update_header_kwargs = dict(
            BIASCOR = True,
            BCORTIME = Time.now().isot,
            BIASPATH = str(bias_image.path),
        )
        if master_cards is not None:
            update_header_kwargs.update(master_cards)
        
        calib_data.header.update(update_header_kwargs)
        
        # Create new image object
        calib_image = type(target_img)(path  = target_img.path, telinfo = target_img.telinfo, load = False)
        calib_image.savedir = getattr(target_img, '_savedir', None)  # keep a custom savedir (None = archive layout)
        calib_image.data = calib_data.data
        calib_image.header = calib_data.header
        # calib_image.logger.info(f"BIAS correction applied with {bias_image.savepath.savepath}")
        # bias_image.logger.info(f"Used for BIAS correction: FILEPATH = {calib_image.savepath.savepath}")
        if save:
            calib_image.write(verbose = verbose)
        return calib_image

    
    def _correct_bias(self, tgt_data : CCDData, bias_data : CCDData):
        calib_data = ccdproc.subtract_bias(tgt_data, bias_data)
        return calib_data
    
    def correct_dark(self, target_img: ScienceImage or CalibrationImage, 
                     dark_image: Union[CalibrationImage, MasterImage], 
                     save : bool = False,
                     verbose: bool = True,
                     master_cards: dict = None,
                     **kwargs
                     ):
        """
        Correct dark in the image.
        
        Parameters
        ----------
        target_img : ScienceImage or CalibrationImage
            The target image to correct dark.
        dark_image : CalibrationImage or MasterImage
            The dark image to correct dark.
        save : bool, optional
            Whether to save the corrected image.
        master_cards : dict, optional
            Header cards of the master-map lookup of dark_image (mastermap.masters_from_map), added to the header.
            None = dark_image passed directly: no map cards are added.
        **kwargs : dict, optional
            Additional keyword arguments.
        
        Returns
        -------
        calib_image : ScienceImage
            The corrected image.
        """

        # Convert input images to CCDData
        if target_img.data is None:
            target_img.load_data()
        if dark_image.data is None:
            dark_image.load_data()
        sci_ccddata = ccdproc.CCDData(data = target_img.data, meta = target_img.header, unit = 'adu')
        dark_ccddata = ccdproc.CCDData(data = dark_image.data, meta = dark_image.header, unit = 'adu')
        
        # Perform dark correction
        calib_data = self._correct_dark(tgt_data = sci_ccddata, dark_data = dark_ccddata)
        
        # Determine data types and convert to selected data type
        tgt_dtype = target_img.data.dtype
        dark_dtype = dark_image.data.dtype
        selected_dtype = np.promote_types(tgt_dtype, dark_dtype)
        calib_data.data = calib_data.data.astype(selected_dtype)
        
        # Add metadata
        update_header_kwargs = dict(
            DARKCOR = True,
            DCORTIME = Time.now().isot,
            DARKPATH = str(dark_image.path),
        )
        if master_cards is not None:
            update_header_kwargs.update(master_cards)
        
        calib_data.header.update(update_header_kwargs)
        
        # Create new image object
        calib_image = type(target_img)(path  = target_img.path, telinfo = target_img.telinfo, load = False)
        calib_image.savedir = getattr(target_img, '_savedir', None)  # keep a custom savedir (None = archive layout)
        calib_image.data = calib_data.data
        calib_image.header = calib_data.header
        # calib_image.logger.info(f"DARK correction applied with {dark_image.savepath.savepath}")
        # dark_image.logger.info(f"Used for DARK correction: FILEPATH = {calib_image.savepath.savepath}")
        if save:
            calib_image.write(verbose = verbose)
        return calib_image

    def _correct_dark(self, tgt_data : CCDData, dark_data : CCDData):
        calib_data = ccdproc.subtract_dark(tgt_data, dark_data, scale = True, exposure_time = 'EXPTIME', exposure_unit = u.second)
        return calib_data
    
    def correct_flat(self, target_img: ScienceImage, 
                     flat_image: Union[CalibrationImage, MasterImage],
                     save : bool = False,
                     verbose: bool = True,
                     master_cards: dict = None,
                     **kwargs
                     ):
        """
        Correct flat in the image.
        
        Parameters
        ----------
        target_img : ScienceImage
            The target image to correct flat.
        flat_image : CalibrationImage or MasterImage    
            The flat image to correct flat.
        save : bool, optional
            Whether to save the corrected image.
        master_cards : dict, optional
            Header cards of the master-map lookup of flat_image (mastermap.masters_from_map), added to the header.
            None = flat_image passed directly: no map cards are added.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        calib_image : ScienceImage
            The corrected image.
        """
        # Convert input images to CCDData
        if target_img.data is None:
            target_img.load_data()
        if flat_image.data is None:
            flat_image.load_data()
        sci_ccddata = ccdproc.CCDData(data = target_img.data, meta = target_img.header, unit = 'adu')
        flat_ccddata = ccdproc.CCDData(data = flat_image.data, meta = flat_image.header, unit = 'adu')
        
        # Perform flat correction
        calib_data = self._correct_flat(tgt_data = sci_ccddata, flat_data = flat_ccddata)
        
        # Determine data types and convert to selected data type
        tgt_dtype = target_img.data.dtype
        flat_dtype = flat_image.data.dtype
        selected_dtype = np.promote_types(tgt_dtype, flat_dtype)
        calib_data.data = calib_data.data.astype(selected_dtype)
        
        # Update header
        update_header_kwargs = dict(
            FLATCOR = True,
            FCORTIME = Time.now().isot,
            FLATPATH = str(flat_image.path),
        )
        if master_cards is not None:
            update_header_kwargs.update(master_cards)
        
        calib_data.header.update(update_header_kwargs)
        
        # Create new image object
        calib_image = type(target_img)(path  = target_img.path, telinfo = target_img.telinfo, load = False)
        calib_image.savedir = getattr(target_img, '_savedir', None)  # keep a custom savedir (None = archive layout)
        calib_image.data = calib_data.data
        calib_image.header = calib_data.header
        # calib_image.logger.info(f"FLAT correction applied with {flat_image.savepath.savepath}")
        # flat_image.logger.info(f"Used for FLAT correction: FILEPATH = {calib_image.savepath.savepath}")
        if save:
            calib_image.write(verbose = verbose)
        return calib_image
        
    def _correct_flat(self, tgt_data : CCDData, flat_data : CCDData):
        calib_data = ccdproc.flat_correct(tgt_data, flat_data)
        return calib_data
    
    def generate_masterframe(self, calib_imagelist : List[CalibrationImage], 
                             mbias : Union[CalibrationImage or List[CalibrationImage], MasterImage, List[MasterImage]] = None,
                             mdark : Union[CalibrationImage or List[CalibrationImage], MasterImage, List[MasterImage]] = None,
                             
                             # Combine parameters
                             combine_type: str = 'median',
                             n_proc: int = 4,
                             clip_type: str = 'extrema',
                             sigma: float = 3.0,
                             nlow: int = 1,
                             nhigh: int = 1,
                            
                             # Other parameters
                             verbose: bool = True,
                             save: bool = True,
                             **kwargs
                             ):
        """
        Generate master bias, dark, flat frames.
        
        Parameters
        ----------
        calib_imagelist : List[CalibrationImage]
            The list of calibration images to generate master frames from.
        mbias : Union[CalibrationImage or List[CalibrationImage], MasterImage, List[MasterImage]], optional
            The master bias image to use for bias correction.
        mdark : Union[CalibrationImage or List[CalibrationImage], MasterImage, List[MasterImage]], optional
            The master dark image to use for dark correction.
        combine_type : str, optional
            The type of combination to use for the master frames.
        n_proc : int, optional
            The number of processors to use for the master frames.
        clip_type : str, optional
            The type of clipping to use for the master frames.
        sigma : float, optional
            The sigma for the master frames.
        nlow : int, optional
            The number of low values to clip for the master frames.
        nhigh : int, optional
            The number of high values to clip for the master frames.
        verbose : bool, optional
            Whether to print verbose output.
        save : bool, optional
            Whether to save the master frames.
        **kwargs : dict, optional   
            Additional keyword arguments.

        Returns
        -------
        master_files : dict
            The master frames.
        """
        
        def empty_memory(imagelist : Union[CalibrationImage or List[CalibrationImage], MasterImage, List[MasterImage]]):
            if isinstance(imagelist, CalibrationImage):
                imagelist = [imagelist]
            for image in imagelist:
                image.data = None

        combiner = Stack()
        all_filelist = [image.path for image in calib_imagelist]
        all_fileinfo = self.helper.get_imginfo(all_filelist, normalize_key = True)
        all_fileinfo['image'] = calib_imagelist
        all_fileinfo_by_group = all_fileinfo.group_by(['binning', 'gain']).groups
        master_files = dict()
        for group in all_fileinfo_by_group:
            key = (group['binning'][0], group['gain'][0])
            master_files[key] = dict(BIAS = None, DARK = dict(), FLAT = dict())
        
        if mbias:
            if isinstance(mbias, CalibrationImage) or isinstance(mbias, MasterImage):
                mbias = [mbias]
            for bias in mbias:
                bias_key = (str(bias.binning), str(bias.gain))
                master_files[bias_key]['BIAS'] = bias
        if mdark:
            if isinstance(mdark, CalibrationImage) or isinstance(mdark, MasterImage):
                mdark = [mdark]
            for dark in mdark:
                header = dark.header
                dark_key = (str(dark.binning), str(dark.gain))
                master_files[dark_key]['DARK'][str(dark.exptime)] = dark
        
        # Run the calibration
        for group in all_fileinfo_by_group:
            # Separate the images by type
            key = (group['binning'][0], group['gain'][0])
            if not master_files[key]['BIAS']:
                bias_key = ['BIAS', 'ZERO', 'Bias', 'bias', 'Zero', 'zero']
                bias_mask  = np.isin(group['imgtype'], bias_key)
                bias_fileinfo = group[bias_mask]
                new_bias = None
                if bias_fileinfo:
                    bias_rep = bias_fileinfo[0]
                    bias_imagelist = bias_fileinfo['image']
                    new_bias, _ = combiner.stack_multiprocess(
                        target_imglist = bias_imagelist,
                        target_bkgrmslist= None,
                        target_outpath = None,
                        bkgrms_outpath = None,
                        combine_type = combine_type,
                        n_proc = n_proc,
                        clip_type = clip_type,
                        sigma = sigma, 
                        nlow = nlow,
                        nhigh = nhigh,
                        verbose = verbose)
                    empty_memory(bias_imagelist)
                    
                    master_files[key]['BIAS'] = new_bias
                    if save:
                        new_bias.write(verbose = verbose)
                else:
                    # No bias frames in this group: the master bias of the master map (read only, not written again)
                    new_bias = masters_from_map(group[0]['image'], kinds = ('bias',), arg_names = dict(bias = 'mbias'), map_arg = False)[0]['bias']
                    master_files[key]['BIAS'] = new_bias
                
            if not master_files[key]['DARK']:
                if not master_files[key]['BIAS']:
                    raise ValueError("Master BIAS is not found.")
                
                dark_key = ['DARK', 'Dark', 'dark']
                dark_mask  = np.isin(group['imgtype'], dark_key)
                dark_fileinfo = group[dark_mask]
                if dark_fileinfo:
                    dark_fileinfo_by_exptime = dark_fileinfo.group_by('exptime').groups
                    for dark_group in dark_fileinfo_by_exptime:
                        dark_rep = dark_group[0]
                        exptime_name = dark_rep['exptime']
                        b_darkimagelist = []
                        dark_imagelist = dark_group['image']
                        for dark in tqdm(dark_imagelist, desc = 'BIAS correction on DARK frames...'):
                            b_dark_image = self.correct_bias(
                                target_img = dark, 
                                bias_image = master_files[key]['BIAS'],
                                save = False)
                            b_darkimagelist.append(b_dark_image)
                        
                        empty_memory(dark_imagelist)
                        
                        del dark_imagelist
                        gc.collect()
                        
                        new_dark, _ = combiner.stack_multiprocess(
                            target_imglist = b_darkimagelist,
                            target_bkgrmslist= None,
                            target_outpath = None,
                            bkgrms_outpath = None,
                            combine_type = combine_type,
                            n_proc = n_proc,
                            clip_type = clip_type,
                            sigma = sigma, 
                            nlow = nlow,
                            nhigh = nhigh,
                            verbose = verbose)   
                        master_files[key]['DARK'][exptime_name] = new_dark

                        if save:
                            new_dark.write(verbose = verbose)
                        
                        del b_darkimagelist
                        gc.collect()       
                  

                if '100.0' not in master_files[key]['DARK'].keys():
                    # No 100 s dark made from this group: the master dark of the master map (its own exposure as the key,
                    # not replacing a dark of that exposure made from this group)
                    new_dark = masters_from_map(group[0]['image'], kinds = ('dark',), arg_names = dict(dark = 'mdark'), map_arg = False)[0]['dark']
                    master_files[key]['DARK'].setdefault(str(new_dark.exptime), new_dark)
                
            
            if not master_files[key]['FLAT']:    
                if (not master_files[key]['DARK']) or (not master_files[key]['BIAS']):
                    raise ValueError("Master BIAS or DARK frame not found.")

                flat_key = ['FLAT', 'Flat', 'flat']
                flat_mask = np.isin(group['imgtype'], flat_key)
                flat_fileinfo = group[flat_mask]
                if flat_fileinfo:
                    flat_fileinfo_by_filter = flat_fileinfo.group_by('filter').groups
                    for flat_group in flat_fileinfo_by_filter:
                        flat_rep = flat_group[0]
                        filter_name = flat_rep['filter']
                        db_flatimagelist = []
                        flat_imagelist = flat_group['image']
                        for flat in tqdm(flat_imagelist, desc = 'BIAS, DARK correction on FLAT frames...'):
                            mbias = master_files[key]['BIAS']
                            # Convert list of exposure time strings to floats
                            mdark_exptime_key_float = [float(x) for x in master_files[key]['DARK'].keys()]

                            # Find the closest exposure time to 20.0 seconds
                            closest_exptime = min(mdark_exptime_key_float, key=lambda x: abs(x - 20.0))

                            # Use the string version as key to access master dark
                            closest_exptime_key = str(closest_exptime)       
                            mdark = master_files[key]['DARK'][closest_exptime_key]  
                                               
                            db_flat_image = self.correct_bd(
                                target_img = flat, 
                                bias_image = mbias, 
                                dark_image = mdark,
                                save = False)
                            db_flatimagelist.append(db_flat_image)
                        empty_memory(flat_imagelist)
                        
                        new_flat, _ = combiner.stack_multiprocess(
                            target_imglist = db_flatimagelist,
                            target_bkgrmslist= None,
                            target_outpath = None,
                            bkgrms_outpath = None,
                            combine_type = combine_type,
                            n_proc = n_proc,
                            clip_type = clip_type,
                            sigma = sigma, 
                            nlow = nlow,
                            nhigh = nhigh,
                            verbose = verbose)    
                        master_files[key]['FLAT'][filter_name] = new_flat
                        if save:
                            new_flat.write(verbose = verbose)
                        
                        del db_flatimagelist
                        gc.collect()    
            
        return master_files
#%%
if __name__ == '__main__':
    self = Preprocess()
    target_img = ScienceImage('/home/hhchoi1022/ezphot/data/scidata/7DT/7DT_C361K_HIGH_1x1/T01222/7DT14/m625/7DT14_20241205_074017_T01222_m625_1x1_100.0s_0002.fits')
    bias_image = target_img.get_masterframe(imagetyp = 'BIAS')
    dark_image = target_img.get_masterframe(imagetyp = 'DARK')
    flat_image = target_img.get_masterframe(imagetyp = 'FLAT')
    verbose = True

# %%
