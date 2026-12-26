
#%%
import inspect
import json
import re
import warnings
from typing import Union, List
from pathlib import Path
from astropy.table import Table
from astropy.time import Time
from astropy.io import ascii, fits
from tqdm import tqdm
import numpy as np
from shapely.geometry import Polygon
from astropy.nddata import Cutout2D
from astropy.coordinates import SkyCoord
from astropy.stats import sigma_clipped_stats
from photutils.aperture import CircularAperture, aperture_photometry
from matplotlib.gridspec import GridSpec
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import uuid

from ezphot.helper import Helper
from ezphot.imageobjects import ScienceImage, ReferenceImage
from ezphot.imageobjects import Background, Errormap, Mask
from ezphot.methods import Stack
from ezphot.methods import PhotometricCalibration
from ezphot.methods import AperturePhotometry
from ezphot.methods import BackgroundGenerator
from ezphot.methods import MaskGenerator
from ezphot.dataobjects import Catalog
from ezphot.utils import ImageQuerier
from ezphot.methods import Reproject
#%%
class Subtract:
    """
    Subtract a reference image from a target image.
    
    This class will prepare the subtracted region by trimming both images to the overlapping region.
    Then, run HOTPANTS subtraction to find transients.
    """
    
    def __init__(self):
        """
        Initialize the Subtract class.
        
        Parameters
        ----------
        None
        
        Returns
        -------
        None
        """
        self.helper = Helper()
        self.background = BackgroundGenerator()
        self.combiner = Stack()
        self.aperphot = AperturePhotometry()
        self.photcal = PhotometricCalibration()
        self.masking = MaskGenerator()
        self.projection = Reproject()
        self.imagequerier = ImageQuerier()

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

    def subtract(self,
                 target_img: ScienceImage,
                 reference_img: ReferenceImage,
                 target_ivpmask: Mask = None,
                 reference_ivpmask: Mask = None,
                 target_stamp: str = None,
                 id_ : int = 0,
                 save: bool = True,
                 verbose: bool = True,
                 visualize: bool = True,
                 convim: str = 'auto',
                 normim: str = 'i',
                 nrx: int = 1,
                 nry: int = 1,
                 iu: float = 60000,
                 il: float = -10000,
                 tu: float = 60000,
                 tl: float = -10000,
                 ko: int = 2,
                 bgo: int = 1,
                 nsx: int = 10,
                 nsy: int = 10,
                 r: int = 10,
                 ng: str = '3 6 0.70 4 1.50 2 3.00',
                 ig: float = None,
                 tg: float = None,
                 tp: float = None,
                 exclude_coords: list = None,
                 exclude_radius_arcsec: float = 10.0,
                 hotpants_notes: dict = None
                 ):
        """
        Subtract the target_img from reference-img. 
        It will prepare the subtracted region by trimming both images to the overlapping region.
        Then, run HOTPANTS subtraction.
        The trimmed images (returned and saved; sci_/ref_ after find_transients) keep the input values, NaN included
        (e.g. the no-weight edges of a Reproject.reproject output). Hotpants reads temporary copies with NaN set to 0
        (<subframe>.hotpantsin / .hotpantsref, deleted after the run), so the TARGET / TEMPLATE cards hotpants writes
        into the difference image name those copies. target_img and reference_img data are not changed.

        Parameters
        ----------
        target_img : ScienceImage
            The target image to subtract from.
        reference_img : ReferenceImage
            The reference image to subtract.
        target_ivpmask : Mask, optional
            The mask for the target image.
        reference_ivpmask : Mask, optional
            The mask for the reference image.
        target_stamp : str, optional
            File of stamp centres for hotpants -ssf: "x y" per line, 0-based pixels of the full target_img grid
            (as Catalog.to_stamp writes them). Shifted into the subframe and written 1-based for hotpants.
            None (default): hotpants picks the stamps itself.
        id_ : int, optional
            The id for the target image.
        save : bool, optional
            Whether to save the subtracted image. With save, a sidecar sub_<name>.fits.hotpants.json is written next
            to it (hotpants command and version, the stamps hotpants used (-savexy), subframe origin, exclusion
            positions, ig/tg/tp or why each was left out) and the header gets HPJSON, HPSTAMP, HPNSTAMP, HPXMIN,
            HPYMIN, HPEXCLN, HPEXCLR.
        verbose : bool, optional
            Whether to print verbose output.
        visualize : bool, optional
            Whether to visualize the subtracted image.
        convim : str, optional
            The convolution image type. ['t', 'i']
        normim : str, optional
            The normalization image type. ['t', 'i']
        nrx : int, optional
            The number of regions for subtraction.
        nry : int, optional
            The number of regions for subtraction.
        iu : float, optional
            The upper limit for the input image.
        il : float, optional
            The lower limit for the input image.
        tu : float, optional
            The upper limit for the template image.
        tl : float, optional
            The lower limit for the template image.
        ko : int, optional
            spatial order of kernel variation within region
        bgo: int, optional
            spatial order of background variation within region
        nsx: int, optional
            number of each region's stamps in x dimension
        nsy: int, optional
            number of each region's stamps in y dimension
        r: int, optional
            convolution kernel half width
        ng: str, optional
            ngauss degree0 sigma0 .. degreeN sigmaN
                : ngauss = number of gaussians which compose kernel (3)
                : degree = degree of polynomial associated with gaussian #
                        (6 4 2)
                : sigma  = width of gaussian #
                        (0.70 1.50 3.00)
                : N = 0 .. ngauss - 1
        ig, tg : float, optional
            Gain (e-/ADU) of target_img and reference_img for hotpants -ig / -tg. None: not given (hotpants default).
        tp : float, optional
            ADU pedestal of reference_img for hotpants -tp (noise model). With convim 't' (reference convolved, conv_
            header CONVOL00 TEMPLATE) hotpants writes conv_ with kernel sum x |tp| added; with convim 'i' the background
            term of sub_ takes it up. None: not given.
        exclude_coords : list of (ra, dec), optional
            Sky positions (deg) kept out of the hotpants stamps: a disc of exclude_radius_arcsec around each is set
            in a copy of the target invalid-pixel mask given to hotpants as -imi only (deleted after the run; the
            invalid-pixel masks themselves are unchanged). Hotpants takes no stamp whose box touches such a pixel and
            does not blank them in its output. None or empty: no exclusion.
        exclude_radius_arcsec : float, optional
            Radius of the exclusion discs in arcsec.
        hotpants_notes : dict, optional
            Why ig, tg or tp is None ({'tp': reason, ...}), written to the sidecar.
        Returns
        -------
        (subframe_target_img, subframe_reference_img, subframe_subtract_img, fullframe_subtract_mask, subframe_subtract_mask) : Tuple[ScienceImage, ReferenceImage, ScienceImage, Mask, Mask]
            The subtracted image, the reference image, the subtracted image, the full frame mask, and the subframe mask.
        """
        # Set the target_stamp 
        if target_stamp is not None:
            self.helper.print(f"Using target stamp from {target_stamp}", verbose)
        
        # Trim images
        subframe_target_img, subframe_reference_img, subframe_target_ivpmask, subframe_reference_ivpmask, fullframe_subtract_mask, subframe_subtract_mask, subframe_target_stamp, region_info = self._prepare_subtract_region(
            target_img = target_img,
            reference_img = reference_img,
            target_ivpmask = target_ivpmask,
            reference_ivpmask = reference_ivpmask,
            target_stamp = target_stamp,
            id_ = id_,
            save = True,
            verbose = verbose,
            visualize = visualize,
            exclude_coords = exclude_coords,
            exclude_radius_arcsec = exclude_radius_arcsec
        )
            
        # Run HOTPANTS subtraction. -imi is the mask copy with the exclusion discs when there is one.
        # -inim / -tmplim are NaN -> 0 copies of the subframes (the saved subframes keep NaN).
        # -savexy files (<sub_ path>.hotpants.xy, .all, .skipped), the mask copy and the input copies are temporary.
        savexy_path = Path(str(subframe_target_img.savepath.subtractpath) + '.hotpants.xy')
        try:
            result_hotpants, subtracted_path = self.helper.run_hotpants(
                target_path = region_info['hotpants_target'],
                reference_path = region_info['hotpants_reference'],
                convolve_path = subframe_target_img.savepath.convolvepath,
                target_mask = region_info['target_mask'] or subframe_target_ivpmask.savepath.savepath,
                reference_mask = subframe_reference_ivpmask.savepath.savepath,
                stamp = subframe_target_stamp,
                target_outpath = subframe_target_img.savepath.subtractpath,
                verbose = verbose,
                convim = convim,
                normim = normim,
                nrx = nrx,
                nry = nry,
                iu = iu,
                il = il,
                tu = tu,
                tl = tl,
                ko = ko,
                bgo = bgo,
                nsx = nsx,
                nsy = nsy,
                r = r,
                ng = ng,
                ig = ig,
                tg = tg,
                tp = tp,
                savexy = savexy_path
                )
            # Used stamps: "image;box(x,y,w,h) # color=green" per stamp
            stamps_used, stamp_box = [], None
            if savexy_path.exists():
                for line in savexy_path.read_text().splitlines():
                    m = re.search(r'box\(\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+)\)', line)
                    if m:
                        stamps_used.append([int(m.group(1)), int(m.group(2))])
                        stamp_box = int(m.group(3))
        finally:
            for p in (savexy_path, Path(f'{savexy_path}.all'), Path(f'{savexy_path}.skipped'), region_info['target_mask'],
                      region_info['hotpants_target'], region_info['hotpants_reference']):
                if p is not None:
                    Path(p).unlink(missing_ok = True)
        
        subframe_convolve_img = type(subframe_target_img)(subframe_target_img.savepath.convolvepath, telinfo = subframe_target_img.telinfo, load = True)
        #subframe_convolve_img.remove()
        subframe_subtract_img = type(target_img)(subtracted_path, telinfo = target_img.telinfo, load = True)
        subframe_subtract_img.savedir = getattr(target_img, '_savedir', None)  # keep a custom savedir (None = archive layout)
        subframe_subtract_mask.path = subframe_subtract_img.savepath.invalidmaskpath
        
        if save:
            # Record of this hotpants run: sidecar sub_<name>.fits.hotpants.json + a few header cards
            hotpants_json_path = Path(str(subframe_subtract_img.savepath.savepath) + '.hotpants.json')
            notes = hotpants_notes or {}
            noise = dict(ig = ig, tg = tg, tp = tp)
            n_excluded = sum(1 for e in region_info['exclude'] if e['n_pix'] > 0)
            hotpants_record = dict(
                hotpants_command = self.helper.last_hotpants_command,   # argv; the -savexy file is deleted after reading
                hotpants_inputs_note = '-inim / -tmplim: temporary copies of the saved subframes with NaN -> 0 '
                                       '(*.hotpantsin / *.hotpantsref, deleted after the run); the saved subframes '
                                       '(sci_ / ref_ after find_transients) keep NaN (rerun: fill the NaN with 0)',
                hotpants_version = subframe_subtract_img.header.get('SOFTVERS'),
                convim = convim,
                subframe_origin = dict(x_min = region_info['x_min'], y_min = region_info['y_min'],
                                       note = 'subframe 0-based pixel (i, j) = full target_img grid 0-based pixel (i + x_min, j + y_min)'),
                stamps = dict(source = 'auto' if subframe_target_stamp is None else 'ssf',
                              ssf_file = None if subframe_target_stamp is None else str(subframe_target_stamp),
                              n_ssf = region_info['n_ssf'],
                              used = stamps_used,
                              box_px = stamp_box,
                              note = 'used = hotpants -savexy as written: 1-based subframe pixels for convim t; hotpants 5.1.11 writes them 1 px larger for convim i (offset pixMin = rXBMin + 1)'),
                exclude = dict(radius_arcsec = exclude_radius_arcsec, radius_pix = region_info['exclude_radius_pix'],
                               positions = region_info['exclude'],
                               note = 'x, y: 1-based subframe pixels (hotpants frame); n_pix: disc pixels inside the subframe set in the hotpants -imi copy'),
                noise = dict(**noise, omitted = {k: notes.get(k, 'not given') for k, v in noise.items() if v is None}),
            )
            with open(hotpants_json_path, 'w') as f:
                json.dump(hotpants_record, f, indent = 2, default = float)   # numpy scalars given by the caller
            subframe_subtract_img.header['HPJSON'] = (hotpants_json_path.name, 'hotpants run record (sidecar)')
            subframe_subtract_img.header['HPSTAMP'] = (hotpants_record['stamps']['source'], 'hotpants stamps: auto or ssf list')
            subframe_subtract_img.header['HPNSTAMP'] = (len(stamps_used), 'number of stamps hotpants used')
            subframe_subtract_img.header['HPXMIN'] = (region_info['x_min'], 'subframe origin x (0-based, full grid)')
            subframe_subtract_img.header['HPYMIN'] = (region_info['y_min'], 'subframe origin y (0-based, full grid)')
            subframe_subtract_img.header['HPEXCLN'] = (n_excluded, 'positions kept out of the hotpants stamps')
            subframe_subtract_img.header['HPEXCLR'] = (exclude_radius_arcsec, '[arcsec] radius kept out of the stamps')
            subframe_subtract_img.write(verbose = verbose)
            fullframe_subtract_mask.write(verbose = verbose)
            subframe_subtract_mask.write(verbose = verbose)
        else:
            subframe_subtract_img.data
            subframe_subtract_img.remove(verbose = verbose)
            
        if visualize:
            subframe_subtract_img.show()
        return subframe_target_img, subframe_reference_img, subframe_subtract_img, fullframe_subtract_mask, subframe_subtract_mask
    
    def find_transients(self,
                        target_img: ScienceImage,
                        reference_imglist: List[ReferenceImage] or ReferenceImage,
                        target_bkg: Background = None,
                        
                        # Photometry configuration
                        detection_sigma: float = 1.5,
                        aperture_diameter_arcsec: List[float] = [3, 5, 7, 10, 15],
                        aperture_diameter_seeing: List[float] = [2.5, 3.5],
                        kron_factor: float = 1.5,
                        catalog_type: str = 'GAIAXP',
                        
                        reject_variable_sources: bool = False,
                        negative_detection: bool = True,
                        reverse_subtraction: bool = False,                        
                        save_transient_figure: bool = True,
                        save_candidate_figure: bool = True,
                        show_transient_numbers: int = 100,
                        show_candidate_numbers: int = 100,
                        
                        convim: str = 'auto',
                        normim: str = 'i',
                        tu: float = None,
                        tl: float = None,
                        iu: float = None,
                        il: float = None,
                        nrx: int = 1,
                        nry: int = 1,
                        nsx: int = 10,
                        nsy: int = 10,
                        ko: int = 2,
                        bgo: int = 1,
                        r: int = 10,
                        ng: str = 'auto',
                        save: bool = True,
                        verbose: bool = True,
                        visualize: bool = False,
                        exclude_coords: list = None,
                        exclude_radius_arcsec: float = 10.0,
                        n_empty_apertures: int = None):
        """
        Find transients in the subtracted image.
        
        This function will prepare the subtracted image by trimming the target image to the overlapping region.
        Then, run HOTPANTS subtraction to find transients.
        
        Parameters
        ----------
        target_img : ScienceImage
            The target image to find transients in.
        reference_imglist : List[ReferenceImage]
            The list of reference images to find transients in.
        target_bkg : Background, optional
            The background for the target image.
        detection_sigma : float, optional
            The detection sigma for the target image.
        aperture_diameter_arcsec : List[float], optional
            The aperture diameter in arcseconds for the target image. Default [3, 5, 7, 10, 15], the science
            apertures (AperturePhotometry.sex_photometry): the difference image carries the science header
            ZP_APER_k, which apply_zp puts on MAG_APER_k of the same index k.
        aperture_diameter_seeing : List[float], optional
            The aperture diameter in seeing for the target image. Default [2.5, 3.5], as for the science image.
        kron_factor : float, optional
            The Kron factor for the target image.
        target_transient_number : int, optional
            The number of transients to find in the target image.
        reject_variable_sources : bool, optional
            Whether to reject variable sources.
        negative_detection : bool, optional
            Whether to detect negative sources.
        reverse_subtraction : bool, optional
            Whether to reverse the subtraction.
        save : bool, optional
            Whether to save the subtracted image.
        verbose : bool, optional
            Whether to print verbose output.
        visualize : bool, optional
            Whether to visualize the subtracted image.
        save_transient_figure : bool, optional
            Whether to save the transient figure.
        save_candidate_figure : bool, optional
            Whether to save the candidate figure.
        show_transient_numbers : int, optional
            The number of transients to show in the transient figure.
        show_candidate_numbers : int, optional
            The number of candidates to show in the candidate figure.
        tu : float, optional
            The upper limit for the template image.
        tl : float, optional
            The lower limit for the input image.
        iu : float, optional
            The upper limit for the input image.
        il : float, optional
            The lower limit for the input image.
        nrx : int, optional
            The number of regions for subtraction.
        nry : int, optional
            The number of regions for subtraction.
        nsx : int, optional
            The number of regions for subtraction.
        nsy : int, optional
            The number of regions for subtraction.
        ko : int, optional
            The number of regions for subtraction.
        bgo : int, optional
            The number of regions for subtraction.
        r : int, optional
            The number of regions for subtraction.
        exclude_coords : list of (ra, dec), optional
            Sky positions (deg), e.g. the target and known transients, kept out of the hotpants stamps (see
            Subtract.subtract). Hotpants picks the stamps itself (no -ssf list).
        exclude_radius_arcsec : float, optional
            Radius in arcsec around each exclude_coords position.
        n_empty_apertures : int, optional
            None (default) or 0: off, as before. A number (recipes: 3000): the correlated noise of each difference
            image is measured in up to that many random empty circles, after subtracting the mesh background
            SExtractor subtracts (BACK_SIZE, default 64 px; _difference_noise_ratio): the transient S/N cut becomes
            SNR_CORR = SNR / max(k, 1) > 5 (select_transients noise_ratio; k per source at the area
            min(NPIX_AUTO, pi FWHM_pix^2) from circles of 0.5-1 FWHM_pix, FWHM = the difference-image seeing), and
            the sub_ header SKYSIG, UL3SKY_*/UL5SKY_* and NOISE_RATIO_* become the difference-image values (k measured
            separately at the catalog apertures; science values kept as SKYSIGSCI, UL3SKYSCI_*, ...; status DIFNOISE),
            with UL3_*/UL5_* catalog columns so that apply_zp gives the header depth. The reverse subtraction
            measures the k of its own image for its S/N cut.

        Hotpants noise model per reference: -ig = EGAIN of the reprojected science, -tg = EGAIN of the reprojected
        reference, -tp = -SKYSIG_ref**2 x EGAIN_ref (the sky taken out of a sky-subtracted reference, in ADU), with
        SKYSIG_ref and SKYVAL_ref from the reprojected reference header, else the photometric calibration of it.
        An option is left out (hotpants default) with a printed warning, and the reason in the sidecar, when its
        EGAIN is missing, not a number, not finite or not positive; -tp also when SKYSIG_ref is not measured, not
        finite or not positive, SKYVAL_ref is not measured or not finite, or |SKYVAL_ref| > SKYSIG_ref (reference sky
        not subtracted). Reverse subtraction: -ig EGAIN_ref, -tg EGAIN_sci, no -tp (template =
        science, sky not subtracted).
            
        Returns
        -------
        (transient_catalogs, candidate_catalogs) : Tuple[List[Table], List[Table]]
            The list of transient catalogs and the list of candidate catalogs.
        """
        
        # Step 1. Subtract background from the target image when target_bkg is not None
        step_number = 1
        if target_bkg is not None:
            self.helper.print(f"{step_number}. Background subtraction", verbose, 50)
            step_number += 1
            target_img_sub = target_img.subtract_background(
                target_bkg = target_bkg,
                save = save,
                overwrite = False,
                visualize = visualize,
                save_fig = False)
        else:
            target_img_sub = target_img.copy()
        
        # Free memory
        target_img.clear(verbose = False)
        if target_bkg is not None:
            target_bkg.clear(verbose = False)
                
        self.helper.print(f"{step_number}. Target Image Reprojection", verbose, 50)
        step_number += 1
        center_target = target_img.center
        
        reprojected_target_img, _, reprojected_target_ivpmask = target_img_sub.reproject(
            swarp_params = None,
            resample_type = 'LANCZOS3',
            center_ra = center_target['ra'],
            center_dec = center_target['dec'],
            pixelscale = target_img_sub.pixelscale.mean(),
            keep_header_keys = ['GAIN'],
            verbose = verbose,
            overwrite = False,
            save = True,
            return_ivpmask = True
        )
        # Free memory
        target_img_sub.clear(verbose = False)
        
        self.helper.print(f"{step_number}. Determination of transient criteria", verbose, 50)
        step_number += 1

        reprojected_target_catalog = reprojected_target_img.photometry_sex(
            target_bkg = None,  # No background for subtraction
            target_bkgrms = None,  # No background RMS for subtraction
            target_mask = None,
            detection_sigma = detection_sigma,
            aperture_diameter_arcsec = aperture_diameter_arcsec,
            seeing_arcsec = reprojected_target_img.seeing, # header seeing from the image's own calibration
            aperture_diameter_seeing = aperture_diameter_seeing,
            saturation_level = 60000,
            kron_factor = kron_factor,
            save = False,
            verbose = verbose,
            visualize = visualize,
            save_fig = False
        )
        
        try:
            # Rough estimation 
            reprojected_target_img, reprojected_target_catalog, reprojected_target_ref_catalog, update_kwargs = reprojected_target_img.photometric_calibration(
                target_catalog = reprojected_target_catalog,
                catalog_type = catalog_type,
                max_distance_second = 5.0,
                calculate_color_terms = False,
                calculate_mag_terms = False,
                mag_lower = 12.5,
                mag_upper = 15.5,
                dynamic_mag_range = False,
                classstar_lower = 0.5,
                elongation_upper = 1.7,
                elongation_sigma = 5,
                fwhm_lower_arcsec = 1,
                fwhm_upper_arcsec = 15,
                fwhm_sigma = 5,
                flag_upper = 1,
                maskflag_upper = 1,
                inner_fraction = 0.7, # Fraction of the images
                isolation_radius_arcsec = 10.0,
                update_header = False,
                save = False,
                verbose = verbose,
                visualize = visualize,
                save_fig = False,
                save_refcat = False,
                zp_map = None,   # regridded image: no 2-D ZP map
                strict = False,   # rough values for the transient criteria: go on with few reference stars
                n_empty_apertures = None   # depth not used here: no empty-aperture noise
                )
        except:
            update_kwargs = dict(SEEING = (np.median(reprojected_target_catalog.data['FWHM_IMAGE']) * np.mean(reprojected_target_img.pixelscale),''))
            reprojected_target_ref_catalog = None   # no reference stars: default CLASS_STAR / ELONGATION criteria below
        
        reprojected_target_img.remove(remove_main = False, remove_connected_files = True, skip_patterns = ['*.refcat', '*.invalidmask'], verbose = verbose)
        
        transient_criteria = dict()
        if 'SATURATE' in reprojected_target_img.header:
            saturation_level_target = min(float(reprojected_target_img.header['SATURATE']) * 0.5, 60000)
        else:
            if 'SATURATE' in update_kwargs.keys():
                saturation_level_target = update_kwargs['SATURATE'][0]
            else:
                saturation_level_target = 60000

        if 'SKYVAL' in reprojected_target_img.header:
            skyval_target = float(reprojected_target_img.header['SKYVAL'])
        else:
            if 'SKYVAL' in update_kwargs.keys():
                skyval_target = update_kwargs['SKYVAL'][0]
            else:
                skyval_target = 0
        
        if 'SKYSIG' in reprojected_target_img.header:
            skysig_target = float(reprojected_target_img.header['SKYSIG'])
        else:
            if 'SKYSIG' in update_kwargs.keys():
                skysig_target = update_kwargs['SKYSIG'][0]
            else:
                skysig_target = 50

                
        if reprojected_target_ref_catalog is not None:
            reprojected_target_ref_catalog_data = reprojected_target_ref_catalog.data
            transient_criteria['classstar_lower'] = min(0.0, 0.9 * np.median(reprojected_target_ref_catalog_data['CLASS_STAR']))
            transient_criteria['elongation_upper'] = max(2.0, 1.5 * np.median(reprojected_target_ref_catalog_data['ELONGATION']))
        else:   # the bounds the two lines above never go past
            transient_criteria['classstar_lower'] = 0.0
            transient_criteria['elongation_upper'] = 2.0
        if iu is None:
            transient_criteria['flux_upper_target'] = saturation_level_target
        else:
            transient_criteria['flux_upper_target'] = iu
        if il is None:
            transient_criteria['flux_lower_target'] = skyval_target - 15 * skysig_target
        else:
            transient_criteria['flux_lower_target'] = il
        is_criteria_determined = True
        
        # No -ssf list: hotpants picks the stamps itself, away from exclude_coords
            
        final_subtraction_mask = Mask(path = target_img.savepath.submaskpath, masktype = 'subtraction', load = False)
        final_subtraction_mask.data = np.zeros_like(reprojected_target_img.data, dtype=bool)
        
        subtracted_catalogs = []
        candidate_catalogs = []
        transient_catalogs = []
        if isinstance(reference_imglist, ReferenceImage):
            reference_imglist = [reference_imglist]
        for i, reference_img in enumerate(reference_imglist):
            reference_img_temp = reference_img.copy()
            # Temporary copy in the target's product directory (as in _reproject_to_target), not the reference's
            reference_img_temp.savedir = reprojected_target_img.savepath.savedir
            reference_img_temp.path = reference_img_temp.savedir / (uuid.uuid4().hex + '.fits')
            # ScienceImage.savepath uses .filename (fixed at init): point it at the temporary name too, or write()
            # and remove() below would act on the reference's own file name in this directory
            reference_img_temp.filename = reference_img_temp.path.name
            reference_img_temp.write(verbose = False)
            
            # Step 2: Reproject reference images to reprojected_target_img
            self.helper.print(f"{step_number}. {i+1}th Reference Image Reprojection", verbose, 50)
            step_number += 1
            reprojected_reference_img, reprojected_reference_ivpmask = self._reproject_to_target(
                reference_img = reference_img_temp,
                target_img = reprojected_target_img,
                save = True,
                verbose = verbose
            )
            
            self.helper.print(f"{step_number}. {i+1}th Reference Image Quality Check", verbose, 50)
            step_number += 1
            reference_img_temp.clear(verbose = False)
            reference_img_temp.remove(remove_main = True, remove_connected_files = True, skip_patterns = [], verbose = verbose)
            reference_catalog = self.aperphot.sex_photometry(
                target_img = reprojected_reference_img,
                target_bkg = None,  # No background for subtraction
                target_bkgrms = None,  # No background RMS for subtraction
                target_mask = None,
                detection_sigma = detection_sigma,
                aperture_diameter_arcsec = aperture_diameter_arcsec,
                seeing_arcsec = reprojected_reference_img.seeing, # header seeing from the image's own calibration
                aperture_diameter_seeing = aperture_diameter_seeing,
                saturation_level = 60000,
                kron_factor = kron_factor,
                save = False,
                verbose = verbose,
                visualize = visualize,
                save_fig = False)
            
            try:
                reprojected_reference_img, reprojected_reference_catalog, reprojected_reference_ref_catalog, update_kwargs = reprojected_reference_img.photometric_calibration(
                    target_catalog = reference_catalog,
                    catalog_type = catalog_type,
                    catalog_version = 'v1',
                    max_distance_second = 5.0,
                    min_number_of_sources = 10,
                    calculate_color_terms = False,
                    calculate_mag_terms = False,
                    mag_lower = 12,
                    mag_upper = 15,
                    dynamic_mag_range = False,
                    classstar_lower = 0.8,
                    elongation_upper = 1.7,
                    elongation_sigma = 5,
                    fwhm_lower_arcsec = 1,
                    fwhm_upper_arcsec = 15,
                    fwhm_sigma = 5,
                    flag_upper = 1,
                    maskflag_upper = 1,
                    inner_fraction = 0.7, # Fraction of the images
                    isolation_radius_arcsec = 10.0,
                    update_header = False,
                    save = False,
                    verbose = verbose,
                    visualize = visualize,
                    save_fig = False,
                    save_refcat = False,
                    zp_map = None,   # regridded image: no 2-D ZP map
                    strict = False,   # rough values (seeing, sky, saturation) for hotpants: go on with few reference stars
                    n_empty_apertures = None   # depth not used here: no empty-aperture noise
                    )         
            except:
                update_kwargs = dict(SEEING = (np.median(reference_catalog.data['FWHM_IMAGE']) * np.mean(reprojected_reference_img.pixelscale),''))


            if np.sum(reprojected_reference_ivpmask.data == 0) < 20000:
                self.helper.print('Reference image and target image are not overlapping enough for subtraction.', verbose)
                # continue
            
            # Step 3. Update transient criteria based on the seeing of reprojected images
            if reprojected_reference_img.seeing is None:
                reference_seeing = update_kwargs['SEEING'][0]
            else:
                reference_seeing = reprojected_reference_img.seeing

            if 'SATURATE' in reprojected_reference_img.header:
                saturation_level_reference = min(0.5* float(reprojected_reference_img.header['SATURATE']), 60000)
            else:
                if 'SATURATE' in update_kwargs.keys():
                    saturation_level_reference = update_kwargs['SATURATE'][0]
                else:
                    saturation_level_reference = 60000
                    
            skyval_reference_measured = skysig_reference_measured = True
            if 'SKYVAL' in reprojected_reference_img.header:
                skyval_reference = float(reprojected_reference_img.header['SKYVAL'])
            else:
                if 'SKYVAL' in update_kwargs.keys():
                    skyval_reference = update_kwargs['SKYVAL'][0]
                else:
                    skyval_reference = 0
                    skyval_reference_measured = False
                
            if 'SKYSIG' in reprojected_reference_img.header:
                skysig_reference = float(reprojected_reference_img.header['SKYSIG'])
            else:
                if 'SKYSIG' in update_kwargs.keys():
                    skysig_reference = update_kwargs['SKYSIG'][0]
                else:
                    skysig_reference = 50
                    skysig_reference_measured = False

            # HOTPANTS noise model: gains and the template pedestal (the sky taken out of a sky-subtracted reference).
            # An option without a trustworthy value is left out (hotpants default), with a warning and the reason.
            def _egain(img, name):
                try:
                    gain = img.egain
                except (TypeError, ValueError):   # EGAIN that does not parse as a number
                    return None, f'{name} EGAIN not a number'
                if gain is None:
                    return None, f'no EGAIN in the {name} header'
                if not (np.isfinite(gain) and gain > 0):
                    return None, f'{name} EGAIN not finite/positive ({gain})'
                return float(gain), None
            hotpants_noise, hotpants_notes = dict(ig = None, tg = None, tp = None), dict()
            egain_target, reason_target = _egain(reprojected_target_img, 'science')
            egain_reference, reason_reference = _egain(reprojected_reference_img, 'reference')
            if egain_target is None:
                hotpants_notes['ig'] = reason_target
            else:
                hotpants_noise['ig'] = egain_target
            if egain_reference is None:
                hotpants_notes['tg'] = hotpants_notes['tp'] = reason_reference
            else:
                hotpants_noise['tg'] = egain_reference
                if not skysig_reference_measured:
                    hotpants_notes['tp'] = 'reference SKYSIG not measured (default 50)'
                elif not (np.isfinite(skysig_reference) and skysig_reference > 0):
                    hotpants_notes['tp'] = f'reference SKYSIG not finite/positive ({skysig_reference})'
                elif not skyval_reference_measured:
                    hotpants_notes['tp'] = 'reference SKYVAL not measured'
                elif not np.isfinite(skyval_reference):
                    hotpants_notes['tp'] = f'reference SKYVAL not finite ({skyval_reference})'
                elif abs(skyval_reference) > skysig_reference:
                    hotpants_notes['tp'] = f'reference sky not subtracted (|SKYVAL| {abs(skyval_reference):.3g} > SKYSIG {skysig_reference:.3g})'
                else:
                    hotpants_noise['tp'] = float(-skysig_reference**2 * egain_reference)
            for key, reason in hotpants_notes.items():
                print(f"[Subtract] Warning: hotpants -{key} left out: {reason}", flush = True)
            
            # If target seeing is larger, convolve template to target image.
            # Then the subtraction image will have the worse seeing.
            target_fwhm = reprojected_target_img.seeing      # arcsec
            reference_fwhm = reference_seeing                # arcsec
            pixscale = np.mean(reprojected_target_img.pixelscale)   # arcsec/pix

            if target_fwhm >= reference_fwhm:
                match_fwhm_arcsec = np.sqrt(target_fwhm**2 - reference_fwhm**2)
                if convim == 'auto':
                    convim = 't'   # convolve template

            else:
                match_fwhm_arcsec = np.sqrt(reference_fwhm**2 - target_fwhm**2)
                if convim == 'auto':
                    convim = 'i'   # convolve image

            # HOTPANTS ng expects Gaussian sigma in pixel units.
            # Near-identical seeing gives a sub-pixel sigma, which leaves the Gaussian
            # basis unsamplable on the pixel grid and makes hotpants return an empty
            # convolution. Floor it so the narrowest basis stays >= 0.60 px.
            sigma_match_pix = max(match_fwhm_arcsec / 2.355 / pixscale, 1.2)
            if ng == 'auto':
                ng = f"3 6 {0.5*sigma_match_pix:.2f} 4 {sigma_match_pix:.2f} 2 {2.0*sigma_match_pix:.2f}" # larger_3

                # ng = f"3 6 {0.2*sigma_match_pix:.2f} 4 {0.5*sigma_match_pix:.2f} 2 {1.0*sigma_match_pix:.2f}" # smaller_3
                # ng = f"4 6 {0.1*sigma_match_pix:.2f} 4 {0.3*sigma_match_pix:.2f} 2 {0.5*sigma_match_pix:.2f} 2 {1.0*sigma_match_pix:.2f}" # smaller_4
                
            elif ng == None:
                ng = '3 6 0.70 4 1.50 2 3.00'
            else:
                pass
                
            if convim == 't':
                subtract_fwhm = target_fwhm
            else:
                subtract_fwhm = reference_fwhm

            # Seeing cuts for transient candidates (arcsec)
            transient_criteria['seeing_upper'] = 1.5 * subtract_fwhm
            transient_criteria['seeing_lower'] = max(1.0, 0.7 * subtract_fwhm)

            # Heuristic minimum area after convolution (pixel^2)
            subtract_fwhm_pix = subtract_fwhm / pixscale
            match_sigma_pix = sigma_match_pix

            convolved_source_minarea = (np.pi * (subtract_fwhm_pix / 2.0)**2)
 
            # Set saturation level
            if tu is None:
                transient_criteria['flux_upper_reference'] = saturation_level_reference
            else:
                transient_criteria['flux_upper_reference'] = tu
            if tl is None:
                transient_criteria['flux_lower_reference'] = skyval_reference - 15 * skysig_reference
            else:
                transient_criteria['flux_lower_reference'] = tl
            
            
            # Step 4: Subtration
            self.helper.print(f"{step_number}. {i+1}th Subtraction", verbose, 50)
            step_number += 1
                
            subframe_target_imglist = []
            subframe_reference_imglist = []
            subframe_subtract_imglist = []      
                            
            subframe_target_img, subframe_reference_img, subframe_subtract_img, fullframe_subtract_mask, subframe_subtract_ivpmask = self.subtract(
                target_img = reprojected_target_img,
                reference_img = reprojected_reference_img,
                target_ivpmask = reprojected_target_ivpmask,
                reference_ivpmask = reprojected_reference_ivpmask,
                id_ = i,
                save = save,
                verbose = verbose,
                visualize = visualize, 
                # HOTPANTS Parameters
                convim = convim,
                normim = normim,
                nrx = nrx,
                nry = nry,
                iu = transient_criteria['flux_upper_target'],
                il = transient_criteria['flux_lower_target'],
                tu = transient_criteria['flux_upper_reference'],
                tl = transient_criteria['flux_lower_reference'],
                ng = ng,
                # Other hotpants parameters
                ko = ko,
                bgo = bgo,
                nsx = nsx,
                nsy = nsy,
                r = r,
                **hotpants_noise,
                exclude_coords = exclude_coords,
                exclude_radius_arcsec = exclude_radius_arcsec,
                hotpants_notes = hotpants_notes)
                            
            
            reprojected_reference_img.remove(remove_main = True, remove_connected_files = True, verbose = verbose)
            subframe_target_img.remove(remove_main = False, remove_connected_files = True, verbose = verbose)
            subframe_reference_img.remove(remove_main = False, remove_connected_files = True, verbose = verbose)
            subframe_subtract_img.remove(remove_main = False, remove_connected_files = True, skip_patterns = ['*.invalidmask', '*.hotpants.json'], verbose = verbose)
            final_subtraction_mask.combine_mask(fullframe_subtract_mask.data, operation='add')
            
            output_name = subframe_target_img.savepath.savepath.name
            subframe_target_img.rename(new_name = 'sci_' + output_name, verbose = False)
            subframe_reference_img.rename(new_name = 'ref_'+ output_name, verbose = False)

            # convim 'i': sub_ has the reference PSF in the science flux scale -> aperture ZPs from conv_/sci_ fluxes
            if convim == 'i':
                if reprojected_target_ref_catalog is not None:
                    zp_stars = reprojected_target_ref_catalog.data
                    star_ra, star_dec = zp_stars['X_WORLD'], zp_stars['Y_WORLD']
                else:
                    star_ra = star_dec = None
                self._convolved_science_zp(
                    subtract_img = subframe_subtract_img,
                    star_ra = star_ra,
                    star_dec = star_dec,
                    aperture_diameter_arcsec = aperture_diameter_arcsec,
                    aperture_diameter_seeing = aperture_diameter_seeing,
                    verbose = verbose)
                if save:
                    subframe_subtract_img.write(verbose = False)

            # Step 5: Extract sources
            tbl_first = subframe_subtract_img.photometry_sex(
                target_bkg = None,  # No background for subtraction
                target_bkgrms = None,  # No background RMS for subtraction
                target_mask = subframe_subtract_ivpmask,
                sex_params = dict(SEEING_FWHM = subtract_fwhm, DETECT_MINAREA = convolved_source_minarea),
                detection_sigma = detection_sigma,
                aperture_diameter_arcsec = aperture_diameter_arcsec,
                seeing_arcsec = subframe_subtract_img.seeing, # header seeing from the image's own calibration
                aperture_diameter_seeing = aperture_diameter_seeing,  
                saturation_level = 60000,
                save = save,
                verbose = verbose,
                visualize = visualize,
                save_fig = False
            )
            # Correlated noise of the difference image: per-source k for the S/N cut, sub_ header depth (n_empty_apertures)
            noise_ratio = None
            if n_empty_apertures:
                noise_ratio = self._difference_noise_ratio(
                    subtract_img = subframe_subtract_img,
                    subtract_ivpmask = subframe_subtract_ivpmask,
                    catalog = tbl_first,
                    fwhm_pix = subtract_fwhm_pix,
                    n_empty_apertures = n_empty_apertures,
                    update_header = True,
                    verbose = verbose)
                if save:
                    subframe_subtract_img.write_header(verbose = False)
            tbl_first.apply_zp(
                target_img = subframe_subtract_img,
                save = True,
                verbose = verbose
            )
        
            # Step 6: Filter the table for significant sources
            self.helper.print(f"{step_number}. {i+1}th Transient Selection", verbose, 50)
            step_number += 1
                
            all_catalog, selected_catalog = self.select_transients(
                target_catalog = tbl_first,
                snr_lower = 5.0,
                fwhm_lower = transient_criteria['seeing_lower'],
                fwhm_upper = transient_criteria['seeing_upper'],
                flag_upper = 1,
                maskflag_upper = 1,
                class_star_lower = transient_criteria['classstar_lower'],
                elongation_upper = transient_criteria['elongation_upper'],
                flux_key = 'FLUX_AUTO',
                fluxerr_key = 'FLUXERR_AUTO',
                fwhm_key = 'FWHM_WORLD',
                flag_key = 'FLAGS',
                maskflag_key = 'IMAFLAGS_ISO',
                classstar_key = 'CLASS_STAR',
                elongation_key = 'ELONGATION',
                verbose = verbose,
                save = save,
                noise_ratio = noise_ratio,
            )
            
            candidate_catalog = selected_catalog.copy()

            subframe_subtract_img.remove(remove_main = False, remove_connected_files = True, skip_patterns = ['*.invalidmask', '*.hotpants.json', '*.transient', '*.candidate', '*.cat'], verbose = verbose)

            # Step 7: negative image & Photometry
            if negative_detection:
                self.helper.print(f"{step_number}. {i+1}th Negative Detection", verbose, 50)
                step_number += 1
                negative_subframe_subtract_img = subframe_subtract_img.copy()
                negative_subframe_subtract_img.path = subframe_subtract_img.savepath.savedir / ('inv_' + subframe_subtract_img.savepath.savepath.name)
                # ScienceImage.savepath uses .filename: without this the inverted image is never written and
                # SExtractor runs on the positive sub_ image (and save=False deletes its sub_*.cat)
                negative_subframe_subtract_img.filename = negative_subframe_subtract_img.path.name
                negative_subframe_subtract_img.data = -subframe_subtract_img.data        
                # Written here, always: photometry_sex would take an inv_ file left by an interrupted run as it is
                negative_subframe_subtract_img.write(verbose = False)

                tbl_second = negative_subframe_subtract_img.photometry_sex(
                    target_bkg = None,  # No background for subtraction
                    target_bkgrms = None,  # No background RMS for subtraction
                    target_mask = subframe_subtract_ivpmask,
                    sex_params = dict(SEEING_FWHM = subtract_fwhm, DETECT_MINAREA = convolved_source_minarea),
                    detection_sigma = detection_sigma,
                    aperture_diameter_arcsec = aperture_diameter_arcsec,
                    seeing_arcsec = negative_subframe_subtract_img.seeing, # header seeing from the image's own calibration
                    aperture_diameter_seeing = aperture_diameter_seeing,    
                    saturation_level = 60000,
                    kron_factor = kron_factor,
                    save = False,
                    verbose = verbose,
                    visualize = visualize,
                    save_fig = False
                )

                # Remove
                negative_subframe_subtract_img.remove(verbose = verbose)
                
                # Only keep the unmatched sources from the first photometry step
                if len(tbl_second.data) > 0:
                    coord_first = SkyCoord(ra=candidate_catalog.data['X_WORLD'],
                                        dec=candidate_catalog.data['Y_WORLD'],
                                        unit = 'deg')
                    coord_second = SkyCoord(ra=tbl_second.data['X_WORLD'],
                                            dec=tbl_second.data['Y_WORLD'],
                                            unit = 'deg')
                    matched_first, matched_second, unmatched_first = self.helper.cross_match(coord_first, coord_second, subtract_fwhm)
                    candidate_catalog.data = candidate_catalog.data[unmatched_first]
                    self.helper.print(f"Found {len(candidate_catalog.data)} transients after negative detection.", verbose)
                else:
                    self.helper.print("No significant sources found in the second photometry step.", verbose)
                    pass
            
                
            # Step 8: reverse subtraction (reference_img - target_img)
            if reverse_subtraction:
                self.helper.print(f"{step_number}. {i+1}th Reverse Subtraction", verbose, 50)
                step_number += 1
                if convim == 'i':
                    convim_reverse = 't'
                else:
                    convim_reverse = 'i'
                _, _, reverse_subframe_subtract_img, _, reverse_subframe_subtract_ivpmask = self.subtract(
                    target_img = reprojected_reference_img,
                    reference_img = reprojected_target_img,
                    target_ivpmask = reprojected_reference_ivpmask,
                    reference_ivpmask = reprojected_target_ivpmask,
                    id_ = i,
                    save = save,
                    verbose = verbose,
                    visualize = visualize,
                    # HOTPANTS Parameters
                    convim = convim_reverse, # Just use the same convolution image type as the target image
                    normim = normim, # Just use the same normalization image type as the target image
                    nrx = nrx,
                    nry = nry,
                    iu = transient_criteria['flux_upper_reference'],
                    il = transient_criteria['flux_lower_reference'],
                    tu = transient_criteria['flux_upper_target'],
                    tl = transient_criteria['flux_lower_target'],
                    # Other hotpants parameters
                    ko = ko,
                    bgo = bgo,
                    nsx = nsx,
                    nsy = nsy,
                    r = r,
                    # Swapped gains; no -tp: the template is now the science (sky not subtracted)
                    ig = hotpants_noise['tg'],
                    tg = hotpants_noise['ig'],
                    exclude_coords = exclude_coords,
                    exclude_radius_arcsec = exclude_radius_arcsec,
                    hotpants_notes = dict(ig = hotpants_notes.get('tg'), tg = hotpants_notes.get('ig'),
                                          tp = 'reverse: template = science (sky not subtracted)'),
                    )
                
                tbl_third = reverse_subframe_subtract_img.photometry_sex(
                    target_bkg = None,  # No background for subtraction
                    target_bkgrms = None,  # No background RMS for subtraction
                    target_mask = reverse_subframe_subtract_ivpmask,
                    sex_params = dict(SEEING_FWHM = subtract_fwhm),
                    detection_sigma = detection_sigma,
                    aperture_diameter_arcsec = [6,9,12],
                    seeing_arcsec = reverse_subframe_subtract_img.seeing, # header seeing from the image's own calibration
                    saturation_level = 60000,
                    save = save,
                    verbose = verbose,
                    visualize = visualize,
                    save_fig = False
                )
                # The k of this image for its S/N cut (no header: the image is removed below)
                noise_ratio_reverse = None
                if n_empty_apertures:
                    noise_ratio_reverse = self._difference_noise_ratio(
                        subtract_img = reverse_subframe_subtract_img,
                        subtract_ivpmask = reverse_subframe_subtract_ivpmask,
                        catalog = tbl_third,
                        fwhm_pix = subtract_fwhm_pix,
                        n_empty_apertures = n_empty_apertures,
                        update_header = False,
                        verbose = verbose)
            
                # Step 6: Filter the table for significant sources
                all_catalog, selected_catalog = self.select_transients(
                    target_catalog = tbl_third,
                    snr_lower = 5.0,
                    fwhm_lower = transient_criteria['seeing_lower'],
                    fwhm_upper = transient_criteria['seeing_upper'],
                    flag_upper = 1,
                    maskflag_upper = 1,
                    class_star_lower = transient_criteria['classstar_lower'],
                    elongation_upper = transient_criteria['elongation_upper'],
                    flux_key = 'FLUX_AUTO',
                    fluxerr_key = 'FLUXERR_AUTO',
                    fwhm_key = 'FWHM_WORLD',
                    flag_key = 'FLAGS',
                    maskflag_key = 'IMAFLAGS_ISO',
                    classstar_key = 'CLASS_STAR',
                    elongation_key = 'ELONGATION',
                    verbose = verbose,
                    save = False,
                    noise_ratio = noise_ratio_reverse,
                )

                # Remove 
                reverse_subframe_subtract_img.remove(verbose = verbose)
                reverse_subframe_subtract_ivpmask.remove(verbose = verbose)
                
                # Match the first and third photometry results
                if len(selected_catalog.data) > 0:
                    coord_first = SkyCoord(ra=candidate_catalog.data['X_WORLD'],
                                        dec=candidate_catalog.data['Y_WORLD'],
                                        unit = 'deg')
                    coord_third = SkyCoord(ra=selected_catalog.data['X_WORLD'],
                                            dec=selected_catalog.data['Y_WORLD'],
                                            unit = 'deg')
                    matched_first, matched_third, unmatched_first = self.helper.cross_match(coord_first, coord_third, subtract_fwhm * 2)
                    candidate_catalog.data = candidate_catalog.data[unmatched_first]
                else:
                    self.helper.print("No significant sources found in the third photometry step.", verbose)
                    pass
            
            # Variable source rejection. If variable, keep them as candidates. If not variable, keep them as transients.
            transient_catalog = None
            if reject_variable_sources:
                # Match the first photometry results with the reference catalog to reject variable sources
                transient_catalog = Catalog(path = candidate_catalog.savepath.transientcatalogpath, catalog_type = 'transient', load = False, target_img = candidate_catalog.target_img)
                transient_catalog.data = candidate_catalog.data
                if len(transient_catalog.data) > 0:
                    coord_first = SkyCoord(ra=transient_catalog.data['X_WORLD'],
                                        dec=transient_catalog.data['Y_WORLD'],
                                        unit = 'deg')
                    coord_second = SkyCoord(ra=reference_catalog.data['X_WORLD'],
                                            dec=reference_catalog.data['Y_WORLD'],
                                            unit = 'deg')
                    matched_first, matched_second, unmatched_first = self.helper.cross_match(coord_first, coord_second, subtract_fwhm)
                    transient_catalog.data = transient_catalog.data[unmatched_first]
                    self.helper.print(f"Found {len(transient_catalog.data)} transients after variable source rejection.", verbose)
                    if len(transient_catalog.data) > 0:
                        transient_catalog = transient_catalog.apply_zp(
                            target_img = subframe_subtract_img,
                            save = True,
                            verbose = verbose)
                if save and len(transient_catalog.data) == 0:
                    transient_catalog.write(verbose = verbose)   # none left: replace an earlier .transient
                        
                if save_transient_figure:
                    all_transients = transient_catalog.data[:show_transient_numbers]
                    ra = all_transients['X_WORLD']
                    dec = all_transients['Y_WORLD']
                    idx = all_transients['NUMBER']
                    if len(all_transients) > 0:
                        self.show_transient_positions(
                            science_img = subframe_target_img,
                            reference_img = subframe_reference_img,
                            subtracted_img = subframe_subtract_img,
                            x_list = ra,
                            y_list = dec,
                            idx_list = idx,
                            coord_type = 'coord',
                            zoom_radius_pixel = 30,
                            downsample = 1,
                            ncols = 3,
                            cmap = 'viridis',
                            scale = 'zscale',
                            subtitles = [f'Science', f'Reference', f'Subtracted'],
                            transient_type = 'transient',
                            save = save,
                            visualize = visualize
                        )
                    
                if len(candidate_catalog.data) > 0:
                    candidate_catalog = candidate_catalog.apply_zp(
                        target_img = subframe_subtract_img,
                        save = True,
                        verbose = verbose
                    )   
                elif save:
                    # none left after the negative/reverse passes: replace the unfiltered .candidate written by select_transients
                    candidate_catalog.write(verbose = verbose)
                if save_candidate_figure:
                    all_candidates = candidate_catalog.data[:show_candidate_numbers]
                    ra = all_candidates['X_WORLD']
                    dec = all_candidates['Y_WORLD']
                    idx = all_candidates['NUMBER']
                    if len(all_candidates) > 0:
                        self.show_transient_positions(
                            science_img = subframe_target_img,
                            reference_img = subframe_reference_img,
                            subtracted_img = subframe_subtract_img,
                            x_list = ra,
                            y_list = dec,
                            idx_list = idx,
                            coord_type = 'coord',
                            zoom_radius_pixel = 30,
                            downsample = 1,
                            ncols = 3,
                            cmap = 'viridis',
                            scale = 'zscale',
                            subtitles = [f'Science', f'Reference', f'Subtracted'],
                            transient_type = 'candidate',
                            save = save,
                            visualize = visualize
                            )
                    
            else:
                if len(candidate_catalog.data) > 0:
                    candidate_catalog = candidate_catalog.apply_zp(
                        target_img = subframe_subtract_img,
                        save = True,
                        verbose = verbose
                    )   
                elif save:
                    # none left after the negative/reverse passes: replace the unfiltered .candidate written by select_transients
                    candidate_catalog.write(verbose = verbose)
                if save_candidate_figure:
                    all_candidates = candidate_catalog.data[:show_candidate_numbers]
                    ra = all_candidates['X_WORLD']
                    dec = all_candidates['Y_WORLD']
                    idx = all_candidates['NUMBER']
                    if len(all_candidates) > 0:
                        self.show_transient_positions(
                            science_img = subframe_target_img,
                            reference_img = subframe_reference_img,
                            subtracted_img = subframe_subtract_img,
                            x_list = ra,
                            y_list = dec,
                            idx_list = idx,
                            coord_type = 'coord',
                            zoom_radius_pixel = 30,
                            downsample = 1,
                            ncols = 3,
                            cmap = 'viridis',
                            scale = 'zscale',
                            subtitles = [f'Science', f'Reference', f'Subtracted'],
                            transient_type = 'candidate',
                            save = save,
                            visualize = visualize
                            )
                            
            final_subtraction_mask.write(verbose = False)
            subtracted_catalogs.append(all_catalog)
            candidate_catalogs.append(candidate_catalog)
            transient_catalogs.append(transient_catalog)
            subframe_target_img.clear(verbose = False)
            subframe_reference_img.clear(verbose = False)
            subframe_subtract_img.clear(verbose = False)
            subframe_target_imglist.append(subframe_target_img)
            subframe_reference_imglist.append(subframe_reference_img)
            subframe_subtract_imglist.append(subframe_subtract_img)     
        return subtracted_catalogs, candidate_catalogs, transient_catalogs, subframe_target_imglist, subframe_reference_imglist, subframe_subtract_imglist

    def _convolved_science_zp(self,
                              subtract_img: ScienceImage,
                              star_ra,
                              star_dec,
                              aperture_diameter_arcsec,
                              aperture_diameter_seeing,
                              min_stars: int = 10,
                              verbose: bool = True) -> dict:
        """
        Aperture ZPs of a difference image made with convim 'i' (hotpants -c i: science convolved to the reference
        PSF). With -n i (normim, default) hotpants keeps sub_ in the flux scale of the science, but its sources have
        the reference PSF, so the science header ZP_APER_k it carries (aperture losses of the science PSF) make
        aperture magnitudes on sub_ too faint. Per aperture k with a ZP_APER_k in the header of subtract_img:
        dZP_k = 2.5 log10(median over stars of F_conv,k / F_sci,k), F = aperture sum minus the 3-sigma-clipped mean of
        an annulus (radii max(15", r_max + 5") to that + 10"), on conv_<name> (hotpants -oci output: the convolved
        science, science flux scale) and sci_<name> (the science subframe) next to sub_<name>, same pixel grid as
        subtract_img (its data in memory).
        Apertures: aperture_diameter_arcsec, then aperture_diameter_seeing x the header SEEING (science seeing), in
        the order of the catalog columns MAG_APER, MAG_APER_1, ... (index k = position in that list, as for
        AperturePhotometry.sex_photometry). Stars: star_ra / star_dec (deg) whose box lies inside the images with
        finite pixels and no hotpants fill (0 < |value| < 1e-20, e.g. above iu/tu in sub_); per aperture the stars
        with a positive science flux there.
        Per aperture with at least min_stars stars and a median ratio in [0.5, 1.05] (a convolution with a unit-sum
        kernel can only lower the light inside an aperture), in the header of subtract_img (in memory):
        ZP_APER_k += dZP_k, HIERARCH ZPSCI_APER_k = the science value, HIERARCH DZPCONV_APER_k = dZP_k. The other
        apertures keep the science ZP_APER_k and get no ZPSCI/DZPCONV card. ZPCONV = 'APPLIED' (all corrected),
        'PARTIAL' (some; the others named in its comment and a printed warning) or 'SKIPPED' (none, or no conv_/sci_
        file, no ZP_APER_k, no stars, or an error while measuring: reason in its comment, printed warning);
        ZPCONVN = number of stars measured. Reads sci_/conv_ (memory maps), writes no file; does not raise.

        Returns
        -------
        dict
            status ('APPLIED', 'PARTIAL' or 'SKIPPED'), reason, n_stars, dzp ({ZP key: dZP_k} of the corrected).
        """
        header = subtract_img.header
        sub = Path(subtract_img.path)
        name = sub.name[len('sub_'):] if sub.name.startswith('sub_') else sub.name
        sci, conv = sub.with_name('sci_' + name), sub.with_name('conv_' + name)
        diameters = [float(d) for d in np.atleast_1d(aperture_diameter_arcsec)]
        seeing = subtract_img.seeing
        if aperture_diameter_seeing is not None and seeing is not None:
            diameters += [seeing * float(k) for k in np.atleast_1d(aperture_diameter_seeing)]
        apertures = {('ZP_APER' if k == 0 else f'ZP_APER_{k}'): d for k, d in enumerate(diameters)}
        apertures = {key: d for key, d in apertures.items() if key in header}
        result = dict(status = 'SKIPPED', reason = None, n_stars = 0, dzp = dict())

        def _skip(reason):
            result['reason'] = reason
            header['ZPCONV'] = ('SKIPPED', reason[:46].encode('ascii', 'replace').decode())   # FITS cards are ASCII
            header['ZPCONVN'] = (result['n_stars'], 'stars of the convim i ZP correction')
            print(f"[Subtract] Warning: {sub.name}: convim i ZP correction skipped ({reason}); ZP_APER_k = science values", flush = True)
            return result

        if len(apertures) == 0:
            return _skip('no ZP_APER_k in the header')
        if not (sci.exists() and conv.exists()):
            return _skip(f'no {sci.name if not sci.exists() else conv.name}')
        if star_ra is None or len(star_ra) == 0:
            return _skip('no reference stars')

        try:   # a measurement error (file, WCS, photometry) skips the correction instead of failing the DIA
            scale = float(np.mean(subtract_img.pixelscale))   # arcsec / px
            radii = np.array(list(apertures.values())) / 2 / scale
            r_in = max(15.0 / scale, radii.max() + 5.0 / scale)
            r_out = r_in + 10.0 / scale
            b = int(np.ceil(r_out)) + 2
            yy, xx = np.mgrid[-b:b + 1, -b:b + 1]
            x, y = subtract_img.wcs.all_world2pix(np.asarray(star_ra, float), np.asarray(star_dec, float), 0)
            ratios = []   # per star: F_conv,k / F_sci,k, NaN where F_sci,k <= 0
            sub_data = subtract_img.data   # in memory (with save=False its file is already gone)
            with fits.open(sci, memmap = True) as hdul_sci, fits.open(conv, memmap = True) as hdul_conv:
                ny, nx = hdul_sci[0].shape
                for xi, yi in zip(x, y):
                    if not (np.isfinite(xi) and np.isfinite(yi)):
                        continue
                    xa, ya = int(round(xi)), int(round(yi))
                    if not (b <= xa < nx - b and b <= ya < ny - b):
                        continue
                    box = (slice(ya - b, ya + b + 1), slice(xa - b, xa + b + 1))
                    cuts = [np.array(d[box], dtype = float) for d in (hdul_sci[0].data, hdul_conv[0].data, sub_data)]
                    if not all(np.all(np.isfinite(c) & ~((np.abs(c) > 0) & (np.abs(c) < 1e-20))) for c in cuts):
                        continue
                    rr = np.hypot(xx - (xi - xa), yy - (yi - ya))
                    annulus = (rr >= r_in) & (rr < r_out)
                    aper = [CircularAperture((xi - xa + b, yi - ya + b), r = r) for r in radii]
                    f_sci, f_conv = (np.array([float(t[f'aperture_sum_{i}'][0]) for i in range(len(aper))])
                                     for t in (aperture_photometry(c - sigma_clipped_stats(c[annulus], sigma = 3.0)[0], aper)
                                               for c in cuts[:2]))
                    if np.any(f_sci > 0):
                        with np.errstate(divide = 'ignore', invalid = 'ignore'):
                            ratios.append(np.where(f_sci > 0, f_conv / f_sci, np.nan))
            ratios = np.array(ratios).reshape(-1, len(apertures))
            n_k = np.isfinite(ratios).sum(axis = 0)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)   # an aperture without any star: NaN
                median_ratio = np.nanmedian(ratios, axis = 0) if len(ratios) else np.full(len(apertures), np.nan)
        except Exception as e:
            return _skip(f'{type(e).__name__}: {e}')
        result['n_stars'] = len(ratios)

        # Per aperture: corrected only with >= min_stars stars and a median ratio in [0.5, 1.05]
        skipped = []
        for (key, _), ratio, n in zip(apertures.items(), median_ratio, n_k):
            if n < min_stars or not (0.5 <= ratio <= 1.05):
                skipped.append(f"{key[len('ZP_'):]} ({n} stars, ratio {ratio:.3f})")
                continue
            dzp = float(2.5 * np.log10(ratio))
            zp_science = float(header[key])
            suffix = key[len('ZP_'):]
            header[f'ZPSCI_{suffix}'] = (zp_science, 'science ZP, uncorrected')
            header[f'DZPCONV_{suffix}'] = (dzp, 'convim i ZP correction')
            header[key] = (zp_science + dzp, f'Zeropoint for MAG_{suffix}, convim i')
            result['dzp'][key] = dzp
        if len(result['dzp']) == 0:
            return _skip('no aperture passed: ' + '; '.join(skipped))
        if skipped:
            result['status'] = 'PARTIAL'
            result['reason'] = 'not corrected: ' + '; '.join(skipped)
            header['ZPCONV'] = ('PARTIAL', ('not corrected: ' + ' '.join(k.split(' ')[0] for k in skipped))[:46])
            print(f"[Subtract] Warning: {sub.name}: convim i ZP correction {result['reason']}; those ZP_APER_k = science values", flush = True)
        else:
            result['status'] = 'APPLIED'
            header['ZPCONV'] = ('APPLIED', 'ZP_APER_k += DZPCONV_APER_k (convim i)')
        header['ZPCONVN'] = (len(ratios), 'stars of the convim i ZP correction')
        self.helper.print(f"convim i ZP correction from {len(ratios)} stars: "
                          + ', '.join(f'{k} {v:+.4f}' for k, v in result['dzp'].items()), verbose)
        return result

    def _difference_noise_ratio(self,
                                subtract_img: ScienceImage,
                                subtract_ivpmask: Mask,
                                catalog: Catalog,
                                fwhm_pix: float,
                                n_empty_apertures: int,
                                update_header: bool = True,
                                verbose: bool = True) -> np.ndarray:
        """
        Correlated-noise ratio k of a difference image (find_transients n_empty_apertures). SNR = FLUX_AUTO /
        FLUXERR_AUTO takes the SExtractor pixel sigma as white noise; the pixels of a difference image are correlated
        (convolution, resampling), so aperture sums are noisier by k.
        k(r) = AperturePhotometry._empty_aperture_ratios (no annulus) with the scalar sigma = SKYSIG of catalog
        (SExtractor global rms of this image, unchanged) and up to n_empty_apertures random empty circles (fixed seed)
        on the pixels of subtract_img (in memory) minus the mesh background SExtractor took out of FLUX_AUTO on this
        image (target_bkg None): photutils Background2D with BACK_SIZE / BACK_FILTERSIZE of the image's SExtractor
        configuration (default 64 / 3), 3-sigma clip and SExtractorBackground, so that background structure larger
        than the mesh, not in the noise of FLUX_AUTO, stays out of k. Masked (mesh and circles): subtract_ivpmask,
        non-finite and |value| < 1e-20 pixels. Two separate measurements, so
        that a failure of the second keeps the first: the S/N cut at radius 0.5, 0.75 and 1.0 x fwhm_pix (empty =
        no invalid pixel within 1.0 x fwhm_pix) and, with update_header, the header depth at the radii
        sqrt(NPIX_APER_k / pi) of the catalog's circular apertures (empty within the largest of them).
        Per source: k at the area min(NPIX_AUTO, pi fwhm_pix^2), linear in the area pi r^2 over the three PSF radii,
        clamped at the ends (a larger Kron area gets the 1 FWHM value, a few to 20 per cent below the noise of its
        aperture: k(10")/k(1 FWHM) 1.02-1.22 in injection tests, conservative for completeness; NaN for every source
        when none of them is measured).
        Not measured: fewer than max(n_empty_apertures // 4, 10) empty circles for a radius, or an error while
        measuring (one printed warning per measurement); an error while preparing the pixels, mask or mesh background
        (e.g. an image smaller than one mesh: nothing measured, one printed warning); no SKYSIG (empty catalog) or
        SKYSIG not finite and positive (nothing measured, printed warning).
        With update_header, for each MAG_<s> column apply_zp uses (not all 0) with an NPIX_<s> column, ZP_<s> in the
        header of subtract_img and a positive median area A_s of NPIX_<s> (median, not mean: a few huge spurious
        detections of a difference image move the mean NPIX_AUTO; NPIX_APER_k is constant), with k_s = the measured
        value for MAG_APER* (circular) and, for the others (AUTO), the circular values interpolated in the area at A_s
        (clamped; as photometric_calibration), 1 when not measured:
        - catalog.data: UL3_<s> / UL5_<s> = -2.5 log10(3 / 5 x SKYSIG x sqrt(A_s) x k_s) (one value for all rows), so
          that apply_zp gives UL3SKY_<s> / UL5SKY_<s> equal to the header values below;
        - header (memory): SKYSIG = SKYSIG of catalog, NOISE_RATIO_<s> = k_s, UL3SKY_<s> / UL5SKY_<s> = ZP_<s> +
          UL3_<s> / UL5_<s> (the depth of photometric_calibration with n_empty_apertures), NOISE_RATIO_OK = every
          catalog aperture measured, NOISE_RATIO_FWHM = k at r = fwhm_pix (only when measured); the science values
          they replace are kept as SKYSIGSCI, NOISE_RATIOSCI_<s>, UL3SKYSCI_<s>, UL5SKYSCI_<s> and NOISE_RATIOSCI_OK
          (as ZPSCI_* in _convolved_science_zp). DIFNOISE = 'APPLIED' (every PSF radius and catalog aperture
          measured), 'PARTIAL' (some; the missing ones in its comment) or 'NORATIO' (none: k = 1 for the S/N cut,
          SKYSIG and depths of the difference image with ratio 1). Without SKYSIG the header is unchanged except
          DIFNOISE = 'SKIPPED' (reason in its comment) and no UL3_/UL5_ column is added.
        Writes no file; a measurement error does not raise.

        Returns
        -------
        np.ndarray
            k per row of catalog (NaN: not measured).
        """
        data = catalog.data
        name = Path(str(subtract_img.path)).name
        sigma = float(data['SKYSIG'][0]) if len(data) > 0 else np.nan
        if not (np.isfinite(sigma) and sigma > 0):
            reason = 'no SKYSIG (no source)' if len(data) == 0 else f'SKYSIG not finite/positive ({sigma:.3g})'
            print(f"[Subtract] Warning: {name}: difference-image noise not measured ({reason}); transient S/N not "
                  "corrected" + ("; header SKYSIG/UL3SKY/UL5SKY = science values" if update_header else ""), flush = True)
            if update_header:
                subtract_img.header['DIFNOISE'] = ('SKIPPED', reason[:46])
            return np.full(len(data), np.nan)

        header = subtract_img.header if update_header else None
        mag_keys, areas = [], dict()   # magnitude columns of the header depth (as apply_zp) and their median areas
        if update_header:
            for mag_key in data.colnames:
                npix_key, zp_key = mag_key.replace('MAG_', 'NPIX_'), mag_key.replace('MAG_', 'ZP_')
                if (mag_key.startswith('MAG_') and not np.all(data[mag_key] == 0) and npix_key in data.colnames
                        and zp_key in header):
                    # median: a difference-image catalog holds a few huge spurious NPIX_AUTO (up to ~5e7 px) that move
                    # the mean; NPIX_APER_k is one constant per column, so circular apertures are unaffected (NaN -> NaN)
                    area = float(np.median(data[npix_key]))
                    if np.isfinite(area) and area > 0:
                        mag_keys.append(mag_key)
                        areas[mag_key] = area
        psf_factors = (0.5, 0.75, 1.0)
        psf_radii = np.array([f * fwhm_pix for f in psf_factors])
        area_cap = np.pi * psf_radii[-1]**2
        circular = [k for k in mag_keys if k.startswith('MAG_APER')]
        circular_radii = np.array([np.sqrt(areas[k] / np.pi) for k in circular])
        n = int(n_empty_apertures)
        try:   # a measurement error leaves k unmeasured (NaN) instead of failing the DIA
            from astropy.stats import SigmaClip
            from photutils.background import Background2D, SExtractorBackground
            pixels = self.helper.to_native(subtract_img.data)
            mask = ~np.isfinite(pixels) | ((pixels > -1e-20) & (pixels < 1e-20))   # as _empty_aperture_ratios
            if subtract_ivpmask is not None:
                mask |= np.asarray(subtract_ivpmask.data).astype(bool)
            # The mesh background SExtractor takes out of FLUX_AUTO here (target_bkg None: BACK_TYPE AUTO, BACKPHOTO_TYPE
            # GLOBAL, BACK_SIZE / BACK_FILTERSIZE of its configuration, '<size>' or '<width>,<height>'; if absent
            # 64 / 3 as default.sexconfig): structure larger than the mesh is not in the noise of FLUX_AUTO
            sexconfig = self.helper.load_config(subtract_img.config['SEX_CONFIG'])

            def _mesh(key, default):   # SExtractor '<size>' or '<width>,<height>' -> (ny, nx)
                values = [int(float(v)) for v in str(sexconfig.get(key, default)).split(',')]
                return (values[-1], values[0])

            box_size, filter_size = _mesh('BACK_SIZE', 64), _mesh('BACK_FILTERSIZE', 3)
            if pixels.shape[0] < box_size[0] or pixels.shape[1] < box_size[1]:
                raise ValueError(f'image {pixels.shape} smaller than the background mesh {box_size}')
            background = Background2D(pixels, box_size, mask = mask, filter_size = filter_size,
                                      sigma_clip = SigmaClip(sigma = 3.0), bkg_estimator = SExtractorBackground())
            # NaN at the invalid pixels: they stay out of the empty circles after the subtraction
            pixels = np.where(mask, np.nan, pixels - background.background)
            del background
            prepare_error = None
        except Exception as e:
            prepare_error = f'{type(e).__name__}: {e}'

        def _measure(radii):   # (ratios, error text or None); NaN ratios when not measured
            if len(radii) == 0:
                return np.array([]), None
            if prepare_error is not None:
                return np.full(len(radii), np.nan), prepare_error
            try:
                return AperturePhotometry._empty_aperture_ratios(pixels, sigma, mask, radii, None, n), None
            except Exception as e:
                return np.full(len(radii), np.nan), f'{type(e).__name__}: {e}'

        def _interp(area, radii, ratios):   # linear in pi r^2 over the measured radii, clamped; NaN when none measured
            finite = np.isfinite(ratios)
            if not finite.any():
                return np.full(np.shape(area), np.nan)
            nodes = np.pi * radii[finite]**2
            order = np.argsort(nodes)
            return np.interp(area, nodes[order], ratios[finite][order])

        k_psf, error_psf = _measure(psf_radii)
        k_circular, error_circular = _measure(circular_radii)
        missing = []   # for the warnings and the DIFNOISE comment
        if prepare_error is not None:   # pixels, mask or mesh background: nothing measured, one warning
            print(f"[Subtract] Warning: {name}: difference-image noise not measured ({prepare_error}): transient S/N "
                  "not corrected (k = 1)" + ("; header depth with ratio 1" if update_header else ""), flush = True)
        for what, ratios, error, effect in (('PSF radii', k_psf, error_psf, 'transient S/N not corrected (k = 1)'),
                                            ('catalog apertures', k_circular, error_circular, 'header depth with ratio 1')):
            finite = np.isfinite(ratios)
            if not finite.all():
                missing.append(what if not finite.any() else f'some {what}')
                if prepare_error is not None:
                    continue
                cause = error if error is not None else f'fewer than {max(n // 4, 10)} empty apertures'
                print(f"[Subtract] Warning: {name}: difference-image noise at the {what} not measured "
                      + (f"for some ({cause}): interpolated from the others" if finite.any() else f"({cause}): {effect}"),
                      flush = True)

        k_source = _interp(np.fmin(np.asarray(data['NPIX_AUTO'], dtype = float), area_cap), psf_radii, k_psf)
        self.helper.print(f"{name}: difference-image noise ratio k (SKYSIG {sigma:.4g}) at r = "
                          + ', '.join(f'{f:g}' for f in psf_factors) + ' FWHM: '
                          + ', '.join(f'{k:.3f}' for k in k_psf), verbose)

        if update_header:
            def _keep_science(base, suffix = None):   # the science value replaced below, as ZPSCI_*
                key = base if suffix is None else f'{base}_{suffix}'
                if key in header:
                    header[f'{base}SCI' if suffix is None else f'{base}SCI_{suffix}'] = (header[key], 'science value')
            _keep_science('SKYSIG')
            header['SKYSIG'] = (sigma, 'Global background noise in ADU')
            measured_circular = dict(zip(circular, k_circular))
            for mag_key in mag_keys:
                suffix = mag_key[len('MAG_'):]
                k_s = float(measured_circular[mag_key] if mag_key in measured_circular
                            else _interp(areas[mag_key], circular_radii, k_circular))
                ratio = k_s if np.isfinite(k_s) else 1.0
                for base in ('NOISE_RATIO', 'UL3SKY', 'UL5SKY'):
                    _keep_science(base, suffix)
                header[f'NOISE_RATIO_{suffix}'] = ((ratio, "empty-aperture/SKYSIG noise") if np.isfinite(k_s)
                                                   else (1.0, "not measured: ratio 1"))
                zp = float(header[f'ZP_{suffix}'])
                for n_sigma in (3, 5):
                    ul = float(-2.5 * np.log10(n_sigma * sigma * np.sqrt(areas[mag_key]) * ratio))
                    data[f'UL{n_sigma}_{suffix}'] = np.full(len(data), ul)
                    header[f'UL{n_sigma}SKY_{suffix}'] = (zp + ul, f"{n_sigma}-sigma depth for {mag_key}")
            _keep_science('NOISE_RATIO', 'OK')
            header['NOISE_RATIO_OK'] = (bool(np.isfinite(k_circular).all()), "all NOISE_RATIO_* measured")
            if np.isfinite(k_psf).any():
                header['NOISE_RATIO_FWHM'] = (float(_interp(area_cap, psf_radii, k_psf)), 'k at r = 1 FWHM, S/N cut')
            if not missing:
                header['DIFNOISE'] = ('APPLIED', 'SKYSIG UL3SKY UL5SKY NOISE_RATIO: difference')
            elif np.isfinite(k_psf).any() or np.isfinite(k_circular).any():
                header['DIFNOISE'] = ('PARTIAL', ('not measured: ' + ', '.join(missing))[:46])
            else:
                header['DIFNOISE'] = ('NORATIO', 'no k measured: ratio 1, S/N not corrected')
        return k_source

    def select_transients(self,
                            target_catalog: Catalog,
                            snr_lower: float = 5.0,
                            fwhm_lower: float = 1.5,
                            fwhm_upper: float = 5.0,
                            flag_upper: int = 1,
                            maskflag_upper: int = 1,
                            class_star_lower: float = 0.9,
                            elongation_upper: float = 1.3,
                            flux_key: str = 'FLUX_AUTO',
                            fluxerr_key: str = 'FLUXERR_AUTO',
                            fwhm_key: str = 'FWHM_WORLD',
                            flag_key: str = 'FLAGS',
                            maskflag_key: str = 'NIMAFLAGS_ISO',
                            classstar_key: str = 'CLASS_STAR',
                            elongation_key: str = 'ELONGATION',
                            verbose: bool = True,
                            save: bool = True,
                            noise_ratio: Union[float, np.ndarray] = None):
        """
        Select valid sources from the catalog based on SNR, flags, class star, and elongation.
        
        Parameters
        ----------
        target_catalog : Catalog
            The catalog to select sources from.
        snr_lower : float, optional
            The lower limit for the SNR.    
        fwhm_lower : float, optional
            The lower limit for the FWHM.
        fwhm_upper : float, optional
            The upper limit for the FWHM.
        flag_upper : int, optional
            The upper limit for the flags.
        maskflag_upper : int, optional
            The upper limit for the mask flags.
        class_star_lower : float, optional
            The lower limit for the class star.
        elongation_upper : float, optional
            The upper limit for the elongation.
        flux_key : str, optional
            The key for the flux.
        fluxerr_key : str, optional
            The key for the flux error.
        fwhm_key : str, optional
            The key for the FWHM.
        flag_key : str, optional
            The key for the flags.
        maskflag_key : str, optional    
            The key for the mask flags.
        classstar_key : str, optional
            The key for the class star.
        elongation_key : str, optional
            The key for the elongation.
        verbose : bool, optional    
            Whether to print verbose output.
        save : bool, optional
            Whether to save the catalog.
        noise_ratio : float or array, optional
            Measured / predicted noise of the flux error per source (one value or one per row of target_catalog;
            find_transients n_empty_apertures). None (default): the S/N cut is on SNR, as before. Given: columns
            NOISE_RATIO (the values as given, NaN kept) and SNR_CORR = SNR / max(NOISE_RATIO, 1) (NaN taken as 1:
            correlated noise does not lower the variance of an aperture sum, a value below 1 is sampling noise) after
            SNR, and the S/N cut (SNR_CORR > snr_lower) and FLAG_SNR are on SNR_CORR, so with snr_lower >= 0 the
            selected sources are a subset of those with noise_ratio None. SNR (= flux / flux error) and the flux
            error are unchanged.

        Returns
        -------
        (target_catalog, candidate_catalog) : Tuple[Catalog, Catalog]
            The target catalog and the candidate catalog.
        """
        
        target_catalog_data = target_catalog.data
        target_catalog_data['SNR'] = target_catalog_data[flux_key] / target_catalog_data[fluxerr_key]
        snr_key = 'SNR'
        if noise_ratio is not None:
            ratio = np.array(np.broadcast_to(np.asarray(noise_ratio, dtype = float), (len(target_catalog_data),)))
            target_catalog_data['NOISE_RATIO'] = ratio
            target_catalog_data['SNR_CORR'] = target_catalog_data['SNR'] / np.fmax(ratio, 1.0)   # fmax: NaN -> 1
            snr_key = 'SNR_CORR'
        if fwhm_key.upper() == 'FWHM_WORLD':
            target_catalog_data['SEEING'] = target_catalog_data['FWHM_WORLD'] * 3600
            fwhm_key = 'SEEING'
        
        snr_lower_idx = (target_catalog_data[snr_key] > snr_lower)
        fwhm_lower_idx = (target_catalog_data[fwhm_key] > fwhm_lower)
        fwhm_upper_idx = (target_catalog_data[fwhm_key] < fwhm_upper)
        flag_upper_idx = (target_catalog_data[flag_key] < flag_upper)
        maskflag_upper_idx = (target_catalog_data[maskflag_key] < maskflag_upper)
        classstar_lower_idx = (target_catalog_data[classstar_key] > class_star_lower)
        elongation_upper_idx = (target_catalog_data[elongation_key] < elongation_upper)
        all_idx = snr_lower_idx & fwhm_lower_idx & fwhm_upper_idx & flag_upper_idx & maskflag_upper_idx & classstar_lower_idx & elongation_upper_idx
        
        target_catalog_data['FLAG_SNR'] = snr_lower_idx
        target_catalog_data['FLAG_FWHM'] = fwhm_lower_idx & fwhm_upper_idx
        target_catalog_data['FLAG_MASK'] = maskflag_upper_idx
        target_catalog_data['FLAG_CLASS_STAR'] = classstar_lower_idx
        target_catalog_data['FLAG_ELONGATION'] = elongation_upper_idx
        target_catalog_data['FLAG_Transient'] = all_idx
        # Update the flags
        
        candidate_catalog = Catalog(path = target_catalog.savepath.candidatecatalogpath, catalog_type = 'candidate', load = False, target_img = target_catalog.target_img)
        candidate_catalog.data = target_catalog_data[all_idx]
        target_catalog.data = target_catalog_data
        
        if verbose:
            self.helper.print(f"Filtering sources based on criteria:", verbose)
            self.helper.print(f"{snr_key} > {snr_lower}: {np.sum(snr_lower_idx)}", verbose)
            self.helper.print(f"{fwhm_key} > {fwhm_lower} and FWHM < {fwhm_upper}: {np.sum(fwhm_lower_idx & fwhm_upper_idx)}", verbose)
            self.helper.print(f"{flag_key} < {flag_upper}: {np.sum(flag_upper_idx)}", verbose)
            self.helper.print(f"{maskflag_key} < {maskflag_upper}: {np.sum(maskflag_upper_idx)}", verbose)
            self.helper.print(f"{classstar_key} > {class_star_lower}: {np.sum(classstar_lower_idx)}", verbose)
            self.helper.print(f"{elongation_key} < {elongation_upper}: {np.sum(elongation_upper_idx)}", verbose)
            self.helper.print(f'Sources with all criteria met: {np.sum(all_idx)}', verbose)

        if save:
            target_catalog.write(verbose = verbose)
            candidate_catalog.write(verbose = verbose)
        
        return target_catalog, candidate_catalog
        
    def show_transient_positions(
        self,
        science_img: Union[ScienceImage, ReferenceImage],
        reference_img: Union[ScienceImage, ReferenceImage],
        subtracted_img: Union[ScienceImage, ReferenceImage],
        x_list: list,
        y_list: list,
        idx_list: list = None,
        coord_type='coord',
        zoom_radius_pixel=30,
        downsample=1,
        cmap='viridis',
        scale='zscale',
        ncols=2,
        subtitles: list = None,
        transient_type: str = 'transient',
        save: bool = True,
        visualize: bool = True
        ):
        """
        Show the transient positions on the science, reference, and subtracted images.
        
        Parameters
        ----------
        science_img : ScienceImage
            The science image.
        reference_img : ReferenceImage
            The reference image.
        subtracted_img : ScienceImage
            The subtracted image.
        x_list : list
            The list of x coordinates.
        y_list : list
            The list of y coordinates.
        idx_list : list, optional
            The list of indices.
        coord_type : str, optional
            The coordinate type. ['coord', 'pixel']
        zoom_radius_pixel : int, optional
            The zoom radius in pixels.
        downsample : int, optional
            The downsample factor.
        cmap : str, optional
            The colormap.
        scale : str, optional
            The scale. ['linear', 'log', 'sqrt', 'arcsinh']
        ncols : int, optional
            The number of columns.
        subtitles : list, optional
            The subtitles for the images.
        transient_type : str, optional
            The transient type. ['transient', 'candidate']
        save : bool, optional
            Whether to save the figure.
        visualize : bool, optional
            Whether to visualize the figure.
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        axes : list
            The axes.
        """
        import math
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        import numpy as np
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        if len(x_list) != len(y_list):
            raise ValueError("x_list and y_list must have the same length.")

        n_transients = len(x_list)
        n_rows = math.ceil(n_transients / ncols)

        height, width = science_img.data.shape
        aspect = width / height  # image aspect ratio

        # === Outer GridSpec: Controls spacing between triplets ===
        fig = plt.figure(figsize=(3 * ncols * aspect * 1.2, 2.5 * n_rows))
        outer_grid = gridspec.GridSpec(n_rows, ncols, figure=fig, wspace=0.3, hspace=0.6)  

        img_list = [science_img, reference_img, subtracted_img]
        subtitles = subtitles or ['Science', 'Reference', 'Residual']
        axes = []

        for idx, (x, y) in enumerate(zip(x_list, y_list)):
            row = idx // ncols
            col = idx % ncols
            idx_label = idx_list[idx] if idx_list is not None else None

            # Inner grid: 3 columns per triplet (science, ref, residual)
            inner_grid = gridspec.GridSpecFromSubplotSpec(
                1, 3, subplot_spec=outer_grid[row, col], wspace=0.15  # spacing within triplet
            )

            triplet_axes = [fig.add_subplot(inner_grid[0, j]) for j in range(3)]
            axes.extend(triplet_axes)

            # Plot images
            for j, (img, subtitle) in enumerate(zip(img_list, subtitles)):
                ax = triplet_axes[j]
                img.show_position(
                    x=x, y=y,
                    coord_type=coord_type,
                    zoom_radius_pixel=zoom_radius_pixel,
                    downsample=downsample,
                    cmap=cmap,
                    scale=scale,
                    ax=ax
                )

                # Formatting titles
                coord = SkyCoord(ra=x, dec=y, unit='deg')
                ra_str = coord.ra.to_string(unit=u.hourangle, sep='', pad=True, precision=2)   # HHMMSS.ss
                dec_str = coord.dec.to_string(sep='', alwayssign=True, pad=True, precision=1)  # ±DDMMSS.s
                objname = f'{transient_type}_J{ra_str}_{dec_str}'
                if idx_label is not None:
                    objname = f'[{idx_label:02d}] {objname}'

                ax.set_xticks([])
                ax.set_yticks([])
                if j != 1:  # Science & Residual only
                    ax.set_title(f"\n{subtitle}", fontsize=10, pad=6)
                else:
                    ax.set_title(f"{objname}\n{subtitle}", fontsize=10, pad=6)
        
        # Check scale
        for ax in fig.axes:
            for im in ax.get_images():
                vmin, vmax = im.get_clim()
                if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
                    self.helper.print(f"[FIX] Invalid clim in axis {ax}, resetting.", True)
                    data = im.get_array()
                    vmin, vmax = np.nanmin(data), np.nanmax(data)
                    if vmin == vmax:  # flat image
                        vmin, vmax = vmin - 1, vmax + 1
                    im.set_clim(vmin, vmax)
        
        if save:
            fig.savefig(
                science_img.savepath.savedir / f'{science_img.savepath.savepath.name}.{transient_type}.png',
                bbox_inches='tight', dpi=300
            )
            
        if visualize:
            plt.show()
        else:
            plt.close()
        return fig, axes

    def get_referenceframe_from_image(self, 
                                      target_img: Union[ScienceImage],
                                      telname: str = None,
                                      min_obsdate: Union[str, float, Time] = None,
                                      max_obsdate: Union[str, float, Time] = None,
                                      sort_key: Union[str, List[str]] = ['fraction', 'depth'],
                                      overlap_threshold: float = 0.5,
                                      return_groups: bool = True,
                                      group_overlap_threshold: float = 0.5,
                                      verbose: bool = True
                                      ):
        """
        Get the reference frame from the target image.
        
        Parameters
        ----------
        target_img : ScienceImage
            The target image to get the reference frame from.
        telname : str, optional
            The telescope name.
        max_obsdate : Union[str, float, Time], optional
            The maximum observation date.
        sort_key : Union[str, List[str]], optional
            The sort key.
        overlap_threshold : float, optional
            The overlap threshold.
        return_groups : bool, optional
            Whether to return the groups.
        group_overlap_threshold : float, optional
            The group overlap threshold.
            
        Returns
        -------
        reference_img : ReferenceImage
            The reference image.
        reference_frames : Table
            The metadata of the reference frames matched the criteria.
        """
        if max_obsdate is None:
            max_obsdate = target_img.obsdate
            self.helper.print(f"No max_obsdate provided, using target image's obsdate instead ({max_obsdate}).", verbose)

        # Define fallback attempts
        seeing = target_img.seeing
        depth = target_img.depth
        if seeing is None:
            seeing = 4
        if depth is None:
            depth = 15
            
        attempt_configs = [
            {'seeing': seeing, 'depth': depth},
            {'seeing': seeing + 2, 'depth': depth},
            {'seeing': seeing + 2, 'depth': depth - 2},
        ]

        reference_frames = None
        for cfg in attempt_configs:
            reference_frames = self.get_referenceframe(
                observatory = target_img.observatory,
                telkey = target_img.telkey,
                filter_ = target_img.filter,
                ra = target_img.ra,
                dec = target_img.dec,
                ra_fov = target_img.fovx,
                dec_fov = target_img.fovy,
                telname = telname,
                min_obsdate = min_obsdate,
                max_obsdate = max_obsdate,
                seeing_limit = cfg['seeing'],
                depth_limit = cfg['depth'],
                return_groups = return_groups,
                overlap_threshold = overlap_threshold,
                group_overlap_threshold = group_overlap_threshold,
                verbose = False
            )
            if reference_frames is not None and len(reference_frames) > 0:
                break  # success
                    
        if reference_frames is None:
            self.helper.print("No reference frames found for the target image.", verbose)
            return None

        # Normalize to list
        if isinstance(sort_key, str):
            sort_key = [sort_key]

        # Determine sort direction for each key
        # Use descending (reverse=True) for 'depth' and 'fraction' by default
        reverse_map = {
            'depth': True,
            'fraction': True,
            'seeing': False,
            'obsdate': False,
        }
        reverse_flags = [reverse_map.get(k, False) for k in sort_key]

        # Apply sort
        reference_frames.sort(sort_key, reverse=reverse_flags)

        reference_img = ReferenceImage(reference_frames[0]['file'], telinfo=target_img.telinfo, load=True)
        return reference_img, reference_frames
    
    def get_referenceframe(self,
                           observatory: str,
                           telkey: str,
                           filter_: str,
                           ra: float,
                           dec: float,
                           ra_fov: float = 1.35,
                           dec_fov: float = 0.9,
                           telname: str = None,
                           min_obsdate: str = None,
                           max_obsdate: str = None,
                           seeing_limit: float = None,
                           depth_limit: float = None,
                           return_groups: bool = True,
                           overlap_threshold: float = 0.5,
                           group_overlap_threshold: float = 0.8,
                           verbose: bool = True
                           ):
        """
        Get the reference frame from the target image.
        
        Parameters
        ----------
        observatory : str
            The observatory name.
        telkey : str
            The telescope key.
        filter_ : str
            The filter name.
        ra : float
            The right ascension of the target image.
        dec : float
            The declination of the target image.
        ra_fov : float, optional
            The field of view in right ascension.
        dec_fov : float, optional
            The field of view in declination.
        telname : str, optional
            The telescope name.
        max_obsdate : str, optional
            The maximum observation date.
        seeing_limit : float, optional
            The seeing limit.
        depth_limit : float, optional
            The depth limit.
        return_groups : bool, optional
            Whether to return the groups.
        overlap_threshold : float, optional
            The overlap threshold.
        group_overlap_threshold : float, optional
            The group overlap threshold.
            
        Returns
        -------
        ref_table : Table
            The metadata of the reference frames matched the criteria.
        """
        
        # Load summary tables
        all_referenceframe_info = {}
        referenceframe_summary_path = Path(self.helper.config['REFDATA_DIR']) / 'summary.ascii_fixed_width'

        if referenceframe_summary_path.exists():
            tbl = ascii.read(referenceframe_summary_path, format='fixed_width')
            all_referenceframe_tbl = tbl
        else:
            all_referenceframe_tbl = Table()
                
        if len(all_referenceframe_tbl) == 0:
            raise FileNotFoundError("No calibration frame metadata found.")

        # Basic filtering
        mask = np.ones(len(all_referenceframe_tbl), dtype=bool)

        # Apply filters only if not None
        mask &= all_referenceframe_tbl['observatory'] == observatory
        mask &= all_referenceframe_tbl['telkey'] == telkey
        mask &= all_referenceframe_tbl['filtername'] == filter_
        if telname is not None:
            mask &=  np.array([telname in str(row) for row in all_referenceframe_tbl['telname']])
        if min_obsdate is not None:
            obsdate_target = self.helper.flexible_time_parser(min_obsdate)
            obs_times = Time(all_referenceframe_tbl['obsdate'], format='isot', scale='utc')
            mask &= obs_times > obsdate_target
        if max_obsdate is not None:
            obsdate_target = self.helper.flexible_time_parser(max_obsdate)
            obs_times = Time(all_referenceframe_tbl['obsdate'], format='isot', scale='utc')
            mask &= obs_times < obsdate_target
        if seeing_limit is not None:
            mask &= all_referenceframe_tbl['seeing'] <= seeing_limit
        if depth_limit is not None:
            mask &= all_referenceframe_tbl['depth'] >= depth_limit
        
        filtered_tbl = all_referenceframe_tbl[mask]
        
        if len(filtered_tbl) == 0:
            try:
                self.helper.print(f"No reference frames matched the filtering criteria. [Depth > %.1f, Seeing < %.1f, Obsdate <= %s]" %(depth_limit, seeing_limit, obsdate_target), verbose)
            except:
                self.helper.print(f"No reference frames matched the filtering criteria.Obsdate <= %s" % max_obsdate, verbose)
            return None
        else:
            pass
        
        # Geometry filtering using RA, Dec, FOV
        target_poly = Polygon([
            (ra - ra_fov / 2, dec - dec_fov / 2),
            (ra + ra_fov / 2, dec - dec_fov / 2),
            (ra + ra_fov / 2, dec + dec_fov / 2),
            (ra - ra_fov / 2, dec + dec_fov / 2)
        ])
        target_area = target_poly.area

        # Geometry filtering: keep only intersecting reference frames
        matched_rows = []
        fractions = []

        for row in filtered_tbl:
            ref_poly = Polygon([
                (row['ra'] - row['fov_ra'] / 2, row['dec'] - row['fov_dec'] / 2),
                (row['ra'] + row['fov_ra'] / 2, row['dec'] - row['fov_dec'] / 2),
                (row['ra'] + row['fov_ra'] / 2, row['dec'] + row['fov_dec'] / 2),
                (row['ra'] - row['fov_ra'] / 2, row['dec'] + row['fov_dec'] / 2)
            ])

            if ref_poly.intersects(target_poly):
                matched_rows.append(row)
                inter_area = target_poly.intersection(ref_poly).area
                frac = inter_area / target_area if target_area > 0 else 0.0
                fractions.append(frac)

        if len(matched_rows) == 0:
            self.helper.print(f"No reference frames found overlapping RA={ra}, Dec={dec} with FOV=({ra_fov}, {dec_fov})", verbose)
            return None

        # Build final table with overlap fractions
        ref_table = Table(rows=matched_rows, names=filtered_tbl.colnames)
        ref_table['fraction'] = fractions
        ref_table = ref_table[ref_table['fraction'] > overlap_threshold]

        # Optional: assign overlap-based group IDs
        if return_groups:
            def assign_groups(ref_table: Table, overlap_threshold: float = 0.8) -> Table:
                n = len(ref_table)
                polygons = []
                for row in ref_table:
                    poly = Polygon([
                        (row['ra'] - row['fov_ra'] / 2, row['dec'] - row['fov_dec'] / 2),
                        (row['ra'] + row['fov_ra'] / 2, row['dec'] - row['fov_dec'] / 2),
                        (row['ra'] + row['fov_ra'] / 2, row['dec'] + row['fov_dec'] / 2),
                        (row['ra'] - row['fov_ra'] / 2, row['dec'] + row['fov_dec'] / 2),
                    ])
                    polygons.append(poly)

                adjacency = [set() for _ in range(n)]
                for i in range(n):
                    for j in range(i + 1, n):
                        inter_area = polygons[i].intersection(polygons[j]).area
                        min_area = min(polygons[i].area, polygons[j].area)
                        if min_area > 0 and (inter_area / min_area) >= overlap_threshold:
                            adjacency[i].add(j)
                            adjacency[j].add(i)

                visited = [False] * n
                group_ids = [-1] * n
                group = 0
                for i in range(n):
                    if not visited[i]:
                        queue = [i]
                        while queue:
                            current = queue.pop()
                            if not visited[current]:
                                visited[current] = True
                                group_ids[current] = group
                                queue.extend(adjacency[current])
                        group += 1

                ref_table['group'] = group_ids
                return ref_table

            ref_table = assign_groups(ref_table, overlap_threshold=group_overlap_threshold)
        
        file_abspath = [Path(self.helper.config['REFDATA_DIR']) / Path(row['file']) for row in ref_table]
        ref_table['file'] = file_abspath
        
        return ref_table
    
    def query_referenceframe_from_image(self,
                                        target_img: Union[ScienceImage],
                                        catalog_key: str = 'SkyMapper/SMSS4/g',
                                        ):
        """
        Query the reference frame from the target image using HIPS2FITS.
        
        Parameters
        ----------
        target_img : ScienceImage
            The target image to query the reference frame from.
        catalog_key : str, optional 
            The catalog key to query the reference frame from.
            
        Returns
        -------
        reference_img : ReferenceImage
            The reference image.
        """
        imagequerier = ImageQuerier(catalog_key = catalog_key)
        reference_path = target_img.savedir / f'{target_img.objname}_ref.fits'
        reference_img = imagequerier.query(
            width = int(target_img.naxis1 * 1.2),
            height = int(target_img.naxis2 * 1.2),
            ra = target_img.ra,
            dec = target_img.dec,
            pixelscale = np.mean(target_img.pixelscale),
            telinfo = target_img.telinfo,
            save_path = reference_path,
            objname = target_img.objname,
        )      
        return reference_img
         
    def select_reference_image(self, 
                               target_imglist: Union[List[ScienceImage], List[ReferenceImage]],
                               max_obsdate: Union[Time, str, float] = None,
                               seeing_key: str = 'SEEING',
                               depth_key: str = 'UL5_5',
                               ellipticity_key: str = 'ELLIP',
                               obsdate_key: str = 'DATE-OBS',
                               weight_ellipticity: float = 2.0,
                               weight_seeing: float = 1.0,
                               weight_depth: float = 1.5,
                               max_numbers: int = 1):
        """
        Select the reference image from the target image list.
        
        Parameters
        ----------
        target_imglist : List[ScienceImage]
            The list of target images.
        max_obsdate : Union[Time, str, float], optional
            The maximum observation date.
        seeing_key : str, optional
            The seeing key.
        depth_key : str, optional
            The depth key.
        ellipticity_key : str, optional
            The ellipticity key.
        obsdate_key : str, optional
            The observation date key.
        weight_ellipticity : float, optional
            The weight for the ellipticity.
        weight_seeing : float, optional
            The weight for the seeing.
        weight_depth : float, optional
            The weight for the depth.
        max_numbers : int, optional
            The maximum number of images to select.
            
        Returns
        -------
        best_image : ScienceImage
            The best image.
        """
        
        seeinglist = []
        depthlist = []
        ellipticitylist = []
        obsdatelist = []
        for target_img in tqdm(target_imglist, desc = 'Querying reference images...'):
            seeinglist.append(target_img.header.get(seeing_key, None))
            depthlist.append(target_img.header.get(depth_key, None))
            ellipticitylist.append(target_img.header.get(ellipticity_key, None))
            obsdatelist.append(target_img.header.get(obsdate_key, None))
        
        try:
            obsdate_time = Time(obsdatelist)
            max_obs_time = self.helper.flexible_time_parser(max_obsdate) if max_obsdate is not None else Time.now()
        except Exception as e:
            raise ValueError(f"Invalid date format: {e}")          
        # Mask for images before max_obsdate
        valid_obs_mask = obsdate_time < max_obs_time
        
        # Also apply validity mask for seeing, depth, ellipticity
        seeinglist = np.array(seeinglist, dtype=float)
        depthlist = np.array(depthlist, dtype=float)
        ellipticitylist = np.array(ellipticitylist, dtype=float)
        valid_value_mask = (~np.isnan(seeinglist)) & (~np.isnan(depthlist)) & (~np.isnan(ellipticitylist))
        combined_mask = valid_obs_mask & valid_value_mask
          
        # Apply final mask
        ell = np.array(ellipticitylist)[combined_mask]
        see = np.array(seeinglist)[combined_mask]
        dep = np.array(depthlist)[combined_mask]
        filtered_imgs = np.array(target_imglist)[combined_mask]
        filtered_obsd = np.array(obsdate_time)[combined_mask]

        # Normalize
        scaler = MinMaxScaler()
        ell_norm = scaler.fit_transform(ell.reshape(-1, 1)).flatten()
        see_norm = scaler.fit_transform(see.reshape(-1, 1)).flatten()
        dep_norm = scaler.fit_transform(dep.reshape(-1, 1)).flatten()

        # Compute combined score
        # You can adjust weights if needed
        score = (1 - ell_norm) * weight_ellipticity + (1 - see_norm) * weight_seeing + dep_norm * weight_depth

        # Rank and select best
        sorted_idx = np.argsort(score)[::-1]  # descending
        best_images = filtered_imgs[sorted_idx]

        # Top N or just best
        best_image = best_images[0]
        
        # Data for plotting
        x = np.array(seeinglist)
        y = np.array(depthlist)
        c = np.array(ellipticitylist)
        x_valid = x[combined_mask]
        y_valid = y[combined_mask]
        c_valid = c[combined_mask]
        best_idx = sorted_idx[0]
        best_x = see[best_idx]
        best_y = dep[best_idx]
        best_c = ell[best_idx]
        selected_idx = sorted_idx[:max_numbers]
        selected_x = see[selected_idx]
        selected_y = dep[selected_idx]
        selected_c = ell[selected_idx]
        marker_sizes = np.where(obsdate_time < max_obs_time, 50, 10)
        marker_alphas = np.where(obsdate_time < max_obs_time, 0.8, 0.2)

        # Calculate percentiles (90%, 75%, and 50%)
        p90_x, p75_x, p50_x, p25_x, p10_x = np.percentile(x_valid, [10, 25, 50, 75, 90])
        p90_y, p75_y, p50_y, p25_y, p10_y = np.percentile(y_valid, [90, 75, 50, 25, 10])

        # Calculate the number of images for each percentile
        num_images_p90 = np.sum((x_valid <= p90_x) & (y_valid >= p90_y))  # Number of images below or equal to the 10th percentile
        num_images_p75 = np.sum((x_valid <= p75_x) & (y_valid >= p75_y))  # Number of images below or equal to the 25th percentile
        num_images_p50 = np.sum((x_valid <= p50_x) & (y_valid >= p50_y))  # Number of images below or equal to the 50th percentile
        num_images_p25 = np.sum((x_valid <= p25_x) & (y_valid >= p25_y))  # Number of images below or equal to the 75th percentile

        # Create figure with GridSpec layout
        fig = plt.figure(figsize=(6, 6), dpi=300)
        gs = GridSpec(4, 4, fig)

        # Create scatter plot
        ax_main = fig.add_subplot(gs[1:, :-1])
        sc = ax_main.scatter(x[valid_value_mask], y[valid_value_mask],
                            c=c[valid_value_mask],
                            s=marker_sizes[valid_value_mask],
                            alpha=marker_alphas[valid_value_mask],
                            cmap='viridis', edgecolors='k', linewidths=0.5,
                            label = 'All images')        
        ax_main.scatter(0,0, s = 10, alpha = 0.2, label = 'Out of date range')
        cbar = fig.colorbar(sc, ax=ax_main, pad=0.01)
        cbar.set_label('Ellipticity')
        ax_main.axvline(p90_x, color='r', linestyle='--')
        ax_main.axvline(p75_x, color='b', linestyle='--')
        ax_main.axvline(p50_x, color='g', linestyle='--')
        ax_main.axvline(p25_x, color='k', linestyle='--')
        ax_main.axhline(p90_y, color='r', linestyle='--')
        ax_main.axhline(p75_y, color='b', linestyle='--')
        ax_main.axhline(p50_y, color='g', linestyle='--')
        ax_main.axhline(p25_y, color='k', linestyle='--')
        ax_main.set_xlim(p90_x - 0.5, p10_x + 0.5)
        ax_main.set_ylim(p10_y - 1, p90_y + 1)
        ax_main.set_xlabel('Seeing [arcsec]')
        ax_main.set_ylabel('Depth [AB]')
        ax_main.scatter(selected_x, selected_y, marker='*', s=200, c='red', edgecolors='black', label='Selected')
        ax_main.scatter(best_x, best_y, marker='*', s=200, c='red', edgecolors='black')
        ax_main.text(best_x, best_y + 0.3,
                    f"Best\nSeeing = {best_x:.2f} arcsec\nDepth = {best_y:.2f} AB\nEllipticity = {best_c:.2f}",
                    color='red', fontsize=8, ha='center', va='bottom',
                    bbox=dict(facecolor='white', edgecolor='red', boxstyle='round,pad=0.3'))
        ax_main.legend(loc='upper right', fontsize=8, frameon=True)


        # Create top histogram
        ax_histx = fig.add_subplot(gs[0, :-1], sharex=ax_main)
        ax_histx.hist(x_valid, bins=30, color='black', edgecolor='black', alpha=0.7)
        ax_histx.spines['top'].set_visible(False)  # Hide top spine
        ax_histx.spines['right'].set_visible(False)  # Hide right spine

        # Create right histogram
        ax_histy = fig.add_subplot(gs[1:, -1], sharey=ax_main)
        ax_histy.hist(y_valid, bins=30, color='black', edgecolor='black', alpha=0.7, orientation='horizontal')
        ax_histy.spines['top'].set_visible(False)  # Hide top spine
        ax_histy.spines['right'].set_visible(False)  # Hide right spine

        # Set limits for histograms to fit within the black box
        ax_histx.set_xlim(ax_main.get_xlim())
        ax_histy.set_ylim(ax_main.get_ylim())

        # Plot vertical regions for percentiles in histograms
        ax_histx.axvline(p90_x, color='r', linestyle='--', label='90%')
        ax_histx.axvline(p75_x, color='b', linestyle='--', label='75%')
        ax_histx.axvline(p50_x, color='g', linestyle='--', label='50%')
        ax_histx.axvline(p25_x, color='k', linestyle='--', label='25%')

        ax_histy.axhline(p90_y, color='r', linestyle='--', label='90%')
        ax_histy.axhline(p75_y, color='b', linestyle='--', label='75%')
        ax_histy.axhline(p50_y, color='g', linestyle='--', label='50%')
        ax_histy.axhline(p25_y, color='k', linestyle='--', label='25%')

        # Add text annotation in the upper right region of the scatter plot
        text = f'Percentile (# of images, Seeing, Depth):\n'
        text += f'90% ({num_images_p90}, {p90_x:.2f}, {p90_y:.2f})\n'
        text += f'75% ({num_images_p75}, {p75_x:.2f}, {p75_y:.2f})\n'
        text += f'50% ({num_images_p50}, {p50_x:.2f}, {p50_y:.2f})\n'
        text += f'25% ({num_images_p25}, {p25_x:.2f}, {p25_y:.2f})'
        ax_main.text(0.5, 0.15, text,
                    ha='center', va='center',
                    transform=ax_main.transAxes,
                    bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))
        
        from matplotlib.lines import Line2D

        dashed_lines = [
            Line2D([0], [0], color='red', linestyle='--', label='90%'),
            Line2D([0], [0], color='blue', linestyle='--', label='75%'),
            Line2D([0], [0], color='green', linestyle='--', label='50%'),
            Line2D([0], [0], color='black', linestyle='--', label='25%')
        ]

        fig.legend(handles=dashed_lines,
                loc='upper right',
                bbox_to_anchor=(0.95, 0.95),
                fontsize=10, frameon=True)
        plt.tight_layout()
        plt.show()
        
        selected_images = []
        for img in tqdm(best_images[:max_numbers], desc='Loading selected images...'):
            ref_img = ReferenceImage(img.path, img.telinfo, load=True)
            ref_img.load()
            ref_img.path = ref_img.savepath.savepath
            selected_images.append(ref_img)
        return selected_images

    def _reproject_to_target(self,
                             reference_img: ReferenceImage,
                             target_img: ScienceImage,
                             save: bool = True,
                             verbose: bool = True):
        """
        Reproject the reference image to the target image's central WCS
        """
        reference_img.savedir = target_img.savepath.savedir
        center_target = target_img.center
        reprojected_reference, _, reprojected_reference_ivpmask = self.projection.reproject(
            target_img = reference_img,
            swarp_params = None,
            resample_type = 'LANCZOS3',
            center_ra = center_target['ra'],
            center_dec = center_target['dec'],
            x_size = target_img.naxis1,
            y_size = target_img.naxis2,
            pixelscale = target_img.pixelscale.mean(),
            verbose = verbose,
            overwrite = False,
            save = save,
            return_ivpmask = True
        )
        
        if not self.helper.is_wcs_equal(reprojected_reference.wcs, target_img.wcs):
            self.helper.print(f"Warning: target_img is not reprojected (not aligned to the North). Run Projection().reproject", verbose)
        return reprojected_reference, reprojected_reference_ivpmask

    def _prepare_subtract_region(self,
                                 target_img: ScienceImage,
                                 reference_img: ReferenceImage,
                                 target_ivpmask: Mask = None,
                                 reference_ivpmask: Mask = None,
                                 target_stamp: str = None,
                                 id_: int = 0,
                                 save: bool = True,
                                 verbose: bool = True,
                                 visualize: bool = True,
                                 exclude_coords: list = None,
                                 exclude_radius_arcsec: float = 10.0):
        """
        target_img: should be reprojected
        reference_img: should be reprojected
        So, both images should have the same WCS.
        target_ivpmask: Mask for the target image, if None, will be created
        reference_ivpmask: Mask for the reference image, if None, will be created
        target_stamp: "x y" per line, 0-based pixels of the full target_img grid; written for hotpants -ssf as
            1-based subframe pixels (<stamp stem>_subframe_<id_><suffix>)
        exclude_coords: (ra, dec) deg; with save, a copy of the subframe target invalid-pixel mask with value 1 in a
            disc of exclude_radius_arcsec around each is written to <subframe target>.hotpantsmask (for hotpants -imi)
        This will create the subtracted region by trimming both images to the overlapping region.
        fullframe (of target_img) subtraction region also will be returned 
        The last element returned is a dict: x_min, y_min (subframe origin, 0-based full grid), target_mask (the mask
        copy path or None when no disc pixel falls in the subframe), exclude (per position: ra, dec, 1-based subframe
        x, y, n_pix), exclude_radius_pix, n_ssf (rows of the -ssf file or None), hotpants_target, hotpants_reference.
        The subframes keep NaN (in memory and saved; their data are views of target_img / reference_img data, which
        are not changed). With save, hotpants_target / hotpants_reference are copies of the saved subframes with NaN
        set to 0 (<subframe>.hotpantsin / <subframe reference>.hotpantsref, same header; for hotpants -inim / -tmplim,
        deleted by subtract() after the run); None without save.
        """
        
        # If wcs is not equal, reproject target to reference
        if not self.helper.is_wcs_equal(reference_img.wcs, target_img.wcs, tolerance = 1e-3):
            raise RuntimeError("Target and reference images have different WCS. Please reproject the target image to match the reference image WCS.")
        else:
            if target_ivpmask is None:
                target_ivpmask = self.masking.mask_invalidpixel(
                    target_img = target_img,
                    save = False,
                    verbose = verbose,
                    visualize = False,
                    save_fig = False
                )
            if reference_ivpmask is None:
                reference_ivpmask = self.masking.mask_invalidpixel(
                    target_img = reference_img,
                    save = False,
                    verbose = verbose,
                    visualize = False,
                    save_fig = False
                )
            
        # All data and mask are ready
        # Create a new mask that combines the invalid pixel masks
        fullframe_subtract_mask = target_ivpmask.copy()
        fullframe_subtract_mask.masktype = 'subtraction'
        fullframe_subtract_mask.path = target_img.savepath.submaskpath
        fullframe_subtract_mask.combine_mask(reference_ivpmask.data, operation='or')
        fullframe_subtract_mask.data = 1 - fullframe_subtract_mask.data
        
        valid_mask = fullframe_subtract_mask.data == 1
        y_valid, x_valid = np.where(valid_mask)
        y_min, y_max = np.min(y_valid), np.max(y_valid) + 1
        x_min, x_max = np.min(x_valid), np.max(x_valid) + 1
        shape = (y_max - y_min, x_max - x_min)
        position = (x_min + shape[1] // 2, y_min + shape[0] // 2)  # (x_center, y_center)
        
        cutout_target = Cutout2D(data=target_img.data, position=position, size=shape, wcs=target_img.wcs)
        cutout_reference = Cutout2D(data=reference_img.data, position=position, size=shape, wcs=reference_img.wcs)

        # Update image and WCS
        subframe_target_img = target_img.copy()
        subframe_target_img.path = target_img.savepath.savedir / (target_img.savepath.savepath.stem + f'_subframe_{id_}' + target_img.savepath.savepath.suffix)
        subframe_target_img.data = cutout_target.data
        subframe_target_img.header.update(cutout_target.wcs.to_header())

        subframe_reference_img = reference_img.copy()
        subframe_reference_img.path = subframe_reference_img.savepath.savedir / (subframe_reference_img.savepath.savepath.stem + f'_subframe_{id_}' + subframe_reference_img.savepath.savepath.suffix)
        subframe_reference_img.savedir = subframe_target_img.savedir # Change the savedir to the same as target_img
        subframe_reference_img.data = cutout_reference.data
        subframe_reference_img.header.update(cutout_reference.wcs.to_header())
        
        subframe_target_ivpmask = target_ivpmask.copy()
        subframe_target_ivpmask.path = subframe_target_img.savepath.invalidmaskpath#target_ivpmask.savepath.savedir / (target_ivpmask.savepath.savepath.stem + f'_subframe_{id_}' + target_ivpmask.savepath.savepath.suffix)
        subframe_target_ivpmask.data = target_ivpmask.data[y_min:y_max, x_min:x_max]
        subframe_target_ivpmask.header.update(cutout_target.wcs.to_header())
        
        subframe_reference_ivpmask = reference_ivpmask.copy()
        subframe_reference_ivpmask.path = subframe_reference_img.savepath.invalidmaskpath#reference_ivpmask.savepath.savedir / (reference_ivpmask.savepath.savepath.stem + f'_subframe_{id_}' + reference_ivpmask.savepath.savepath.suffix)
        subframe_reference_ivpmask.data = reference_ivpmask.data[y_min:y_max, x_min:x_max]
        subframe_reference_ivpmask.header.update(cutout_reference.wcs.to_header())
        
        subframe_subtract_mask = subframe_target_ivpmask.copy()
        subframe_subtract_mask.masktype = 'subtraction'
        subframe_subtract_mask.path = 'None'
        subframe_subtract_mask.combine_mask(subframe_reference_ivpmask.data, operation='or')
        
        # If target_stamp is provided, trim the subframe_target_img to the target_stamp
        subframe_target_stamp_path = None
        n_ssf = None
        if target_stamp is not None:
            target_stamp = Path(target_stamp)
            if not target_stamp.exists():
                self.helper.print(f"Target stamp file {target_stamp} does not exist.", verbose)
            else:
                stamp_tbl = Table.read(target_stamp, format='ascii')
                x_key = stamp_tbl.colnames[0]
                y_key = stamp_tbl.colnames[1]
                x_full = np.array(stamp_tbl[x_key])
                y_full = np.array(stamp_tbl[y_key])

                # Filter for sources within the cutout region
                in_cutout = (
                    (x_full >= x_min) & (x_full < x_max) &
                    (y_full >= y_min) & (y_full < y_max)
                )

                # Shift coordinates to subframe system, 1-based as hotpants -ssf reads them
                x_sub = x_full[in_cutout] - x_min + 1
                y_sub = y_full[in_cutout] - y_min + 1
                
                subframe_target_stamp = Table()
                subframe_target_stamp[x_key] = x_sub
                subframe_target_stamp[y_key] = y_sub
                subframe_target_stamp_path = target_stamp.parent / (target_stamp.stem + f'_subframe_{id_}' + target_stamp.suffix)
                subframe_target_stamp.write(subframe_target_stamp_path, format='ascii', overwrite=True)
                n_ssf = len(subframe_target_stamp)

        # Exclusion discs for the hotpants stamp search, in a copy of the target invalid-pixel mask (value 1) given to
        # hotpants as -imi only. Hotpants (5.1.11) marks -imi pixels > 0 as FLAG_INPUT_MASK: no stamp centre or stamp box
        # may contain one, and they are not filled in its output (only mask bits 0x80/0x8000 are).
        exclude_info = []
        exclude_radius_pix = None
        hotpants_target_mask_path = None
        if exclude_coords is not None and len(exclude_coords) > 0:
            coords = np.atleast_2d(np.asarray(exclude_coords, dtype=float))
            exclude_radius_pix = float(exclude_radius_arcsec / np.mean(target_img.pixelscale))
            x_ex, y_ex = cutout_target.wcs.all_world2pix(coords[:, 0], coords[:, 1], 0)
            hotpants_mask_data = subframe_target_ivpmask.data.astype(np.int16)
            ny_sub, nx_sub = hotpants_mask_data.shape
            rr = exclude_radius_pix
            for (ra_ex, dec_ex), xc, yc in zip(coords, x_ex, y_ex):
                n_pix = 0
                if np.isfinite(xc) and np.isfinite(yc):
                    x0, x1 = max(int(np.floor(xc - rr)), 0), min(int(np.ceil(xc + rr)) + 1, nx_sub)
                    y0, y1 = max(int(np.floor(yc - rr)), 0), min(int(np.ceil(yc + rr)) + 1, ny_sub)
                    if x0 < x1 and y0 < y1:
                        yy, xx = np.mgrid[y0:y1, x0:x1]
                        disc = (xx - xc)**2 + (yy - yc)**2 <= rr**2
                        hotpants_mask_data[y0:y1, x0:x1][disc] = 1
                        n_pix = int(disc.sum())
                exclude_info.append(dict(ra = float(ra_ex), dec = float(dec_ex), x = float(xc) + 1, y = float(yc) + 1, n_pix = n_pix))
            if save and sum(e['n_pix'] for e in exclude_info) > 0:   # written last (below), deleted by subtract() after hotpants
                hotpants_target_mask_path = subframe_target_img.savepath.savedir / (subframe_target_img.savepath.savepath.name + '.hotpantsmask')
        region_info = dict(x_min = int(x_min), y_min = int(y_min), target_mask = hotpants_target_mask_path,
                           exclude = exclude_info, exclude_radius_pix = exclude_radius_pix, n_ssf = n_ssf)
        
        # NaN (e.g. the no-weight edges of the reprojection) stays NaN in the subframes (saved below; sci_/ref_ after
        # find_transients). Their data are views of target_img/reference_img data, so they are not filled: hotpants
        # reads NaN -> 0 copies written last (below)
        #subframe_target_img.data += 10* subframe_target_img.header['SKYSIG']
        #subframe_reference_img.data += 10* subframe_reference_img.header['SKYSIG']

        if visualize:
            subframe_target_img.show()
            subframe_reference_img.show()
        
        if save:
            subframe_target_img.write(verbose = verbose)
            subframe_reference_img.write(verbose = verbose)
            subframe_target_ivpmask.write(verbose = verbose) 
            subframe_reference_ivpmask.write(verbose = verbose)
        
        if hotpants_target_mask_path is not None:
            fits.PrimaryHDU(data = hotpants_mask_data, header = subframe_target_ivpmask.header).writeto(hotpants_target_mask_path, overwrite = True)
        # Hotpants -inim / -tmplim: copies of the saved subframes with NaN -> 0 (same header), deleted by subtract()
        region_info['hotpants_target'] = region_info['hotpants_reference'] = None
        if save:
            for key, img, suffix in (('hotpants_target', subframe_target_img, '.hotpantsin'),
                                     ('hotpants_reference', subframe_reference_img, '.hotpantsref')):
                data_filled = img.data.copy()
                data_filled[np.isnan(data_filled)] = 0
                region_info[key] = img.savepath.savedir / (img.savepath.savepath.name + suffix)
                fits.writeto(region_info[key], data_filled, img.header, overwrite = True)
                del data_filled
        return subframe_target_img, subframe_reference_img, subframe_target_ivpmask, subframe_reference_ivpmask, fullframe_subtract_mask, subframe_subtract_mask, subframe_target_stamp_path, region_info

# %%
if __name__ == '__main__':
    from ezphot.utils import DataBrowser
    db = DataBrowser('scidata')
    db.objname = 'T01222'
    db.filter = 'm475'
    target_imgset = db.search('*com.fits', return_type = 'science')
    target_img = target_imgset.target_images[0]
#%%
if __name__ == '__main__':
    self = Subtract()
    # reference_imglist = [self.get_referenceframe_from_image(target_img = target_img, verbose = False)[0]]
    reference_imglist = [target_imgset.target_images[-1]]
    target_ivpmask = None
    target_bkg = None
    
    # Photometry configuration
    detection_sigma: float = 1.5
    aperture_diameter_arcsec = [3, 5, 7, 10, 15]
    aperture_diameter_seeing = [2.5, 3.5]
    kron_factor = 1.5
    catalog_type = 'GAIAXP'
    
    reject_variable_sources: bool = False
    negative_detection: bool = True
    reverse_subtraction: bool = False                        
    save_transient_figure: bool = True
    save_candidate_figure: bool = True
    show_transient_numbers: int = 100
    show_candidate_numbers: int = 100
    
    reference_ivpmask = None
    target_stamp: str = None
    id_ : int = 0
    save: bool = True
    verbose: bool = True
    visualize: bool = True
    convim: str = 'auto'
    normim: str = 'i'
    nrx: int = 1
    nry: int = 1
    iu: float = 60000
    il: float = -10000
    tu: float = 60000
    tl: float = -10000
    ko: int = 2
    bgo: int = 1
    nsx: int = 10
    nsy: int = 10
    r: int = 10
    subtract_result = self.find_transients(
        target_img = target_img,
        reference_imglist = reference_imglist,
        target_bkg = None,
        
        # Photometry configuration
        detection_sigma = 1.5,
        aperture_diameter_arcsec = [3, 5, 7, 10, 15],
        aperture_diameter_seeing = [2.5, 3.5],
        kron_factor = 1.5,
        catalog_type = 'GAIAXP',
        
        reject_variable_sources = True,
        negative_detection = True,
        reverse_subtraction = False,                        
        save_transient_figure = True,
        save_candidate_figure = True,
        show_transient_numbers = 100,
        show_candidate_numbers = 100,
        
        convim = 'auto',
        normim = 'i',
        tu = None,
        tl = None,
        iu = None,
        il = None,
        nrx = 1,
        nry = 1,
        nsx = 10,
        nsy = 10,
        ko = 2,
        bgo = 1,
        r = 10,
        ng = 'auto',
        save = True,
        verbose = False,
        visualize = False)


# %%
