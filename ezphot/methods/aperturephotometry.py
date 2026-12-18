#%%
import inspect
import os
import shutil
import tempfile
from typing import Union, Optional
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, Circle, Annulus
from tqdm import tqdm
from scipy.ndimage import mean as ndi_mean
from astropy.table import Table
from astropy.modeling import models, fitting
from astropy.coordinates import SkyCoord
from astropy.wcs.utils import pixel_to_skycoord, skycoord_to_pixel
from photutils.segmentation import detect_sources, deblend_sources, SourceCatalog
from photutils.aperture import (
    CircularAperture, CircularAnnulus, aperture_photometry,
    EllipticalAnnulus, EllipticalAperture
)
from photutils.utils import calc_total_error
from astropy.stats import SigmaClip
from photutils.aperture import ApertureStats
from ezphot.methods import BackgroundGenerator, ErrormapGenerator
from ezphot.helper import Helper
from ezphot.imageobjects import (
    ScienceImage, ReferenceImage, CalibrationImage,
    Background, Mask, Errormap
)
from ezphot.dataobjects import Catalog
from ezphot.utils import *

def _local_tmpdir(nbytes: int):
    """New private folder (tempfile.mkdtemp) for a temporary file of about nbytes / 2: under /dev/shm (RAM disk) when
    it is a writable folder with at least nbytes free, else under tempfile.gettempdir() on the same condition; None when
    neither works (the caller keeps its own folder). The caller removes it."""
    for base in ('/dev/shm', tempfile.gettempdir()):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK) and shutil.disk_usage(base).free >= nbytes:
                return Path(tempfile.mkdtemp(prefix='ezphot_subbkg_', dir=base))
        except OSError:
            continue
    return None

#%%
class AperturePhotometry:
    """
    Method class for performing aperture photometry.
    
    This class provides methods 
    
    1. SExtractor-based aperture photometry.
    
    2. Photutils-based aperture photometry.
    
    3. Circular aperture photometry.
    
    4. Elliptical aperture photometry.

    """
    def __init__(self):
        """
        Initialize the AperturePhotometry class.
        
        Parameters
        ----------
        None
        """ 
        self.helper = Helper()
        self.background = BackgroundGenerator()
        self.errormap = ErrormapGenerator() 
        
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
        print(f"Help for {self.__class__.__name__}\n{help_text}\nPublic methods:\n" + "\n".join(lines))
      
    @staticmethod
    def _sky_residual_stats(data, mask=None, stride: int = 4, sigma: float = 3.0, maxiters: int = 5) -> dict:
        """Sigma-clipped mean/median/SExtractor-mode/std of (subsampled) sky pixels of a background-subtracted frame."""
        from astropy.stats import sigma_clipped_stats
        sub = np.asarray(data)[::stride, ::stride]
        if mask is not None:
            sub = sub[~np.asarray(mask)[::stride, ::stride].astype(bool)]
        sub = sub[np.isfinite(sub)]
        mean, median, std = sigma_clipped_stats(sub, sigma=sigma, maxiters=maxiters)
        return dict(mean=float(mean), median=float(median), mode=float(2.5 * median - 1.5 * mean), std=float(std))

    @staticmethod
    def _empty_aperture_ratios(data, bkgrms, mask, radii, annulus_radii, n: int, host=None,
                               seed: int = 0) -> np.ndarray:
        """Measured / predicted background noise for apertures of these radii (pixels), from up to n random empty
        positions over the whole image (fixed seed: the same positions for images of the same shape).
        r = 4-sigma-clipped std of net / pred, with net = aperture sum minus, given annulus_radii (r_in, r_out), the
        5-sigma-clipped annulus mean x area (the targets' estimator) and pred = sqrt(aperture sum of bkgrms**2) (the
        targets' SKYSIG; a scalar bkgrms, without host, is one sigma per pixel: pred = bkgrms x sqrt(aperture area)).
        Empty: largest aperture and annulus inside the image; no masked, non-finite or invalid pixel
        (|value| < 1e-20: 0, or the 1e-30 hotpants writes for invalid output pixels; assumes ADU-scale pixel values)
        in the largest aperture; with host
        (first 2n such positions), its flux in the largest aperture, minus its own annulus mean x area when
        annulus_radii are given (without them the host background is taken as flat), not more than 3 pred above the
        median of those positions (no source of the host image). NaN for a radius with fewer than max(n // 4, 10)
        usable positions."""
        from astropy.stats import sigma_clipped_stats
        n_min = max(n // 4, 10)
        ny, nx = data.shape
        ratios = np.full(len(radii), np.nan)
        rmax = float(np.max(radii))
        edge = int(np.ceil(max(rmax, annulus_radii[1] if annulus_radii is not None else 0))) + 1
        if nx <= 2 * edge + 1 or ny <= 2 * edge + 1:
            return ratios
        rng = np.random.default_rng(seed)
        pos = np.column_stack([rng.uniform(edge, nx - 1 - edge, 4 * n), rng.uniform(edge, ny - 1 - edge, 4 * n)])
        bad = ~np.isfinite(data) | ((data > -1e-20) & (data < 1e-20))   # bool temporaries only, no float copy
        if mask is not None:
            bad |= np.asarray(mask).astype(bool)
        largest = CircularAperture(pos, r=rmax)
        pos = pos[np.asarray(aperture_photometry(bad.astype(np.uint8), largest, method='center')['aperture_sum']) == 0]
        variance = bkgrms**2
        if host is not None and len(pos):
            pos = pos[:2 * n]
            largest = CircularAperture(pos, r=rmax)
            pred = np.sqrt(np.asarray(aperture_photometry(variance, largest)['aperture_sum']))
            host_sum = np.asarray(aperture_photometry(host, largest)['aperture_sum'])
            if annulus_radii is not None:
                host_sum = host_sum - largest.area * np.array(ApertureStats(
                    host, CircularAnnulus(pos, r_in=annulus_radii[0], r_out=annulus_radii[1]),
                    sigma_clip=SigmaClip(sigma=5.0, maxiters=5), mask=mask).mean)
            pos = pos[host_sum - np.nanmedian(host_sum) <= 3 * pred]
        pos = pos[:n]
        if len(pos) < n_min:
            return ratios
        local = 0.0
        if annulus_radii is not None:
            local = np.array(ApertureStats(data, CircularAnnulus(pos, r_in=annulus_radii[0], r_out=annulus_radii[1]),
                                           sigma_clip=SigmaClip(sigma=5.0, maxiters=5), mask=mask).mean)
        for i, r in enumerate(radii):
            aperture = CircularAperture(pos, r=r)
            net = np.asarray(aperture_photometry(data, aperture, mask=mask)['aperture_sum']) - local * aperture.area
            if np.ndim(bkgrms) == 0:   # one sigma per pixel; no masked pixel centre in the apertures: the full area
                pred = float(bkgrms) * np.sqrt(aperture.area)
            else:
                pred = np.sqrt(np.asarray(aperture_photometry(variance, aperture, mask=mask)['aperture_sum']))
            z = net / pred
            z = z[np.isfinite(z)]
            if len(z) >= n_min:
                ratios[i] = sigma_clipped_stats(z, sigma=4.0, maxiters=5)[2]
        return ratios

    def sex_photometry(self,  
                       # Input parameters
                       target_img: Union[ScienceImage, ReferenceImage, CalibrationImage], 
                       target_bkg: Optional[Union[Background, float, int]] = None, # If target_bkg is given, subtract background before sextractor
                       target_bkgrms: Optional[Errormap] = None, # It must be background error map
                       target_mask: Optional[Mask] = None, # For masking certain source (such as hot pixels)
                       sex_params: dict = None,
                       detection_sigma: float = 1.5,
                       aperture_diameter_arcsec: Union[float, list] = [3, 5, 7, 10, 15],
                       aperture_diameter_seeing: Union[float, list] = [2.5, 3.5], # If given, use seeing to calculate aperture size
                       seeing_arcsec: float = None, # If None, estimated from the image (header SEEING is not used)
                       annulus_width_arcsec: float = None, # Not supported (ValueError if given); use circular_photometry
                       local_bkg_bias_limit: float = 0.02, # Unused (kept for compatibility)
                       saturation_level: float = 60000,
                       kron_factor: float = 2.5,
                       
                       # Others
                       save: bool = True,
                       verbose: bool = True,
                       visualize: bool = True,
                       save_fig: bool = False,
                       **kwargs
                       ):
        """
        Perform aperture photometry using SExtractor.

        Parameters
        ----------
        target_img : Union[ScienceImage, ReferenceImage, CalibrationImage]
            The target image to perform aperture photometry on.
        target_bkg : Optional[Background], optional
            The background to subtract from the target image. Defaults to None. If None, SExtractor's own background
            (BACK_TYPE AUTO, mode-type) is used and a [CRITICAL] message is printed (unless sex_params sets BACK_TYPE MANUAL).
        target_bkgrms : Optional[Errormap], optional
            The background RMS to use for the aperture photometry. Defaults to None.
        detection_sigma : float, optional
            The detection sigma for the aperture photometry. Defaults to 5.
        aperture_diameter_arcsec : Union[float, list], optional
            The aperture diameter in arcseconds. Defaults to [3, 5, 7, 10, 15].
        aperture_diameter_seeing : Union[float, list], optional
            The aperture diameter in seeing units. Defaults to [2.5, 3.5].
        seeing_arcsec : float, optional
            Seeing FWHM [arcsec] for SEEING_FWHM and the seeing-scaled apertures. If None, it is estimated
            from a first SExtractor run; the header SEEING is never read, so the result depends only on the
            pixels and not on earlier calibrations that rewrote the header. Defaults to None.
        annulus_width_arcsec : float, optional
            Not supported: must be None (the background is always BACKPHOTO_TYPE GLOBAL). Any other value raises
            ValueError before anything is run. SExtractor's LOCAL background is a mode-type estimate
            (~2.5*median - 1.5*mean) that biases faint sources bright on a photon-skewed sky; for a local
            background use circular_photometry (5-sigma-clipped mean annulus). Defaults to None.
        local_bkg_bias_limit : float, optional
            Unused (kept for compatibility). Defaults to 0.02.
        saturation_level : float, optional
            The saturation level for the aperture photometry. Defaults to 60000.
        kron_factor : float, optional
            The Kron factor for the aperture photometry. Defaults to 2.5.
        save : bool, optional
            Whether to save the aperture photometry catalog. Defaults to True.
        verbose : bool, optional
            Whether to print verbose output. Defaults to True.
        visualize : bool, optional
            Whether to visualize the aperture photometry. Defaults to True.
        save_fig : bool, optional
            Whether to save the aperture photometry figure. Defaults to False.

        Raises
        ------
        ValueError: If annulus_width_arcsec is not None.
        ValueError: If target_img is not a ScienceImage, ReferenceImage, or CalibrationImage.
        RuntimeError: If the source extractor fails.
        RuntimeError: If the source extractor fails.

        Returns
        -------
        target_catalog : Catalog
            The aperture photometry catalog.
        """
        # if not isinstance(target_img, (ScienceImage, ReferenceImage, CalibrationImage)):
        #     raise ValueError('target_img must be a ScienceImage, ReferenceImage, or CalibrationImage.')
        
        if annulus_width_arcsec is not None:
            raise ValueError(
                "sex_photometry: annulus_width_arcsec is not supported (got %r). SExtractor's LOCAL background "
                "(BACKPHOTO_TYPE LOCAL) is a mode-type estimate (~2.5*median - 1.5*mean) that biases faint sources "
                "bright on a photon-skewed sky. Use annulus_width_arcsec=None (background map only) or, for a local "
                "background, circular_photometry / ImageMethod.photometry_forced_circular (5-sigma-clipped mean "
                "annulus; note its annulus_width_arcsec is added to the annulus inner diameter, a different "
                "meaning)." % (annulus_width_arcsec,))

        if not target_img.is_saved:
            target_img.write(verbose = False)
        
        # If sex_params is None, use default parameters
        if sex_params is None:
            sex_params = dict()
        
        #target_img = target_img.copy()
        img_path = target_img.savepath.savepath
        cat_path = target_img.savepath.catalogpath
        sexconfig_path = target_img.config['SEX_CONFIG']
        all_sexconfig = self.helper.load_config(sexconfig_path)
        
        # If target_bkg is given, subtract background before sextractor
        remove_subbkg = False
        subbkg_tmpdir = None   # local temporary folder of the subbkg_ image (SExtractor input), removed in finally
        try:
            if target_bkg is not None:
                if isinstance(target_bkg, (float, int)):
                    sex_params['BACK_TYPE'] = 'MANUAL'
                    sex_params['BACK_VALUE'] = target_bkg
                    target_img_sub = target_img
                else:
                    target_img_sub = self.background.subtract_background(
                        target_img = target_img,
                        target_bkg = target_bkg,
                        save = False,
                        overwrite = False,
                        visualize = visualize,
                        save_fig = save_fig,
                        verbose = verbose
                    )
                    # subbkg_<name> is only SExtractor's input (removed below): write it to a local temporary folder
                    # (RAM disk when it fits) instead of the image folder; with save_fig its figure stays next to the
                    # image, so the image is written there as before
                    image_savedir = getattr(target_img_sub, '_savedir', None)
                    if not save_fig:
                        subbkg_tmpdir = _local_tmpdir(2 * target_img_sub.data.nbytes)
                    if subbkg_tmpdir is not None:
                        target_img_sub.savedir = subbkg_tmpdir
                        try:
                            target_img_sub.write(verbose = verbose)
                        except OSError as e:   # e.g. ENOSPC: drop the temporary folder, write next to the image as before
                            self.helper.print(f"[WARNING] subbkg_ image not written to {subbkg_tmpdir} ({e}); writing it to the image folder", verbose)
                            shutil.rmtree(subbkg_tmpdir, ignore_errors=True)
                            subbkg_tmpdir = None
                            target_img_sub.savedir = image_savedir
                    if subbkg_tmpdir is None:
                        target_img_sub.write(verbose = verbose)
                    saturation_level -= target_bkg.info.BKGVALU
                    img_path = target_img_sub.savepath.savepath
                    sex_params['BACK_TYPE'] = 'MANUAL'
                    sex_params['BACK_VALUE'] = 0
                    remove_subbkg = True
            else:
                target_img_sub = target_img
                # No target_bkg: SExtractor estimates the background itself unless the caller set BACK_TYPE MANUAL
                back_type = next((value for key, value in sex_params.items() if str(key).upper() == 'BACK_TYPE'),
                                 all_sexconfig.get('BACK_TYPE', 'AUTO'))
                if str(back_type).strip().upper() != 'MANUAL':
                    print(f"[CRITICAL] sex_photometry {target_img.path.name}: target_bkg is None, so SExtractor's internal background (BACK_TYPE {back_type}) is used; "
                          "it is a mode-type estimate (~2.5*median - 1.5*mean) that under-subtracts a photon-skewed sky and makes faint sources too bright (bias grows with aperture area).\n"
                          "[CRITICAL] Pass target_bkg (e.g. ImageMethod.calculate_bkg, 10-sigma-clipped mean) or sex_params BACK_TYPE MANUAL; "
                          "on a background-subtracted/difference image (sky ~0, symmetric noise) the effect is small.")
            
            # Background RMS
            remove_bkgrms = False
            if target_bkgrms is not None:
                if not target_bkgrms.is_saved:
                    target_bkgrms.write(verbose = False)
                    remove_bkgrms = True
                bkgrms_path = target_bkgrms.savepath.savepath
            else:
                bkgrms_path = None
        
            # Mask
            remove_mask = False
            if target_mask is not None:
                if not target_mask.is_saved:
                    target_mask.write(verbose = False)
                    remove_mask = True
                mask_path = target_mask.savepath.savepath
            else:
                mask_path = None
                    
            # First Sextractor run to estimate seeing if not provided
            if seeing_arcsec is None:
                result, catalog_first, global_bkgval, global_bkgrms = self.helper.run_sextractor(
                    target_path = img_path,
                    sex_configfile = sexconfig_path,
                    sex_params = {'DETECT_THRESH': 10},
                    target_mask = mask_path,
                    target_weight = None,
                    weight_type = 'MAP_RMS',
                    target_outpath = cat_path,
                    return_result = True,
                    verbose = verbose
                ) 
                if not result:
                    raise RuntimeError('Source extractor is failed.')
            
                seeing_estimate = None
                rough_flags = np.ones(len(catalog_first), dtype=bool)
                if 'FLAGS' in catalog_first.colnames:
                    rough_flags = (catalog_first['FLAGS'] == 0)
                if 'MAG_AUTO' in catalog_first.colnames:
                    rough_flags &= (catalog_first['MAG_AUTO'] < 0)
                    rough_flags &= (catalog_first['MAG_AUTO'] > -20)
                if 'FLUX_MAX' in catalog_first.colnames:
                    rough_flags &= (catalog_first['FLUX_MAX'] < 60000)
                if 'ELONGATION' in catalog_first.colnames:
                    rough_flags &= (catalog_first['ELONGATION'] < 1.3)
                if 'CLASS_STAR' in catalog_first.colnames:
                    rough_flags &= (catalog_first['CLASS_STAR'] > 0.2)
                fwhm_arcsec = catalog_first['FWHM_WORLD'] * 3600
                rough_flags &= (fwhm_arcsec < 10)
                rough_flags &= (fwhm_arcsec > 0.5)
                catalog_filtered = catalog_first[rough_flags]
                seeing_estimate = max(1.2, np.mean(catalog_filtered['FWHM_WORLD']) * 3600)
            else:
                seeing_estimate = seeing_arcsec
        
            if "SEEING_FWHM" not in sex_params.keys():
                sex_params['SEEING_FWHM'] = '%.2f' %seeing_estimate   
            pixelscale = np.mean(target_img.pixelscale)         
            sex_params['PIXEL_SCALE'] = pixelscale
        
            all_apertures = []
            aperture_diameter_arcsec = np.atleast_1d(aperture_diameter_arcsec)
            for aperture_size in aperture_diameter_arcsec:
                all_apertures.append(aperture_size)
            if aperture_diameter_seeing is not None:
                aperture_diameter_seeing = np.atleast_1d(aperture_diameter_seeing)
                for aperture_seeing_ratio in aperture_diameter_seeing:
                    all_apertures.append(seeing_estimate * aperture_seeing_ratio)
        
            aperture_diameter_pixel = ','.join(["%.2f"%(float(size / pixelscale)) for size in all_apertures])
            sex_params['PHOT_APERTURES'] = aperture_diameter_pixel # This is aperture size in pixel
            sex_params['SATUR_LEVEL'] = saturation_level
            sex_params['PHOT_AUTOPARAMS'] = f"{kron_factor},3.5"
            if 'DETECT_MINAREA' in sex_params.keys():
                if sex_params['DETECT_MINAREA'] < 3:
                    sex_params['DETECT_MINAREA'] = 3
                    self.helper.print(f"[WARNING] DETECT_MINAREA is less than 3. It is set to 3.", verbose)
            if 'DETECT_THRESH' in sex_params.keys():
                if sex_params['DETECT_THRESH'] < 1.0:
                    sex_params['DETECT_THRESH'] = 1.0
                    self.helper.print('[WARNING] DETECT_THRESH is less than 1.0. It is set to 1.0.', verbose)
            else:
                sex_params['DETECT_THRESH'] = detection_sigma
            
            # Residual-sky statistics of the background-subtracted frame (sigma-clipped, subsampled; ~0.3 s).
            # On a photon-skewed (low-count) sky mode < median < mean even for a perfect bkgmap, so any
            # mode-type estimator applied afterwards (SExtractor LOCAL/AUTO) under-subtracts by (mean - mode).
            # Only printed, so only computed with verbose.
            if verbose and target_bkg is not None and not isinstance(target_bkg, (float, int)):
                sky_stats = self._sky_residual_stats(target_img_sub.data,
                                                     mask=target_mask.data if target_mask is not None else None)
                self.helper.print("[BKG] residual after bkgmap (ADU/pix): mean=%+.3f median=%+.3f SEx-mode=%+.3f sigma=%.2f"
                                  % (sky_stats['mean'], sky_stats['median'], sky_stats['mode'], sky_stats['std']), verbose)

            # LOCAL (annulus_width_arcsec) is rejected at the top; GLOBAL also overrides a user BACKPHOTO_TYPE
            sex_params['BACKPHOTO_TYPE'] = 'GLOBAL'
            
            for key, value in sex_params.items():
                all_sexconfig[key] = value
        
            # Second Sextractor run with the estimated parameters
            result, catalog, global_bkgval, global_bkgrms = self.helper.run_sextractor(
                target_path = img_path,
                sex_configfile = sexconfig_path,
                sex_params = sex_params.copy(),
                target_mask = mask_path,
                target_weight = bkgrms_path,
                weight_type = 'MAP_RMS',
                target_outpath = cat_path,
                return_result = True,
                verbose = verbose
            ) 
        
            if not result:
                raise RuntimeError('Source extractor is failed.')
        
            # Modification of the catalog
            catalog['X_IMAGE'] = catalog['X_IMAGE'] -1 # 0-based index
            catalog['Y_IMAGE'] = catalog['Y_IMAGE'] -1 # 0-based index
            catalog['SKYSIG'] = global_bkgrms
            catalog['SKYVAL'] = global_bkgval
            catalog['DETECT_THRESH'] = detection_sigma

            # Kron aperture area
            a = catalog['KRON_RADIUS'] * catalog['A_IMAGE']
            b = catalog['KRON_RADIUS'] * catalog['B_IMAGE']
            catalog['NPIX_AUTO'] = np.pi * a * b

            # Circular aperture areas

            pixelscale = np.mean(target_img.pixelscale)
            for i, ap_size_arcsec in enumerate(all_apertures):
                radius_pixel = ap_size_arcsec / pixelscale / 2
                area_pixel = np.pi * (radius_pixel)**2
                npix_colname = 'NPIX_APER' if i == 0 else f'NPIX_APER_{i}'
                catalog[npix_colname] = np.full(len(catalog), area_pixel)
                pixsize_colname = 'PIXSIZE_APER' if i == 0 else f'PIXSIZE_APER_{i}'
                catalog[pixsize_colname] = np.full(len(catalog), ap_size_arcsec / pixelscale)

            target_catalog = Catalog(path = cat_path, catalog_type = 'all', load = False, target_img = target_img) 
            target_catalog.data = catalog
        
            if save:
                target_catalog.write(verbose = verbose)
            else:
                target_catalog.remove(verbose = verbose)
        
            if visualize:
                save_path = None
                if save_fig:
                    save_path = str(target_catalog.path) + '.png'
                self._visualize_objects(target_img=target_img_sub, 
                                        objects=target_catalog.data, 
                                        radius_arcsec = 5,
                                        annulus_inner_radius_arcsec = None,
                                        annulus_outer_radius_arcsec = None,
                                        size=1000, 
                                        plot_entire_image = False,
                                        save_path = save_path,
                                        show = visualize)
            
            for remove_trigger, remove_object in zip(
                [remove_subbkg, remove_bkgrms, remove_mask],
                [target_img_sub, target_bkgrms, target_mask]):
                if remove_trigger:
                    remove_object.remove(verbose = verbose)
            return target_catalog
        finally:
            if subbkg_tmpdir is not None:
                shutil.rmtree(subbkg_tmpdir, ignore_errors=True)
    
    def photutils_photometry(self,
                             # Input parameters
                             target_img: Union[ScienceImage, ReferenceImage, CalibrationImage], 
                             target_bkg: Optional[Background] = None,
                             target_bkgrms: Optional[Errormap] = None,
                             target_mask: Optional[Mask] = None,
                             detection_sigma: float = 1.5,
                             aperture_diameter_arcsec: Union[float, list] = [5,7,10],
                             kron_factor: float = 2.5,
                             minarea_pixels: int = 5,
                             calc_accurate_fwhm: bool = True,
                            
                             # Other options
                             save: bool = True,
                             verbose: bool = True,
                             visualize: bool = True,
                             save_fig: bool = False,
                             **kwargs):
        """
        Perform circular and Kron photometry using photutils.SourceCatalog.
        
        Parameters
        ----------
        target_img : Union[ScienceImage, ReferenceImage, CalibrationImage]
            The target image to perform aperture photometry on.
        target_bkg : Optional[Background], optional
            The background to subtract from the target image. Defaults to None.
        target_bkgrms : Optional[Errormap], optional
            The background RMS to use for the aperture photometry. Defaults to None.
        target_mask : Optional[Mask], optional
            The mask to use for the aperture photometry. Defaults to None.
        detection_sigma : float, optional
            The detection sigma for the aperture photometry. Defaults to 1.5.
        aperture_diameter_arcsec : Union[float, list], optional
            The aperture diameter in arcseconds. Defaults to [5,7,10].
        kron_factor : float, optional
            The Kron factor for the aperture photometry. Defaults to 2.5.
        minarea_pixels : int, optional
            The minimum area in pixels for the aperture photometry. Defaults to 5.
        calc_accurate_fwhm : bool, optional
            Whether to calculate the accurate FWHM. Defaults to True.
        save : bool, optional
            Whether to save the aperture photometry catalog. Defaults to True.
        verbose : bool, optional
            Whether to print verbose output. Defaults to True.
        visualize : bool, optional
            Whether to visualize the aperture photometry. Defaults to True.
        save_fig : bool, optional
            Whether to save the aperture photometry figure. Defaults to False.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        target_catalog : Catalog
            The aperture photometry catalog.
        """
        # if not isinstance(target_img, (ScienceImage, ReferenceImage, CalibrationImage)):
        #     raise ValueError("target_img must be a ScienceImage, ReferenceImage, or CalibrationImage.")
        
        bkgrms_map = None
        bkgrms = None
        mask_map = target_mask.data if target_mask is not None else None
        mask_map = self.helper.to_native(mask_map)
        target_data = self.helper.to_native(target_img.data)
        # Step 1: Background subtraction
        if target_bkg is not None:
            target_img_sub = self.background.subtract_background(
                target_img=target_img,
                target_bkg=target_bkg,
                save = False,
                overwrite=False,
                visualize = visualize,
                save_fig = save_fig,
            )
            target_data = self.helper.to_native(target_img_sub.data)
            target_bkg_data = target_bkg.data
        else:
            target_bkg_data = None

        # Step 2: Set error map
        if target_bkgrms is not None:
            bkgrms = self.helper.to_native(target_bkgrms.data)
        else:
            # Use sigma-clipped std if no error map available
            bkgrms_map, _, _ = self.errormap.calculate_errormap_from_image(
                target_img=target_img,
                target_mask=None,
                mode='photutils',
                errormap_type='bkgrms',
                n_iterations = 0,
                save=False,
                visualize=visualize,
                save_fig = False,
                **kwargs
            )
            bkgrms = bkgrms_map.data
        
        error = calc_total_error(data=target_data, bkg_error=bkgrms, effective_gain=target_img.egain)

        # 3. Segmentation and deblending
        threshold = detection_sigma * bkgrms
        segm = detect_sources(target_data, threshold, npixels=minarea_pixels, mask=mask_map)
        if segm is None:
            return None
        segm = deblend_sources(target_data, segm, npixels=minarea_pixels, nlevels=32, contrast=0.005)
        
        # 4. SourceCatalog (deblended)
        cat = SourceCatalog(data=target_data, segment_img=segm, error=error, mask=mask_map, background = target_bkg_data, wcs = target_img.wcs, kron_params = (kron_factor, 1.0, 0))
        cat_tbl = cat.to_table()
        cat_tbl['kron_radius'] = cat.kron_radius * kron_factor
        cat_tbl['flux_radius'] = cat.fluxfrac_radius(0.5)
        cat_tbl['ellipticity'] = cat.ellipticity
        cat_tbl['fwhm_pixel'] = 2.3548 / 1.1774 * cat_tbl['flux_radius'] # From flux radius, gaussian approximation
        coords = cat_tbl['sky_centroid']
        cat_tbl['ra'] = coords.ra.value
        cat_tbl['dec'] = coords.dec.value

        # FWHM calculation
        if calc_accurate_fwhm:
            all_fwhm = []
            # DEPENDING ON THE VERSION OF PHOTUTILS (x_centroid in newer releases, xcentroid in 2.2.0)
            xkey, ykey = ('x_centroid', 'y_centroid') if 'x_centroid' in cat_tbl.colnames else ('xcentroid', 'ycentroid')
            for source in tqdm(cat_tbl, desc = 'Calculating FWHM...'):
                x0, y0 = source[xkey], source[ykey]
                stamp = self.helper.img_extract_stamp(target_data, x0, y0, size=25)  # make your own stamp function
                y, x = np.indices(stamp.shape)
                
                model = models.Gaussian2D(amplitude=np.max(stamp), x_mean=12.5, y_mean=12.5, x_stddev=2, y_stddev=2)
                fitter = fitting.LevMarLSQFitter()
                fit_model = fitter(model, x, y, stamp)
                
                fwhm_x = 2.3548 * fit_model.x_stddev.value
                fwhm_y = 2.3548 * fit_model.y_stddev.value
                fwhm_avg = np.sqrt(fwhm_x * fwhm_y)
                all_fwhm.append(fwhm_avg)
            cat_tbl['fwhm_pixel'] = all_fwhm
        
        rename_map = {
            'label': 'NUMBER',
            'xcentroid': 'X_IMAGE',
            'ycentroid': 'Y_IMAGE',
            'ra': 'X_WORLD',
            'dec': 'Y_WORLD',
            'bbox_xmin': 'XMIN_IMAGE',
            'bbox_xmax': 'XMAX_IMAGE',
            'bbox_ymin': 'YMIN_IMAGE',
            'bbox_ymax': 'YMAX_IMAGE',
            'area': 'ISOAREA_IMAGE',
            'semimajor_sigma': 'A_IMAGE',
            'semiminor_sigma': 'B_IMAGE',
            'orientation': 'THETA_IMAGE', 
            'eccentricity': 'ECCENTRICITY',
            'ellipticity': 'ELLIPTRICITY',
            'min_value': 'FLUX_MIN',
            'max_value': 'FLUX_MAX',
            'segment_flux': 'FLUX_ISO',
            'segment_fluxerr': 'FLUXERR_ISO',
            'kron_flux': 'FLUX_AUTO',
            'kron_fluxerr': 'FLUXERR_AUTO',
            'kron_radius': 'KRON_RADIUS',
            'flux_radius': 'FLUX_RADIUS',
            'fwhm_pixel': 'FWHM_IMAGE',
        }
        
        catalog = Table()#objects.copy()

        # Modification of the catalog
        for old, new in rename_map.items():
            if old in cat_tbl.colnames:
                catalog[new] = cat_tbl[old]
                
        catalog['MAG_AUTO'] = -2.5 * np.log10(catalog['FLUX_AUTO'])
        catalog['MAGERR_AUTO'] = 2.5 / np.log(10) * catalog['FLUXERR_AUTO'] / catalog['FLUX_AUTO']
        a = catalog['KRON_RADIUS'] * catalog['A_IMAGE']
        b = catalog['KRON_RADIUS'] * catalog['B_IMAGE']
        catalog['NPIX_AUTO'] = np.pi * a * b
        catalog['ELONGATION'] = catalog['A_IMAGE'] / catalog['B_IMAGE']
        catalog['SKYSIG'] = ndi_mean(bkgrms, labels=segm.data, index=segm.labels)
        catalog['THRESHOLD'] = catalog['SKYSIG'] * detection_sigma
        catalog['DETECT_THRESH'] = detection_sigma

        # Circular photometry 
        pixelscale = np.mean(target_img.pixelscale)
        aperture_diameter_arcsec = np.atleast_1d(aperture_diameter_arcsec)
        aperture_diameter_pixel = aperture_diameter_arcsec / pixelscale

        for i, diameter_pixel in enumerate(aperture_diameter_pixel):
            radius_pixel = diameter_pixel / 2
            circular_phot = cat.circular_photometry(radius=radius_pixel)
            suffix_key = '' if i == 0 else '_%d' % i
            catalog[f'FLUX_APER{suffix_key}'] = circular_phot[0]
            catalog[f'FLUXERR_APER{suffix_key}'] = circular_phot[1]
            catalog[f'MAG_APER{suffix_key}'] = -2.5*np.log10(circular_phot[0])
            catalog[f'MAGERR_APER{suffix_key}'] = 2.5/np.log(10) * circular_phot[1] / circular_phot[0]
            
            area_pixel = np.pi * (radius_pixel)**2
            catalog[f'NPIX_APER{suffix_key}'] = np.full(len(catalog), area_pixel)

        cat_path = target_img.savepath.catalogpath  
        target_catalog = Catalog(path = cat_path, catalog_type = 'all', load = False, target_img = target_img) 
        target_catalog.data = catalog
        
        if save:
            target_catalog.write(verbose = verbose)
        else:
            target_catalog.remove(verbose = verbose)
            
        if visualize:
            save_path = None
            if save_fig:
                save_path = str(target_catalog.path) + '.png'
            self._visualize_objects(target_img=target_img, 
                                    objects=target_catalog.data, 
                                    radius_arcsec = 5,
                                    annulus_inner_radius_arcsec = None,
                                    annulus_outer_radius_arcsec = None,
                                    size = 1000,
                                    plot_entire_image = False,
                                    save_path = save_path,
                                    show = visualize)
            
        if target_bkg is not None:
            target_img_sub.remove(verbose = verbose)
        return target_catalog
        
    def circular_photometry(self,
                            target_img: Union[ScienceImage, ReferenceImage],
                            x_arr: Union[float, list, np.ndarray],
                            y_arr: Union[float, list, np.ndarray],
                            aperture_diameter_arcsec: Union[float, list] = [3, 5, 7, 10, 15],
                            aperture_diameter_seeing: Union[float, list] = [2.5, 3.5], # If given, use seeing to calculate aperture size
                            annulus_width_arcsec: Union[float, list] = None, # When local background is used
                            unit: str = 'coord',
                            target_bkg: Optional[Background] = None,
                            target_mask: Union[str, Path, np.ndarray] = None,
                            target_bkgrms: Optional[Errormap] = None,
                            
                            # Other paramters
                            save: bool = True,
                            verbose: bool = True,
                            visualize: bool = True,
                            save_fig: bool = False,
                            annulus_errors: bool = True,
                            n_empty_apertures: int = None,
                            host_img: Union[ScienceImage, ReferenceImage] = None,
                            **kwargs
                            ):
        """
        Perform circular aperture photometry.
        
        Parameters
        ----------
        target_img : Union[ScienceImage, ReferenceImage, CalibrationImage]
            The target image to perform aperture photometry on.
        x_arr : Union[float, list, np.ndarray]
            The x-coordinates of the sources.
        y_arr : Union[float, list, np.ndarray]
            The y-coordinates of the sources.
        aperture_diameter_arcsec : Union[float, list], optional
            The aperture diameter in arcseconds. Defaults to [5,7,10].
        annulus_width_arcsec : float, optional
            Local background annulus (5-sigma-clipped mean) when given. Defaults to None. Inner diameter = largest
            aperture + 1.5 seeing (1.5 x largest aperture without seeing), outer diameter = inner diameter + this value
            (so the radial width is half of it).
        unit : str, optional
            The unit of the coordinates. Defaults to 'pixel'.
        target_bkg : Optional[Background], optional
            The background to subtract from the target image. Defaults to None.
        target_mask : Optional[Mask], optional
            The mask to use for the aperture photometry. Defaults to None.
        target_bkgrms : Optional[Errormap], optional
            The background RMS to use for the aperture photometry. Defaults to None.
        save : bool, optional
            Whether to save the aperture photometry catalog. Defaults to True.
        visualize : bool, optional
            Whether to visualize the aperture photometry. Defaults to True.
        save_fig : bool, optional
            Whether to save the aperture photometry figure. Defaults to False.
        annulus_errors : bool, optional
            With annulus_width_arcsec: True (default) takes SKYSIG/UL3/UL5 and the background part of FLUXERR from the
            annulus std; False uses the annulus only for the background level subtracted from the flux, and the errors
            and upper limits are those without annulus (bkgrms summed over the aperture, calc_total_error).
        n_empty_apertures : int, optional
            None (default): off. N: measure the background noise in up to N random empty apertures of each size
            (_empty_aperture_ratios, fixed seed) and multiply SKYSIG_APER_k, UL3/UL5_APER_k and the background part of
            FLUXERR_APER_k by r_k = measured / predicted (bkgrms) noise, written as NOISE_RATIO_APER_k (NaN, and no
            scaling, when too few empty apertures were found). Pixels with |value| < 1e-20 count as invalid, which
            assumes ADU-scale pixel values. Needs the bkgrms errors (no annulus or annulus_errors=False).
        host_img : ScienceImage or ReferenceImage, optional
            None (default): off. An image on the pixel grid and flux scale of target_img holding the light under the
            sources that target_img itself lacks (for a difference image: the convolved reference, conv_). Its aperture
            sum (minus its own annulus mean x area with annulus_width_arcsec; without an annulus its background must be
            ~0), written as HOST_FLUX_APER_k, clipped at 0 and divided by target_img.egain, is added to the FLUXERR
            variance (so MAGERR); SKYSIG and the upper limits do not change. A non-finite host flux (NaN
            HOST_FLUX_APER_k) adds nothing. With n_empty_apertures it also keeps the empty apertures off its sources. Needs the bkgrms errors.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        target_catalog : Catalog
            The aperture photometry catalog.
        """
        if (n_empty_apertures or host_img is not None) and annulus_width_arcsec is not None and annulus_errors:
            raise ValueError("n_empty_apertures and host_img scale the bkgrms errors: "
                             "with annulus_width_arcsec set annulus_errors=False")

        # Step 1: Background subtraction
        if target_bkg is not None:
            target_img_sub = self.background.subtract_background(
                target_img=target_img,
                target_bkg=target_bkg,
                save = False,
                overwrite=False,
                visualize = visualize,
                save_fig = save_fig,
            )
            data = self.helper.to_native(target_img_sub.data)
        else:
            data = self.helper.to_native(target_img.data)
            
        # If target_bkgrms is not given, calculate it from the target image
        if target_bkgrms is None:
            target_bkgrms, _, _ = self.errormap.calculate_errormap_from_image(
                target_img = target_img,
                errormap_type = 'bkgrms',
                save = False,
                verbose = True,
                visualize = visualize,
                save_fig = False
            )
            
        # Step 2: Prepare data
        mask = self.helper.to_native(target_mask.data) if target_mask is not None else None
        bkgrms = self.helper.to_native(target_bkgrms.data)

        # Step 3: Pixel scale (arcsec/pix)
        pixelscale = np.mean(target_img.pixelscale)

        # Step 4: Normalize radius inputs
        all_apertures = []
        aperture_diameter_arcsec = np.atleast_1d(aperture_diameter_arcsec)
        for aperture_size in aperture_diameter_arcsec:
            all_apertures.append(aperture_size)
        if aperture_diameter_seeing is not None:
            if target_img.seeing is not None:
                aperture_diameter_seeing = np.atleast_1d(aperture_diameter_seeing)
                for aperture_seeing_ratio in aperture_diameter_seeing:
                    all_apertures.append(target_img.seeing * aperture_seeing_ratio)
            else:
                print("[WARNING] target_img.seeing is not defined. Using aperture_diameter_seeing is ignored.")
        all_apertures_pixel = np.array(all_apertures) / pixelscale
        
        annulus_inner_radius = None
        annulus_outer_radius = None
        if annulus_width_arcsec is not None:
            max_aperture = max(all_apertures)
            if target_img.seeing is None:
                print("[WARNING] target_img.seeing is not defined. Annulus inner radius is started from 1.5x aperture radius")
                annulus_inner_diameter = max_aperture * 1.5
                annulus_outer_diameter = annulus_inner_diameter + annulus_width_arcsec
            else:
                annulus_inner_diameter = max_aperture + target_img.seeing * 1.5
                annulus_outer_diameter = annulus_inner_diameter + annulus_width_arcsec

            annulus_inner_radius = annulus_inner_diameter / 2
            annulus_outer_radius = annulus_outer_diameter / 2
            if target_img.seeing is not None:
                gap = annulus_inner_radius - max_aperture / 2
                if gap < 0.5 * target_img.seeing:   # default geometry gives 0.75 seeing (wing < 0.4% of flux)
                    print("[WARNING] sky annulus starts only %.1f\" (%.1f FWHM) beyond the largest aperture; "
                          "PSF wings of the source itself will be subtracted as sky." % (gap, gap / target_img.seeing))

        # Step 5: Source positions
        x_arr = np.atleast_1d(x_arr)
        y_arr = np.atleast_1d(y_arr)

        skycoord = None
        if unit == 'pixel':
            positions = np.transpose((x_arr, y_arr))
            wcs = target_img.wcs
            if wcs:
                skycoord = pixel_to_skycoord(x_arr, y_arr, wcs)
        elif unit == 'coord':
            skycoord = SkyCoord(ra=x_arr, dec=y_arr, unit='deg')
            x_pix, y_pix = skycoord_to_pixel(skycoord, target_img.wcs, origin = 0)
            positions = np.transpose((x_pix, y_pix))
        else:
            raise ValueError("unit must be either 'pixel' or 'coord'")

        # Per-pixel total error. calc_total_error works pixel by pixel and aperture_photometry reads the error only in
        # each aperture's box, so take it in the box around all apertures (zeros outside, never read); the whole image
        # when a position is not finite or the box is empty.
        ny, nx = data.shape
        box = None
        if len(positions) and np.all(np.isfinite(positions)) and np.shape(bkgrms) == data.shape:
            rmax = float(np.max(all_apertures_pixel)) / 2
            x0 = max(int(np.floor(np.min(positions[:, 0]) - rmax)) - 2, 0)
            x1 = min(int(np.ceil(np.max(positions[:, 0]) + rmax)) + 3, nx)
            y0 = max(int(np.floor(np.min(positions[:, 1]) - rmax)) - 2, 0)
            y1 = min(int(np.ceil(np.max(positions[:, 1]) + rmax)) + 3, ny)
            if x0 < x1 and y0 < y1:
                box = (slice(y0, y1), slice(x0, x1))
        if box is None:
            error = calc_total_error(data=data, bkg_error=bkgrms, effective_gain=target_img.egain)
        else:
            error_box = calc_total_error(data=data[box], bkg_error=bkgrms[box], effective_gain=target_img.egain)
            error = np.zeros(data.shape, dtype=error_box.dtype)
            error[box] = error_box

        # Step 6: Photometry
        results = Table()
        results['X_IMAGE'] = positions[:, 0]
        results['Y_IMAGE'] = positions[:, 1]
        if skycoord:
            results['X_WORLD'] = skycoord.ra.value
            results['Y_WORLD'] = skycoord.dec.value
        
        for i, diameter_pixel in enumerate(all_apertures_pixel):
            radius_pixel = diameter_pixel /2
            aperture = CircularAperture(positions, r=radius_pixel)

            # Photometry on background-subtracted image
            phot_table = aperture_photometry(data, aperture, error=error, mask=mask)
                
            suffix_key = '' if i == 0 else '_%d'%i
            flux_key = f'FLUX_APER{suffix_key}'
            fluxerr_key = f'FLUXERR_APER{suffix_key}'
            mag_key = f'MAG_APER{suffix_key}'
            magerr_key = f'MAGERR_APER{suffix_key}'
            npix_key = f'NPIX_APER{suffix_key}'
            skysig_key = f'SKYSIG_APER{suffix_key}'
            ul5_key = f'UL5_APER{suffix_key}'
            ul3_key = f'UL3_APER{suffix_key}'
            bkg_key = 'BACKGROUND'

            # Aperture area
            results[npix_key] = np.full(len(results), aperture.area)
            
            # When annulus is defined
            if annulus_width_arcsec is not None:

                # Convert annulus radii to pixels
                annulus_inner_radius_pixel = annulus_inner_radius / pixelscale
                annulus_outer_radius_pixel = annulus_outer_radius / pixelscale

                annulus = CircularAnnulus(
                    positions,
                    r_in=annulus_inner_radius_pixel,
                    r_out=annulus_outer_radius_pixel
                )

                # --- Sigma-clipped MEAN statistics (not median/mode): on the photon-skewed low-count
                # sky the median sits ~1/6 e-/pix below the mean and biases faint sources bright
                # (2026-10-21). 5 sigma rejects sources without trimming the skewed sky tail.
                sigma_clip = SigmaClip(sigma=5.0, maxiters=5)

                annulus_stats = ApertureStats(
                    data,
                    annulus,
                    sigma_clip=sigma_clip,
                    mask=mask
                )

                # Per-source values (arrays)
                bkg_mean = np.array(annulus_stats.mean)
                bkg_std = np.array(annulus_stats.std)

                # --- Background subtraction ---
                annulus_bkg_flux = bkg_mean * aperture.area
                aperture_flux = np.array(phot_table['aperture_sum'])
                flux_net = aperture_flux - annulus_bkg_flux

                results[flux_key] = flux_net
                results[bkg_key] = bkg_mean

                # --- Safe magnitude calculation ---
                mag = np.full(len(flux_net), np.nan)
                valid_flux = flux_net > 0
                mag[valid_flux] = -2.5 * np.log10(flux_net[valid_flux])
                results[mag_key] = mag

                # --- Flux error propagation ---
                if annulus_errors and 'aperture_sum_err' in phot_table.colnames:

                    # Photutils aperture error (includes poisson + bkgrms input)
                    aper_err = np.array(phot_table['aperture_sum_err'])

                    # Background uncertainty from annulus
                    n_annulus_eff = np.array(annulus_stats.sum_aper_area)
                    bkg_level_err = bkg_std / np.sqrt(n_annulus_eff)
                    bkg_flux_err = aperture.area * bkg_level_err
                    total_flux_err = np.sqrt(aper_err**2 + bkg_flux_err**2)

                    results[fluxerr_key] = total_flux_err

                    magerr = np.full(len(flux_net), np.nan)
                    valid = (flux_net > 0) & (total_flux_err > 0)
                    magerr[valid] = 2.5 / np.log(10) * total_flux_err[valid] / flux_net[valid]
                    results[magerr_key] = magerr

                # --- Local sky sigma in aperture ---
                if annulus_errors:
                    sky_sigma = bkg_std * np.sqrt(aperture.area)
                    results[skysig_key] = sky_sigma

                    # --- Upper limits ---
                    ul5_flux = 5.0 * sky_sigma
                    ul3_flux = 3.0 * sky_sigma

                    ul5 = np.full(len(ul5_flux), np.nan)
                    ul3 = np.full(len(ul3_flux), np.nan)

                    valid5 = ul5_flux > 0
                    valid3 = ul3_flux > 0

                    ul5[valid5] = -2.5 * np.log10(ul5_flux[valid5])
                    ul3[valid3] = -2.5 * np.log10(ul3_flux[valid3])

                    results[ul5_key] = ul5
                    results[ul3_key] = ul3
                
            # When annulus is NOT defined (pure aperture photometry)
            else:

                aperture_flux = np.array(phot_table['aperture_sum'])
                results[flux_key] = aperture_flux

                # Safe magnitude
                mag = np.full(len(aperture_flux), np.nan)
                valid_flux = aperture_flux > 0
                mag[valid_flux] = -2.5 * np.log10(aperture_flux[valid_flux])
                results[mag_key] = mag

            # Errors and upper limits from bkgrms: without annulus, or with an annulus that only sets the
            # background level (annulus_errors=False)
            if annulus_width_arcsec is None or not annulus_errors:
                flux = np.array(results[flux_key])

                # Error propagation
                if 'aperture_sum_err' in phot_table.colnames:
                    flux_err = np.array(phot_table['aperture_sum_err'])
                    results[fluxerr_key] = flux_err

                    magerr = np.full(len(flux), np.nan)
                    valid = (flux > 0) & (flux_err > 0)
                    magerr[valid] = 2.5 / np.log(10) * flux_err[valid] / flux[valid]
                    results[magerr_key] = magerr

                # Use global bkgrms for UL if available
                if bkgrms is not None:
                    var_tbl = aperture_photometry(bkgrms**2, aperture, mask=mask)
                    sky_sigma = np.sqrt(var_tbl['aperture_sum'])

                    results[skysig_key] = sky_sigma

                    ul5_flux = 5.0 * sky_sigma
                    ul3_flux = 3.0 * sky_sigma

                    ul5 = np.full(len(ul5_flux), np.nan)
                    ul3 = np.full(len(ul3_flux), np.nan)

                    valid5 = ul5_flux > 0
                    valid3 = ul3_flux > 0

                    ul5[valid5] = -2.5 * np.log10(ul5_flux[valid5])
                    ul3[valid3] = -2.5 * np.log10(ul3_flux[valid3])

                    results[ul5_key] = ul5
                    results[ul3_key] = ul3

        # Step 7: measured background noise (n_empty_apertures) and host Poisson term (host_img) on the bkgrms errors
        if n_empty_apertures or host_img is not None:
            annulus_radii = None
            if annulus_width_arcsec is not None:
                annulus_radii = (annulus_inner_radius / pixelscale, annulus_outer_radius / pixelscale)
            host = self.helper.to_native(host_img.data) if host_img is not None else None
            ratios = np.full(len(all_apertures_pixel), np.nan)
            if n_empty_apertures:
                ratios = self._empty_aperture_ratios(data, bkgrms, mask, all_apertures_pixel / 2, annulus_radii,
                                                     int(n_empty_apertures), host=host)
                if not np.all(np.isfinite(ratios)):
                    print(f"[WARNING] too few empty apertures in {target_img.path.name}: "
                          "SKYSIG/UL/FLUXERR not scaled for the apertures with NOISE_RATIO NaN")
            for i, diameter_pixel in enumerate(all_apertures_pixel):
                suffix_key = '' if i == 0 else '_%d' % i
                aperture = CircularAperture(positions, r=diameter_pixel / 2)
                ratio = ratios[i] if np.isfinite(ratios[i]) else 1.0
                sky_sigma = np.array(results[f'SKYSIG_APER{suffix_key}'])
                flux_var = np.array(results[f'FLUXERR_APER{suffix_key}'])**2 + (ratio**2 - 1) * sky_sigma**2
                if host is not None:
                    host_flux = np.array(aperture_photometry(host, aperture, mask=mask)['aperture_sum'])
                    if annulus_radii is not None:   # the host image's own local level, as for the target
                        host_annulus = CircularAnnulus(positions, r_in=annulus_radii[0], r_out=annulus_radii[1])
                        host_stats = ApertureStats(host, host_annulus, sigma_clip=SigmaClip(sigma=5.0, maxiters=5),
                                                   mask=mask)
                        host_flux = host_flux - np.array(host_stats.mean) * aperture.area
                    # Host aperture or annulus not finite: no host term for that source, HOST_FLUX NaN shows it
                    finite = np.isfinite(host_flux)
                    flux_var = flux_var + np.where(finite, np.clip(host_flux, 0, None), 0.0) / target_img.egain
                    results[f'HOST_FLUX_APER{suffix_key}'] = np.where(finite, host_flux, np.nan)
                flux = np.array(results[f'FLUX_APER{suffix_key}'])
                flux_err = np.sqrt(flux_var)
                sky_sigma = ratio * sky_sigma
                magerr = np.full(len(flux), np.nan)
                valid = (flux > 0) & (flux_err > 0)
                magerr[valid] = 2.5 / np.log(10) * flux_err[valid] / flux[valid]
                results[f'FLUXERR_APER{suffix_key}'] = flux_err
                results[f'MAGERR_APER{suffix_key}'] = magerr
                results[f'SKYSIG_APER{suffix_key}'] = sky_sigma
                for n_sigma in (5, 3):
                    ul = np.full(len(sky_sigma), np.nan)
                    valid = sky_sigma > 0
                    ul[valid] = -2.5 * np.log10(n_sigma * sky_sigma[valid])
                    results[f'UL{n_sigma}_APER{suffix_key}'] = ul
                if n_empty_apertures:
                    results[f'NOISE_RATIO_APER{suffix_key}'] = np.full(len(results), ratios[i])

        cat_path = target_img.savepath.catalogpath.with_suffix('.circ.cat')
        target_catalog = Catalog(path = cat_path, catalog_type = 'all', load = False, target_img = target_img) 
        target_catalog.data = results
        
        if save:
            target_catalog.write(verbose = verbose)
        else:
            target_catalog.remove(verbose = verbose)
        
        if visualize:
            save_path = None
            if save_fig:
                save_path = str(target_catalog.path) + '.png'
            self._visualize_objects(target_img=target_img, 
                                    objects=target_catalog.data, 
                                    radius_arcsec = np.array(all_apertures)/2,
                                    annulus_inner_radius_arcsec = annulus_inner_radius,
                                    annulus_outer_radius_arcsec = annulus_outer_radius,
                                    plot_entire_image = False,
                                    size=100, 
                                    save_path = save_path,
                                    show = visualize)  
        
        if target_bkg is not None:
            target_img_sub.remove(verbose = verbose)
                  
        return target_catalog

    def elliptical_photometry(self,
                              target_img: Union[ScienceImage, ReferenceImage],
                              x_arr: Union[float, list, np.ndarray],  # pixel or RA
                              y_arr: Union[float, list, np.ndarray],  # pixel or Dec
                              sma_arr: Union[float, list, np.ndarray],  # semi-major (arcsec or pixel)
                              smi_arr: Union[float, list, np.ndarray],  # semi-minor (arcsec or pixel)
                              theta_arr: Union[float, list, np.ndarray],  # degrees
                              unit: str = 'pixel',             # 'pixel' or 'coord'
                              annulus_ratio: float = None, 
                              target_bkg: Optional[Background] = None,
                              target_mask: Union[str, Path, np.ndarray] = None,
                              target_bkgrms: Optional[Errormap] = None,
                              # Other parameters
                              save: bool = True,
                              verbose: bool = True,
                              visualize: bool = True,
                              save_fig: bool = False,
                              **kwargs
                              ):
        """
        Perform elliptical aperture photometry.

        Parameters
        ----------
        target_img : Union[ScienceImage, ReferenceImage, CalibrationImage]
            The target image to perform aperture photometry on.
        x_arr : Union[float, list, np.ndarray]
            The x-coordinates of the sources.
        y_arr : Union[float, list, np.ndarray]
            The y-coordinates of the sources.
        sma_arr : Union[float, list, np.ndarray]
            The semi-major axis of the sources.
        smi_arr : Union[float, list, np.ndarray]
            The semi-minor axis of the sources.
        theta_arr : Union[float, list, np.ndarray]
            The position angle of the sources.
        unit : str, optional
            The unit of the coordinates. Defaults to 'pixel'.
        annulus_ratio : float, optional
            Elliptical annulus for the local sky: inner ellipse = the aperture itself, outer ellipse = the
            aperture scaled by annulus_ratio (a, b both x annulus_ratio; must be > 1). The sky level is the
            5-sigma-clipped mean of the annulus pixels (mask applied): FLUX_EANNULUS = mean x aperture area,
            FLUX_ELIP = aperture sum - FLUX_EANNULUS. With target_bkgrms, FLUXERR_ELIP also includes
            aperture area x std / sqrt(annulus area). NaN for a source whose annulus has no usable pixel
            (fully masked or off the image). If None, no annulus subtraction. Defaults to None.
        target_bkg : Optional[Background], optional
            The background to subtract from the target image. Defaults to None.
        target_mask : Optional[Mask], optional
            The mask to use for the aperture photometry. Defaults to None.
        target_bkgrms : Optional[Errormap], optional
            The background RMS to use for the aperture photometry (FLUXERR_ELIP, MAGERR_ELIP and SKYSIG =
            per-pixel sky sigma in the aperture, sqrt(sum of bkgrms^2 / aperture area) [ADU]). Defaults to None.
        save : bool, optional
            Whether to save the aperture photometry catalog. Defaults to True.
        visualize : bool, optional
            Whether to visualize the aperture photometry. Defaults to True.
        save_fig : bool, optional
            Whether to save the aperture photometry figure. Defaults to False.
        **kwargs : dict, optional
            Additional keyword arguments.

        Returns
        -------
        target_catalog : Catalog
            The aperture photometry catalog.
        """

        # Step 1: Background subtraction
        if target_bkg is not None:
            target_img = self.background.subtract_background(
                target_img=target_img,
                target_bkg=target_bkg,
                save = False,
                overwrite=False,
                visualize = visualize,
                save_fig = save_fig,
            )

        # Step 2: Prepare image data
        data = self.helper.to_native(target_img.data)
        mask = self.helper.to_native(target_mask.data) if target_mask is not None else None
        bkgrms = self.helper.to_native(target_bkgrms.data) if target_bkgrms is not None else None

        error = None
        if bkgrms is not None:
            error = calc_total_error(data=data, bkg_error=bkgrms, effective_gain=target_img.egain)

        # Step 3: Convert inputs
        x_raw = np.atleast_1d(x_arr)
        y_raw = np.atleast_1d(y_arr)
        sma_raw = np.atleast_1d(sma_arr)
        smi_raw = np.atleast_1d(smi_arr)
        theta = np.radians(np.atleast_1d(theta_arr))  # convert to radians

        # Step 4: Convert (RA, Dec) to (x, y) if needed
        skycoord = None
        if unit == 'coord':
            skycoord = SkyCoord(ra=x_raw, dec=y_raw, unit='deg')
            x, y = skycoord_to_pixel(skycoord, target_img.wcs)
        elif unit == 'pixel':
            wcs = target_img.wcs
            if wcs:
                skycoord = pixel_to_skycoord(x_raw, y_raw, wcs)
            x, y = x_raw, y_raw
        else:
            raise ValueError("coord_type must be either 'pixel' or 'sky'")

        # Step 5: Convert a/b from arcsec to pixels if needed
        pixelscale = np.mean(target_img.pixelscale)  # arcsec/pixel
        if unit == 'coord':
            sma_image = sma_raw / pixelscale
            smi_image = smi_raw / pixelscale
        elif unit == 'pixel':
            sma_image = sma_raw
            smi_image = smi_raw
        else:
            raise ValueError("unit must be either 'pixel' or 'coord'")

        # Step 6: Initialize results table
        results = Table()
        results['X_IMAGE'] = x
        results['Y_IMAGE'] = y
        results['SMA_IMAGE'] = sma_image
        results['SMI_IMAGE'] = smi_image
        results['THETA_IMAGE'] = np.degrees(theta)
        if skycoord:
            results['X_WORLD'] = skycoord.ra.value
            results['Y_WORLD'] = skycoord.dec.value
            results['SMA_WORLD'] = sma_image * pixelscale
            results['SMI_WORLD'] = smi_image * pixelscale

        # Step 8: Aperture photometry
        fluxes, fluxerrs, areas = [], [], []
        apertures = []
        for xi, yi, smai, smii, thetai in zip(x, y, sma_image, smi_image, theta):
            aperture = EllipticalAperture((xi, yi), a=smai, b=smii, theta=thetai)
            apertures.append(aperture)
            tbl = aperture_photometry(data, aperture, error=error, mask=mask)
            fluxes.append(tbl['aperture_sum'][0])
            areas.append(aperture.area)
            if 'aperture_sum_err' in tbl.colnames:
                fluxerrs.append(tbl['aperture_sum_err'][0])
        
        bkgrms_all = []
        if bkgrms is not None:
            for aperture in apertures:
                var_tbl = aperture_photometry(bkgrms**2, aperture, mask=mask)
                # per-pixel sky sigma (ADU/pix) as SKYSIG elsewhere: sqrt(sum of bkgrms^2 / aperture area)
                sky_sigma = np.sqrt(var_tbl['aperture_sum'][0] / aperture.area)
                bkgrms_all.append(sky_sigma)
            results['SKYSIG'] = bkgrms_all
            
        results['FLUX_ELIP'] = fluxes
        results['MAG_ELIP'] = -2.5 * np.log10(fluxes)
        results['NPIX_ELIP'] = areas 

        if fluxerrs:
            results['FLUXERR_ELIP'] = fluxerrs
            results['MAGERR_ELIP'] = 2.5 / np.log(10) * np.array(fluxerrs) / np.array(fluxes)

        # Step 9: Annulus subtraction
        if annulus_ratio is not None:
            # 5-sigma-clipped MEAN of the annulus as the sky level (as circular_photometry): the median/mode
            # biases faint sources bright on a photon-skewed sky; 5 sigma rejects neighbours.
            # NaN when the annulus has no usable pixel (fully masked or off the image).
            sigma_clip = SigmaClip(sigma=5.0, maxiters=5)
            bkg_means, bkg_stds, n_annulus_eff = [], [], []
            for xi, yi, smai, smii, thetai in zip(x, y, sma_image, smi_image, theta):
                annulus = EllipticalAnnulus((xi, yi), a_in=smai, a_out=smai * annulus_ratio,
                                            b_in=smii, b_out=smii * annulus_ratio, theta=thetai)
                annulus_stats = ApertureStats(data, annulus, sigma_clip=sigma_clip, mask=mask)
                bkg_means.append(np.array(annulus_stats.mean, dtype=float).ravel()[0])
                bkg_stds.append(np.array(annulus_stats.std, dtype=float).ravel()[0])
                n_annulus_eff.append(np.array(annulus_stats.sum_aper_area, dtype=float).ravel()[0])

            annulus_bkg_flux = np.array(bkg_means) * np.array(areas)
            flux_net = np.array(fluxes) - annulus_bkg_flux
            results['FLUX_ELIP'] = flux_net
            results['FLUX_EANNULUS'] = annulus_bkg_flux
            results['MAG_ELIP'] = -2.5 * np.log10(results['FLUX_ELIP'])
            results['MAG_EANNULUS'] = -2.5 * np.log10(results['FLUX_EANNULUS'])

            # Background-level uncertainty of the annulus mean, scaled to the aperture area
            if fluxerrs:
                bkg_flux_err = np.array(areas) * np.array(bkg_stds) / np.sqrt(np.array(n_annulus_eff))
                total_flux_err = np.sqrt(np.array(fluxerrs)**2 + bkg_flux_err**2)
                results['FLUXERR_ELIP'] = total_flux_err
                magerr = np.full(len(flux_net), np.nan)
                valid = (flux_net > 0) & (total_flux_err > 0)
                magerr[valid] = 2.5 / np.log(10) * total_flux_err[valid] / flux_net[valid]
                results['MAGERR_ELIP'] = magerr
        
        cat_path = target_img.savepath.catalogpath.with_suffix('.ellip.cat')
        target_catalog = Catalog(path = cat_path, catalog_type = 'all', load = False, target_img = target_img) 
        target_catalog.data = results
        
        if save:
            target_catalog.write(verbose = verbose)
        else:
            target_catalog.remove(verbose = verbose)
        
        if visualize:
            save_path = None
            if save_fig:
                save_path = str(target_catalog.path) + '.png'
            self._visualize_objects(target_img=target_img, 
                                    objects=target_catalog.data, 
                                    size=1000, 
                                    plot_entire_image = False,
                                    save_path = save_path,
                                    show = visualize)

        return target_catalog

    def _visualize_objects(self, 
                           target_img: Union[ScienceImage, ReferenceImage],
                           objects: Table,
                           radius_arcsec: Optional[Union[float, list]] = 5,
                           annulus_inner_radius_arcsec: float = None,
                           annulus_outer_radius_arcsec: float = None,
                           size: int = 1000,
                           plot_entire_image: bool = False,
                           save_path: str = None,
                           show: bool = False):
        # import matplotlib.cm as cm
        import matplotlib
        
        radius_arcsec_list = np.atleast_1d(radius_arcsec)
        # cmap = cm.get_cmap('jet', len(radius_arcsec_list)) 
        cmap = matplotlib.colormaps['viridis'].resampled(len(radius_arcsec_list))
        colors = [cmap(i) for i in range(len(radius_arcsec_list))]

        data = target_img.data
        h, w = data.shape

        # Step 1: Compute mean position of all sources
        mean_x = np.mean(objects['X_IMAGE'])
        mean_y = np.mean(objects['Y_IMAGE'])

        # Step 2: Find the object closest to that mean position
        dx = np.array(objects['X_IMAGE']) - mean_x
        dy = np.array(objects['Y_IMAGE']) - mean_y
        dist2 = dx**2 + dy**2
        closest_idx = np.argmin(dist2)

        # Use this object to center the zoom-in box
        center_x = float(objects[closest_idx]['X_IMAGE'])
        center_y = float(objects[closest_idx]['Y_IMAGE'])

        # Step 3: Define cropped region centered on that object
        half_box = size // 2
        x_min = int(max(0, center_x - half_box))
        x_max = int(min(w, center_x + half_box))
        y_min = int(max(0, center_y - half_box))
        y_max = int(min(h, center_y + half_box))

        cropped_data = data[y_min:y_max, x_min:x_max]

        # Step 4: Plot setup
        if plot_entire_image:
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))

            m, s = np.mean(data), np.std(data)
            im0 = axes[0].imshow(data, interpolation='nearest', cmap='gray',
                                vmin=m - s, vmax=m + s, origin='lower')
            axes[0].set_title("Full Background-Subtracted Image")
            plt.colorbar(im0, ax=axes[0], fraction=0.03, pad=0.04)

            # Draw red rectangle showing zoomed region
            zoom_box = Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                linewidth=2, edgecolor='red', facecolor='none')
            axes[0].add_patch(zoom_box)

            # --- Zoomed-in region ---
            m_crop, s_crop = np.mean(cropped_data), np.std(cropped_data)
            im1 = axes[1].imshow(cropped_data, interpolation='nearest', cmap='gray',
                                vmin=m_crop - s_crop, vmax=m_crop + s_crop, origin='lower')
            axes[1].set_title(f"Zoomed Region Centered on Closest to Mean Position")

            # Step 5: Draw apertures for all sources in zoomed region
            for obj in objects:
                x, y = float(obj['X_IMAGE']), float(obj['Y_IMAGE'])
                if x_min <= x <= x_max and y_min <= y <= y_max:
                    dx_local = x - x_min
                    dy_local = y - y_min
                    
                    patches = []
                    if 'A_IMAGE' in obj.colnames and 'B_IMAGE' in obj.colnames:
                        a = float(obj['A_IMAGE'])
                        b = float(obj['B_IMAGE'])
                        theta = float(obj['THETA_IMAGE']) if 'THETA_IMAGE' in obj.colnames else 0.0
                        patch = Ellipse((dx_local, dy_local), width=6*a, height=6*b, angle=theta,
                                        edgecolor='lime', facecolor='none', linewidth=1.5, alpha=0.6)
                        patches.append(patch)
                    elif 'SMA_IMAGE' in obj.colnames and 'SMI_IMAGE' in obj.colnames:
                        a = float(obj['SMA_IMAGE'])
                        b = float(obj['SMI_IMAGE'])
                        theta = float(obj['THETA_IMAGE']) if 'THETA_IMAGE' in obj.colnames else 0.0
                        patch = Ellipse((dx_local, dy_local), width=6*a, height=6*b, angle=theta,
                                        edgecolor='lime', facecolor='none', linewidth=1.5, alpha=0.6)
                        patches.append(patch)
                    else:
                        for i, radius_arcsec in enumerate(radius_arcsec_list):
                            patch = Circle((dx_local, dy_local), radius= radius_arcsec / target_img.pixelscale[0],
                                        edgecolor=colors[i], facecolor='none', linewidth=1.5, alpha=0.6, label = f'Aperture [{radius_arcsec*2:.1f}]')
                            patches.append(patch)
                            
                        if (annulus_inner_radius_arcsec is not None) and (annulus_outer_radius_arcsec is not None):
                            ann_in_pix = annulus_inner_radius_arcsec / target_img.pixelscale[0]
                            ann_out_pix = annulus_outer_radius_arcsec / target_img.pixelscale[0]
                            ann_width_pix = (annulus_outer_radius_arcsec - annulus_inner_radius_arcsec) / target_img.pixelscale[0]

                            patch = Annulus(
                                (dx_local, dy_local),
                                r=ann_out_pix,
                                width=ann_width_pix,
                                edgecolor='yellow',
                                facecolor='none',
                                linewidth=1.2,
                                alpha=0.8,
                                label='Annulus',
                            )
                            # patch = Annulus(
                            #     (dx_local, dy_local),
                            #     r=ann_in_pix,
                            #     width=ann_width_pix,
                            #     edgecolor='yellow',
                            #     facecolor='none',
                            #     linewidth=1.2,
                            #     alpha=0.8,
                            #     label = 'Annulus'
                            # )
                            patches.append(patch)
                                
                    for patch in patches:
                        axes[1].add_patch(patch)

            plt.tight_layout()
            axes[1].legend(loc='upper right')
        
        else:
            fig, ax = plt.subplots(1, 1, figsize=(8, 8))

            # --- Zoomed-in region ---
            m_crop, s_crop = np.mean(cropped_data), np.std(cropped_data)
            im1 = ax.imshow(cropped_data, interpolation='nearest', cmap='gray',
                                vmin=m_crop - s_crop, vmax=m_crop + s_crop, origin='lower')
            ax.set_title(f"Zoomed Region Centered on Closest to Mean Position")

            # Step 5: Draw apertures for all sources in zoomed region
            for obj in objects:
                x, y = float(obj['X_IMAGE']), float(obj['Y_IMAGE'])
                if x_min <= x <= x_max and y_min <= y <= y_max:
                    dx_local = x - x_min
                    dy_local = y - y_min
                    
                    patches = []
                    if 'A_IMAGE' in obj.colnames and 'B_IMAGE' in obj.colnames:
                        a = float(obj['A_IMAGE'])
                        b = float(obj['B_IMAGE'])
                        theta = float(obj['THETA_IMAGE']) if 'THETA_IMAGE' in obj.colnames else 0.0
                        patch = Ellipse((dx_local, dy_local), width=6*a, height=6*b, angle=theta,
                                        edgecolor='lime', facecolor='none', linewidth=1.5, alpha=0.6)
                        patches.append(patch)
                    elif 'SMA_IMAGE' in obj.colnames and 'SMI_IMAGE' in obj.colnames:
                        a = float(obj['SMA_IMAGE'])
                        b = float(obj['SMI_IMAGE'])
                        theta = float(obj['THETA_IMAGE']) if 'THETA_IMAGE' in obj.colnames else 0.0
                        patch = Ellipse((dx_local, dy_local), width=6*a, height=6*b, angle=theta,
                                        edgecolor='lime', facecolor='none', linewidth=1.5, alpha=0.6)
                        patches.append(patch)
                    else:
                        for i, radius_arcsec in enumerate(radius_arcsec_list):
                            patch = Circle((dx_local, dy_local), radius= radius_arcsec / target_img.pixelscale[0],
                                        edgecolor=colors[i], facecolor='none', linewidth=1.5, alpha=0.6, label = f'Aperture [{radius_arcsec*2:.1f}]')
                            patches.append(patch)
                            
                        if (annulus_inner_radius_arcsec is not None) and (annulus_outer_radius_arcsec is not None):
                            ann_out_pix = annulus_outer_radius_arcsec / target_img.pixelscale[0]
                            ann_width_pix = (annulus_outer_radius_arcsec - annulus_inner_radius_arcsec)/ target_img.pixelscale[0]
                            patch = Annulus(
                                (dx_local, dy_local),
                                r=ann_out_pix,
                                width=ann_width_pix,
                                edgecolor='yellow',
                                facecolor='yellow',
                                linewidth=1.2,
                                alpha=0.2,
                                label = 'Annulus'
                            )
                            patches.append(patch)
                                
                    for patch in patches:
                        ax.add_patch(patch)

            plt.tight_layout()
            ax.legend(loc='upper right')

        if save_path is not None:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            print(f"Figure saved to {save_path}")
        
        if show:
            plt.show()
            
        plt.close()
# %%
