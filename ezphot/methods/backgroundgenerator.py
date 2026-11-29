
#%%
import copy
import hashlib
import inspect
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Union, Optional
from pathlib import Path
from astropy.stats import SigmaClippedStats
from astropy.stats.nanfunctions import nanmean as astropy_nanmean
from typing import Optional

import numpy as np
import sep
import cv2
from astropy.stats import SigmaClip

from ezphot.imageobjects import Mask, Background, ScienceImage, ReferenceImage
from ezphot.helper import Helper

# Last estimate_with_photutils result (key, Background2D, global offset, map before the offset, background_rms
# prefetch), reused once by an identical call
_PHOTUTILS_BKG_CACHE = None
# Background2D.background_rms started in a thread by estimate_with_photutils: (pid, Background2D handed out, Future)
_PHOTUTILS_RMS_PREFETCH = None
# (pid, one-thread executor) for that zoom (scipy releases the GIL); a forked child makes its own
_BKGRMS_POOL = None

def _array_digest(array):
    return hashlib.sha1(np.ascontiguousarray(array)).hexdigest()

def _bkgrms_pool():
    global _BKGRMS_POOL
    if _BKGRMS_POOL is None or _BKGRMS_POOL[0] != os.getpid():
        _BKGRMS_POOL = (os.getpid(), ThreadPoolExecutor(max_workers=1, thread_name_prefix='ezphot-bkgrms'))
    return _BKGRMS_POOL[1]

#%%
class BackgroundGenerator:
    """
    Method class to estimate and subtract the background of astronomical images using 
    SEP (Source Extractor-like) or photutils-based methods.

    This class provides methods 
    
    1. Calculation of 2D background map from SEP or photutils-based methods.
    
    2. Calculation of 1D (constant) background level from SEP or photutils-based methods.
    
    3. Subtraction of background from the target image.
    """

    def __init__(self):
        """
        Initialize the BackgroundGenerator class.
        
        Parameters
        ----------
        None
        
        Returns
        -------
        None
        """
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
        print(f"Help for {self.__class__.__name__}\n{help_text}\nPublic methods:\n" + "\n".join(lines))

    def estimate_with_sep(self,
                          # Input parameters
                          target_img: Union[ScienceImage, ReferenceImage],
                          target_srcmask: Optional[Mask] = None,
                          target_ivpmask: Optional[Mask] = None,
                          is_2D_bkg: bool = True,
                          box_size: int = 32,
                          filter_size: int = 3,
                          correct_global_offset: bool = True,
  
                          # Others
                          save: bool = False,
                          verbose: bool = True,
                          visualize: bool = True,
                          save_fig: bool = False,
                          ):
        """
        Estimate the background of an astronomical image using SEP.
        
        Parameters
        ----------
        target_img : ScienceImage or ReferenceImage
            The target image to estimate the background from.
        target_srcmask : Mask, optional
            The source mask to use for the background estimation.
        target_ivpmask : Mask, optional
            The invalid pixel mask to use for the background estimation.
        is_2D_bkg : bool, optional
            Whether to estimate a 2D background.
        box_size : int, optional
            The size of the box for the background estimation.
        filter_size : int, optional
            The size of the filter for the background estimation.
        save : bool, optional
            Whether to save the background image.
        verbose : bool, optional
            Whether to print verbose output.
        visualize : bool, optional
            Whether to visualize the background image.
        save_fig : bool, optional
            Whether to save the background image as a figure.
            
        Returns
        -------
        target_bkg : Background
            The estimated background image instance from ezphot.
        bkg : sep.Background
            The background image instance from sep.
        """
        
        # Step 1: Load the image and mask
        mask_to_use = None
        if target_srcmask is None:
            pass
        else:
            mask_to_use = target_srcmask.data.astype(bool)
            self.helper.print("External mask is loaded.", verbose)
            
        image_data = target_img.data
        # If image_data is uint16, convert to float32
        if image_data.dtype == np.uint16:
            image_data = image_data.astype(np.float32)

        # Create a mask of NaN values
        # invalid_mask = ~np.isfinite(image_data)

        # if np.any(invalid_mask):
        #     mask = invalid_mask.astype(np.uint8)
        #     image_filled = np.nan_to_num(image_data, nan=0, posinf=0.0, neginf=0.0).astype(np.float32)
        #     # Inpaint using the mask
        #     image_data = cv2.inpaint(image_filled, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

        if target_ivpmask is not None:
            image_data = image_data.copy()  # do not write NaN into target_img.data
            image_data[target_ivpmask.data.astype(bool)] = np.nan

        # Step 2: Background estimation
        image_data = self.helper.to_native(image_data)
        
        bkg = sep.Background(image_data, 
                             mask=mask_to_use, 
                             bw=box_size, 
                             bh=box_size,
                             fw=filter_size, 
                             fh=filter_size)
        bkg_map = bkg.back()
        if is_2D_bkg:
            bkg_map = bkg_map
        else:
            bkg_val = np.mean(bkg_map)
            bkg_map = np.full_like(image_data, bkg_val, dtype=image_data.dtype)
        
        if target_ivpmask is not None:
            bkg_map[target_ivpmask.data.astype(bool)] = np.nan
            
            
        if correct_global_offset:
            global_offset, global_offset_std = self._estimate_global_offset(image_data - bkg_map,
                                                                            mask = mask_to_use, 
                                                                            sigma_clip = True,
                                                                            sigma = 5.0, 
                                                                            maxiters = 5,
                                                                            use = "mean")
            bkg_map += global_offset
        
        target_bkg = Background(target_img.savepath.bkgpath, load=False)
        target_bkg.data = bkg_map
        target_bkg.header = target_img.header
        
        # Update header of the background image
        update_header_kwargs = dict(
            TGTPATH = str(target_img.path),
            BKGTYPE = 'SEP',
            BKGIS2D = True,
            BKGVALU = float(np.nanmean(bkg_map)),
            BKGSIG = float(np.nanstd(bkg_map)),
            BKGBOX = int(box_size),
            BKGFILT = int(filter_size),
        )
        target_bkg.header.update(update_header_kwargs)
        
        # Update header of the target image
        update_header_kwargs_image = dict(
            BKGTYPE = 'SEP'
        )
        target_img.header.update(update_header_kwargs_image)


        if save:
            target_bkg.write(verbose = verbose)
        
        if visualize or save_fig:
            save_path = None
            if save_fig:
                save_path = str(target_img.savepath.bkgpath) + '.png'
            self._visualize(target_img = target_img,
                            mask_data = mask_to_use ,
                            bkg_map = bkg_map, 
                            save_path = save_path,
                            show = visualize)
        
        return target_bkg, bkg

    def estimate_with_photutils(self,
                                # Input parameters
                                target_img: Union[ScienceImage, ReferenceImage],
                                target_mask: Optional[Mask] = None,
                                is_2D_bkg: bool = True,
                                box_size: int = 128,
                                filter_size: int = 3,
                                bkg_estimator: str = 'sextractor', # 'mean', 'median', 'sextractor'
                                sigma: float = 5.0,
                                target_ivpmask: Optional[Mask] = None,
                                correct_global_offset: bool = False,
                                
                                # Others
                                save: bool = False,
                                verbose: bool = True,
                                visualize: bool = True,
                                save_fig: bool = False):     
        """
        Estimate the background of an astronomical image using photutils.
        scienceimage.calculate_bkg() uses this with bkg_estimator='mean', sigma=5: flat-fielded counts sit on a
        ~1 ADU comb, so mode/median estimators step by ~1 ADU along the flat contours; the clipped mean does not.
        
        Parameters
        ----------
        target_img : ScienceImage or ReferenceImage
            The target image to estimate the background from.
        target_mask : Mask, optional
            The mask to use for the background estimation.
        is_2D_bkg : bool, optional
            Whether to estimate a 2D background.
        box_size : int, optional
            The size of the box for the background estimation.
        filter_size : int, optional
            The size of the filter for the background estimation.
        bkg_estimator : str, optional
            The background estimator to use.
        sigma : float, optional
            Sigma-clipping threshold per box. 5 keeps the positive photon-noise tail of low-count sky, so 'mean'
            gives the sky mean that aperture sums need; 3 cuts that tail and biases 'mean' low.
        target_ivpmask : Mask, optional
            The invalid pixel mask; excluded from the estimation and set to NaN in the map.
        correct_global_offset : bool, optional
            Whether to add the sigma-clipped mean of the residual (image - map) over unmasked pixels.
        save : bool, optional
            Whether to save the background image.
        verbose : bool, optional
            Whether to print verbose output.
        visualize : bool, optional
            Whether to visualize the background image.
        save_fig : bool, optional
            Whether to save the background image as a figure.
            
        Returns
        -------
        target_bkg : Background
            The estimated background image instance from ezphot.
        bkg : photutils.background.Background2D
            The background image instance from photutils.
        """
        from photutils.background import Background2D, MedianBackground, MeanBackground, SExtractorBackground

        # Step 1: Load the image and mask
        mask_to_use = None
        if target_mask is None:
            pass
        else:
            mask_to_use = target_mask.data.astype(bool)
            self.helper.print("External mask is loaded.", verbose)
            
        image_data = target_img.data.astype(np.float32).copy()
        invalid = ~np.isfinite(image_data)
        if target_ivpmask is not None:
            invalid |= target_ivpmask.data.astype(bool)
        mask_to_use = invalid if mask_to_use is None else (mask_to_use | invalid)

        # Step 2: Background estimation
        # Set the background estimation methods
        bkg_estimator_dict = {
            'mean': MeanBackground(),
            'median': MedianBackground(),
            'sextractor': SExtractorBackground()
        }
        if bkg_estimator.lower() not in bkg_estimator_dict:
            raise ValueError(f"Invalid background estimator '{bkg_estimator}'. Choose from 'mean', 'median', 'sextractor'.")
        bkgestimator = bkg_estimator_dict[bkg_estimator.lower()]

        self.helper.print('Estimating 2D background...', verbose)
        # Background2D, its map and the global offset are pure functions of (pixels, mask, settings). When the previous
        # call had exactly these (calculate_bkg then calculate_bkgrms on one image), reuse them once; everything
        # below (map, header, save, figure) runs as before. The entry is popped here and stores a deep copy.
        global _PHOTUTILS_BKG_CACHE, _PHOTUTILS_RMS_PREFETCH
        cache_key = (image_data.shape, _array_digest(image_data), _array_digest(mask_to_use),
                     repr((box_size, filter_size, bkg_estimator.lower(), sigma, is_2D_bkg, correct_global_offset)))
        cached, _PHOTUTILS_BKG_CACHE = _PHOTUTILS_BKG_CACHE, None
        is_cached = cached is not None and cached[0] == cache_key
        prefetch = None   # (pid, Future of bkg.background_rms)
        if is_cached:
            bkg = cached[1]
            prefetch = cached[4]
        else:
            bkg = Background2D(image_data,
                               box_size = (box_size, box_size),
                               mask=mask_to_use,
                               filter_size=(filter_size, filter_size),
                               sigma_clip=SigmaClip(sigma=sigma, maxiters = 10),
                               bkg_estimator=bkgestimator)
            if is_2D_bkg:
                # background_rms (the zoom calculate_bkgrms / calculate_errormap_from_image takes, via _background_rms)
                # in a thread, overlapping the background zoom and global offset below. Both lazy meshes are built
                # here first, so afterwards the two threads only read the object.
                _ = (bkg.background_mesh, bkg.background_rms_mesh)
                try:
                    prefetch = (os.getpid(), _bkgrms_pool().submit(getattr, bkg, 'background_rms'))
                except Exception:
                    prefetch = None   # no thread (e.g. interpreter shutting down): background_rms computed when asked
        _PHOTUTILS_RMS_PREFETCH = None if prefetch is None else (prefetch[0], bkg, prefetch[1])
        if is_cached:
            bkg_map = cached[3]   # the map below before the offset (Background2D.background re-interpolates per access)
        elif is_2D_bkg:
            bkg_map = bkg.background.astype(np.float32)
        else:
            bkg_val = np.mean(bkg.background)
            bkg_map = np.full_like(image_data, bkg_val, dtype=image_data.dtype)
        bkg_map_raw = None if is_cached else bkg_map.copy()

        global_offset = None
        if correct_global_offset:
            if is_cached:
                global_offset = cached[2]
            else:
                global_offset, global_offset_std = self._estimate_global_offset(image_data - bkg_map,
                                                                                mask = mask_to_use,
                                                                                sigma_clip = True,
                                                                                sigma = sigma,
                                                                                maxiters = 5,
                                                                                use = "mean")
            bkg_map += global_offset
        if not is_cached:
            try:
                _PHOTUTILS_BKG_CACHE = (cache_key, copy.deepcopy(bkg), global_offset, bkg_map_raw, prefetch)
            except Exception:
                _PHOTUTILS_BKG_CACHE = None   # copy failed: no reuse, this call's result is unaffected

        if target_ivpmask is not None:
            bkg_map[target_ivpmask.data.astype(bool)] = np.nan

        target_bkg = Background(target_img.savepath.bkgpath, load=False)
        target_bkg.data = bkg_map
        target_bkg.header = target_img.header

        # Update header/status 
        update_header_kwargs = dict(
            TGTPATH = str(target_img.path),
            BKGTYPE = 'Photutils',
            BKGIS2D = True,
            BKGVALU = float(np.nanmean(bkg_map)),
            BKGSIG = float(np.nanstd(bkg_map)),
            BKGBOX = int(box_size),
            BKGFILT = int(filter_size),
        )
        target_bkg.header.update(update_header_kwargs)
        
        # Update header of the target image
        update_header_kwargs_image = dict(
            BKGTYPE = 'Photutils'
        )
        target_img.header.update(update_header_kwargs_image)


        if save:
            target_bkg.write(verbose = verbose)

        if save_fig or visualize:
            save_path = None
            if save_fig:
                save_path = str(target_img.savepath.bkgpath) + '.png'
            self._visualize(target_img = target_img, 
                            mask_data = mask_to_use , 
                            bkg_map = bkg_map, 
                            save_path = save_path,
                            show = visualize)
        
        return target_bkg, bkg

    def _background_rms(self, bkg):
        """bkg.background_rms: the zoom estimate_with_photutils started in a thread when it handed out this object
        (same process; used once), else computed here."""
        global _PHOTUTILS_RMS_PREFETCH
        prefetch, _PHOTUTILS_RMS_PREFETCH = _PHOTUTILS_RMS_PREFETCH, None
        if prefetch is not None and prefetch[0] == os.getpid() and prefetch[1] is bkg:
            try:
                return prefetch[2].result()
            except Exception:
                return bkg.background_rms   # the thread failed: compute it here (raises here if it fails again)
        return bkg.background_rms

    def subtract_background(self,
                            target_img: Union[ScienceImage, ReferenceImage],
                            target_bkg: Background,
                            
                            # Other parameters
                            overwrite: bool = False,
                            save: bool = False,
                            verbose: bool = True,
                            visualize: bool = True,
                            save_fig: bool = False):
        """
        Subtract the background from the target image.
        
        Parameters
        ----------
        target_img : ScienceImage or ReferenceImage
            The target image to subtract the background from.
        target_bkg : ezphot.imageobjects.Background
            The background image to subtract from the target image.
        overwrite : bool, optional
            Whether to overwrite the target image.
        save : bool, optional
            Whether to save the subtracted image.
        verbose : bool, optional
            Whether to print verbose output.
        visualize : bool, optional
            Whether to visualize the subtracted image.
        save_fig : bool, optional
            Whether to save the subtracted image as a figure.
            
        Returns
        -------
        target_img : ScienceImage or ReferenceImage
            The subtracted image.
        """
        # Step 1: Load the image and mask
        #target_img = target_img.copy()
        image_data = target_img.data
        image_data = image_data.astype(image_data.dtype.newbyteorder("="))
        image_header = target_img.header.copy()
        bkg_data = target_bkg.data
        bkg_data = bkg_data.astype(bkg_data.dtype.newbyteorder("="))
        
        # Step 2: Subtract the background
        if not overwrite:
            new_path = target_img.savepath.savepath.parent / Path('subbkg_' + target_img.savepath.savepath.name)
            src_img = target_img
            target_img = type(target_img)(path = new_path, telinfo = target_img.telinfo, load = False)
            target_img.savedir = getattr(src_img, '_savedir', None)  # keep a custom savedir (None = archive layout)
            target_img.header = image_header
        target_img.data = image_data - bkg_data
        bkg_value = np.mean(bkg_data)
        # Step 3: Update the header
        # Update backgroundimg info
        target_img.header.update(target_bkg.info.to_dict())
        update_header_kwargs = dict(
            BKGVALU = 0.0,  # Background value is set to 0 after subtraction
        )
        # Update subbkg info
        target_img.header.update(update_header_kwargs)
        # Step 4: Save the image
        if save:
            target_img.write(verbose = verbose)
        
        if visualize or save_fig:
            save_path = None
            if save_fig:
                save_path = str(target_img.savepath.savepath) + '.subbkg.png'
            self._visualize(
                target_img = target_img,
                mask_data = None ,
                bkg_map = bkg_data, 
                save_path = save_path,
                show = visualize)
        
        return target_img
    
    def _visualize(self, 
                   target_img: Union[ScienceImage, ReferenceImage],
                   mask_data: Optional[np.ndarray] = None,
                   bkg_map: Optional[np.ndarray] = None,
                   subtitles: Optional[list] = None,
                   save_path: str = None,
                   show: bool = False):
        """
        Visualize available data: image, mask, and/or background map.
        """
        from astropy.visualization import ZScaleInterval
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        import matplotlib.pyplot as plt
        import numpy as np

        interval = ZScaleInterval()

        def downsample(data, factor=4):
            return data[::factor, ::factor]

        panels = []
        default_titles = []

        image_data = target_img.data
        image_data_small = downsample(image_data)
        vmin, vmax = interval.get_limits(image_data_small)
        panels.append((image_data_small, dict(cmap='Greys_r', vmin=vmin, vmax=vmax)))
        default_titles.append("Target Image")

        if mask_data is not None:
            mask_data_small = downsample(mask_data)
            panels.append((mask_data_small, dict(cmap='Greys_r', vmin=0, vmax=1)))
            default_titles.append("Mask")

        if bkg_map is not None:
            bkg_map_small = downsample(bkg_map)
            vmin, vmax = interval.get_limits(bkg_map_small)
            panels.append((bkg_map_small, dict(cmap='Greys_r', vmin=vmin, vmax=vmax)))
            default_titles.append("2D Background")

        n = len(panels)
        if n == 0:
            self.helper.print("Nothing to visualize.", True)
            return

        if subtitles is None or len(subtitles) != n:
            subtitles = default_titles

        fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
        if n == 1:
            axes = [axes]

        for i, (data, imshow_kwargs) in enumerate(panels):
            ax = axes[i]
            divider = make_axes_locatable(ax)
            cax = divider.append_axes('right', size='5%', pad=0.05)
            im = ax.imshow(data, origin='lower', **imshow_kwargs)
            ax.set_title(subtitles[i])
            fig.colorbar(im, cax=cax, orientation='vertical')
            
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        if show:
            plt.show()
        
        plt.close(fig)

    def _estimate_global_offset(self,
                                img_sub: np.ndarray,
                                mask: Optional[np.ndarray] = None,
                                sigma_clip: bool = False,
                                sigma: float = 5.0,
                                maxiters: int = 5,
                                use: str = "mean"):
        """
        Estimate residual global background offset.

        Parameters
        ----------
        sigma_clip : bool
            If True, use sigma-clipped statistics (the returned std is then NaN).
            If False, use simple mean/median (fast).
        use : str
            'mean' or 'median'
        """

        data = np.asarray(img_sub, dtype=np.float64)

        # --- select sky pixels ---
        if mask is not None:
            sky = data[np.isfinite(data) & (~mask.astype(bool))]
        else:
            sky = data[np.isfinite(data)]

        if sky.size < 1000:
            # safety fallback
            sky = data[np.isfinite(data)]

        # --- compute offset ---
        if sigma_clip:
            # sigma_clipped_stats would also take the other centre and the std; std is NaN here (no caller uses it)
            if use == "median" or sky.size == 0:
                stats = SigmaClippedStats(sky, sigma=sigma, maxiters=maxiters)
                offset = stats.median() if use == "median" else stats.mean()
            else:
                # the same clip (median/std centre and width, sigma, maxiters) through astropy's C path (axis given,
                # ~2x faster) and the same nanmean that SigmaClippedStats.mean() takes
                clipped = SigmaClip(sigma=sigma, maxiters=maxiters)(sky[None, :], axis=1, masked=False)
                offset = astropy_nanmean(clipped[0])
            std = np.nan
        else:
            offset = np.median(sky) if use == "median" else np.mean(sky)
            std = np.std(sky)

        return float(offset), float(std)
