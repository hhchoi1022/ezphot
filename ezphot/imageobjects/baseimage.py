#%%
import logging
from astropy import wcs as astropy_wcs
# Disable ALL logging handlers inside astropy WCS
# astropy_wcs.wcs.log.setLevel(logging.CRITICAL)
import logging
logging.getLogger('astropy').setLevel(logging.ERROR)

import re
import sys
from pathlib import Path
from typing import Union

import numpy as np
from astropy.io import fits
from astropy.io.fits import Header 
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.nddata import Cutout2D
from astropy.coordinates import SkyCoord
from astropy.coordinates import Angle
import astropy.units as u

from ezphot.configuration import Configuration
from ezphot.helper import Helper
from ezphot.error import *

#%%

# class LazyFileHandler(logging.FileHandler):
#     def __init__(self, filename, mode='a', encoding=None, delay=True):
#         # `delay=True` avoids creating the file immediately
#         super().__init__(filename, mode, encoding, delay=delay)
    
# class Logger:
#     def __init__(self, logger_name):
#         self.path = logger_name
#         self._log = self.createlogger(logger_name)

#     def log(self):
#         return self._log

#     def createlogger(self, logger_name, logger_level='INFO'):
#         logger = logging.getLogger(logger_name)
#         if len(logger.handlers) > 0:
#             return logger  # Logger already exists

#         logger.setLevel(logger_level)
#         formatter = logging.Formatter(
#             datefmt='%Y-%m-%d %H:%M:%S',
#             fmt='[%(levelname)s] %(asctime)-15s | %(message)s'
#         )

#         # Stream Handler
#         streamHandler = logging.StreamHandler()
#         streamHandler.setLevel(logger_level)
#         streamHandler.setFormatter(formatter)
#         logger.addHandler(streamHandler)

#         # Lazy File Handler
#         fileHandler = LazyFileHandler(filename=logger_name, delay=True)
#         fileHandler.setLevel(logger_level)
#         fileHandler.setFormatter(formatter)
#         logger.addHandler(fileHandler)

#         return logger
    
#%%
# Header keywords astropy.wcs.WCS(header) can read, as prefixes (a superset): wcslib's image-header parser
# with relax=True (core WCS + alternates, time/observer/spectral/auxiliary keys, distortions) and astropy's
# own NAXIS, SIP and distortion-paper reads; legacy DSS plate / IRAF keys are added as insurance. A card outside
# these cannot change WCS(header).
_WCS_KEY_PREFIXES = (
    'NAXIS', 'WCS', 'CTYPE', 'CUNIT', 'CRPIX', 'CRVAL', 'CDELT', 'CROTA', 'CD', 'PC', 'PV', 'PS', 'PROJP',
    'CNAME', 'CRDER', 'CSYER', 'CZPHS', 'CPERI', 'LONPOLE', 'LONGPOLE', 'LATPOLE', 'REST', 'RADESYS', 'RADECSYS',
    'EQUINOX', 'EPOCH', 'SPECSYS', 'SSYS', 'VELOSYS', 'VSOURCE', 'ZSOURCE', 'VELANGL', 'VELREF',
    'DATE', 'MJD', 'JD', 'BEPOCH', 'JEPOCH', 'TIME', 'TIMSYER', 'TIMRDER', 'TREF', 'TRPOS', 'TSTART', 'TSTOP',
    'XPOSURE', 'TELAPSE', 'PLEPHEM', 'OBSGEO', 'OBSORBIT',
    'RSUN_REF', 'DSUN_OBS', 'CRLN_OBS', 'CRLT_OBS', 'HGLN_OBS', 'HGLT_OBS', 'BLON_OBS', 'BLAT_OBS', 'BDIS_OBS',
    'A_', 'B_', 'C_RADIUS', 'AP_', 'BP_', 'CPDIS', 'CQDIS', 'CPERR', 'CQERR', 'DVERR', 'DP', 'DQ', 'D2IM', 'AXISCORR',
    'PLT', 'PPO', 'AMD', 'CNPIX', 'XPIXELSZ', 'YPIXELSZ', 'WAT', 'LTV', 'LTM',
)

def _wcs_signature(header):
    """(keyword, type, value) of every WCS-readable card, in header order: equal signatures give equal WCS(header)."""
    return tuple((card.keyword, type(card.value), card.value)
                 for card in header.cards if card.keyword.startswith(_WCS_KEY_PREFIXES))

class BaseImage(Configuration):
    """Base class for loading, managing, and inspecting FITS images.

    Provides lazy-loading of FITS data and header, WCS access, metadata extraction,
    and visualization support. Used as the parent class for all telescope-acquired images
    such as science, reference, and calibration frames.

    Parameters
    ----------
    path : Union[str, Path]
        Path to the FITS image file.
    telinfo : dict, optional
        Telescope information dictionary. If not provided, it will be estimated automatically.
    """

    def __init__(self, path: Union[Path, str], telinfo : dict = None):
        path = Path(path)

        self.helper = Helper()
        self.path = Path(path).resolve()
        self.filename = self.path.name
        self._hdul = None
        self._data = None
        self._header = Header()
        if telinfo is None:
            try:
                telinfo = self.helper.estimate_telinfo(self.path, self.header)
            except:
                print('WARNING: Failed to estimate/load telinfo. telinfo must be manually provided.\nTo load the telinfo, use ezphot.helper.get_telinfo()')
                # Non-interactive runs (bridge, recipes, agents; not a terminal or Jupyter) would block on input(): fail instead.
                if not (sys.stdin is not None and sys.stdin.isatty()) and 'ipykernel' not in sys.modules:
                    raise AttributeError(f'Telescope information could not be estimated for {self.path} '
                                         '(non-interactive session); pass telinfo=ezphot.helper.get_telinfo(...).')
                telinfo = self.helper.register_telinfo()
                if telinfo is None:
                    raise AttributeError('Telescope information is not inputted. Please input the telescope information.')

        self.telinfo = telinfo
        self.telkey = self._get_telkey()
        try:
            super().__init__(telkey = self.telkey)
        except (ValueError, FileNotFoundError):
            super().__init__(telkey = None)

    def __getstate__(self):
        # Pickling (e.g. to worker processes) drops the cached WCS: a pickled WCS is rebuilt through to_fits(),
        # not the same object as WCS(header), and the cache is rebuilt on first use anyway.
        state = self.__dict__.copy()
        state.pop('_wcs_cache', None)
        return state

    def rename(self, new_name: str, verbose: bool = True):
        """Rename the image file and update the internal path.
        
        Parameters
        ----------
        new_name : str
            New name of the image file.
        
        Returns
        -------
        None
        """
        old_path = self.path
        new_path = self.path.parent / new_name

        # If the target exists, remove it (overwrite)
        if new_path.exists():
            new_path.unlink()  # remove the existing file

        old_path.rename(new_path)
        self.path = new_path
        self.helper.print(f"Renamed {old_path} to {new_path}", verbose)

    def clear(self, clear_data: bool = True, clear_header: bool = False, verbose: bool = True):
        """Clear the image data and/or header from memory.
        
        Parameters
        ----------
        clear_data : bool, optional
            If True, clear the image data. Default is True.
        clear_header : bool, optional
            If True, clear the image header. Default is False.
        """
        if clear_data:
            self._data = None
            if self._hdul is not None:
                try:
                    self._hdul.close()
                finally:
                    self._hdul = None
        if clear_header:
            self._header = Header()
        self.helper.print("Cleared data and/or header from memory.", verbose)

    def update_header(self, **kwargs):
        """Update FITS header values using known key variants.
        
        Parameters
        ----------
        kwargs : dict
            Keyword arguments to update the FITS header.
        
        Returns
        -------
        None
        """
        if self._header is None:
            print("WARNING: Header is not loaded. Cannot update.")
            return
        else:
            for key, value in kwargs.items():
                key_upper = key.upper()
                if key_upper in self._key_variants.keys():
                    key_variants = self._key_variants[key_upper]
                    for key_variant in key_variants:
                        if key_variant in self._header:
                            self._header[key_variant] = value
                else:
                    print(f'WARNING: Key {key} not found in key_variants.')

    def load(self):
        """Load both image data and header from disk.
        
        Parameters
        ----------
        None
        
        Returns
        -------
        None
        """
        if not self.is_exists:
            raise FileNotFoundError(f'File not found: {self.path}')
        self.data
        self.header
        
    def show(self, 
            coord_type: str = "coord",
            cmap='gray', 
            scale='zscale', 
            downsample=4, 
            figsize=(8, 6), 
            title=None, 
            save_path: str = False,
            close_fig: bool = False):
        """
        Visualize the FITS image with optional WCS overlay and downsampling.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from astropy.visualization import ZScaleInterval, MinMaxInterval
        from astropy import units as u

        # ----------------------------
        # 1. Prepare data and WCS
        # ----------------------------
        if self.data is None:
            print("WARNING: Image data is not loaded. Please load the image first.")
            return

        data = np.nan_to_num(self.data, nan=0.0, posinf=0.0, neginf=0.0)
        w = getattr(self, "wcs", None)
        if not w.has_celestial:
            print("WARNING: WCS is not calculated. coord_type will be set to 'pixel'")
            coord_type = 'pixel'

        if downsample > 1:
            data = data[::downsample, ::downsample]
            if coord_type == "coord" and w is not None:
                w = w.deepcopy()
                # Scale the pixel scale by the downsample factor
                if w.wcs.has_cd():
                    w.wcs.cd *= downsample
                elif w.wcs.has_pc():
                    w.wcs.pc *= downsample
                w.wcs.cdelt *= downsample
                
                # Update reference pixel for downsampling
                # because it operates on the current WCS coordinate system
                w.wcs.crpix = (w.wcs.crpix - 1) / downsample + 1

        # ----------------------------
        # 2. Prepare visualization
        # ----------------------------
        interval = ZScaleInterval() if scale == 'zscale' else MinMaxInterval()
        vmin, vmax = interval.get_limits(data)

        use_wcs = (coord_type == "coord" and w is not None)

        # ----------------------------
        # 3. Plotting
        # ----------------------------
        if use_wcs:
            try:
                fig, ax = plt.subplots(figsize=figsize, subplot_kw={'projection': w})
                ax.grid(color='white', ls='dotted')

                # Force decimal degree ticks with 0.1 degree spacing
                lon, lat = ax.coords[0], ax.coords[1]
                lon.set_format_unit(u.deg)
                lat.set_format_unit(u.deg)
                
                lon.set_major_formatter('d.ddd')  # RA with 4 decimals
                lat.set_major_formatter('d.dd')    # Dec with 3 decimals
                
                # Set grid spacing to get exactly 5 grid lines for each axis
                # Calculate spacing based on field of view
                # fov_ra = self.fovx  # Field of view in RA (degrees)
                # fov_dec = self.fovy  # Field of view in Dec (degrees)
                
                # Correct RA spacing for declination (RA lines converge toward poles)
                # center = self.center
                # if center['dec'] is not None:
                #     dec_rad = np.radians(center['dec'])
                #     ra_spacing = (fov_ra / 4) / np.cos(dec_rad)
                # else:
                #     ra_spacing = fov_ra / 4
                
                # dec_spacing = fov_dec / 4
                
                #lon.set_ticks(spacing=ra_spacing * u.deg)
                #lat.set_ticks(spacing=dec_spacing * u.deg)
                
                # Rotate x-axis tick labels by 45 degrees
                ax.tick_params(axis='x', rotation=45)

                ax.set_xlabel("RA [deg]")
                ax.set_ylabel("Dec [deg]")
            except Exception as e:
                print(f"WARNING: WCS plotting failed ({e}). Falling back to pixel coords.")
                fig, ax = plt.subplots(figsize=figsize)
                use_wcs = False
        else:
            fig, ax = plt.subplots(figsize=figsize)

        # Show image
        img = ax.imshow(data, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)

        # Colorbar
        cbar = fig.colorbar(img, ax=ax, orientation='vertical', fraction=0.046, pad=0.04)
        cbar.set_label("Pixel value")

        # Pixel coordinate ticks
        if not use_wcs:
            yticks = np.linspace(0, data.shape[0]-1, num=6, dtype=int)
            xticks = np.linspace(0, data.shape[1]-1, num=6, dtype=int)
            ax.set_yticks(yticks)
            ax.set_yticklabels((yticks * downsample).astype(int))
            ax.set_xticks(xticks)
            ax.set_xticklabels((xticks * downsample).astype(int))
            ax.set_xlabel("X pixel")
            ax.set_ylabel("Y pixel")

        # Title
        ax.set_title(title or self.path.name)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"Saved: {save_path}")
        if close_fig:
            plt.close(fig)

        return fig, ax

    def show_position(self,
                      # Position paramters
                      x: float,
                      y: float,
                      coord_type: str = 'coord',
                      # Aperture parameters
                      radius_arcsec: float = None,
                      a_arcsec: float = None,
                      b_arcsec: float = None,
                      theta_deg: float = None,
                      aperture_linewidth: float = 1.0,
                      aperture_color: str = 'red',
                      aperture_label: str = 'detected',
                      # Visualization paramters
                      downsample: int = 4,
                      zoom_radius_pixel: int = 100,
                      cmap: str = 'gray',
                      scale: str = 'zscale',
                      figsize=(6, 6),
                      title: str = None,
                      title_fontsize: int = 18,
                      # Other parameters
                      ax=None,
                      save_path: str = None,
                      ):
        """
        Display a zoomed-in view around a given (x, y) or (RA, Dec) position.

        Parameters
        ----------
        x : float
            X-coordinate (pixel or RA)
        y : float
            Y-coordinate (pixel or Dec)
        radius_arcsec : float, optional
            Radius of the circle in arcseconds. Default is None.
        a_arcsec : float, optional
            Semi-major axis of the ellipse in arcseconds. Default is None.
        b_arcsec : float, optional
            Semi-minor axis of the ellipse in arcseconds. Default is None.
        theta_deg : float, optional
            Position angle of the ellipse in degrees. Default is None.
        coord_type : str, optional
            'pixel' or 'coord'. Default is 'pixel'.
        downsample : int, optional
            Step size for downsampling via slicing. Default is 4.
        zoom_radius_pixel : int, optional
            Radius of the zoom-in region in pixels. Default is 100.
        cmap : str, optional
            Matplotlib colormap. Default is 'gray'.
        scale : str, optional
            Scaling method. Default is 'zscale'.
        figsize : tuple, optional
            Matplotlib figure size. Default is (6, 6).
        ax : matplotlib Axes object, optional
            If provided, the image will be plotted on this axis. Default is None.
        save_path : str, optional
            Path to save the figure. Default is None.
        title : bool, optional
            Whether to display the title. Default is True.
        """
        import matplotlib.pyplot as plt
        from astropy.visualization import ZScaleInterval, MinMaxInterval
        from matplotlib.patches import Circle

        data = self.data
        wcs = self.wcs
        if data is None:
            print("No image data loaded.")
            return

        # Convert (RA, Dec) to pixel if needed
        if coord_type == 'coord':
            if wcs is None:
                print("No valid WCS for sky-to-pixel conversion.")
                return
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            coord = SkyCoord(x * u.deg, y * u.deg, frame='icrs')
            x_pix, y_pix = wcs.world_to_pixel(coord)
        elif coord_type == 'pixel':
            x_pix, y_pix = x, y
        else:
            raise ValueError("coord_type must be 'pixel' or 'coord'.")

        ny, nx = data.shape

        # coverage check: target position itself must be on the image
        if not (0 <= x_pix < nx and 0 <= y_pix < ny):
            raise OutofCoverageError(
                f"Requested position ({x_pix:.2f}, {y_pix:.2f}) is outside image coverage "
                f"for image shape ({ny}, {nx})."
            )

        x_int = int(x_pix)
        y_int = int(y_pix)

        # optional: if your image contains uncovered regions as NaN
        if not np.isfinite(data[y_int, x_int]):
            raise OutofCoverageError(
                f"Requested position ({x_pix:.2f}, {y_pix:.2f}) is not covered by valid image data."
            )

        x_pix, y_pix = x_int, y_int

        # Extract zoom window
        x_min = max(0, x_pix - zoom_radius_pixel)
        x_max = min(data.shape[1], x_pix + zoom_radius_pixel)
        y_min = max(0, y_pix - zoom_radius_pixel)
        y_max = min(data.shape[0], y_pix + zoom_radius_pixel)
        size = x_max - x_min
        pixelscale = np.mean(self.pixelscale)  # arcsec / original pixel
        x_c, y_c = (x_pix - x_min)//downsample, (y_pix - y_min)//downsample

        if radius_arcsec is None:
            # keep your heuristic, but make units explicit
            radius = (size / downsample) * 0.08
        else:
            # convert arcsec → cutout pixels
            radius = radius_arcsec / (pixelscale * downsample)
        cutout = data[y_min:y_max:downsample, x_min:x_max:downsample]

        # Scaling
        interval = ZScaleInterval() if scale == 'zscale' else MinMaxInterval()
        vmin, vmax = interval.get_limits(cutout)

        # Draw
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        ax.imshow(cutout, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
        if a_arcsec is not None and b_arcsec is not None and theta_deg is not None:
            from matplotlib.patches import Ellipse
            ax.add_patch(Ellipse(
                (x_c, y_c),
                width=6*a_arcsec/pixelscale, height=6*b_arcsec/pixelscale, angle=theta_deg,
                edgecolor=aperture_color, facecolor='none', linewidth= aperture_linewidth
            ))
            if aperture_label is not None:
                ax.text(
                    x_c,
                    y_c - 1.5 * radius,   # small offset below the aperture
                    aperture_label,
                    color=aperture_color,
                    fontsize=10,
                    ha='center',
                    va='top',
                    zorder=10,
                    bbox=dict(
                        facecolor='white',
                        edgecolor='none',
                        alpha=0.6,
                        pad=1.5
                    )
                )

        else:
            ax.add_patch(Circle(
                (x_c, y_c),
                radius=radius, edgecolor=aperture_color, facecolor='none', linewidth=aperture_linewidth
            ))
            if aperture_label is not None:
                ax.text(
                    x_c,
                    y_c - 1.5 * radius,   # small offset below the aperture
                    aperture_label,
                    color=aperture_color,
                    fontsize=10,
                    ha='center',
                    va='top',
                    zorder=10,
                    bbox=dict(
                        facecolor='white',
                        edgecolor='none',
                        alpha=0.6,
                        pad=1.5
                    )
                )
            
        ax.axis('off')
        ax.set_aspect('auto')  # ? Avoid square enforcement

        if title is not None:
            ax.set_title(f"{title}", fontsize=title_fontsize)

        if save_path:
            fig.savefig(save_path, dpi=300)
            print(f"Saved: {save_path}")

        return fig, ax

    def cutout(self, 
               x: float, 
               y: float, 
               size_pixel: Union[float, tuple], 
               coord_type: str = 'pixel'):
        """
        Create a cutout of the image around a given position.
        
        Parameters
        ----------
        x : float
            X-coordinate (pixel or RA in degrees)
        y : float
            Y-coordinate (pixel or Dec in degrees)
        size_pixel : float or tuple
            Size of the cutout. If float, creates square cutout.
            If tuple (width, height), creates rectangular cutout.
        coord_type : str, optional
            Coordinate type: 'pixel' or 'coord'. Default is 'pixel'.
            
        Returns
        -------
        cutout_image : BaseImage (or subclass instance)
            New image instance with cutout data and properly updated WCS.
            The instance type will be the same as the calling class 
            (e.g., ScienceImage if called from ScienceImage).
            
        Notes
        -----
        The WCS (World Coordinate System) is automatically updated for the cutout
        region regardless of coord_type. Cutout2D handles the WCS transformation
        to ensure astronomical coordinates are correctly preserved.
        """
        if self.data is None:
            raise ValueError("Cannot create cutout: image data is not loaded.")
        
        # Convert coordinates to pixel if needed
        if coord_type == 'coord':
            if self.wcs is None:
                raise ValueError("Cannot create cutout: WCS is not available for coordinate conversion.")
            coord = SkyCoord(x * u.deg, y * u.deg, frame='icrs')
            x_pix, y_pix = self.wcs.world_to_pixel(coord)
            position = (x_pix, y_pix)
            
            # Convert size from arcseconds to pixels
            # if isinstance(size, (int, float)):
            #     pixel_scale = np.mean(self.pixelscale) if self.pixelscale is not None else self.telinfo.get('pixelscale', 1.0)
            #     size_pixels = size / pixel_scale
            #     size = (size_pixels, size_pixels)
            # elif isinstance(size, tuple):
            #     pixel_scale = np.mean(self.pixelscale) if self.pixelscale is not None else self.telinfo.get('pixelscale', 1.0)
            #     size_pixels = (size[0] / pixel_scale, size[1] / pixel_scale)
            #     size = size_pixels
        elif coord_type == 'pixel':
            position = (x, y)
            # size is already in pixels
            # Note: WCS will still be properly updated by Cutout2D
        else:
            raise ValueError("coord_type must be 'pixel' or 'coord'.")
        
        # Create the cutout using Cutout2D which properly handles WCS
        # Cutout2D automatically updates the WCS to correspond to the cutout region
        try:
            cutout = Cutout2D(data=self.data, position=position, size=size_pixel, wcs=self.wcs)
        except Exception as e:
            raise ValueError(f"Failed to create cutout: {e}")
        
        # Create new instance of the same class type
        new_path = self.path.parent / Path('cutout_' + self.path.name)
        new_instance = self.__class__(new_path, telinfo=self.telinfo)
        
        # Copy the cutout data
        new_instance.data = cutout.data
        
        # Copy and update header with proper WCS information
        new_instance._header = self.header.copy()
        
        # Update header with new WCS information from Cutout2D
        if cutout.wcs is not None:
            # Cutout2D automatically calculates the correct WCS transformation
            # for the cutout region, including updating CRPIX, CRVAL, etc.
            wcs_header = cutout.wcs.to_header()
            new_instance._header.update(wcs_header)
            
            # Validate that the WCS was properly updated
            if 'CRPIX1' in wcs_header and 'CRPIX2' in wcs_header:
                # CRPIX should be updated to reflect the cutout's reference pixel
                pass  # Cutout2D handles this automatically
            new_instance._header['NAXIS1'] = cutout.data.shape[1]
            new_instance._header['NAXIS2'] = cutout.data.shape[0]
        
        else:
            # If no WCS, update basic header information for the cutout
            new_instance._header['NAXIS1'] = cutout.data.shape[1]
            new_instance._header['NAXIS2'] = cutout.data.shape[0]
        
        return new_instance

    def run_ds9(self):
        """Open the image with SAOImage DS9.
        
        Parameters
        ----------
        None
        
        Returns
        -------
        None
        """
        self.helper.run_ds9(self.path)        
        
    @property
    def data(self):
        """Image data array."""
        if not self.is_data_loaded and self.is_exists:
            try:
                self._hdul = fits.open(self.path, memmap=True)
                self._data = self._hdul[0].data
            except Exception as e:
                self._hdul = fits.open(self.path, memmap=False)
                self._data = self._hdul[0].data
        return self._data


    @data.setter
    def data(self, value):
        self._data = value
        self._data_unsaved = True   # replaced in memory: write_header() writes the whole file until write()

    @property
    def header(self):
        """FITS header object."""
        if not self.is_header_loaded and self.is_exists:
            try:
                self._header = fits.getheader(self.path)
            except Exception as e:
                print(f"Failed to load header from {self.path}: {e}")
        return self._header

    @header.setter
    def header(self, value):
        self._header = value
        self._wcs_cache = None
         
    @property
    def is_data_loaded(self):
        """Whether the image data is loaded."""
        return self._data is not None

    @property
    def is_header_loaded(self):
        """Whether the image header is loaded."""
        return isinstance(self._header, Header) and len(self._header) > 0

    @property
    def is_exists(self):
        """Whether the image file exists."""
        return self.path.exists()
        
    @property
    def observatory(self):
        """ Name of the observatory."""
        return str(self.telinfo['telescope'])
    
    @property
    def telname(self):
        """ Name of the telescope."""
        header = self.header
        for key in self._key_variants['TELESCOP']:
            if key in header:
                return str(header[key])
        return None
    
    @property
    def ccd(self):
        """ Name of the CCD."""
        return str(self.telinfo['ccd'])
    
    @property
    def imgtype(self):
        """ Type of the image. Among BIAS, DARK, FLAT, LIGHT, OBJECT, UNKNOWN."""
        header = self.header
        for key in self._key_variants['IMGTYPE']:
            if key in header.keys():
                imgtype = header[key]
                imgtype_variants = dict(BIAS= ['BIAS', 'Bias', 'bias', 'ZERO', 'Zero', 'zero'],
                                        DARK= ['DARK', 'Dark', 'dark'],
                                        FLAT= ['FLAT', 'Flat', 'flat'],
                                        LIGHT= ['LIGHT', 'Light', 'light', 'OBJECT', 'Object', 'object'])
                for key, variants in imgtype_variants.items():
                    if imgtype in variants:
                        return key
        print('WARNING: IMGTYPE not found in header')
        return 'UNKNOWN'
    
    @property
    def altitude(self):
        """ Altitude of the telescope.
        
        Parameters
        ----------
        None
        
        Returns
        -------
        altitude : float
            Altitude of the telescope.
        """
        header = self.header
        for key in self._key_variants['ALTITUDE']:
            if key in header:
                return float(header[key])
        return None

    
    @property
    def azimuth(self):
        """Azimuth of the telescope."""
        header = self.header
        for key in self._key_variants['AZIMUTH']:
            if key in header:
                return float(header[key])
        return None

    @property 
    def ra(self):
        """Right ascension of the target."""
        center = self.center
        if center['ra'] is not None:
            return center['ra']
        
        header = self.header
        for key in self._key_variants['RA']:
            if key in header:
                value = header[key]
                try:
                    return float(value)
                except:
                    return Angle(value, unit=u.hourangle).degree

        return None
        
    @property
    def dec(self):
        """Declination of the target."""
        center = self.center
        if center['dec'] is not None:
            return center['dec']
        
        header = self.header
        for key in self._key_variants['DEC']:
            if key in header:
                value = header[key]
                try:
                    return float(value)
                except:
                    return Angle(value, unit=u.deg).degree

        return None
    
    @property
    def objname(self):
        """Object name."""
        header = self.header
        for key in self._key_variants['OBJECT']:
            if key in header:
                return str(header[key])
        return None
    
    @property
    def obsmode(self):
        """Observation mode."""
        header = self.header
        for key in self._key_variants['OBSMODE']:
            if key in header:
                return str(header[key])
        return None
    
    @property
    def specmode(self):
        """Spectroscopic mode."""
        header = self.header
        for key in self._key_variants['SPECMODE']:
            if key in header:
                return str(header[key])
        return None
    
    @property
    def filter(self):
        """Filter name."""
        header = self.header
        for key in self._key_variants['FILTER']:
            if key in header:
                return str(header[key])
        return None
    
    @property
    def ccdtemp(self):
        """CCD temperature."""
        header = self.header
        for key in self._key_variants['CCD-TEMP']:
            if key in header:
                return float(header[key])
        return None
    
    @property
    def obsdate(self):
        """Observation date in UTC."""
        header = self.header
        # First, search for utcdate
        for key in self._key_variants['DATE-OBS']:
            if key in header:
                return Time(header[key], format = 'isot', scale = 'utc').isot
        # If not found, search for jd
        for key in self._key_variants['JD']:
            if key in header:
                return Time(header[key], format = 'jd').isot
        # If not found, search for mjd
        for key in self._key_variants['MJD']:
            if key in header:
                return Time(header[key], format = 'mjd').isot
        # If not found, estimate from filename
        try:
            name = self.path.stem
            # Try YYYYMMDD or YYYY-MM-DD or YYYY_MM_DD
            m = re.search(r'(?<!\d)(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)', name)
            if m:
                year = int(m.group(1))
                month = int(m.group(2))
                day = int(m.group(3))
            else:
                # Try YYMMDD or YY-MM-DD or YY_MM_DD
                m = re.search(r'(?<!\d)(\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)', name)
                if m:
                    yy = int(m.group(1))
                    year = 2000 + yy
                    month = int(m.group(2))
                    day = int(m.group(3))
                else:
                    return None

            # Basic validation of month/day ranges
            if not (1 <= month <= 12 and 1 <= day <= 31):
                return None

            datestr = f"{year:04d}-{month:02d}-{day:02d}T00:00:00"
            return Time(datestr, format='isot', scale='utc').isot
        except Exception:
            return None
    
    @property
    def mjd(self):
        """Modified Julian date of the observation."""
        return Time(self.obsdate, format='isot').mjd
    
    @property
    def jd(self):
        """Julian date of the observation."""
        return Time(self.obsdate, format='isot').jd

    @property
    def exptime(self):
        """Exposure time of the image."""
        header = self.header
        for key in self._key_variants['EXPTIME']:
            if key in header:
                return float(header[key])
        return None

    @property
    def totexp(self):
        """Exposure time of the image."""
        header = self.header
        for key in self._key_variants['TOTEXP']:
            if key in header:
                return float(header[key])
        return None
    
    @property
    def binning(self):
        """Binning of the image."""
        header = self.header
        for key in self._key_variants['BINNING']:
            if key in header:
                return int(header[key])
        return None
        
    @property
    def gain(self):
        """Gain of the image."""
        header = self.header
        for key in self._key_variants['GAIN']:
            if key in header:
                return float(header[key])
        return None
    
    @property
    def egain(self):
        """Electron gain of the image."""
        header = self.header
        for key in self._key_variants['EGAIN']:
            if key in header:
                return float(header[key])
        return None
    
    @property
    def naxis1(self):
        """Number of pixels along the first axis."""
        header = self.header
        for key in self._key_variants['NAXIS1']:
            if key in header:
                return int(header[key])
        return None

    @property
    def naxis2(self):
        """Number of pixels along the second axis."""
        header = self.header
        for key in self._key_variants['NAXIS2']:
            if key in header:
                return int(header[key])
        return None
    
    @property
    def ncombine(self):
        """Number of combined images."""
        header = self.header
        for key in self._key_variants['NCOMBINE']:
            if key in header:
                return int(header[key])
        return None
    
    @property
    def biaspath(self):
        """Path to the bias image."""
        header = self.header
        for key in self._key_variants['BIASPATH']:
            if key in header:
                return str(header[key])
        return None
            
    @property
    def darkpath(self):
        """Path to the dark image."""
        header = self.header
        for key in self._key_variants['DARKPATH']:
            if key in header:
                return str(header[key])
        return None

    @property
    def flatpath(self):
        """Path to the flat image."""
        header = self.header
        for key in self._key_variants['FLATPATH']:
            if key in header:
                return str(header[key])
        return None
    
    @property
    def masktype(self):
        """Type of the mask image."""
        header = self.header
        for key in self._key_variants['MASKTYPE']:
            if key in header:
                return str(header[key])
        return None
    
    @property
    def bkgtype(self):
        """Type of the background image."""
        header = self.header
        for key in self._key_variants['BKGTYPE']:
            if key in header:
                return str(header[key])
        return None

    @property
    def emaptype(self):
        """Type of the emap image."""
        header = self.header
        for key in self._key_variants['EMAPTYPE']:
            if key in header:
                return str(header[key])
        return None
            
    @property
    def fovx(self):
        """Field of view along the first axis."""
        pixelscale = self.pixelscale
        if pixelscale is not None:
            fovx = pixelscale[0] * self.naxis1 / 3600  # Convert to degrees
            return float('%.3f' % fovx)
        else:
            return float('%.3f' %(self.telinfo['pixelscale'] * self.naxis1 / 3600))
    
    @property
    def fovy(self):
        """Field of view along the second axis."""
        pixelscale = self.pixelscale
        if pixelscale is not None:
            fovy = pixelscale[1] * self.naxis2 / 3600  # Convert to degrees
            return float('%.3f' % fovy)
        else:
            return float('%.3f' %(self.telinfo['pixelscale'] * self.naxis2 / 3600))
    
    @property
    def wcs(self):
        """WCS information of the image."""
        try:
            # WCS(header) serialises and parses the whole header (~40 ms): reuse the last one while the
            # WCS-readable cards are unchanged, handing out deep copies so callers cannot alter the cache.
            header = self.header
            try:
                signature = _wcs_signature(header) if isinstance(header, Header) else None
            except Exception:
                signature = None
            cache = getattr(self, '_wcs_cache', None)
            wcs = None
            if signature is not None and cache is not None and cache[0] == signature:
                try:
                    wcs = cache[1].deepcopy()
                except Exception:
                    wcs = None   # copy failed: rebuild from the header below
            if wcs is None:
                wcs = WCS(header)
                try:
                    self._wcs_cache = None if signature is None else (signature, wcs.deepcopy())
                except Exception:
                    self._wcs_cache = None   # no cache; the WCS just built is still returned
            if self.imgtype.upper() in ['BIAS', 'DARK', 'FLAT']:
                raise ValueError("WCS is not available for bias, dark, or flat images.")
            # Drop stale SIP distortion left over from a previous (astrometry.net)
            # solution when the current CTYPE declares a different distortion
            # (e.g. TPV from SCAMP). Otherwise astropy applies SIP *and* TPV,
            # producing position errors that grow toward the image corners.
            if wcs.sip is not None and not any(str(c).endswith('-SIP') for c in wcs.wcs.ctype):
                wcs.sip = None
            return wcs
        except:
            return None

    @property
    def rotang(self):
        """WCS rotation angle in degrees.

        Returns the angle of the image +Y pixel axis relative to projected
        sky north. Returns None if no valid celestial WCS is available.
        """
        try:
            w = self.wcs
            if w is None or not w.has_celestial:
                return None

            matrix = w.celestial.pixel_scale_matrix
            angle_deg = np.degrees(np.arctan2(matrix[0, 1], matrix[1, 1]))
            return float(angle_deg)
        except Exception:
            return None
    
    @property
    def center(self):
        """Center pixel (0-based) and its world coordinates (RA, Dec)."""
        x_center = (self.naxis1 - 1) / 2
        y_center = (self.naxis2 - 1) / 2
        ra = dec = None

        if self.wcs is None:
            return {'x': x_center, 'y': y_center, 'ra': None, 'dec': None}
            
        elif self.wcs.has_celestial:
            try:
                skycoord = self.wcs.pixel_to_world(x_center, y_center)
                ra = skycoord.ra.deg
                dec = skycoord.dec.deg
            except Exception as e:
                print(f"WCS conversion failed: {e}")
        
        else:
            return {'x': x_center, 'y': y_center, 'ra': None, 'dec': None}
        
        return {'x': x_center, 'y': y_center, 'ra': ra, 'dec': dec}
        
    @property
    def pixelscale(self):
        """Pixel scale of the image."""
        try:
            if not self.wcs.has_celestial:
                return None
            return proj_plane_pixel_scales(self.wcs) * 3600  # Convert to arcseconds
        except:
            return None
    
    @property
    def zp(self):
        """Zero point of the image."""
        header = self.header
        for key in self._key_variants['ZP']:
            if key in header:
                return float(header[key])
        return None

    @property
    def zperr(self):    
        """Zero point error of the image."""
        header = self.header
        for key in self._key_variants['ZPERR']:
            if key in header:
                return float(header[key])
        return None
    
    @property
    def depth(self):
        """Depth of the image."""
        header = self.header
        for key in self._key_variants['DEPTH']:
            if key in header:
                return float(header[key])
        return None
    
    @property
    def seeing(self):
        """Seeing of the image."""
        header = self.header
        for key in self._key_variants['SEEING']:
            if key in header:
                return float(header[key])
        return None
    
        
    @property
    def _key_variants(self):
        '''Key variants of the FITS header.'''
        # Define key variants, if a word is duplicated in the same variant, posit the word with the highest priority first
        key_variants_upper = {
            # Observation information
            'ALTITUDE': ['ALT', 'ALTITUDE', 'CENTALT'],
            'AZIMUTH': ['AZ', 'AZIMUTH', 'CENTAZ'],
            'GAIN': ['GAIN'],
            'EGAIN': ['EGAIN'],
            'CCD-TEMP': ['CCDTEMP', 'CCD-TEMP'],
            'FILTER': ['FILTER', 'FILTNAME', 'BAND'],
            'IMGTYPE': ['IMGTYPE', 'IMAGETYP', 'IMGTYP'],
            'TOTEXP': ['TOTEXP', 'EXPTIME', 'EXPOSURE'],
            'EXPTIME': ['EXPTIME', 'EXPOSURE'],
            'DATE-OBS': ['DATE-OBS', 'OBSDATE', 'UTCDATE'],
            'DATE-LOC': ['DATE-LOC', 'DATE-LTC', 'LOCDATE', 'LTCDATE'],
            'JD' : ['JD', 'JD-HELIO', 'JD-UTC', 'JD-OBS'],
            'MJD' : ['MJD', 'MJD-HELIO', 'MJD-UTC', 'MJD-OBS'],
            'RA': ['RA', 'OBJCTRA', 'OBSRA'],
            'DEC': ['DEC', 'DECL', 'DEC.', 'DECL.', 'OBJCTDEC', 'OBSDEC'],   
            'TELESCOP' : ['TELESCOP', 'TELNAME'],
            'BINNING': ['BINNING', 'XBINNING'],
            'OBJECT': ['OBJECT', 'OBJNAME', 'TARGET', 'TARNAME'],
            'OBJCTID': ['OBJCTID', 'OBJID', 'ID'],
            'OBSMODE': ['OBSMODE', 'MODE'],
            'SPECMODE': ['SPECMODE'],
            'NTELESCOP': ['NTELESCOP', 'NTEL'],
            'NCOMBINE': ['NCOMBINE', 'NCOMB', 'NFRAMES'],
            'NOTE': ['NOTE'],
            'NAXIS1': ['NAXIS1'],
            'NAXIS2': ['NAXIS2'],
            # Additional key after processing
            'CTYPE1': ['CTYPE1'],
            'CTYPE2': ['CTYPE2'],
            'CRVAL1': ['CRVAL1'],
            'CRVAL2': ['CRVAL2'],
            'SEEING': ['SEEING'],
            'ELONGATION': ['ELONGATION', 'ELONG'],
            'SKYSIG': ['SKYSIG', 'SKY_SIG'],
            'SKYVAL': ['SKYVAL', 'SKY_VAL'],
            'ZP': ['ZP_APER_3', 'ZP_2'],
            'ZPERR': ['ZPERR_APER_3', 'EZP_2'],
            'DEPTH': ['UL5SKY_APER_3', 'UL5_4'],
            # Path information
            'SAVEPATH': ['SAVEPATH'],
            'BIASPATH': ['BIASPATH'],
            'DARKPATH': ['DARKPATH'],
            'FLATPATH': ['FLATPATH'],
            'BKGTYPE': ['BKGTYPE'],
            'EMAPTYPE': ['EMAPTYPE'],
            'MASKTYPE': ['MASKTYPE'],
        }

        return key_variants_upper

    def _get_telkey(self):
        """ Get the telescope name from the FITS header """
        telinfo = self.telinfo
        if telinfo['readoutmode']:
            telkey = f"{telinfo['telescope']}_{telinfo['ccd']}_{telinfo['readoutmode']}_{telinfo['binning']}x{telinfo['binning']}"
        else:
            telkey = f"{telinfo['telescope']}_{telinfo['ccd']}_{telinfo['binning']}x{telinfo['binning']}"
        return telkey

# %%
