
#%%
from ezphot.imageobjects import Mask, Errormap, Background, CalibrationImage, MasterImage
from typing import Union, List
from astropy.time import Time
from typing import Optional
import numpy as np
#%%

class ImageMethod:    
    def correct_bias(self,
                     bias_image: Union[CalibrationImage, MasterImage] = None,
                     save: bool = False,
                     verbose: bool = True,
                     *,
                     master_map: str = None
                     ):
        
        """
        Correct bias in the image.
        
        Parameters
        ----------
        bias_image : CalibrationImage or MasterImage
            The bias image to correct bias. None = the master bias of the master map (header MMAPFILE, MMAPMD5, BIASDAYS, MCAMERA).
        save : bool, optional
            Whether to save the corrected image.
        master_map : str or Path, optional
            The master map JSON used when bias_image is None. None = config CALIBDATA_MASTERMAP.

        Returns
        -------
        calib_image : ScienceImage
            The corrected image.

        Raises
        ------
        MasterMapError
            bias_image is None and the map gives no master bias for this image (nothing is read or written).
        """
        from ezphot.methods import Preprocess
        from ezphot.methods.mastermap import masters_from_map
        master_cards = None
        if bias_image is None:
            masters, master_cards = masters_from_map(self, kinds = ('bias',), master_map = master_map)
            bias_image = masters['bias']
        preprocess = Preprocess()
        calib_image = preprocess.correct_bias(
            target_img = self,
            bias_image = bias_image,
            save = save,
            verbose = verbose,
            master_cards = master_cards
        )
        return calib_image
    
    def correct_dark(self,
                     dark_image: Union[CalibrationImage, MasterImage] = None, 
                     save : bool = False,
                     verbose: bool = True,
                     *,
                     master_map: str = None
                     ):
        """
        Correct dark in the image.
        
        Parameters
        ----------
        dark_image : CalibrationImage or MasterImage
            The dark image to correct dark. None = the master dark of the master map, scaled by EXPTIME
            (header MMAPFILE, MMAPMD5, DARKDAYS, DARKFLAG, MCAMERA).
        save : bool, optional
            Whether to save the corrected image.
        master_map : str or Path, optional
            The master map JSON used when dark_image is None. None = config CALIBDATA_MASTERMAP.
        
        Returns
        -------
        calib_image : ScienceImage
            The corrected image.

        Raises
        ------
        MasterMapError
            dark_image is None and the map gives no master dark for this image (nothing is read or written).
        """
        from ezphot.methods import Preprocess
        from ezphot.methods.mastermap import masters_from_map
        master_cards = None
        if dark_image is None:
            masters, master_cards = masters_from_map(self, kinds = ('dark',), master_map = master_map)
            dark_image = masters['dark']
        preprocess = Preprocess()
        calib_image = preprocess.correct_dark(
            target_img = self,
            dark_image = dark_image,
            save = save,
            verbose = verbose,
            master_cards = master_cards
        )
        return calib_image
    
    def correct_flat(self,
                     flat_image: Union[CalibrationImage, MasterImage] = None,
                     save: bool = False,
                     verbose: bool = True,
                     *,
                     master_map: str = None
                     ):
        """
        Correct flat in the image.
        
        Parameters
        ----------
        flat_image : CalibrationImage or MasterImage    
            The flat image to correct flat. None = the master flat of the master map for the image filter
            (header MMAPFILE, MMAPMD5, FLATDAYS, FLATFLAG, MCAMERA).
        save : bool, optional
            Whether to save the corrected image.
        master_map : str or Path, optional
            The master map JSON used when flat_image is None. None = config CALIBDATA_MASTERMAP.

        Returns
        -------
        calib_image : ScienceImage
            The corrected image.

        Raises
        ------
        MasterMapError
            flat_image is None and the map gives no master flat for this image (nothing is read or written).
        """
        from ezphot.methods import Preprocess
        from ezphot.methods.mastermap import masters_from_map
        master_cards = None
        if flat_image is None:
            masters, master_cards = masters_from_map(self, kinds = ('flat',), master_map = master_map)
            flat_image = masters['flat']
        preprocess = Preprocess()
        calib_image = preprocess.correct_flat(
            target_img = self,
            flat_image = flat_image,
            save = save,
            verbose = verbose,
            master_cards = master_cards
        )
        return calib_image
    
    def correct_bdf(self,
                    bias_image: Union[CalibrationImage, MasterImage] = None,
                    dark_image: Union[CalibrationImage, MasterImage] = None,
                    flat_image: Union[CalibrationImage, MasterImage] = None,
                    save: bool = False,
                    verbose: bool = True,
                    *,
                    linearity: Union[bool, str] = True,
                    master_map: str = None
                    ):
        """
        Correct bias, dark, and flat.
        
        The masters not given are taken from the master map (one lookup by the image header: TELESCOP, DATE-OBS, FILTER,
        GAIN, XBINNING, CCD-TEMP, CAM_ID; see ezphot.methods.mastermap) before any image data is read. Its status must be
        'ok', otherwise MasterMapError and no image is corrected or written. The map only covers 7DT GAIN 2750 1x1 frames:
        other frames need all three masters passed directly.
        
        Parameters
        ----------
        bias_image : CalibrationImage or MasterImage
            The bias image to correct bias, dark, and flat. None = from the master map.
        dark_image : CalibrationImage or MasterImage
            The dark image to correct bias, dark, and flat. None = from the master map (its 100 s dark, scaled by EXPTIME).
        flat_image : CalibrationImage or MasterImage
            The flat image to correct bias, dark, and flat. None = from the master map.
        save : bool, optional
            Whether to save the corrected image.
        linearity : bool or str, optional
            7DT linearity correction between the dark subtraction and the flat division: True or 'common' (default) = the
            common 7DT function (only 7DT GAIN 2750 1x1 frames of its 16 cameras), 'last' = the LAST function (every 7DT
            GAIN 2750 1x1 frame), 'calibration' = the per-camera table (only 7DT GAIN 2750 1x1 frames of a camera in the
            table), False = off; other values raise ValueError. Header LINCOR, LINFUNC etc.; see Preprocess.correct_bdf.
        master_map : str or Path, optional
            The master map JSON for the masters not given. None = config CALIBDATA_MASTERMAP (ValueError when not set).
            Header: MMAPFILE (map file name), MMAPMD5, BIASDAYS / DARKDAYS / FLATDAYS (master night - frame night, masters
            from the map only), DARKFLAG / FLATFLAG (the map's flag), MCAMERA (the map's camera); with all three masters
            given MMAPFILE and MMAPMD5 are empty.

        Returns
        -------
        calib_image : ScienceImage
            The corrected image.

        Raises
        ------
        MasterMapError
            A master is not given and the map's status for this image is not 'ok' (attributes status, reasons, kind).
        """
        from ezphot.methods import Preprocess
        from ezphot.methods.mastermap import masters_from_map
        masters = dict(bias = bias_image, dark = dark_image, flat = flat_image)
        kinds = tuple(kind for kind, image in masters.items() if image is None)
        master_cards = None
        if kinds:
            found, master_cards = masters_from_map(self, kinds = kinds, master_map = master_map)
            masters.update(found)

        preprocess = Preprocess()
        calib_image = preprocess.correct_bdf(
            target_img = self,
            bias_image = masters['bias'],
            dark_image = masters['dark'],
            flat_image = masters['flat'],
            save = save,
            verbose = verbose,
            linearity = linearity,
            master_cards = master_cards
        )
        return calib_image
    
    def platesolve(self,
                   catalog_type: str = 'GAIA-DR2',
                   overwrite: bool = True,
                   verbose: bool = True,
                   scamp_sexparams: dict = None,
                   scamp_params: dict = None,
                   local_reference: bool = True
                   ):
        """
        Solve astrometry using Astrometry.net.
        
        Parameters
        ----------
        target_img : Union[ScienceImage, ReferenceImage]
            The target image to solve astrometry for.
        overwrite : bool, optional
            Whether to overwrite the existing astrometry solution.
        verbose : bool, optional
            Whether to print verbose output.
        local_reference : bool, optional
            SCAMP uses a reference catalog from the local GAIAXP_CORR_LAMOST tiles (Gaia DR3 propagated to the
            observation time) when they cover >= 50% of the image; otherwise it queries catalog_type.
            
        Returns
        -------
        output_img : ScienceImage
            The output image with astrometry solution.
        """
        from ezphot.methods import Platesolve
        platesolve = Platesolve()
        self = platesolve.solve_astrometry(
            target_img = self,
            overwrite = overwrite,
            verbose = verbose
            )
        
        self = platesolve.solve_scamp(
            target_img = self,
            catalog_type = catalog_type,
            scamp_sexparams = scamp_sexparams,
            scamp_params = scamp_params,
            overwrite = True,
            verbose = verbose,
            local_reference = local_reference
        )[0]
        
        return self
        
    def calculate_invalidmask(self,
                              threshold_invalid_connection: int = 100000,
                              save: bool = False,
                              verbose: bool = True,
                              visualize: bool = True,
                              save_fig: bool = False
                              ):
        """ 
        Calculate the invalid mask for this ScienceImage.
        The invalid mask is a mask of pixels that are invalid (zero or nan value).
        If save is True, the invalid mask is saved. Then, you can load the invalid mask with `self.invalidmask`.
        
        Parameters
        ----------
        threshold_invalid_connection : int
            The threshold for invalid connection.
        save : bool
            If True, save the invalid mask.
        verbose : bool
            If True, print verbose output.
        visualize : bool
            If True, visualize the invalid mask.
        save_fig : bool
            If True, save the figure of the invalid mask.
            
        Returns
        -------
        target_ivpmask : Mask
            The invalid mask.
        """
        from ezphot.methods import MaskGenerator
        maskgenerator = MaskGenerator()
        target_ivpmask = maskgenerator.mask_invalidpixel(
            target_img = self,
            threshold_invalid_connection= threshold_invalid_connection,
            # Others
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig
            )
        return target_ivpmask
    
    def calculate_circularmask(self,
                               target_srcmask: Mask = None,
                               x_position: float = None,
                               y_position: float = None,
                               radius_arcsec: float = None,
                               unit = 'coord',
                               save: bool = False,
                               verbose: bool = True,
                               visualize: bool = True,
                               save_fig: bool = False
                               ):
        """
        Calculate the circular mask for this ScienceImage.
        The circular mask is a mask of pixels that are within a circular region.
        If save is True, the circular mask is saved. Then, you can load the circular mask with `self.circularmask`.
        
        Parameters
        ----------
        target_srcmask : Mask
            The source mask.
        x_position : float
            The x position of the center of the circular mask.
        y_position : float
            The y position of the center of the circular mask.
        radius_arcsec : float
            The radius of the circular mask in arcseconds.
        unit : str
            The unit of the x and y position. 'coord' for coordinate, 'pixel' for pixel.
        save : bool 
            If True, save the circular mask.
        verbose : bool
            If True, print verbose output.
        visualize : bool
            If True, visualize the circular mask.
        save_fig : bool
            If True, save the figure of the circular mask.
        
        Returns 
        -------
        target_circularmask : Mask
            The circular mask.
        """
        from ezphot.methods import MaskGenerator
        maskgenerator = MaskGenerator()
        target_sourcemask = maskgenerator.mask_circle(
            target_img = self,
            target_mask = target_srcmask,
            mask_type = 'source',
            x_position = x_position,
            y_position = y_position,
            radius_arcsec = radius_arcsec,
            unit = unit,
            
            # Others
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig
            )
        return target_sourcemask
        
    def calculate_sourcemask(self,
                             target_srcmask: Mask = None,
                             sigma: float = 5.0,
                             mask_radius_factor: float = 3,
                             saturation_level: float = 50000,
                             save: bool = False,
                             verbose: bool = True,
                             visualize: bool = True,
                             save_fig: bool = False,
                             mask_trails: bool = True
                             ):
        """ 
        Calculate the source mask for this ScienceImage.
        The source mask is a mask of pixels that are sources. Detection is made with global background and background RMS map.
        If save is True, the source mask is saved. Then, you can load the source mask with `self.sourcemask`.
        
        Parameters
        ----------  
        target_srcmask : Mask
            The source mask. 
        sigma : float
            The sigma for the source detection.
        mask_radius_factor : float
            The radius factor for the source detection.
        saturation_level : float
            The saturation level for the source detection.
        save : bool
            If True, save the source mask.
        verbose : bool
            If True, print verbose output.
        visualize : bool
            If True, visualize the source mask.
        save_fig : bool
            If True, save the figure of the source mask.
        mask_trails : bool
            If True, also mask satellite trails (OR-ed into the source mask; header NTRAIL). See `MaskGenerator.mask_sources`.
            
        Returns
        -------
        target_sourcemask : Mask
            The source mask.
        """
        from ezphot.methods import MaskGenerator
        maskgenerator = MaskGenerator()
        target_sourcemask = maskgenerator.mask_sources(
            target_img = self,
            target_mask = target_srcmask,
            sigma = sigma,
            mask_radius_factor = mask_radius_factor,
            saturation_level = saturation_level,

            # Others
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig,
            mask_trails = mask_trails
            )
        return target_sourcemask

    def calculate_bkg(self,
                      target_srcmask: Mask = None,
                      target_ivpmask: Mask = None,
                      is_2D_bkg: bool = True,
                      box_size: int = 64,
                      filter_size: int = 3,
                      save: bool = False,
                      verbose: bool = True,
                      visualize: bool = True,
                      save_fig: bool = False):
        """
        Calculate the background map for this ScienceImage.
        The background map is a map of the background level of the image: per-mesh 10-sigma-clipped mean
        (photutils), not the SExtractor mode.
        If save is True, the background map is saved. Then, you can load the background map with `self.bkgmap`.
        
        Parameters
        ----------
        target_srcmask : Mask
            The source mask.
        target_ivpmask : Mask
            The invalid mask.
        is_2D_bkg : bool
            If True, use 2D background estimation.
        box_size : int
            The box size for the background estimation.
        filter_size : int
            The filter size for the background estimation.
        save : bool
            If True, save the background map.
        verbose : bool
            If True, print verbose output.
        visualize : bool
            If True, visualize the background map.
        save_fig : bool
            If True, save the figure of the background map.
        
        Returns
        -------
        target_bkg : Background
            The calculated background map.
        """
        from ezphot.methods import BackgroundGenerator
        bkggenerator = BackgroundGenerator()
        target_bkg, _ = bkggenerator.estimate_with_photutils(
            target_img = self,
            target_mask = target_srcmask,
            target_ivpmask = target_ivpmask,
            is_2D_bkg = is_2D_bkg,
            box_size = box_size,
            filter_size = filter_size,
            bkg_estimator = 'mean',
            sigma = 10.0,
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig)

        return target_bkg
    
    def calculate_bkgrms(self, 
                         target_srcmask: Mask = None,
                         target_ivpmask: Mask = None,
                         box_size: int = 64,
                         filter_size: int = 3,
                         save: bool = False,
                         verbose: bool = True,
                         visualize: bool = True,
                         save_fig: bool = False):
        """
        Calculate the background RMS map for this ScienceImage.
        The background RMS map is a map of the background RMS level of the image.
        If save is True, the background RMS map is saved. Then, you can load the background RMS map with `self.bkgrms`.
        
        Parameters
        ----------
        target_srcmask : Mask
            The source mask.
        target_ivpmask : Mask
            The invalid mask.
        box_size : int
            The box size for the background RMS estimation.
        filter_size : int
            The filter size for the background RMS estimation.
        save : bool
            If True, save the background RMS map.
        verbose : bool
            If True, print verbose output.
        visualize : bool
            If True, visualize the background RMS map.
        save_fig : bool
            If True, save the figure of the background RMS map.
        
        Returns
        -------
        target_bkgrms : Errormap
            The background RMS map.
        """
        from ezphot.methods import ErrormapGenerator
        errormapgenerator = ErrormapGenerator()
        target_bkgrms, _, _ = errormapgenerator.calculate_errormap_from_image(
            target_img = self,  
            target_srcmask = target_srcmask,
            target_ivpmask = target_ivpmask,
            box_size = box_size,
            filter_size = filter_size,
            errormap_type = 'bkgrms',
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig)
        return target_bkgrms
    
    def calculate_bkgrms_from_propagation(self,
                                          target_bkg: Background = None,
                                          mbias: CalibrationImage = None,
                                          mdark: CalibrationImage = None,
                                          mflat: CalibrationImage = None,
                                          mflaterr: Errormap = None,
                                          save: bool = False,
                                          verbose: bool = True,
                                          visualize: bool = True,
                                          save_fig: bool = False):
        """
        Calculate the background RMS map for this ScienceImage from the background map, bias frame, dark frame, and flat frame.
        The background RMS map is a map of the background RMS level of the image. 
        If save is True, the background RMS map is saved. Then, you can load the background RMS map with `self.bkgrms`.

        Parameters
        ----------
        target_srcmask : Mask
            The source mask.
        target_ivpmask : Mask
            The invalid mask.
        mbias : CalibrationImage
            The bias frame. None = from the master map (config CALIBDATA_MASTERMAP; MasterMapError when it gives none).
        mdark : CalibrationImage
            The dark frame. None = from the master map.
        mflat : CalibrationImage
            The flat frame. None = from the master map.
        mflaterr : Errormap
            The flat error map.
        save : bool
            If True, save the background RMS map.
        verbose : bool
            If True, print verbose output.
        visualize : bool
            If True, visualize the background RMS map.
        save_fig : bool
            If True, save the figure of the background RMS map.

        Returns
        -------
        target_bkgrms : Errormap
            The background RMS map.
        """
        
        from ezphot.methods.mastermap import masters_from_map
        # prepare the data
        if target_bkg is None:
            if self.bkgmap is None:
                raise ValueError("Cannot calculate background RMS map: Input background map. OR Register background map with scienceimage.calculate_background(save = True) first.")
            else:
                target_bkg = self.bkgmap
        
        mbias_path, mdark_path, mflat_path = None, None, None
        # Masters not given: from the master map (MasterMapError when it gives none)
        masters = dict(bias = mbias, dark = mdark, flat = mflat)
        kinds = tuple(kind for kind, image in masters.items() if image is None)
        if kinds:
            masters.update(masters_from_map(self, kinds = kinds, arg_names = dict(bias = 'mbias', dark = 'mdark', flat = 'mflat'), map_arg = False)[0])
        mbias, mdark, mflat = masters['bias'], masters['dark'], masters['flat']

        from ezphot.methods import ErrormapGenerator
        errormapgenerator = ErrormapGenerator()
        target_bkgrms = errormapgenerator.calculate_bkgrms_from_propagation(
            target_img = self,
            target_bkg = target_bkg,
            mbias_img = mbias,
            mdark_img = mdark,
            mflat_img = mflat,
            mflaterr_img = mflaterr,
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig)
                
        return target_bkgrms
        
    def calculate_errormap(self, 
                           target_srcmask: Mask = None,
                           target_ivpmask: Mask = None,
                           box_size: int = 64,
                           filter_size: int = 3,
                           save: bool = False,
                           verbose: bool = True,
                           visualize: bool = True,
                           save_fig: bool = False):
        """
        Calculate the source RMS map for this ScienceImage.
        The source RMS map is a map of the source RMS level of the image.
        If save is True, the source RMS map is saved. Then, you can load the source RMS map with `self.sourcerms`.

        Parameters
        ----------
        target_srcmask : Mask
            The source mask.
        target_ivpmask : Mask
            The invalid mask.
        box_size : int
            The box size for the source RMS estimation.
        filter_size : int
            The filter size for the source RMS estimation.
        save : bool
            If True, save the source RMS map.
        verbose : bool
            If True, print verbose output.
        visualize : bool
            If True, visualize the source RMS map.
        save_fig : bool
            If True, save the figure of the source RMS map.

        Returns
        -------
        target_sourcerms : Errormap
            The source RMS map.
        """
        from ezphot.methods import ErrormapGenerator
        errormapgenerator = ErrormapGenerator()
        target_sourcerms, _, _ = errormapgenerator.calculate_errormap_from_image(
            target_img = self,  
            target_srcmask = target_srcmask,
            target_ivpmask = target_ivpmask,
            box_size = box_size,
            filter_size = filter_size,
            errormap_type = 'sourcerms',
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig)
        return target_sourcerms
    
    def calculate_errormap_from_propagation(self,
                                            mbias: CalibrationImage = None,
                                            mdark: CalibrationImage = None,
                                            mflat: CalibrationImage = None,
                                            mflaterr: Errormap = None,
                                            save: bool = False,
                                            verbose: bool = True,
                                            visualize: bool = True,
                                            save_fig: bool = False):
        """
        Calculate the source RMS map for this ScienceImage from the background map, bias frame, dark frame, and flat frame.
        The source RMS map is a map of the source RMS level of the image.
        If save is True, the source RMS map is saved. Then, you can load the source RMS map with `self.sourcerms`.

        Parameters
        ----------
        target_srcmask : Mask
            The source mask.
        target_ivpmask : Mask
            The invalid mask.
        mbias : CalibrationImage
            The bias frame. None = from the master map (config CALIBDATA_MASTERMAP; MasterMapError when it gives none).
        mdark : CalibrationImage
            The dark frame. None = from the master map.
        mflat : CalibrationImage
            The flat frame. None = from the master map.
        mflaterr : Errormap
            The flat error map.
        save : bool
            If True, save the source RMS map.
        verbose : bool
            If True, print verbose output.
        visualize : bool
            If True, visualize the source RMS map.
        save_fig : bool
            If True, save the figure of the source RMS map.

        Returns
        -------
        target_sourcerms : Errormap
            The source RMS map.
        """
        from ezphot.methods.mastermap import masters_from_map
        # prepare the data

        mbias_path, mdark_path, mflat_path = None, None, None
        # Masters not given: from the master map (MasterMapError when it gives none)
        masters = dict(bias = mbias, dark = mdark, flat = mflat)
        kinds = tuple(kind for kind, image in masters.items() if image is None)
        if kinds:
            masters.update(masters_from_map(self, kinds = kinds, arg_names = dict(bias = 'mbias', dark = 'mdark', flat = 'mflat'), map_arg = False)[0])
        mbias, mdark, mflat = masters['bias'], masters['dark'], masters['flat']

        from ezphot.methods import ErrormapGenerator
        errormapgenerator = ErrormapGenerator()
        target_sourcerms = errormapgenerator.calculate_sourcerms_from_propagation(
            target_img = self,
            mbias_img = mbias,
            mdark_img = mdark,
            mflat_img = mflat,
            mflaterr_img = mflaterr,
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig)
            
        return target_sourcerms
    
    def get_referenceframe(self, 
                           telname: str = None,
                           min_obsdate: Union[str, float, Time] = None,
                           max_obsdate: Union[str, float, Time] = None,
                           sort_key: Union[str, List[str]] = ['fraction', 'depth'],
                           overlap_threshold: float = 0.5,
                           return_groups: bool = True,
                           group_overlap_threshold: float = 0.8,
                           verbose: bool = True
                           ):
        """
        Get the reference frame from the target image.
        
        Parameters
        ----------
        telname : str, optional
            The telescope name.
        min_obsdate : Union[str, float, Time], optional
            The minimum observation date.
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
        from ezphot.methods import Subtract
        subtract = Subtract()
        result = subtract.get_referenceframe_from_image(
            target_img = self,
            telname = telname,
            min_obsdate = min_obsdate,
            max_obsdate = max_obsdate,
            sort_key = sort_key,
            overlap_threshold = overlap_threshold,
            return_groups = return_groups,
            group_overlap_threshold = group_overlap_threshold,
            verbose = verbose)
        return result
    
    def get_masterframe(self,
                        imagetyp: str,
                        *,
                        master_map: str = None
                        ):
        """
        Get master frame from the image.
        
        The master is taken from the master map by this image's header (see ezphot.methods.mastermap).
        
        Parameters
        ----------
        imagetyp : str
            The type of image to get the master frame from. (BIAS, DARK, FLAT; case-insensitive)
        master_map : str or Path, optional
            The master map JSON. None = config CALIBDATA_MASTERMAP.
            
        Returns
        -------
        master_img : MasterImage
            The master frame image (header loaded).

        Raises
        ------
        MasterMapError
            The map gives no master of this type for this image (status 'excluded', 'waiting' or 'error').
        """
        from ezphot.methods import Preprocess
        preprocess = Preprocess()
        result = preprocess.get_masterframe_from_image(
            target_img = self,
            imagetyp = imagetyp,
            master_map = master_map,
            )
                
        return result
    
    def get_referencecatalog(self,
                             catalog_type: str = 'GAIAXP',
                             fraction_criteria: float = 0.05,
                             query_when_not_archived: bool = True,
                             verbose: bool = False):
        from ezphot.skycatalog import SkyCatalogUtility
        skycatalogutility = SkyCatalogUtility()
        skycatalog = skycatalogutility.get_catalogs(
            ra = self.ra, 
            dec = self.dec, 
            objname = self.objname, 
            fov_ra = self.fov_ra, 
            fov_dec = self.fov_dec, 
            catalog_type = catalog_type, 
            fraction_criteria = fraction_criteria, 
            query_when_not_archived = query_when_not_archived, 
            verbose = verbose)
        return skycatalog
    
    def query_referenceframe(self,
                             save_path: str = None,
                             verbose: bool = True,
                             n_processes: int = 4):
        """
        Query the reference frame from the target image.
        
        Parameters
        ----------
        save_path : str, optional
            The save path of the reference frame.
        verbose : bool, optional
            The verbose flag.
        n_processes : int, optional
            The number of processes.
        
        Returns
        -------
        reference_img : ReferenceImage
            The reference image.
        """
        from ezphot.utils import ImageQuerier
        imagequerier = ImageQuerier()
        result = imagequerier.query(
            width = self.naxis1,
            height = self.naxis2,
            ra = self.center['ra'],
            dec = self.center['dec'],
            pixelscale = self.pixelscale[0],
            telinfo = self.telinfo,
            save_path = save_path,
            objname = self.objname,
            rotation_angle = 0.0,
            verbose = verbose,
            n_processes = n_processes)
        return result
    
    def subtract_background(self, 
                            target_bkg: Background,
                            overwrite: bool = False,
                            save: bool = False,
                            verbose: bool = True,
                            visualize: bool = True,
                            save_fig: bool = False):
        """
        Subtract the background from the target image.
        
        Parameters
        ----------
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
        
        from ezphot.methods import BackgroundGenerator
        backgroundgenerator = BackgroundGenerator()
        result = backgroundgenerator.subtract_background(
            target_img = self,
            target_bkg = target_bkg,
            overwrite = overwrite,
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig)
        return result
    
    def photometry_sex(self,
                       target_bkg: Background = None,
                       target_bkgrms: Errormap = None,
                       target_mask: Mask = None,
                       sex_params: dict = None,
                       detection_sigma: float = 1.5,
                       aperture_diameter_arcsec: Union[float, list] = [3, 5, 7, 10, 15],
                       aperture_diameter_seeing: Union[float, list] = [2.5, 3.5],
                       seeing_arcsec: float = None,
                       annulus_width_arcsec: Union[float, list] = None,
                       saturation_level: float = 60000,
                       kron_factor: float = 2.5,
                       save: bool = True,
                       verbose: bool = True,
                       visualize: bool = True,
                       save_fig: bool = False):
        """
        Perform source-extractor photometry on the target image.
        
        Parameters
        ----------
        target_bkg : Background
            The background to subtract from the target image. If None, SExtractor's own background (BACK_TYPE AUTO,
            mode-type) is used and a [CRITICAL] message is printed (unless sex_params sets BACK_TYPE MANUAL).
        target_bkgrms : Errormap
            The background RMS to use for the photometry.
        target_mask : Mask
            The mask to use for the photometry.
        sex_params : dict
            The source-extractor parameters.
        detection_sigma : float
            The detection sigma for the photometry.
        aperture_diameter_arcsec : Union[float, list]
            The aperture diameter in arcseconds.
        aperture_diameter_seeing : Union[float, list]
            The aperture diameter in seeing units.
        seeing_arcsec : float
            Seeing FWHM in arcsec. If None, estimated from the image (header SEEING is not used).
        annulus_width_arcsec : float
            Not supported (ValueError if given; SExtractor LOCAL background is mode-biased). For a local
            background use photometry_forced_circular (5-sigma-clipped mean annulus).
        saturation_level : float
            The saturation level for the photometry.
        kron_factor : float
            The Kron factor for the photometry.
        save : bool
            Whether to save the photometry catalog.
        verbose : bool
            Whether to print verbose output.
        visualize : bool
            Whether to visualize the photometry.
        save_fig : bool
            Whether to save the photometry figure.

        Returns
        -------
        result : Catalog
            The photometry catalog.
        """
        
        from ezphot.methods import AperturePhotometry
        aperturephotometry = AperturePhotometry()
        result = aperturephotometry.sex_photometry(
            target_img = self,
            target_bkg = target_bkg,
            target_bkgrms = target_bkgrms,
            target_mask = target_mask,
            sex_params = sex_params,
            detection_sigma = detection_sigma,
            aperture_diameter_arcsec = aperture_diameter_arcsec,
            aperture_diameter_seeing = aperture_diameter_seeing,
            seeing_arcsec = seeing_arcsec,
            annulus_width_arcsec = annulus_width_arcsec,
            saturation_level = saturation_level,
            kron_factor = kron_factor,
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig)
        return result
    
    def photometry_forced_circular(self,
                                   x_arr: list = None,
                                   y_arr: list = None,
                                   aperture_diameter_arcsec: Union[float, list] = [3, 5, 7, 10, 15],
                                   aperture_diameter_seeing: Union[float, list] = [2.5, 3.5],
                                   annulus_width_arcsec: Union[float, list] = None,
                                   unit: str = 'coord',
                                   target_bkg: Background = None,
                                   target_bkgrms: Errormap = None,
                                   target_mask: Mask = None,
                                   
                                   save: bool = True,
                                   verbose: bool = True,
                                   visualize: bool = True,
                                   save_fig: bool = False,
                                   annulus_errors: bool = True,
                                   n_empty_apertures: int = None,
                                   host_img = None):
        '''
        Perform forced photometry on the target image.
        
        Parameters
        ----------
        x_arr : list
            The x-coordinates of the sources.
        y_arr : list
            The y-coordinates of the sources.
        aperture_diameter_arcsec : Union[float, list]
            The aperture diameter in arcseconds.
        aperture_diameter_seeing : Union[float, list]
            The aperture diameter in seeing units.
        annulus_width_arcsec : Union[float, list]
            Local background annulus: added to the inner diameter (largest aperture + 1.5 seeing) for the outer one.
        unit : str
            The unit of the coordinates.
        target_bkg : Background
            The background to subtract from the target image.
        target_bkgrms : Errormap
            The background RMS to use for the photometry.
        target_mask : Mask
            The mask to use for the photometry.
        save : bool
            Whether to save the photometry catalog.
        verbose : bool
            Whether to print verbose output.
        visualize : bool
            Whether to visualize the photometry.
        save_fig : bool
            Whether to save the photometry figure.
        annulus_errors : bool
            With an annulus, False uses it only for the background level (errors and upper limits from bkgrms).
        n_empty_apertures : int
            None: off. N: scale SKYSIG/UL/FLUXERR background part by the noise measured in N random empty apertures.
        host_img : ScienceImage or ReferenceImage
            None: off. Add the Poisson noise of this image's aperture flux (e.g. the convolved reference of a
            difference image) to FLUXERR/MAGERR. See AperturePhotometry.circular_photometry.

        Returns
        -------
        result : Catalog
            The photometry catalog.
        '''

        from ezphot.methods import AperturePhotometry
        aperturephotometry = AperturePhotometry()
        result = aperturephotometry.circular_photometry(
            target_img = self,
            target_bkg = target_bkg,
            target_bkgrms = target_bkgrms,
            target_mask = target_mask,
            x_arr = x_arr,
            y_arr = y_arr,
            aperture_diameter_arcsec = aperture_diameter_arcsec,
            aperture_diameter_seeing = aperture_diameter_seeing,
            annulus_width_arcsec = annulus_width_arcsec,
            unit = unit,
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig,
            annulus_errors = annulus_errors,
            n_empty_apertures = n_empty_apertures,
            host_img = host_img)
        return result
        
    def photometry_forced_elliptical(self,
                                     x_arr: list = None,
                                     y_arr: list = None,
                                     sma_arr: list = None,
                                     smi_arr: list = None,
                                     theta_arr: list = None,
                                     unit: str = 'pixel',
                                     annulus_ratio: float = None,
                                     target_bkg: Background = None,
                                     target_bkgrms: Errormap = None,
                                     target_mask: Mask = None,
                                     
                                     save: bool = True,
                                     verbose: bool = True,
                                     visualize: bool = True,
                                     save_fig: bool = False):
        '''
        Perform forced photometry on the target image.
        
        Parameters
        ----------
        x_arr : list
            The x-coordinates of the sources.
        y_arr : list
            The y-coordinates of the sources.
        sma_arr : list
            The semi-major axis of the sources.
        smi_arr : list
            The semi-minor axis of the sources.
        theta_arr : list
            The position angle of the sources.
        unit : str
            The unit of the coordinates.
        annulus_ratio : float
            Elliptical annulus from the aperture ellipse (inner) to the aperture scaled by annulus_ratio (outer);
            sky = its 5-sigma-clipped mean. See AperturePhotometry.elliptical_photometry.
        target_bkg : Background
            The background to subtract from the target image.
        target_bkgrms : Errormap
            The background RMS to use for the photometry.
        target_mask : Mask
            The mask to use for the photometry.
        save : bool
            Whether to save the photometry catalog.
        verbose : bool
            Whether to print verbose output.
        visualize : bool
            Whether to visualize the photometry.
        save_fig : bool
            Whether to save the photometry figure.

        Returns
        -------
        result : Catalog
            The photometry catalog.
        '''
        
        from ezphot.methods import AperturePhotometry
        aperturephotometry = AperturePhotometry()
        result = aperturephotometry.elliptical_photometry(
            target_img = self,
            target_bkg = target_bkg,
            target_bkgrms = target_bkgrms,
            target_mask = target_mask,
            x_arr = x_arr,
            y_arr = y_arr,
            sma_arr = sma_arr,
            smi_arr = smi_arr,
            theta_arr = theta_arr,
            unit = unit,
            annulus_ratio = annulus_ratio,
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig)
        return result
        
    def photometric_calibration(self, 
                                target_catalog,
                                catalog_type: str = 'GAIAXP',
                                catalog_version: str = 'v1',
                                max_distance_second: float = 2.5,
                                min_number_of_sources: int = 10,
                                calculate_color_terms: bool = True,
                                calculate_mag_terms: bool = True,
                                
                                # Selection parameters
                                mag_lower: float = 12,
                                mag_upper: float = 16,
                                snr_lower: float = 10,
                                snr_upper: float = 150,
                                dynamic_mag_range: bool = False,
                                classstar_lower: float = 0.8,
                                elongation_upper: float = 1.7,
                                elongation_sigma: float = 5,
                                fwhm_lower_arcsec: float = 1,
                                fwhm_upper_arcsec: float = 10,
                                fwhm_sigma: float = 5,
                                flag_upper: int = 1,
                                maskflag_upper: int = 1,
                                ra_deg: float = None,
                                dec_deg: float = None,
                                radius_arcsec: float = 1500,  
                                inner_fraction: float = 0.7, # Fraction of the images
                                isolation_radius_arcsec: float = 10.0,
                                
                                magnitude_key: str = 'MAG_APER_3',
                                magnitudeerr_key: str = 'MAGERR_APER_3',
                                fwhm_key: str = 'FWHM_WORLD',
                                ra_key: str = 'X_WORLD',
                                dec_key: str = 'Y_WORLD',
                                classstar_key: str = 'CLASS_STAR',
                                elongation_key: str = 'ELONGATION',
                                flag_key: str = 'FLAGS',
                                maskflag_key: str = 'IMAFLAGS_ISO',

                                # Other parameters
                                update_header: bool = True,
                                save: bool = True,
                                verbose: bool = True,
                                visualize: bool = True,
                                save_fig: bool = False,
                                save_refcat: bool = True,
                                save_image: bool = True,
                                zp_map: str = 'plane+r2+r4',
                                zp_map_min_stars: int = 30,
                                strict: bool = True,   # too few reference stars -> InsufficientReferenceStarsError
                                # UL3SKY/UL5SKY from the measured noise of empty apertures (n_empty_apertures None: off)
                                target_bkg: Union[Background, float, int] = None,
                                target_srcmask: Mask = None,
                                target_ivpmask: Mask = None,
                                n_empty_apertures: int = 3000
                                ):
        
        from ezphot.methods import PhotometricCalibration
        from ezphot.dataobjects import Catalog
        if not isinstance(target_catalog, Catalog):
            raise ValueError("target_catalog must be a Catalog object.")
        photometriccalibration = PhotometricCalibration()
    
        result = photometriccalibration.photometric_calibration(
            target_img = self,
            target_catalog = target_catalog,
            catalog_type = catalog_type,
            catalog_version = catalog_version,
            max_distance_second = max_distance_second,
            min_number_of_sources = min_number_of_sources,
            calculate_color_terms = calculate_color_terms,
            calculate_mag_terms = calculate_mag_terms,
            mag_lower = mag_lower,
            mag_upper = mag_upper,
            snr_lower = snr_lower,
            snr_upper = snr_upper,
            dynamic_mag_range = dynamic_mag_range,
            classstar_lower = classstar_lower,
            elongation_upper = elongation_upper,
            elongation_sigma = elongation_sigma,
            fwhm_lower_arcsec = fwhm_lower_arcsec,
            fwhm_upper_arcsec = fwhm_upper_arcsec,
            fwhm_sigma = fwhm_sigma,
            flag_upper = flag_upper,
            maskflag_upper = maskflag_upper,
            ra_deg = ra_deg,
            dec_deg = dec_deg,
            radius_arcsec = radius_arcsec,
            inner_fraction = inner_fraction,
            isolation_radius_arcsec = isolation_radius_arcsec,
            magnitude_key = magnitude_key,
            magnitudeerr_key = magnitudeerr_key,
            fwhm_key = fwhm_key,
            ra_key = ra_key,
            dec_key = dec_key,
            classstar_key = classstar_key,
            elongation_key = elongation_key,
            flag_key = flag_key,
            maskflag_key = maskflag_key,
            update_header = update_header,
            save = save,
            verbose = verbose,
            visualize = visualize,
            save_fig = save_fig,
            save_refcat = save_refcat,
            save_image = save_image,
            zp_map = zp_map,
            zp_map_min_stars = zp_map_min_stars,
            strict = strict,
            target_bkg = target_bkg,
            target_srcmask = target_srcmask,
            target_ivpmask = target_ivpmask,
            n_empty_apertures = n_empty_apertures)
        
        return result
    
    def apply_color_terms(self,
                          target_catalog,
                          comparison_catalog = None,
                          magkey_suffix: Union[str, List[str]] = 'MAGSKY_',
                          max_distance_arcsec: float = 2.5,
                          verbose: bool = True,
                          save: bool = True):
        from ezphot.methods import PhotometricCalibration
        from ezphot.dataobjects import Catalog
        if not isinstance(target_catalog, Catalog):
            raise ValueError("target_catalog must be a Catalog object.")
        if comparison_catalog is not None and not isinstance(comparison_catalog, Catalog):
            raise ValueError("comparison_catalog must be a Catalog object.")
        photometriccalibration = PhotometricCalibration()
        target_catalog = photometriccalibration.apply_color_terms(target_img = self, 
                                                                  target_catalog = target_catalog, 
                                                                  comparison_catalog = comparison_catalog,
                                                                  magkey_suffix = magkey_suffix,
                                                                  max_distance_arcsec = max_distance_arcsec,
                                                                  verbose = verbose, 
                                                                  save = save)
        return target_catalog
    
    def apply_mag_terms(self,
                        target_catalog,
                        magkey_suffix: Union[str, List[str]] = 'MAGSKY_',
                        verbose: bool = True,
                        save: bool = True):
        from ezphot.methods import PhotometricCalibration
        from ezphot.dataobjects import Catalog
        if not isinstance(target_catalog, Catalog):
            raise ValueError("target_catalog must be a Catalog object.")
        photometriccalibration = PhotometricCalibration()
        target_catalog = photometriccalibration.apply_mag_terms(target_img = self, 
                                                                target_catalog = target_catalog, 
                                                                verbose = verbose, 
                                                                save = save)
        return target_catalog
    
    def apply_zp(self,
                 target_catalog,
                 verbose: bool = True,
                 save: bool = True):
        from ezphot.methods import PhotometricCalibration
        from ezphot.dataobjects import Catalog
        if not isinstance(target_catalog, Catalog):
            raise ValueError("target_catalog must be a Catalog object.")
        photometriccalibration = PhotometricCalibration()
        target_catalog = photometriccalibration.apply_zp(target_img = self, 
                                                         target_catalog = target_catalog,
                                                         verbose = verbose, 
                                                         save = save)
        return target_catalog

    def reproject(self, 
                  target_errormap: Optional[Errormap] = None,
                  swarp_params: Optional[dict] = None,
                  resample_type: str = 'LANCZOS3',
                  center_ra: Optional[float] = None,
                  center_dec: Optional[float] = None,
                  x_size: Optional[int] = None,
                  y_size: Optional[int] = None,
                  pixelscale: Optional[float] = None,
                  keep_header_keys: Optional[List[str]] = None,
                  verbose: bool = True,
                  overwrite: bool = False,
                  save: bool = True,
                  return_ivpmask: bool = False,
                  fill_zero_tonan: bool = True,
                  weight0_tonan: bool = True):
        """
        Reproject the image with SWarp.
        
        Parameters
        ----------
        target_errormap : Errormap
            The error map to use for the reproject.
        swarp_params : dict
            The parameters for SWarp.
        resample_type : str
            The type of resampling for SWarp.
        center_ra : float
            The center RA for SWarp.
        center_dec : float
            The center Dec for SWarp.
        x_size : int
            The size of the image in the x direction for SWarp.
        y_size : int
            The size of the image in the y direction for SWarp.
        pixelscale : float
            The pixel scale for SWarp.
        keep_header_keys : List[str]
            The keys to keep in the header.
        verbose : bool
            Whether to print verbose output.
        overwrite : bool
            Whether to overwrite the existing reprojected image.
        save : bool
            Whether to save the reprojected image.
        return_ivpmask : bool
            Whether to return the invalid pixel mask.
        fill_zero_tonan : bool
            Whether to fill the zero to nan (exact 0 pixels of 3x3 or larger all-zero blocks, in input copies;
            Reproject.reproject).
        weight0_tonan : bool
            NaN where the SWarp output weight is <= 0 or not finite (Reproject.reproject).
        """
        from ezphot.methods import Reproject
        reproject = Reproject()
        result = reproject.reproject(
            target_img = self,
            target_errormap = target_errormap,
            swarp_params = swarp_params,
            resample_type = resample_type,
            center_ra = center_ra,
            center_dec = center_dec,
            x_size = x_size,
            y_size = y_size,
            pixelscale = pixelscale,
            keep_header_keys = keep_header_keys,
            verbose = verbose,
            overwrite = overwrite,
            save = save,
            return_ivpmask = return_ivpmask,
            fill_zero_tonan = fill_zero_tonan,
            weight0_tonan = weight0_tonan)
        return result
    
    def DIA(self,
            reference_img: "ReferenceImage" = None,
            target_bkg: Background = None,
            
            # Photometry configuration
            detection_sigma: float = 1.5,
            aperture_diameter_arcsec: List[float] = [3, 5, 7, 10, 15],   # science apertures: index k = header ZP_APER_k
            aperture_diameter_seeing: List[float] = [2.5, 3.5],
            kron_factor: float = 1.5,
            catalog_type: str = 'GAIAXP',
            
            # DIA configuration
            reject_variable_sources: bool = False,
            negative_detection: bool = True,
            reverse_subtraction: bool = False,            
            save_transient_figure: bool = True,
            save_candidate_figure: bool = True,
            show_transient_numbers: int = 100,
            show_candidate_numbers: int = 100,
            # HOTPANTS parameters
            convim: str = 't',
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
            
            # Other parameters
            save: bool = True,
            verbose: bool = True,
            visualize: bool = False,
            # Positions (ra, dec in deg) kept out of the hotpants stamps, radius in arcsec (Subtract.find_transients)
            exclude_coords: list = None,
            exclude_radius_arcsec: float = 10.0
            ):
        
        from ezphot.methods import Subtract
        if reference_img is None:
            reference_result = self.get_referenceframe(verbose = verbose)
            if reference_result is None:
                raise RuntimeError("No reference image found.")            
            reference_img = reference_result[0]
        
        reference_img = np.atleast_1d(reference_img)
        
        subtract = Subtract()
        result = subtract.find_transients(
            target_img = self,
            reference_imglist = reference_img,
            target_bkg = target_bkg,
            detection_sigma = detection_sigma,
            aperture_diameter_arcsec = aperture_diameter_arcsec,
            aperture_diameter_seeing = aperture_diameter_seeing,
            kron_factor = kron_factor,
            catalog_type = catalog_type,
            reject_variable_sources = reject_variable_sources,
            negative_detection = negative_detection,
            reverse_subtraction = reverse_subtraction,
            save_transient_figure = save_transient_figure,
            save_candidate_figure = save_candidate_figure,
            show_transient_numbers = show_transient_numbers,
            show_candidate_numbers = show_candidate_numbers,
            convim = convim,
            normim = normim,
            tu = tu,
            tl = tl,
            iu = iu,
            il = il,
            nrx = nrx,
            nry = nry,
            nsx = nsx,
            nsy = nsy,
            ko = ko,
            bgo = bgo,
            r = r,
            save = save,
            verbose = verbose,
            visualize = visualize,
            exclude_coords = exclude_coords,
            exclude_radius_arcsec = exclude_radius_arcsec,
        )
        return result
