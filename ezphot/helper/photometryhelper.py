# %%
# Standard library
import os
import sys
import re
import shutil
import inspect
import warnings
import subprocess
import signal
import functools
from datetime import datetime
from pathlib import Path
from typing import List, Union, Optional, Tuple
import uuid
import tempfile


# External libraries
import numpy as np
from pympler import asizeof

# Astropy
import astropy.units as u
import astropy.io.fits as fits
from astropy.io.fits import Header
from astropy.io import ascii
from astropy.time import Time
from astropy.table import Table, Row
from astropy.coordinates import SkyCoord
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.convolution import convolve, Gaussian2DKernel
# Custom config
from ezphot.configuration import Configuration
from ezphot.error import ExternalToolError

# Suppress all warnings
warnings.filterwarnings('ignore')


class TimeoutError(Exception):
    pass

class ActionFailedError(Exception):
    pass

def timeout(seconds=10, error_message="Function call timed out"):
    def decorator(func):
        def _handle_timeout(signum, frame):
            raise TimeoutError(error_message)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Set the timeout signal
            signal.signal(signal.SIGALRM, _handle_timeout)
            signal.alarm(seconds)
            try:
                result = func(*args, **kwargs)
            finally:
                # Disable the alarm after the function completes
                signal.alarm(0)
            return result
        return wrapper
    return decorator

class PhotometryHelper(Configuration):

    def __init__(self):
        super().__init__()
        
    @property
    def configpath(self):
        return Path(self.path_config)
    
    @property
    def scamppath(self):
        return Path(self.config['SCAMP_DIR'])
    
    @property  
    def swarppath(self):
        return Path(self.config['SWARP_DIR'])
    
    @property
    def sexpath(self):
        return Path(self.config['SEX_DIR'])
    
    @property
    def psfexpath(self):
        return Path(self.config['PSFEX_DIR'])
        
    def __repr__(self):
        cls = self.__class__
        methods = [
            f'{cls.__name__}.{name}()\n'
            for name, method in inspect.getmembers(cls, predicate=inspect.isfunction)
            if not name.startswith('_') and method.__qualname__.startswith(cls.__name__)
        ]
        return '[Methods]\n' + ''.join(methods)

    def print(self,
              message: str,
              enabled: bool = False,
              width: int = None,
              fill: str = "="):
        """
        Conditional formatted print function.

        Parameters
        ----------
        message : str
            Text to print.
        enabled : bool, optional
            If True, print the message. If False, do nothing.
        width : int, optional
            If given, pad or frame the message to a fixed width.
        fill : str, optional
            Character used to fill space when width is specified.
        """
        if not enabled:
            return

        if width is not None:
            message = f" {message} "
            message = message.center(width, fill)

        print(message)
        
    # Load information
    def load_fits(self,
                  target_img: Union[str, Path, np.ndarray]):
        if isinstance(target_img, (str, Path)):
            target_img = Path(target_img)
            with fits.open(target_img) as hdul:
                target_data = hdul[0].data
                target_header = hdul[0].header
            return target_data, target_header
        elif isinstance(target_img, np.ndarray):
            target_data = target_img
            return target_data, None
        else:
            raise TypeError("target_img must be a Path, string, or NumPy array.")
    
    def get_imginfo(self, 
                    filelist: Union[List[str], List[Path]],
                    pattern: Optional[str] = '*.fits',
                    keywords: Optional[List[str]] = None,
                    normalize_key: bool = True,
                    verbose: bool = True) -> Table:
        """
        Collects FITS image metadata from all given files.

        Parameters
        ----------
        1. filelist : (list) List of FITS file paths.
        2. normalize_key : (bool) If True, normalize FITS header keywords based on required_key_variants.

        Returns
        -------
        1. all_coll : astropy.table.Table
                    Combined metadata from all FITS files.

        Notes
        -----
        - Ensures consistency in string formatting for table columns.
        - Normalizes keywords if `normalize_key=True`.
        - Handles missing FITS files gracefully.
        """
        from astropy.table import Table, vstack
        from ccdproc import ImageFileCollection
        import os
        filelist = list(Path(file) for file in filelist)

        # Get unique parent directories
        directories = list(set(file.parent for file in filelist))
        
        # Initialize an empty table
        all_coll = Table()

        # Iterate through directories and collect FITS file metadata
        for directory in directories:
            coll = ImageFileCollection(location=directory, glob_include= pattern)
            if len(coll.files) > 0:
                self.print(f"Loaded {len(coll.files)} FITS files from {directory}", verbose)

                # Get metadata table
                summary = coll.summary.copy() if keywords is None else coll.summary[keywords]

                # Convert "file" column to absolute paths
                summary['file'] = [directory / f for f in summary['file']]

                if normalize_key:
                    # Normalize header keys
                    new_column_names = {}
                    seen_keys = set()
                    for colname in summary.colnames:
                        normalized_key = self.normalize_required_keys(colname)
                        if normalized_key:
                            #if normalized_key in seen_keys:
                            #    normalized_key += f"_{colname}"  # Append original name to avoid collision
                            seen_keys.add(normalized_key)
                            new_column_names[colname] = normalized_key

                    # Rename columns to normalized keys
                    new_column_names = {key: value for key, value in new_column_names.items() if value not in summary.colnames}
                    summary.rename_columns(list(new_column_names.keys()), list(new_column_names.values()))

                    # Keep only valid normalized keys
                    valid_keys = set(self.required_key_variants.keys()) | {'file'}
                    summary = summary[[col for col in summary.colnames if col in valid_keys]]

                # Ensure string consistency in table columns
                for colname in summary.colnames:
                    col_dtype = summary[colname].dtype
                    if col_dtype.kind in ('O', 'U', 'S'):  # Object, Unicode, or String types
                        summary[colname] = summary[colname].astype(str)
                    elif col_dtype.kind in ('i', 'f'):  # Integer or Float types
                        summary[colname] = summary[colname].astype(str)  # Convert to string for consistency
                        summary[colname].fill_value = ''  # Ensure NaN values are handled

                # Stack tables
                all_coll = vstack([all_coll, summary], metadata_conflicts='silent') if len(all_coll) else summary

            else:
                self.print(f"Warning: No FITS files found in {directory}", verbose)

        # Filter to ensure only filelist rows are returned
        filelist_inputted = filelist
        filelist_queried = np.array([Path(f) for f in all_coll['file']])
        all_coll = all_coll[np.isin(filelist_queried, filelist_inputted)]

        # Sort the final result to match the original filelist order
        file_order = {str(f): i for i, f in enumerate(filelist)}
        sort_idx = np.argsort([file_order.get(f, float('inf')) for f in all_coll['file']])
        all_coll = all_coll[sort_idx]

        # Check final count of combined FITS files
        self.print(f"Total FITS files combined: {len(all_coll)}", verbose)
        return all_coll
    
    def normalize_required_keys(self, key: str):
        # Iterate through the dictionary to find a match
        for canonical_key, variants in self.required_key_variants.items():
            if key.lower() in variants:
                return canonical_key
        return None
    
    @property
    def required_key_variants(self):
        # Define key variants, if a word is duplicated in the same variant, posit the word with the highest priority first
        required_key_variants_lower = {
            'altitude': ['alt', 'altitude'],
            'azimuth': ['az', 'azimuth'],
            'gain': ['gain'],
            'ccd-temp': ['ccdtemp', 'ccd-temp'],
            'filter': ['filter', 'filtname', 'band'],
            'imgtype': ['imgtype', 'imagetyp', 'imgtyp'],
            'exptime': ['exptime', 'exposure'],
            'obsdate': ['date-obs', 'obsdate', 'utcdate'],
            'locdate': ['date-loc', 'date-ltc', 'locdate', 'ltcdate'],
            'jd' : ['jd'],
            'mjd' : ['mjd'],
            'telescop' : ['telescop', 'telname'],
            'binning': ['binning', 'xbinning'],
            'object': ['object', 'objname', 'target', 'tarname'],
            'objctid': ['objctid', 'objid', 'id'],
            'obsmode': ['obsmode', 'mode'],
            'specmode': ['specmode'],
            'ntelescop': ['ntelescop', 'ntel'],
            'note': ['note'],
        }
        # Sort each list in the dictionary by string length (descending order)
        sorted_required_key_variants = {
            key: sorted(variants, key=len, reverse=True)
            for key, variants in required_key_variants_lower.items()
        }
        return sorted_required_key_variants
    
    def get_sexconfigpath(self, 
                          telescope: str,
                          ccd: Optional[str] = None,
                          binning: int = 1,
                          readoutmode: Optional[str] = None,
                          for_scamp: bool = False,
                          for_psfex: bool = False) -> Path:

        file_key = f'{telescope.upper()}'
        if ccd:
            file_key += f'_{ccd.upper()}'
        if readoutmode:
            file_key += f'_{readoutmode.upper()}'
        if binning:
            file_key += f'_{binning}x{binning}'
        if for_scamp:
            file_key += '.scamp'
        if for_psfex:
            file_key += '.psfex'
        file_key += '.sexconfig'
        file_path = self.configpath / 'sextractor' / file_key
        if file_path.exists():
            return file_path
        else:
            raise FileNotFoundError(f'{file_key} not found: {file_path}')

    def get_scampconfigpath(self) -> Path:
        file_path = self.configpath / 'scamp' / 'default.scampconfig'
        if file_path.exists():
            return file_path
        else:
            raise FileNotFoundError(f'default.scampconfig not found :{file_path}')
    
    def get_psfexconfigpath(self) -> Path:
        file_path = self.configpath / 'psfex' / 'default.psfexconfig'
        if file_path.exists():
            return file_path
        else:
            raise FileNotFoundError(f'default.psfexconfig not found :{file_path}')

    def get_swarpconfigpath(self,
                            telescope: str,
                            ccd: Optional[str] = None,
                            binning: int = 1,
                            readoutmode: Optional[str] = None) -> Path:
        file_key = f'{telescope.upper()}'
        if ccd:
            file_key += f'_{ccd.upper()}'
        if readoutmode:
            file_key += f'_{readoutmode.upper()}'
        if binning:
            file_key += f'_{binning}x{binning}'
        file_key += '.swarpconfig'
        file_path = self.configpath / 'swarp' / file_key
        if file_path.exists():
            return file_path
        else:
            raise FileNotFoundError(f'{file_key} not found :{file_path}')


    def merge_header(self, 
                    new_header, 
                    original_header, 
                    include_keys=['*'], 
                    exclude_keys=['PV*']):
        """
        Merge original header metadata into a new header, preserving WCS from the new header.

        Parameters
        ----------
        new_header : astropy.io.fits.Header
            Header from the reprojected (SWarped) image (valid WCS).
        original_header : astropy.io.fits.Header
            Original image header with instrument metadata.
        include_keys : list of str, optional
            List of keys to include from the original header. Wildcards like '*' are supported.
            Default is ['*'] (include all).
        exclude_keys : list of str, optional
            List of keys to exclude from the original header. Wildcards like '*' are supported.
            Default is [''] (exclude none).

        Returns
        -------
        merged_header : astropy.io.fits.Header
        """
        from astropy.wcs import WCS
        from fnmatch import fnmatch

        # WCS keywords to preserve from reprojected header
        wcs_keys = WCS(new_header).to_header(relax=True).keys()

        # Start from a copy of new_header (with valid WCS)
        merged_header = new_header.copy()

        # Check if a key should be included
        def should_include(key):
            return (any(fnmatch(key, pattern) for pattern in include_keys) and
                    not any(fnmatch(key, pattern) for pattern in exclude_keys))

        # Add non-WCS original keywords
        for key, val in original_header.items():
            if (key not in wcs_keys and key not in merged_header and should_include(key)):
                if original_header[key] is not None:
                    merged_header[key] = val

        return merged_header
    

    def estimate_telinfo(self, 
                         path: Union[str, Path],
                         header: Optional[Header] = None):
        """
        Estimate telescope information from file path and header using YAML configuration.
        
        Parameters
        ----------
        path : str or Path
            Path to the FITS file
        header : astropy.io.fits.Header
            FITS header of the image

        Returns
        -------
        telinfo : astropy.table.Row
            Telescope information row from the observatory database
        """
        import yaml
        
        path = Path(path)
        path_str = str(path)
        if path.exists():
            if header is None:
                header = fits.getheader(path)
        else:
            raise FileNotFoundError(f"File not found: {path}")
        
        # Load YAML configuration
        yaml_path = self.configpath / 'common' / 'observatory_info_hint.yaml'
        if not yaml_path.exists():
            raise FileNotFoundError(f"Observatory info hint file not found: {yaml_path}")
            
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Find matching telescope by path or header keywords
        telescope = None
        for tel_name, tel_config in config.items():
            match_config = tel_config.get('match', {})
            matched = False

            if 'path_contains' in match_config:
                if any(keyword in path_str for keyword in match_config['path_contains']):
                    matched = True

            if not matched and 'header' in match_config:
                header_match = True
                for hdr_key, expected in match_config['header'].items():
                    if hdr_key not in header:
                        header_match = False
                        break
                    actual = str(header[hdr_key]).strip()
                    if isinstance(expected, list):
                        try:
                            actual_float = float(actual)
                            if len(expected) == 2:
                                if not (float(expected[0]) <= actual_float <= float(expected[1])):
                                    header_match = False
                                    break
                            else:
                                if actual not in [str(v) for v in expected]:
                                    header_match = False
                                    break
                        except (ValueError, TypeError):
                            header_match = False
                            break
                    else:
                        if actual != str(expected).strip():
                            header_match = False
                            break
                if header_match:
                    matched = True

            if matched:
                telescope = tel_name
                break
        
        if telescope is None:
            raise NotImplementedError(f"WARNING: Telescope information is not found in the configuration. "
                                    f"Please provide telinfo manually or update observatory_info_hint.yaml.")
        
        # Determine CCD
        ccd_config = config[telescope].get('ccd', {})
        if ccd_config == 'None':
            ccd_config = None
        ccd = None
        
        # If ccd is a string (single CCD), return it
        if isinstance(ccd_config, str):
            ccd = ccd_config
        else:
            # If ccd is a dict, find matching CCD
            for ccd_name, ccd_info in ccd_config.items():
                match_config = ccd_info.get('match', {})
                match_found = True
                
                # Check path contains
                if 'path_contains' in match_config:
                    if not any(keyword in path_str for keyword in match_config['path_contains']):
                        match_found = False
                
                # Check header criteria
                if match_found and 'header' in match_config:
                    for key, expected_value in match_config['header'].items():
                        if key not in header:
                            match_found = False
                            break
                        
                        actual_value = str(header[key])
                        # Evaluate condition
                        if isinstance(expected_value, list):
                            # Range check: [min, max]
                            try:
                                actual_float = float(actual_value)
                                if len(expected_value) == 2:
                                    min_val, max_val = expected_value
                                    if not (float(min_val) <= actual_float <= float(max_val)):
                                        match_found = False
                                        break
                                else:
                                    # If list has more than 2 elements, check if actual value is in the list
                                    if actual_value not in [str(v) for v in expected_value]:
                                        match_found = False
                                        break
                            except ValueError:
                                match_found = False
                                break
                        else:
                            # Direct equality comparison
                            expected_value_str = str(expected_value)
                            if actual_value != expected_value_str:
                                match_found = False
                                break
                
                if match_found:
                    ccd = ccd_name
                    break
            
            # Default fallback
            if ccd is None and ccd_config:
                ccd = list(ccd_config.keys())[0]
        
        # Determine binning
        binning_config = config[telescope].get('binning', {})
        if binning_config == 'None':
            binning_config = None
        binning = 1
        
        # If binning is an integer (single binning), return it
        if isinstance(binning_config, int):
            binning = binning_config
        else:
            # If binning is a dict, find matching binning
            for binning_value, binning_info in binning_config.items():
                match_config = binning_info.get('match', {})
                match_found = True
                
                # Check path contains
                if 'path_contains' in match_config:
                    if not any(keyword in path_str for keyword in match_config['path_contains']):
                        match_found = False
                
                # Check header criteria
                if match_found and 'header' in match_config:
                    for key, expected_value in match_config['header'].items():
                        if key not in header:
                            match_found = False
                            break
                        
                        actual_value = str(header[key])
                        # Evaluate condition
                        if isinstance(expected_value, list):
                            # Range check: [min, max]
                            try:
                                actual_float = float(actual_value)
                                if len(expected_value) == 2:
                                    min_val, max_val = expected_value
                                    if not (float(min_val) <= actual_float <= float(max_val)):
                                        match_found = False
                                        break
                                else:
                                    # If list has more than 2 elements, check if actual value is in the list
                                    if actual_value not in [str(v) for v in expected_value]:
                                        match_found = False
                                        break
                            except ValueError:
                                match_found = False
                                break
                        else:
                            # Direct equality comparison
                            expected_value_str = str(expected_value)
                            if actual_value != expected_value_str:
                                match_found = False
                                break
                
                if match_found:
                    binning = int(binning_value)
                    break
        
        # Determine readout mode
        readoutmode_config = config[telescope].get('readoutmode', {})
        if readoutmode_config == 'None':
            readoutmode_config = None
        readoutmode = None
        
        # If readoutmode is None or a string (single mode), return it
        if readoutmode_config is None or isinstance(readoutmode_config, str):
            readoutmode = readoutmode_config
        else:
            # If readoutmode is a dict, find matching mode
            for mode_name, mode_info in readoutmode_config.items():
                match_config = mode_info.get('match', {})
                match_found = True
                
                # Check header criteria
                if 'header' in match_config:
                    for key, expected_value in match_config['header'].items():
                        if key not in header:
                            match_found = False
                            break
                        
                        actual_value =  str(header[key]).strip()
                        # Evaluate condition
                        if isinstance(expected_value, list):
                            # Range check: [min, max]
                            try:
                                actual_float = float(actual_value)
                                if len(expected_value) == 2:
                                    min_val, max_val = expected_value
                                    if not (float(min_val) <= actual_float <= float(max_val)):
                                        match_found = False
                                        break
                                else:
                                    # If list has more than 2 elements, check if actual value is in the list
                                    if actual_value not in [str(v) for v in expected_value]:
                                        match_found = False
                                        break
                            except ValueError:
                                match_found = False
                                break
                        else:
                            # Direct equality comparison
                            expected_value_str = str(expected_value).strip()
                            if actual_value != expected_value_str:
                                match_found = False
                                break
                
                if match_found:
                    readoutmode = mode_name
                    break
        
        # Get telescope info from database
        telinfo = self.get_telinfo(telescope=telescope, ccd=ccd, readoutmode=readoutmode, binning=binning)
        return telinfo

    def get_telinfo(self,
                    telescope: Optional[str] = None, 
                    ccd: Optional[str] = None, 
                    readoutmode: Optional[str] = None, 
                    binning: Optional[int] = None, 
                    obsinfo_file: Optional[Union[str, Path]] = None) -> Row:
        """
        Retrieves telescope and CCD information from an observatory information file.

        Parameters
        ----------
        telescope : str, optional
            Name of the telescope.
        ccd : str, optional
            CCD name.
        readoutmode : str, optional
            Readout mode [High, Merge, Low].
        binning : int, optional
            Binning factor.
        obsinfo_file : str or Path, optional
            Path to the observatory information file.

        Returns
        -------
        obsinfo : astropy.table.Row
            Matched observatory/CCD information.

        Raises
        ------
        AttributeError
            If no matching telescope/CCD is found.
        """

        # Load observatory info file
        if obsinfo_file is None:
            obsinfo_file = self.config['OBSERVATORY_TELESCOPEINFO']

        all_obsinfo = ascii.read(obsinfo_file, format='fixed_width')

        def filter_by_column(data, column, value):
            """Filters a table by a specific column value."""
            if value is None or column not in data.colnames:
                return data
            return data[data[column] == value]

        def prompt_choice(options, message):
            """Prompts user to select from multiple options if interactive."""
            try:
                if not options:
                    raise AttributeError(f"No available options for {message}.")
                options = set(options)
                print(f"{message}: {options}")
                if not (sys.stdin is not None and sys.stdin.isatty()) and 'ipykernel' not in sys.modules:
                    return None   # non-interactive (not a terminal or Jupyter): do not block on input()
                return input("Enter choice: ").strip()
            except Exception as e:
                return None

        # Select telescope if not provided
        if telescope is None:
            telescope = prompt_choice(all_obsinfo['telescope'], "Choose the Telescope")

        # Validate telescope existence
        if telescope not in all_obsinfo['telescope']:
            raise AttributeError(f"Telescope {telescope} information not found. Available: {set(all_obsinfo['telescope'])}")

        # Filter for the selected telescope
        obs_info = filter_by_column(all_obsinfo, 'telescope', telescope)
        if len(obs_info) == 0:
            raise AttributeError(f"No data found for telescope: {telescope}")

        # Select CCD if not provided and multiple options exist
        if ccd is None and len(obs_info['ccd']) > 1:
            ccd = prompt_choice(obs_info['ccd'], "Multiple CCDs found. Choose one")
        obs_info = filter_by_column(obs_info, 'ccd', ccd)

        # Select readout mode if not provided and multiple options exist
        if readoutmode is None and len(obs_info['readoutmode']) > 1:
            readoutmode = prompt_choice(obs_info['readoutmode'], "Multiple modes found. Choose one")
        obs_info = filter_by_column(obs_info, 'readoutmode', readoutmode)

        # Select binning if not provided and multiple options exist
        if 'binning' in obs_info.colnames and binning is None and len(set(obs_info['binning'])) > 1:
            binning = prompt_choice(obs_info['binning'], "Multiple binning values found. Choose one")
        if binning is not None:
            obs_info = filter_by_column(obs_info, 'binning', int(binning))

        if len(obs_info) == 1:
            return obs_info[0]
        elif len(obs_info) == 0:
            raise AttributeError(
                f"No matching info for telescope={telescope}, ccd={ccd}, "
                f"readoutmode={readoutmode}, binning={binning} in {obsinfo_file}."
                f"\nRun helper.register_telinfo() to register the telescope information."
            )

        raise AttributeError(f"Multiple matches for {telescope}/{ccd}. Available: {obs_info}")
        
    def register_telinfo(self):
        """Interactively register a new telescope."""

        class RegistrationCancelled(Exception):
            pass
        proceed = input('Press y/n to resiter telescope information ')
        if proceed.lower() not in ['y', 'yes']:
            return None

        print("================ Current registered telinfos ================")
        telinfo_all = ascii.read(
            self.config["OBSERVATORY_TELESCOPEINFO"],
            format="fixed_width",
        )

        from IPython.display import display
        display(telinfo_all.to_pandas())

        print("============================================================\n\n")
        print("Press Enter to use the default value.")
        print("Enter 'esc', 'q', or 'quit' to cancel registration.\n")

        def prompt_field(name, default, required, dtype):
            req = "*" if required else " "

            if default is not None:
                prompt_str = f"  {req} {name:<14s} [default: {default}]: "
            else:
                prompt_str = f"  {req} {name:<14s}: "

            while True:
                try:
                    raw = input(prompt_str).strip()
                except (KeyboardInterrupt, EOFError):
                    raise RegistrationCancelled

                if raw.lower() in {"esc", "escape", "q", "quit", "cancel"}:
                    raise RegistrationCancelled
                
                if (required is False) and (raw.lower() == ""):
                    return None

                try:
                    return dtype(raw)
                except (ValueError, TypeError):
                    print(f"    → Invalid input. Expected {dtype.__name__}.")

        try:
            telescope = prompt_field(
                "telescope", None, required=True, dtype=str
            )
            ccd = prompt_field(
                "ccd", None, required=True, dtype=str
            )
            readoutmode = prompt_field(
                "readoutmode", None, required=False, dtype=str
            )
            binning = prompt_field(
                "binning", None, required=True, dtype=int
            )
            pixelscale = prompt_field(
                "pixelscale", None, required=True, dtype=float
            )
            gain = prompt_field(
                "gain", None, required=True, dtype=float
            )
            readnoise = prompt_field(
                "readnoise", None, required=True, dtype=float
            )
            darkcurrent = prompt_field(
                "darkcurrent", None, required=False, dtype=float
            )

            # Sanitize names for telkey/directory safety
            telescope = re.sub(r"[^A-Za-z0-9]", "", telescope) or "UNKNOWN"
            ccd = re.sub(r"[^A-Za-z0-9]", "", ccd) or "UNKNOWN"

            if readoutmode:
                telkey = (
                    f"{telescope}_{ccd}_{readoutmode}_"
                    f"{binning}x{binning}"
                )
            else:
                telkey = f"{telescope}_{ccd}_{binning}x{binning}"

            print(f"\n  {'─' * 45}")
            print(f"  Telescope Key : {telkey}")
            print(f"  telescope     : {telescope}")
            print(f"  ccd           : {ccd}")
            print(f"  readoutmode   : {readoutmode or '(none)'}")
            print(f"  binning       : {binning}")
            print(f"  pixelscale    : {pixelscale} arcsec/px")
            print(f"  gain          : {gain} e-/ADU")
            print(f"  readnoise     : {readnoise} e-")
            print(f"  darkcurrent   : {darkcurrent if darkcurrent is not None else '(none)'}")
            print(f"  {'─' * 45}")

            try:
                confirm = input(
                    "\n  Register? (Y/n, q to cancel): "
                ).strip().lower()
            except (KeyboardInterrupt, EOFError):
                raise RegistrationCancelled

            if confirm in {"esc", "escape", "q", "quit", "cancel"}:
                raise RegistrationCancelled

            if confirm not in {"", "y", "yes"}:
                print("Registration was not confirmed.")
                return None

            telinfo = {
                "telescope": telescope,
                "readoutmode": readoutmode,
                "ccd": ccd,
                "binning": binning,
                "pixelscale": pixelscale,
                "gain": gain,
                "readnoise": readnoise,
            }

            self._write_telinfo(
                telinfo,
                darkcurrent=darkcurrent,
            )

            return telinfo

        except RegistrationCancelled:
            print("\nRegistration cancelled.")
            return None

    def _write_telinfo(self, telinfo, darkcurrent=None):
        """Register telescope to observatory_info.dat and observatory_info_hint.yaml.
        
        Skips if the telescope/ccd/binning/readoutmode combination already exists.
        x, y are read from the FITS header (NAXIS1, NAXIS2) automatically.
        """
        if telinfo['telescope'] == 'UNKNOWN' and telinfo['ccd'] == 'UNKNOWN':
            return

        from astropy.io import ascii as astropy_ascii

        dat_path = self.config['OBSERVATORY_TELESCOPEINFO']
        hint_path = self.config['OBSERVATORY_TELESCOPEHINT']

        if not Path(dat_path).exists():
            return

        # Check if already registered (must match all four key fields)
        tbl = astropy_ascii.read(dat_path, format='fixed_width')
        rm = telinfo.get('readoutmode') or ''
        mask = ((tbl['telescope'] == telinfo['telescope']) &
                (tbl['ccd'] == telinfo['ccd']) &
                (tbl['binning'] == telinfo['binning']) &
                (tbl['readoutmode'] == rm))
        if mask.any():
            return

        # --- Append to observatory_info.dat ---

        from astropy.table import Table, vstack
        new_row = {
            'telescope': telinfo['telescope'],
            'ccd': telinfo['ccd'],
            'readoutmode': telinfo.get('readoutmode') or '',
            'binning': telinfo['binning'],
            'pixelscale': round(telinfo['pixelscale'], 4),
            'gain': round(telinfo['gain'], 4),
            'readnoise': round(telinfo['readnoise'], 2),
            'darkcurrent': darkcurrent if darkcurrent is not None else 0.0,
        }
        new_tbl = Table({col: [new_row[col]] for col in tbl.colnames})
        combined = vstack([tbl, new_tbl], join_type='exact')
        astropy_ascii.write(combined, dat_path, format='fixed_width', overwrite=True)


        print(f"Telescope information is registered to {dat_path}"
              f"\nPlease use helper.get_telinfo(telescope={telinfo['telescope']}, ccd={telinfo['ccd']}, readoutmode={telinfo['readoutmode']}, binning={telinfo['binning']}) to get the telinfo"
              f"\nor you can update {hint_path} for automatic telinfo estimation from path")

    def load_config(self, 
                    config_path: Union[str, Path]) -> dict:
        """ Load sextractor, swarp, scamp, psfex configuration file

        Args:
            config_path (str): absolute path of the configuration file

        Returns:
            dict: dictionary of the configuration file
        """
        config_dict = {}

        with open(config_path, 'r') as file:
            for line in file:
                line = line.strip()
                # Skip comments and empty lines
                if not line or line.startswith('#'):
                    continue
                # Split the line into key and value
                key_value = line.split(maxsplit=1)
                if len(key_value) == 2:
                    key, value = key_value
                    # Remove inline comments
                    value = value.split('#', 1)[0].strip()
                    # Attempt to convert value to appropriate type
                    try:
                        # Handle lists
                        # if ',' in value:
                        #     value = [float(v) if '.' in v else int(v)
                        #             for v in value.split(',')]
                        # else:
                        # # Convert to float if possible
                        value = float(value) if '.' in value else int(value)
                    except ValueError:
                        # Keep as string if conversion fails
                        pass
                    config_dict[key] = value
        return config_dict

    def flexible_time_parser(self, value) -> Time:
        # If already a Time instance
        if isinstance(value, Time):
            return value

        # If datetime object
        if isinstance(value, datetime):
            return Time(value)

        # Convert to string
        value = str(value).strip()

        # Handle raw digits: YYMMDD or YYYYMMDD
        if value.isdigit():
            if len(value) == 6:  # YYMMDD
                value = '20' + value
            if len(value) == 8:  # YYYYMMDD
                value = f"{value[:4]}-{value[4:6]}-{value[6:]}"
            return Time(value, format='iso')

        # Handle ISO or ISO with time
        try:
            return Time(value, format='iso', scale='utc')
        except ValueError:
            pass

        # Fallback to automatic parsing
        return Time(value)

    # Calculation
    def to_skycoord(self, 
                    ra: Union[float, str], 
                    dec: Union[float, str], 
                    frame: str = 'icrs') -> SkyCoord:
        """
        Converts RA and Dec to an Astropy SkyCoord object.

        Parameters
        ----------
        ra : str or float
            Right ascension in various formats (see Notes).
        dec : str or float
            Declination in various formats (see Notes).
        frame : str, optional
            Reference frame for the coordinates, default is 'icrs'.

        Returns
        -------
        skycoord : astropy.coordinates.SkyCoord
            The corresponding SkyCoord object.

        Notes
        -----
        Supported RA/Dec formats:
        1. "15h32m10s", "50d15m01s"
        2. "15 32 10", "50 15 01"
        3. "15:32:10", "50:15:01"
        4. 230.8875, 50.5369 (Decimal degrees)
        """

        from astropy.coordinates import SkyCoord
        import astropy.units as u

        ra, dec = str(ra).strip(), str(dec).strip()

        if any(symbol in ra for symbol in [':', 'h', ' ']) and any(symbol in dec for symbol in [':', 'd', ' '] ):
            units = (u.hourangle, u.deg)
        else:
            units = (u.deg, u.deg)

        return SkyCoord(ra=ra, dec=dec, unit=units, frame=frame)

    def to_native(self, value):
        """Ensure array is a NumPy array with native byte order. Return as-is if not an array."""
        if not isinstance(value, np.ndarray):
            return value
        return value.astype(value.dtype.newbyteorder('=')) if value.dtype.byteorder not in ('=', '|') else value

    def bn_median(self, masked_array: np.ma.MaskedArray, axis: Optional[int] = None) -> np.ndarray:
        """

        parameters
        ----------
        masked_array : `numpy.ma.masked_array`
                        Array of which to find the median.
        axis : optional, int 
                        Axis along which to perform the median. Default is to find the median of
                        the flattened array.

        returns
        ----------

        notes
        ----------
        Source code from Gregory S.H. Paek
        Perform fast median on masked array
        ----------
        """

        import numpy as np
        import bottleneck as bn
        data = masked_array.filled(fill_value=np.NaN)
        med = bn.nanmedian(data, axis=axis)
        # construct a masked array result, setting the mask from any NaN entries
        return np.ma.array(med, mask=np.isnan(med))

    def report_memory(self, threshold_mb: float = 1.0, sort: bool = True, top_n: int = 20):
        frame = inspect.currentframe().f_back
        var_sizes = []

        for name, val in frame.f_locals.items():
            try:
                size_mb = asizeof.asizeof(val) / 1024**2
                if size_mb > threshold_mb:
                    var_sizes.append((name, size_mb))
            except Exception as e:
                print(e)

        if sort:
            var_sizes.sort(key=lambda x: -x[1])

        print(f"[Memory usage by variable > {threshold_mb} MB]")
        for name, size in var_sizes[:top_n]:
            print(f"{name}: {size:.2f} MB")

    def report_memory_process(self):
        import psutil
        import os
        process = psutil.Process(os.getpid())
        mem = process.memory_info().rss / (1024 ** 2)
        print(f"[MEMORY REPORT] Memory usage: {mem:.2f} MB")

    def cross_match(self, 
                    obj_coords: SkyCoord, 
                    sky_coords: SkyCoord, 
                    max_distance_second: float = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fast cross-match using vectorized operations.
        """
        from astropy.coordinates import match_coordinates_sky
        import numpy as np

        # Match coordinates
        closest_ids, closest_dists, _ = match_coordinates_sky(obj_coords, sky_coords)

        # Convert distance threshold to degrees (SkyCoord uses degrees internally)
        max_distance_deg = max_distance_second / 3600.0

        # Vectorized masking (no Python loops)
        matched_mask = closest_dists.value < max_distance_deg

        # Extract indices
        matched_object_idx = np.where(matched_mask)[0]
        matched_catalog_idx = closest_ids[matched_mask]
        no_matched_object_idx = np.where(~matched_mask)[0]

        return matched_object_idx, matched_catalog_idx, no_matched_object_idx


    # def group_table(self, tbl: Table, key: str, tolerance: float = 0.1):
    #     """
    #     Group rows in the table where values of the specified key are within a given tolerance.

    #     Parameters
    #     ----------
    #     tbl : Table
    #         The input astropy table.
    #     key : str
    #         The column name to group by, using value proximity within tolerance.
    #     tolerance : float
    #         The maximum difference between values to consider them in the same group.

    #     Returns
    #     -------
    #     Table
    #         Table with an additional 'group' column indicating group ID.
    #     """
    #     import numpy as np
    #     from astropy.table import Table, vstack
    #     import pandas as pd
    #     table = tbl.copy()
    #     table[key] = pd.to_numeric(table[key], errors='coerce')
    #     table.sort(key)  # Sort by key to make grouping faster
    #     group_ids = np.full(len(table), -1, dtype=int)

    #     current_group = 0
    #     i = 0

    #     while np.any(group_ids == -1):
    #         idx_unassigned = np.where(group_ids == -1)[0]
    #         ref_idx = idx_unassigned[0]
    #         ref_val = table[key][ref_idx]

    #         # Assign all unassigned rows close to ref_val
    #         close_idx = idx_unassigned[np.abs(table[key][idx_unassigned] - ref_val) < tolerance]
    #         group_ids[close_idx] = current_group

    #         current_group += 1
    #         i += 1

    #     table['group'] = group_ids
    #     return table.group_by('group')
    
    def group_table(self, tbl: Table, key: str, tolerance: float = 0.1):
        """
        Group rows by proximity in `key` while preserving original row order.
        """
        import numpy as np
        import pandas as pd

        table = tbl.copy()
        table[key] = pd.to_numeric(table[key], errors='coerce')

        values = np.array(table[key], dtype=float)

        # Sort indices by key, NOT the table itself
        order = np.argsort(values)
        sorted_vals = values[order]

        group_ids_sorted = np.full(len(table), -1, dtype=int)

        current_group = 0
        i = 0
        n = len(sorted_vals)

        while i < n:
            ref_val = sorted_vals[i]
            close = np.abs(sorted_vals - ref_val) < tolerance
            close &= (group_ids_sorted == -1)

            group_ids_sorted[close] = current_group
            current_group += 1

            # move to next unassigned
            unassigned = np.where(group_ids_sorted == -1)[0]
            if len(unassigned) == 0:
                break
            i = unassigned[0]

        # Map group IDs back to original order
        group_ids = np.empty(len(table), dtype=int)
        group_ids[order] = group_ids_sorted

        table['group'] = group_ids
        return table


    def match_table(self, 
                    tbl1: Table, 
                    tbl2: Table, 
                    key1: str,
                    key2: str, 
                    tolerance: float = 0.01) -> Table:
        '''
        parameters
        ----------
        {two tables} to combine with the difference of the {key} smaller than the {tolerance}

        returns 
        -------
        1. combined table
        2. phase

        notes 
        -----
        Combined table have both columns of original tables. 
        They are horizontally combined in the order of tbl1, tbl2
        -----
        '''

        from astropy.table import vstack, hstack

        matched_tbl = Table()
        for obs in tbl1:
            ol_idx = (np.abs(obs[key1] - tbl2[key2]) < tolerance)
            if True in ol_idx:
                closest_idx = np.argmin(np.abs(obs[key1]-tbl2[key2]))
                compare_tbl = tbl2[closest_idx]
                # join(obs, compare_tbl, keys = 'observatory', join_type = 'outer')
                compare_tbl = hstack([obs, compare_tbl])
                matched_tbl = vstack([matched_tbl, compare_tbl])

        return matched_tbl

    def binning_table(self, 
                      tbl: Table, 
                      key: str, 
                      tolerance: float = 0.01) -> Table:
        '''
        Parameters
        ----------
        tbl : Astropy.Table
                The input table to be binned.
        key : str
                The column name to apply the binning on.
        tolerance : float, optional
                The tolerance within which to bin the rows. Default is 0.01.

        Returns
        -------
        Astropy.Table
                The binned table with duplicates removed based on the specified tolerance.
        '''
        import pandas as pd
        table = tbl.to_pandas()
        # Sort the table by the key for efficient processing
        table = table.sort_values(by=key).reset_index(drop=True)

        binned_rows = []
        start_idx = 0

        while start_idx < len(table):
            end_idx = start_idx
            while (end_idx < len(table)) and (table[key].iloc[end_idx] - table[key].iloc[start_idx] < tolerance):
                end_idx += 1

            compare_table = table.iloc[start_idx:end_idx]

            # Aggregate the values within the tolerance range
            row = []
            for col in table.columns:
                if pd.api.types.is_numeric_dtype(table[col]):
                    result_val = round(compare_table[col].mean(), 4)
                else:
                    result_val = compare_table[col].iloc[0]
                row.append(result_val)

            binned_rows.append(row)
            start_idx = end_idx

        binned_table = pd.DataFrame(binned_rows, columns=tbl.columns)
        binned_tbl = Table().from_pandas(binned_table)
        return binned_tbl

    def remove_rows_table(self, 
                          tbl: Table, 
                          column_key: str, 
                          remove_keys: Union[str, List[str]]) -> Table:
        '''
        Parameters
        ----------
        tbl : astropy.table.Table
                The input table from which rows need to be removed.
        column_key : str
                The column name based on which rows will be removed.
        remove_keys : str or list
                The value or list of values to be removed from the specified column in the table.

        Returns
        -------
        astropy.table.Table
                The table with specified rows removed.

        Notes
        -----
        This function removes rows from the input table where the values in the specified column
        match any of the values in `remove_keys`. `remove_keys` can be a single value (string)
        or a list of values. The function modifies the table in place and returns the modified table.
        -----
        '''
        if isinstance(remove_keys, str):
            remove_mask = tbl[column_key] == remove_keys
            remove_idx = np.where(remove_mask == True)
            tbl.remove_rows(remove_idx)
        else:
            for remove_key in remove_keys:
                remove_mask = tbl[column_key] == remove_key
                remove_idx = np.where(remove_mask == True)
                tbl.remove_rows(remove_idx)
        return tbl

    def is_wcs_equal(self, wcs1, wcs2, tolerance = 1e-3, check_sip=False):
        """
        Compare whether two WCS headers represent the same projection.

        Parameters
        ----------
        header1, header2 : astropy.io.fits.Header
            FITS headers to compare.
        rtol : float
            Relative tolerance for comparing matrix values.
        atol : float
            Absolute tolerance for comparing CRVAL and CRPIX.
        check_sip : bool
            Whether to compare SIP distortion terms.

        Returns
        -------
        bool
            True if WCS match within tolerances.
        """

        # Check CRVAL (sky center)
        if not np.allclose(wcs1.wcs.crval, wcs2.wcs.crval, atol=tolerance):
            return False

        # Check CRPIX (reference pixel)
        if not np.allclose(wcs1.wcs.crpix, wcs2.wcs.crpix, atol=tolerance):
            return False

        # Check PC/CD matrix
        if wcs1.wcs.has_pc() and wcs2.wcs.has_pc():
            matrix1 = wcs1.wcs.pc
            matrix2 = wcs2.wcs.pc
        elif wcs1.wcs.has_cd() and wcs2.wcs.has_cd():
            matrix1 = wcs1.wcs.cd
            matrix2 = wcs2.wcs.cd
        else:
            return False  # Incompatible or missing projection matrix

        if not np.allclose(matrix1, matrix2, atol=tolerance):
            return False

        # # Check projection type
        # if wcs1.wcs.ctype != wcs2.wcs.ctype:
        #     return False

        # Check pixel scale
        scale1 = proj_plane_pixel_scales(wcs1)
        scale2 = proj_plane_pixel_scales(wcs2)
        if not np.allclose(scale1, scale2, atol=tolerance):
            return False

        # Check SIP distortion terms
        if check_sip:
            sip1 = getattr(wcs1.sip, 'a', None)
            sip2 = getattr(wcs2.sip, 'a', None)
            if (sip1 is not None) or (sip2 is not None):
                if (sip1 is None) or (sip2 is None):
                    return False
                if not np.allclose(sip1, sip2, atol=tolerance):
                    return False
        return True
        
    def img_astroalign(self, 
                       target_img: Union[str, Path, np.ndarray], 
                       reference_img: Union[str, Path, np.ndarray], 
                       target_header: Optional[Header] = None, 
                       reference_header: Optional[Header] = None, 
                       target_outpath: Optional[str] = None,
                       detection_sigma: float = 5.0, 
                       verbose: bool = True):

        """
        WARNING: Astroalign fails when the image size is too large and distortion exists in the images.
        parameters
        ----------
        1. target_img : str or np.ndarray
                        (str) Absolute path of the target image 
                        (np.ndarray) Image data
        2. reference_img : str or np.ndarray
                        (str) Absolute path of the reference image
                        (np.ndarray) Image data
        3. target_header : astropy.io.fits.Header (optional)
                        Required if target_img is np.ndarray
        4. reference_header : astropy.io.fits.Header (optional)
                        Required if reference_img is np.ndarray
        5. detection_sigma : float
                        Detection threshold for astroalign (default: 5)
        6. verbose : bool
                        If True, prints progress messages (default: True)

        returns
        ----------
        1. If target_img is str:
            target_outpath : str
                Absolute path of the aligned image
        2. If target_img is np.ndarray:
            (aligned_data, aligned_header) : tuple
                (np.ndarray, astropy.io.fits.Header)
        """

        import astroalign as aa
        from ccdproc import CCDData
        from astropy.wcs import WCS
        from astropy.io import fits
        import os

        self.print('Start image alignment... \n', verbose)

        # Convert paths
        if isinstance(target_img, (str, Path)):
            target_img = Path(target_img)
            if not target_img.is_file():
                raise FileNotFoundError(f"File {target_img} does not exist.")
            target_hdul = fits.open(target_img)
            target_data = target_hdul[0].data
            target_header = target_hdul[0].header
            target_hdul.close()
        elif isinstance(target_img, np.ndarray):
            # Input is an image array
            if target_header is None:
                raise ValueError("target_header must be provided when target_img is a numpy array.")
            target_data = target_img
            target_header = target_header
        else:
            raise TypeError("target_img must be either a str or an np.ndarray.")

        if isinstance(reference_img, (str, Path)):
            reference_img = Path(reference_img)
            if not reference_img.is_file():
                raise FileNotFoundError(f"File {reference_img} does not exist.")
            reference_hdul = fits.open(reference_img)
            reference_data = reference_hdul[0].data
            reference_header = reference_hdul[0].header
            reference_hdul.close()
        elif isinstance(reference_img, np.ndarray):
            if reference_header is None:
                raise ValueError("reference_header must be provided when reference_img is a numpy array.")
            reference_data = reference_img
        else:
            raise TypeError("reference_img must be either a str, Path, or an np.ndarray.")

        # Prepare WCS and header update
        reference_wcs = WCS(reference_header)
        wcs_hdr = reference_wcs.to_header(relax=False)
        for key in ['DATE-OBS', 'MJD-OBS', 'RADESYS', 'EQUINOX']:
            wcs_hdr.remove(key, ignore_missing=True)
        target_header.update(wcs_hdr)
        
        if reference_wcs.wcs.has_pc():
            # Use PC matrix if available
            linear_matrix = reference_wcs.wcs.pc
        elif reference_wcs.wcs.has_cd():
            # Use CD matrix if PC is not available
            linear_matrix = reference_wcs.wcs.cd
        else:
            # Fallback to CDELT and CRPIX if no CD matrix is available
            linear_matrix = np.array([[reference_wcs.wcs.cdelt[0], 0],
                                        [0, reference_wcs.wcs.cdelt[1]]])
        # Safely update header with PC matrix, explicitly set even 0s
        target_header['PC1_1'] = linear_matrix[0, 0]
        target_header['PC1_2'] = linear_matrix[0, 1]
        target_header['PC2_1'] = linear_matrix[1, 0]
        target_header['PC2_2'] = linear_matrix[1, 1]
            
        target_header['CD1_1'] = linear_matrix[0, 0]
        target_header['CD1_2'] = linear_matrix[0, 1]
        target_header['CD2_1'] = linear_matrix[1, 0]
        target_header['CD2_2'] = linear_matrix[1, 1]
        
        target_data = np.array(target_data, dtype=target_data.dtype.newbyteorder('<'))
        reference_data = np.array(reference_data, dtype=reference_data.dtype.newbyteorder('<'))

        try:
            # Perform image alignment using astroalign
            aligned_data, footprint = aa.register(target_data, reference_data, 
                                                fill_value=0, 
                                                detection_sigma=detection_sigma, 
                                                max_control_points=30,
                                                min_area=10)

            if isinstance(target_img, Path):
                # Save the aligned image as a FITS file
                aligned_target = CCDData(aligned_data, header=target_header, unit='adu')
                aligned_target.header['ALIGN'] = (True, 'Image has been aligned.')
                aligned_target.header['ALIGTIME'] = (Time.now().isot, 'Time of alignment operation.')
                aligned_target.header['ALIGFILE'] = (str(target_img), 'Original file path before alignment')
                aligned_target.header['ALIGREF'] = (str(reference_img), 'Reference image path')

                if not target_outpath:
                    target_outpath = target_img.parent / f'align_{target_img.name}'
                os.makedirs(target_outpath.parent, exist_ok=True)
                fits.writeto(target_outpath, aligned_target.data, aligned_target.header, overwrite=True)

                self.print('Image alignment complete \n', verbose)
                return str(target_outpath)
            else:
                # Return the aligned data and header
                aligned_header = target_header.copy()
                aligned_header['NAXIS1'] = aligned_data.shape[1]
                aligned_header['NAXIS2'] = aligned_data.shape[0]
                aligned_header['ALIGN'] = (True, 'Image has been aligned.')
                aligned_header['ALIGTIME'] = (Time.now().isot, 'Time of alignment operation.')
                aligned_header['ALIGFILE'] = ('Array input', 'Original data was an array')
                aligned_header['ALIGREF'] = ('Array input', 'Reference data was an array')

                self.print('Image alignment complete \n', verbose)
                return aligned_data, aligned_header, footprint

        except Exception as e:
            self.print('Failed to align the image. Check the image quality and the detection_sigma value.', verbose)
            raise e

    def img_convolve(self,
                    target_img: Union[str, Path, np.ndarray],
                    input_type: str = 'image',
                    kernel: str = 'gaussian',
                    target_header: Optional[Header] = None,
                    target_outpath: Optional[str] = None,
                    fwhm_target: Optional[float] = None,
                    fwhm_reference: Optional[float] = None,
                    fwhm_key: str = 'PEEING',
                    verbose: bool = True):
        """
        Convolve an image or error map with a Gaussian kernel to match target seeing.

        Parameters
        ----------
        target_img : str, Path, or np.ndarray
            Path to the FITS file or image data as a NumPy array.
        kernel : str
            Type of kernel to use ('gaussian').
        target_header : astropy.io.fits.Header, optional
            Header of the image (required if target_img is a NumPy array).
        target_outpath : str, optional
            Path to save the convolved FITS file.
        fwhm_target : float, optional
            Original FWHM of the image.
        fwhm_reference : float
            Desired FWHM after convolution.
        fwhm_key : str
            Header keyword used to read FWHM from FITS header.
        input_type : 'image' or 'error'
            Determines whether to convolve an image or an error map.
        verbose : bool
            Print progress messages.

        Returns
        -------
        str or (np.ndarray, astropy.io.fits.Header) or np.ndarray
            Convolved image or path depending on input.
        """

        self.print(f'Start convolution...', verbose)

        # Load image data and header
        if isinstance(target_img, (str, Path)):
            target_img = Path(target_img)
            if not target_img.is_file():
                raise FileNotFoundError(f"File {target_img} does not exist.")
            with fits.open(target_img) as hdul:
                data = hdul[0].data
                header = hdul[0].header

            if fwhm_target is None:
                if fwhm_key in header:
                    fwhm_target = float(header[fwhm_key])
                else:
                    raise ValueError(f"FWHM not found in header using key '{fwhm_key}', and 'fwhm_target' is not provided.")

        elif isinstance(target_img, np.ndarray):
            data = target_img
            if target_header is not None:
                header = target_header
                if fwhm_target is None:
                    if fwhm_key in header:
                        fwhm_target = float(header[fwhm_key])
                    else:
                        raise ValueError(f"{fwhm_key} not found in target_header and 'fwhm_target' is not provided.")
            else:
                header = None
        else:
            raise TypeError("target_img must be either a Path, string (FITS file path), or a NumPy array.")

        # Create Gaussian kernel
        if isinstance(kernel, str):
            if kernel.lower() == 'gaussian':
                sigma_tgt = fwhm_target / 2.355
                sigma_ref = fwhm_reference / 2.355
                diff_fwhm = fwhm_reference - fwhm_target

                if diff_fwhm < 0.1:
                    self.print(f"FWHM difference ({diff_fwhm:.3f}) is small; applying minimal smoothing kernel (?=0.1)", verbose)
                    sigma_conv = 0.1
                else:
                    sigma_conv = np.sqrt(sigma_ref**2 - sigma_tgt**2)

                self.print(f"Calculated convolution sigma: {sigma_conv:.6f} (method: {kernel})", verbose)
                kernel = Gaussian2DKernel(sigma_conv)
            else:
                raise ValueError(f"Unsupported convolution kernel '{kernel}'. Only 'gaussian' is supported.")
        else:
            # user-defined kernel
            kernel = kernel  # already given as array

        # Perform convolution
        if input_type == 'image':
            convolved_image = convolve(data, kernel, normalize_kernel=True)
        elif input_type == 'error':
            kernel_array = kernel.array if isinstance(kernel, Gaussian2DKernel) else kernel
            var = data**2
            var_convolved = convolve(var, kernel_array**2, normalize_kernel=True) ## kernel_array or kernel_array**2 ???
            convolved_image = np.sqrt(var_convolved)
            self.print("Error map convolved using variance propagation.", verbose)
        else:
            raise ValueError("input_type must be either 'image' or 'error'.")

        # Return result
        if isinstance(target_img, Path):
            if not target_outpath:
                target_outpath = target_img.parent / f'conv_{target_img.name}'
            os.makedirs(target_outpath.parent, exist_ok=True)

            # Update header
            header['CONVOLVE'] = (True, 'Image has been convolved.')
            header['CONVTIME'] = (Time.now().isot, 'Time of convolution operation.')
            header['CONVFILE'] = (str(target_img), 'Original file path before convolution')

            hdu = fits.PrimaryHDU(convolved_image, header=header)
            hdu.writeto(target_outpath, overwrite=True)

            self.print(f"Image convolution complete. Output: {target_outpath}", verbose)
            return str(target_outpath), None

        elif isinstance(target_img, np.ndarray):
            if target_header is not None:
                self.print('Image convolution complete with header.\n', verbose)
                return convolved_image, target_header
            else:
                self.print('Image convolution complete.\n', verbose)
                return convolved_image, None

    def run_psfex(self, 
                  target_path: Union[str, Path], 
                  psfex_sexconfigfile: Union[str, Path], 
                  psfex_configfile: Union[str, Path],                   
                  psfex_sexparams: Optional[dict] = None,
                  psfex_params: Optional[dict] = None,
                  target_outpath: Optional[Union[str, Path]] = None,
                  verbose: bool = True) -> None:

        """
        Run SExtractor followed by PSFEx on the specified image using the provided configuration and parameters.
        """
        from pathlib import Path

        self.print('Start PSFEx process...=====================', verbose)
        current_dir = Path.cwd()
        target_path = Path(target_path)
        psfex_config_path = Path(psfex_configfile)

        # Run SExtractor
        sex_result, output_file, _, _ = self.run_sextractor(
            target_path=target_path, 
            sex_configfile=psfex_sexconfigfile, 
            sex_params=psfex_sexparams, 
            return_result=False, 
            verbose=False)

        # Load default PSFEx config
        all_params = self.load_config(psfex_config_path)

        # Set up history directory for outputs
        if not target_outpath:
            target_outpath = target_path.parent
        if target_outpath.is_file():
            target_outpath = target_outpath.parent
        
        # Handle CHECKIMAGE_NAME parameter
        if not psfex_params:
            psfex_params = dict

        # Check image
        psfex_params['CHECKIMAGE_NAME'] = psfex_params.get('CHECKIMAGE_NAME') or all_params.get('CHECKIMAGE_NAME', '')
        abspath_fits_files = []
        checkimage_filelist = psfex_params['CHECKIMAGE_NAME'].split(',')
        for filename in checkimage_filelist:
            file_ = Path(filename)
            output_file_path = Path(output_file)
            abspath = output_file_path.parent / (file_.stem + '_' + output_file_path.stem + file_.suffix)
            abspath_fits_files.append(abspath)
            
        # Build PSFEx command
        command = [
            "psfex",
            str(output_file),
            "-c",
            str(psfex_configfile),
        ]
        for k,v in psfex_params.items():
            command += [f"-{k}", str(v)]
        
        result = self.run_command(command, cwd = target_path.parent, timeout = 900)
        self.print("PSFEx process finished=====================", verbose)
        return True, abspath_fits_files
            
    def run_hotpants(self,
                     target_path: Union[str, Path],
                     reference_path: Union[str, Path],
                     convolve_path: Optional[Union[str, Path]] = None,
                     target_mask: Optional[Union[str, Path]] = None,
                     reference_mask: Optional[Union[str, Path]] = None,
                     stamp: Optional[Union[str, Path]] = None,
                     target_outpath: Optional[Union[str, Path]] = None,

                     # Hotpants config
                     verbose: bool = True,
                     
                     convim: str = 't',
                     normim: str = 'i',
                     nrx: int = 3,
                     nry: int = 2,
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
                     ig: Optional[float] = None,
                     tg: Optional[float] = None,
                     tp: Optional[float] = None,
                     savexy: Optional[Union[str, Path]] = None) -> str:
        """
        Run Hotpants for image subtraction.

        ig, tg : gain (e-/ADU) of the input (target) and template (reference) image, hotpants -ig / -tg.
        tp : ADU pedestal of the template, hotpants -tp (noise model only; with convim 't' hotpants adds kernel sum
            x |tp| to the convolved template it writes with -oci).
        savexy : file for hotpants -savexy: the stamp centres it used (ds9 box regions, 1-based pixels of the
            -inim frame), plus <savexy>.all and <savexy>.skipped.
        Each is left out of the command when None (hotpants defaults), so the command is unchanged without them.
        The command (argv list) of the last call is kept in self.last_hotpants_command (the DIFFCMD card hotpants
        5.1.11 writes holds only its last argument).
        """
        from pathlib import Path

        target_path = Path(target_path)
        reference_path = Path(reference_path)

        if not target_path.is_file():
            raise FileNotFoundError(f"Target image {target_path} does not exist.")
        if not reference_path.is_file():
            raise FileNotFoundError(f"Reference image {reference_path} does not exist.")
        
        if not target_outpath:
            target_outpath = target_path.parent / f'sub_{target_path.name}'
        else:
            target_outpath = Path(target_outpath)

        self.print(f'Starting image subtraction with hotpants on {target_path.name}...', verbose)

        # Prefer the hotpants of this Python environment: the snap build on PATH cannot read NFS paths.
        env_hotpants = Path(sys.executable).parent / 'hotpants'
        command = [str(env_hotpants) if env_hotpants.exists() else 'hotpants']

        # Required base options
        command.extend([
            '-c', convim,
            '-n', normim,
            '-inim', str(target_path),
            '-tmplim', str(reference_path),
            '-outim', str(target_outpath),
            '-nrx', str(nrx),
            '-nry', str(nry),
            '-iu', str(iu),
            '-il', str(il),
            '-tu', str(tu),
            '-tl', str(tl),
            '-ko', str(ko),
            '-bgo', str(bgo),
            '-nsx', str(nsx),
            '-nsy', str(nsy),
            '-r', str(r),
        ])
        
        if ng is not None:
            if isinstance(ng, str):
                command.extend(['-ng'] + ng.split())
            elif isinstance(ng, (list, tuple)):
                command.extend(['-ng'] + [str(v) for v in ng])
            else:
                raise TypeError("ng must be str, list, tuple, or None")

        if convolve_path:
            convolve_path = Path(convolve_path)
            command.extend(['-oci', str(convolve_path)])
        if target_mask:
            target_mask = Path(target_mask)
            command.extend(['-imi', str(target_mask)])
        if reference_mask:
            reference_mask = Path(reference_mask)
            command.extend(['-tmi', str(reference_mask)])
        if stamp:
            stamp = Path(stamp)
            command.extend(['-ssf', str(stamp)])
        if ig is not None:
            command.extend(['-ig', str(ig)])
        if tg is not None:
            command.extend(['-tg', str(tg)])
        if tp is not None:
            command.extend(['-tp', str(tp)])
        if savexy:
            command.extend(['-savexy', str(Path(savexy))])

        self.last_hotpants_command = list(command)
        self.print(f"RUN COMMAND: {' '.join(command)}", verbose)
        result = self.run_command(command, cwd = target_path.parent, timeout = 900)
        return True, target_outpath

    def run_astrometry(self,
                       target_path: Union[str, Path], 
                       astrometry_sexconfigfile: Union[str, Path],
                       ra: Optional[float] = None,
                       dec: Optional[float] = None,
                       radius: Optional[float] = 1,
                       pixelscale: Optional[float] = None,
                       target_outpath: Optional[Union[str, Path]] = None,
                       verbose: bool = True):

        """
        Run the Astrometry.net process to solve WCS coordinates.
        """

        # current_dir = Path.cwd()
        target_path = Path(target_path)
        target_dir = target_path.parent
        sexconfig_path = Path(astrometry_sexconfigfile)
        hdr = fits.getheader(target_path)
        if ra is None:
            ra_keys = ['RA', 'OBJCTRA', 'CRVAL1']
            for ra_key in ra_keys:
                if ra_key in hdr.keys():
                    ra = hdr[ra_key]
                    self.print(f'RA key found in header: {ra}', verbose)
                    break
        if dec is None:
            dec_keys = ['DEC', 'OBJCTDEC', 'CRVAL2']
            for dec_key in dec_keys:
                if dec_key in hdr.keys():
                    dec = hdr[dec_key]
                    self.print(f'DEC key found in header: {dec}', verbose)
                    break

        if not target_path.is_file():
            raise FileNotFoundError(f"Target image {target_path} does not exist.")
        if not sexconfig_path.is_file():
            raise FileNotFoundError(f"SExtractor config file {sexconfig_path} does not exist.")

        self.print('Start Astrometry process...=====================', verbose)
        
        tmpdir_path = Path.home() / '.astrometry' /'tmp'
        tmpdir_path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir = tmpdir_path) as tmpdir:
            tmpdir = Path(tmpdir)
            # Copy configs into tmpdir
            for ext in ['.param', '.conv', '.nnw', '.psf']:
                for file in Path(self.sexpath).glob(f'*{ext}'):
                    shutil.copy(file, tmpdir)
                    
            # # Set up directories and copy configuration files
            self.print(f'Solving WCS using Astrometry with RA/Dec of {ra}/{dec} and radius of {radius} deg', verbose)

            # Define output path
            if not target_outpath:
                target_outpath = Path(target_dir) / f'astrometry_{target_path.name}'
            else:
                target_outpath = Path(target_outpath)
                
            # Rename target_path if target_outpath and target_path are the same
            remove_tmpfile = False
            tmp_target_path = target_path
            solved = False
            if target_outpath.resolve() == target_path.resolve():
                tmp_target_path = target_path.with_name(target_path.stem + '_tmp.fits')
                target_path.rename(tmp_target_path)  # Rename the actual file
                remove_tmpfile = True
            try:   # from here on: the finally below puts a renamed input back
                # Build the command
                command = [
                    'solve-field', str(tmp_target_path),
                    '--dir', str(tmpdir),
                    '--cpulimit', '300',
                    '--use-source-extractor',
                    '--source-extractor-config', str(sexconfig_path),
                    '--x-column', 'X_IMAGE',
                    '--y-column', 'Y_IMAGE',
                    '--sort-column', 'MAG_AUTO',
                    '--sort-ascending',
                    '--no-remove-lines',
                    '--uniformize', '0',
                    '--no-plots',
                    '--new-fits', str(target_outpath),
                    '--overwrite'
                ]

                if ra is not None and dec is not None:
                    command.extend(['--ra', str(ra), '--dec', str(dec), '--radius', str(radius)])
                if pixelscale:
                    command.extend(['--scale-unit', 'arcsecperpix','--scale-low', str(pixelscale - 0.1), '--scale-high', str(pixelscale + 0.1)])
            
                # Run astrometry with timeout
                command_str = ' '.join(command)
                self.print(f'RUN COMMAND: {command_str}', verbose)
                result = self.run_command(command, cwd = tmpdir, timeout = 900)
                    
                # Check if the output file was created
                solved_file = Path(tmpdir) / Path(tmp_target_path).with_suffix('.solved').name              
                if solved_file.is_file() and target_outpath.is_file():
                    solved = True
                    self.print('Astrometry process finished=====================', verbose)
                    return True, str(target_outpath)
                else:        
                    raise ExternalToolError(f"Astrometry process failed: {result.stderr}")
            finally:
                # In-place run: the input was moved to *_tmp.fits. Delete it only after a
                # successful solve wrote target_outpath; otherwise move it back to its original name.
                if remove_tmpfile and tmp_target_path.exists():
                    if solved:
                        tmp_target_path.unlink()
                    else:
                        os.replace(tmp_target_path, target_path)
                    
    def run_sextractor(self, 
                       target_path: Union[str, Path], 
                       sex_configfile: Union[str, Path], 
                       sex_params: Optional[dict] = None, 
                       
                       # Sextractor parameters
                       target_mask: Optional[Union[str, Path]] = None,
                       target_weight: Optional[Union[str, Path]] = None,
                       weight_type: str = 'MAP_RMS', # BACKGROUND, MAP_RMS, MAP_VAR, MAP_WEIGHT
                       
                       # Optional parameters
                       target_outpath : Optional[Union[str, Path]] = None,
                       return_result: bool = True, 
                       verbose: bool = True):

        """
        Parameters
        ----------
        1. target_path : str
                Absolute path of the target image.
        2. sex_params : dict
                Configuration parameters in dict format. Can be loaded by load_sexconfig().
        3. sex_configfile : str
                Path to the SExtractor configuration file.
        4. return_result : bool
                If True, returns the result as an astropy table.

        Returns
        -------
        1. result : astropy.table.Table or str
                    Source extractor result as a table or the catalog file path.

        Notes
        -------
        This method runs SExtractor on the specified image using the provided configuration and parameters.
        """
        self.print('Start SExtractor process...=====================', verbose)
        
        def prepare_param_file_with_apertures(
            base_param_file,
            len_apertures,
            tmp_param_file
        ):
            """
            Create a process-safe temporary SExtractor parameter file
            """
            base_param_file = Path(base_param_file)
            # Read without a lock: ezphot never writes the base param file while running (only Configuration.initialize
            # copies it), and the per-run copy goes to tmp_param_file. A flock on NFS (e.g. host wfm) waited 30 s and failed.
            with open(base_param_file, 'r') as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                if 'FLUX_APER' in line:
                    new_lines.append(f'FLUX_APER[{len_apertures}]\n')
                elif 'FLUXERR_APER' in line:
                    new_lines.append(f'FLUXERR_APER[{len_apertures}]\n')
                elif 'MAG_APER' in line:
                    new_lines.append(f'MAG_APER[{len_apertures}]\n')
                elif 'MAGERR_APER' in line:
                    new_lines.append(f'MAGERR_APER[{len_apertures}]\n')
                else:
                    new_lines.append(line)

            with open(tmp_param_file, 'w') as f:
                f.writelines(new_lines)

            return tmp_param_file

        target_path = Path(target_path)        
        # Load and apply SExtractor parameters
        default_params = self.load_config(sex_configfile)
        if not sex_params:
            sex_params = dict()
        if not target_outpath:
            target_outpath = target_path.parent / f"{target_path.stem}.cat"
        sex_params['CATALOG_NAME'] = str(target_outpath)
            
        if target_mask is not None:
            sex_params['FLAG_IMAGE'] = str(target_mask)
        # A FLAG_IMAGE needs the IMAFLAGS_ISO columns of sexflag.param; a PARAMETERS_NAME given by the caller is kept
        base_param_name = 'sexflag.param' if target_mask is not None else 'sex.param'
            
        if target_weight is not None:
            sex_params['WEIGHT_GAIN'] = 'N'
            sex_params['WEIGHT_IMAGE'] = str(target_weight)
            sex_params['WEIGHT_TYPE'] = str(weight_type)
            
        tmpdir_path = Path.home() / '.sextractor' /'tmp'
        tmpdir_path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir = tmpdir_path) as tmpdir:
            tmpdir = Path(tmpdir)
            for ext in ['.param', '.conv', '.nnw', '.psf']:
                for file in Path(self.sexpath).glob(f'*{ext}'):
                    shutil.copy(file, tmpdir)
                    
            # write the modified parameter file in this run's tmpdir (multiprocess safe; the base file is only read)
            if not 'PARAMETERS_NAME' in sex_params.keys():
                tmp_param_file = tmpdir / base_param_name
                if 'PHOT_APERTURES' in sex_params.keys():
                    len_apertures = len(sex_params['PHOT_APERTURES'].split(','))
                else:
                    len_apertures = len(default_params['PHOT_APERTURES'].split(','))
                    
                if len_apertures > 1:
                    tmp_param = prepare_param_file_with_apertures(
                        self.sexpath / base_param_name,
                        len_apertures,
                        tmp_param_file
                    )
                    sex_params['PARAMETERS_NAME'] = str(tmp_param)
                elif target_mask is not None:
                    sex_params['PARAMETERS_NAME'] = 'sexflag.param'   # its copy in tmpdir (the cwd), as before
                    
            # SExtractor keeps file names in 256-byte buffers and aborts (SIGABRT, "buffer overflow detected") on longer ones.
            # A file path longer than 200 bytes is passed as a short name in tmpdir (the cwd): an input as a symlink with its
            # file name (numbered prefix on a name clash), the catalog written there and moved to its path after success.
            # Shorter paths are passed unchanged, and sex_params keeps the original paths.
            short_names = dict()  # long path -> name in tmpdir
            tmp_outputs = dict()  # name in tmpdir -> original output path
            def shorten_path(value, output = False):
                paths = [str(value)] if output else str(value).split(',')  # SExtractor splits input lists at commas
                for i, path in enumerate(paths):
                    if len(os.fsencode(path)) <= 200:
                        continue
                    if path not in short_names:
                        name = Path(path).name
                        if Path(path).parent != tmpdir:  # sex.param written above is already in tmpdir
                            n = 0
                            while os.path.lexists(tmpdir / name) or name in short_names.values():
                                n += 1
                                name = f'{n}_{Path(path).name}'
                            if output:
                                tmp_outputs[name] = path
                            else:
                                os.symlink(path, tmpdir / name)
                        short_names[path] = name
                    paths[i] = short_names[path]
                return ','.join(paths)

            command = [
                'source-extractor',
                shorten_path(target_path),
                '-c',
                shorten_path(sex_configfile)
            ]

            for key, value in sex_params.items():
                if key in ('WEIGHT_IMAGE', 'FLAG_IMAGE', 'PARAMETERS_NAME'):
                    value = shorten_path(value)
                elif key == 'CATALOG_NAME':
                    value = shorten_path(value, output = True)
                command.extend([f'-{key}', str(value)])
            
            command_str = ' '.join(command)
            #os.makedirs(os.path.dirname(all_params['CATALOG_NAME']), exist_ok=True)
            self.print(f'RUN COMMAND: {command_str}', verbose)
            
            # Run the SExtractor command using subprocess.run
            result = self.run_command(command, cwd = tmpdir, timeout = 900)
            for name, path in tmp_outputs.items():
                if (tmpdir / name).exists():
                    shutil.move(str(tmpdir / name), path)
            stderr = result.stderr

            # Pattern to match background and RMS
            match = re.search(r'Background:\s*([-+eE0-9.]+)\s+RMS:\s*([-+eE0-9.]+)', stderr)
            global_bkgval = match.group(1) if match else None
            global_bkgrms = match.group(2) if match else None
            self.print("SExtractor process finished=====================", verbose)
            self.print(f'Output path: {target_outpath}', verbose)
            if return_result:
                # Read the catalog produced by SExtractor
                sexresult = ascii.read(sex_params['CATALOG_NAME'])
                return True, sexresult, global_bkgval, global_bkgrms
            else:
                return True, sex_params['CATALOG_NAME'], global_bkgval, global_bkgrms

    def run_scamp(self, 
                  target_path: Union[str, List[str], Path, List[Path]], 
                  scamp_sexconfigfile: Union[str, Path], 
                  scamp_configfile: Union[str, Path],                   
                  catalog_type: str = 'GAIA-DR2',
                  scamp_sexparams: Optional[dict] = None,
                  scamp_params: Optional[dict] = None,
                  output_dir: Optional[str] = None,
                  
                  # Other parameters
                  overwrite: bool = True, 
                  verbose: bool = True,
                  local_reference: bool = True,
                  ):

        """
                  target_path: Union[str, List[str], Path, List[Path]] = target_path
                  sex_configfile: Union[str, Path] = scamp_sexconfigfile
                  scamp_configfile: Union[str, Path] = scamp_configfile
                  scamp_sexparams: Optional[dict] = None
                  scamp_params: Optional[dict] = None
                  target_mask : Optional[Union[str, Path]] = None
                  target_outpath: Optional[Union[str, Path]] = None
                  update_files: bool = True
                  verbose: bool = True
                  remove : bool = True
                  local_reference: bool = True. Use a reference catalog built from the local GAIAXP_CORR_LAMOST
                      tiles (Gaia DR3 propagated to the observation time) when they cover >= 50% of every image;
                      otherwise (or if False) SCAMP queries catalog_type (None: ASTREF_CATALOG of the config).
        
        Run SCAMP for astrometric calibration on a set of images.
        """
        from pathlib import Path
        import os
        import re
        from tqdm import tqdm
        from astropy.io import fits

        # Ensure target_path is a list
        if isinstance(target_path, (str, Path)):
            target_path = [Path(target_path)]
        else:
            target_path = [Path(img) for img in target_path]
            
        if not target_path:
            raise ValueError("No valid images provided for SCAMP.")
                    
        if output_dir is None:
            output_dir = target_path[0].parent
        
        self.print(f'Start SCAMP process on {len(target_path)} images...=====================', verbose)

        sex_output_images = {}
        if verbose:
            iterator = tqdm(target_path, desc='Running Source Extractor...')
        else:
            iterator = target_path
        for image in iterator:
            if not image.is_file():
                self.print(f"Warning: Image {image} does not exist. Skipping...", verbose)
                continue
            
            hdr = fits.getheader(image)
            
            if 'CRVAL1' not in hdr:
                raise RuntimeError(f'CRVAL1 or CRVAL2 is not included in the header. Run astrometry first.')
            
            # Ensure sex_params is a dictionary and update it
            scamp_sexparams = scamp_sexparams or {}
            scamp_sexparams.update({
                'PARAMETERS_NAME': str(Path(self.sexpath) / 'scamp.param'),
                'CATALOG_TYPE': 'FITS_LDAC'
            })

            sex_result, output_file, _, _ = self.run_sextractor(
                target_path= image, 
                sex_configfile= scamp_sexconfigfile, 
                sex_params= scamp_sexparams, 
                target_outpath= output_dir / (image.name + ".scamp.cat"),
                return_result= False, 
                verbose= verbose)
            
            if sex_result:
                sex_output_images[str(image)] = output_file

        # Filter out images that failed
        if not sex_output_images:
            raise ExternalToolError("No valid SExtractor catalogs generated. Aborting SCAMP.")

        scamp_output_images = {key: value.replace('.cat', '.head') for key, value in sex_output_images.items()}
        all_images_str = ' '.join(sex_output_images.values())

        # Load and apply SCAMP parameters
        scamp_params = scamp_params or {}

        tmpdir_path = Path.home() / '.scamp' /'tmp'
        tmpdir_path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir = tmpdir_path) as tmpdir:
            tmpdir = Path(tmpdir)
            try:
                # Reference catalog: local tiles (written in tmpdir) if they cover the images, else catalog_type
                is_local, refcat_message = False, 'local_reference=False'
                if local_reference:
                    refcat_path = tmpdir / 'astrefcat_local.cat'
                    is_local, refcat_message = self._write_local_scamp_refcat(list(sex_output_images.keys()), refcat_path)
                if not is_local:
                    refcat_message += f": SCAMP queries {catalog_type or 'ASTREF_CATALOG of the config'}"
                if 'ASTREF_CATALOG' in scamp_params:
                    refcat_message += f" (scamp_params ASTREF_CATALOG={scamp_params['ASTREF_CATALOG']} takes precedence)"
                self.print(refcat_message, verbose)

                # SCAMP command
                command = ['scamp',
                           str(all_images_str),
                           '-c',
                           str(scamp_configfile)]
                if is_local:
                    command.extend(['-ASTREF_CATALOG', 'FILE', '-ASTREFCAT_NAME', str(refcat_path)])
                elif catalog_type:
                    command.extend(['-ASTREF_CATALOG', catalog_type])

                for key, value in scamp_params.items():
                    command.extend([f'-{key}', str(value)])
                command_str = ' '.join(command)

                self.print(f'RUN COMMAND: {command_str}', verbose)
                try:
                    result = self.run_command(command, cwd = tmpdir, timeout = 900)
                except ExternalToolError as e:
                    # Say which reference catalog was used (and why) with the SCAMP error
                    raise ExternalToolError(f"{refcat_message}\n{e}") from e
                
                is_succeeded = [Path(scamp_output).is_file() for scamp_output in scamp_output_images.values()]
                
                if all(is_succeeded):    
                    self.print("SCAMP process finished=====================", verbose)
                else:
                    self.print("SCAMP process failed. Some output files are missing.", verbose)
                    raise ExternalToolError(f"SCAMP process failed ({refcat_message}): {result.stderr}")
                
                if overwrite:
                    def sanitize_header(header: fits.Header) -> fits.Header:
                        """
                        Remove non-ASCII and non-printable characters from a FITS header.
                        """
                        sanitized_header = fits.Header()
                        for card in header.cards:
                            key, value, comment = card
                            if isinstance(value, str):
                                value = re.sub(r'[^\x20-\x7E]+', '', value)
                            sanitized_header[key] = (value, comment)
                        return sanitized_header

                    def update_fits_with_head(image_file: Path, head_file: Path):
                        """
                        Update the FITS image header with WCS info from SCAMP-generated .head file.
                        """
                        with open(head_file, 'r') as head:
                            head_content = head.read()
                        head_header = fits.Header.fromstring(head_content, sep='\n')
                        head_header = sanitize_header(head_header)

                        # SCAMP writes a TPV (PV*) distortion solution. A previous
                        # astrometry.net solve may have left SIP (A_*/B_*/AP_*/BP_*)
                        # coefficients in the image header. fits.Header.update() does
                        # not delete those, so astropy would apply SIP *and* TPV,
                        # producing position errors that grow toward the corners.
                        # Drop stale SIP unless the new .head itself provides SIP.
                        sip_pattern = re.compile(r'^(A|B|AP|BP)_(ORDER|DMAX|\d+_\d+)$')
                        head_has_sip = any(sip_pattern.match(k) for k in head_header.keys())

                        with fits.open(image_file, mode='update') as hdul:
                            if not head_has_sip:
                                for key in [k for k in hdul[0].header.keys() if sip_pattern.match(k)]:
                                    del hdul[0].header[key]
                            hdul[0].header.update(head_header)
                            hdul.flush()

                        self.print(f"Updated WCS for {image_file} using {head_file}", verbose)

                    for (image, header), result in zip(scamp_output_images.items(), is_succeeded):
                        update_fits_with_head(Path(image), Path(header))
                        # Remove header file
                        os.remove(header)
                    # When updating files, return the updated file names
                    return is_succeeded, list(scamp_output_images.keys())
                else:
                    # When not updating files, return the output files and headers
                    return is_succeeded, scamp_output_images
            
            finally:
                for cat in sex_output_images.values():
                    os.remove(cat)

    def _write_local_scamp_refcat(self, image_paths: List[str], refcat_path: Path) -> Tuple[bool, str]:
        """
        Write a SCAMP reference catalog (FITS_LDAC) from the local GAIAXP_CORR_LAMOST tiles.

        Gaia DR3 positions (J2016.0) are propagated with pmra/pmdec to the mean observation time of the images
        (stars without proper motion are kept as they are); the catalog carries PM = 0 and OBSDATE = that epoch.
        Returns (False, reason) without writing when there is no tile cache, the tiles cover < 50% of an
        image footprint, or the observation time is missing; (True, summary) otherwise.
        """
        from astropy.wcs import WCS
        from astropy.table import vstack, unique
        from shapely.geometry import Polygon, box
        from shapely.ops import unary_union
        from ezphot.skycatalog import SkyCatalogUtility  # local import: ezphot.skycatalog imports ezphot.helper

        skycatalogutility = SkyCatalogUtility()
        if not skycatalogutility.catalog_archive_path.is_file():
            return False, f'No sky catalog summary ({skycatalogutility.catalog_archive_path})'
        tile_data = {}
        obstimes = []
        for image in image_paths:
            hdr = fits.getheader(image)
            if 'DATE-OBS' in hdr:
                obstimes.append(self.flexible_time_parser(hdr['DATE-OBS']).jyear)
            elif 'MJD-OBS' in hdr:
                obstimes.append(Time(hdr['MJD-OBS'], format='mjd').jyear)
            else:
                return False, f'No DATE-OBS/MJD-OBS in {Path(image).name}'

            # Image footprint in (ra, dec), RA unwrapped around the image centre
            wcs = WCS(hdr)
            nx, ny = hdr['NAXIS1'], hdr['NAXIS2']
            ra0, dec0 = (float(v) for v in wcs.all_pix2world((nx - 1) / 2, (ny - 1) / 2, 0))
            corners = wcs.calc_footprint(axes=(nx, ny))
            corner_ra = ra0 + (corners[:, 0] - ra0 + 180) % 360 - 180
            footprint = Polygon(zip(corner_ra, corners[:, 1]))
            fov_ra = np.ptp(corner_ra) * np.cos(np.radians(dec0))
            fov_dec = np.ptp(corners[:, 1])

            tiles = skycatalogutility.get_catalogs(ra=ra0, dec=dec0, objname=None, fov_ra=fov_ra, fov_dec=fov_dec,
                                                   catalog_type='GAIAXP_CORR_LAMOST', query_when_not_archived=False)
            tiles = [tile for tile in tiles if tile.data is not None]
            # Tile rectangles as in SkyCatalogUtility.get_catalogs (fov_ra is an on-sky width)
            tile_boxes = []
            for tile in tiles:
                tile_ra = ra0 + (tile.ra - ra0 + 180) % 360 - 180
                half_ra = tile.fov_ra / 2 / np.cos(np.radians(tile.dec))
                tile_boxes.append(box(tile_ra - half_ra, tile.dec - tile.fov_dec / 2, tile_ra + half_ra, tile.dec + tile.fov_dec / 2))
            coverage = unary_union(tile_boxes).intersection(footprint).area / footprint.area if tile_boxes else 0.0
            if coverage < 0.5:
                return False, f'Local GAIAXP_CORR_LAMOST tiles cover {coverage:.0%} (< 50%) of {Path(image).name}'
            for tile in tiles:
                tile_data[tile.objname] = tile.data

        # Merge tiles (they overlap) and drop duplicated stars
        refcat = unique(vstack([data['id', 'ra', 'dec', 'pmra', 'pmdec', 'g_mean'] for data in tile_data.values()],
                               metadata_conflicts='silent'), keys='id')
        def column(name):
            return np.asarray(np.ma.filled(refcat[name], np.nan), dtype=float)
        epoch = np.mean(obstimes)
        dt = epoch - 2016.0  # Gaia DR3 reference epoch
        dec_2016 = column('dec')
        ra = (column('ra') + np.nan_to_num(column('pmra')) * dt / 3.6e6 / np.cos(np.radians(dec_2016))) % 360
        dec = dec_2016 + np.nan_to_num(column('pmdec')) * dt / 3.6e6
        mag = column('g_mean')
        good = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag)
        n_star = int(good.sum())
        if n_star == 0:
            return False, 'No usable star in the local GAIAXP_CORR_LAMOST tiles'

        # Position errors (not in the tile cache), in mas: 2 mas ~ Gaia DR3 position+PM error propagated ~10 yr
        # at G~17.5, in quadrature with the float32 quantization of the cached ra/dec (rms = spacing/sqrt(12);
        # RA spacing is 27 mas at 64-128 deg). Ellipse axis A is the larger of the RA/Dec components
        # (ERRTHETA_WORLD 0 = along RA, 90 = along Dec).
        err_ra = np.hypot(2.0, np.abs(np.spacing(column('ra').astype(np.float32))) * 3.6e6 / np.sqrt(12) * np.cos(np.radians(dec_2016)))
        err_dec = np.hypot(2.0, np.abs(np.spacing(dec_2016.astype(np.float32))) * 3.6e6 / np.sqrt(12))
        # PM = 0 and OBSDATE = epoch (Julian year) fill the ASTREFPROP_KEYS/ASTREFPROPERR_KEYS/ASTREFOBSDATE_KEY
        # columns: positions are already at the epoch, so any SCAMP-side propagation leaves them unchanged.
        objects = fits.BinTableHDU.from_columns([
            fits.Column(name='X_WORLD', format='1D', unit='deg', array=ra[good]),
            fits.Column(name='Y_WORLD', format='1D', unit='deg', array=dec[good]),
            fits.Column(name='ERRA_WORLD', format='1E', unit='deg', array=np.maximum(err_ra, err_dec)[good] / 3.6e6),
            fits.Column(name='ERRB_WORLD', format='1E', unit='deg', array=np.minimum(err_ra, err_dec)[good] / 3.6e6),
            fits.Column(name='ERRTHETA_WORLD', format='1E', unit='deg', array=np.where(err_ra >= err_dec, 0.0, 90.0)[good]),
            fits.Column(name='PMALPHA_J2000', format='1E', unit='mas/yr', array=np.zeros(n_star)),
            fits.Column(name='PMDELTA_J2000', format='1E', unit='mas/yr', array=np.zeros(n_star)),
            fits.Column(name='PMALPHAERR_J2000', format='1E', unit='mas/yr', array=np.zeros(n_star)),
            fits.Column(name='PMDELTAERR_J2000', format='1E', unit='mas/yr', array=np.zeros(n_star)),
            fits.Column(name='OBSDATE', format='1D', unit='yr', array=np.full(n_star, epoch)),
            fits.Column(name='MAG', format='1E', unit='mag', array=mag[good]),
            fits.Column(name='MAGERR', format='1E', unit='mag', array=np.full(n_star, 0.01)),
        ], name='LDAC_OBJECTS')
        # Minimal LDAC_IMHEAD: one 'Field Header Card' row holding the 80-char cards of an empty header.
        # Written as one string with TDIM1 set afterwards: with dim=, astropy strips each card's trailing blanks (NUL-padded cards).
        imhead_str = fits.PrimaryHDU().header.tostring()
        imhead = fits.BinTableHDU.from_columns([
            fits.Column(name='Field Header Card', format=f'{len(imhead_str)}A', array=np.array([imhead_str]))
        ], name='LDAC_IMHEAD')
        imhead.header['TDIM1'] = f'(80, {len(imhead_str) // 80})'
        fits.HDUList([fits.PrimaryHDU(), imhead, objects]).writeto(refcat_path, overwrite=True)
        return True, f'Local reference catalog: {n_star} stars from GAIAXP_CORR_LAMOST {sorted(tile_data)} at epoch {epoch:.3f} -> {refcat_path}'

    def run_swarp(self,
                  # Input parameters
                  target_path: Union[str, List[str], Path, List[Path]],  
                  swarp_configfile: Union[str, Path],
                  swarp_params: Optional[dict] = None,
                  target_outpath: Union[str, Path] = None,
                  weight_inpath: Optional[Union[str, List[str], Path, List[Path]]] = None,
                  weight_outpath: Optional[str] = None,
                  weight_type: str = 'MAP_RMS', # BACKGROUND, MAP_RMS, MAP_VAR, MAP_WEIGHT
                  
                  # Resampling configuration
                  resample: bool = True,
                  resample_type: bool = 'LANCZOS3',
                  center_ra: Optional[float] = None,
                  center_dec: Optional[float] = None,
                  x_size: Optional[int] = None,
                  y_size: Optional[int] = None,
                  pixelscale: Optional[float] = None,
                  
                  # Combine configuration
                  combine: bool = True,
                  combine_type: str = 'MEDIAN',
                  
                  # Background subtraction configuration (From SWARP, Not recommended)
                  subbkg: bool = False,
                  box_size: int = 512,
                  filter_size: int = 3,
                  
                  # Fill to nan value 
                  fill_zero_tonan: bool = True,                  
                  verbose: bool = True) -> None:

        """_summary_

        Args:
            target_path = '/home/hhchoi1022/data/scidata/7DT/7DT_C361K_HIGH_1x1/T00176/7DT16/g/subbkg_calib_7DT16_T00176_20250315_025251_g_100.fits'
            target_outpath = '/home/hhchoi1022/data/scidata/7DT/7DT_C361K_HIGH_1x1/T00176/7DT16/g/subbkg_calib_7DT16_T00176_20250315_025251_g_100.coadd.fits'
            swarp_configfile = self.get_swarpconfigpath('7DT', 'C361K', 1, 'HIGH')
            swarp_params = None
            weight_inpath: Optional[Union[str, List[str], Path, List[Path]]] = '/home/hhchoi1022/data/scidata/7DT/7DT_C361K_HIGH_1x1/T00176/7DT16/g/calib_7DT16_T00176_20250315_025251_g_100.fits.errormap'
            weight_outpath: Optional[str] = '/home/hhchoi1022/data/scidata/7DT/7DT_C361K_HIGH_1x1/T00176/7DT16/g/calib_7DT16_T00176_20250315_025251_g_100.fits.coadd.errormap'
            weight_type: str = 'MAP_RMS' # BACKGROUND, MAP_RMS, MAP_VAR, MAP_WEIGHT
            
            # Resampling configuration
            resample: bool = True
            center_ra: Optional[float] = None
            center_dec: Optional[float] = None
            x_size: Optional[int] = None
            y_size: Optional[int] = None
            
            # Combine configuration
            combine: bool = False
            combine_type: str = 'median'
            
            # Background subtraction configuration (From SWARP, Not recommended)
            subbkg: bool = False
            box_size: int = 512
            filter_size: int = 3
            
            # fill_zero_tonan: bool = True — SWarp reads copies of the inputs in which exact 0 pixels that belong to a
            # 3x3 (or larger) all-zero block (binary opening of data == 0 with a 3x3 square) are NaN; scattered zeros
            # and lines thinner than 3 px stay 0. The inputs are only read. Integer data (not scaled) raise ValueError
            # on the NaN assignment, as before.
            verbose: bool = True
            
            
        Raises:
            ValueError: _description_

        Returns:
            _type_: _description_
        """
        
        
        from pathlib import Path
        import os
        import subprocess
        import re
        from tqdm import tqdm   
        from astropy.io import fits
            
        # swarp_configfile check
        if Path(swarp_configfile).is_file():
            swarp_config = Path(swarp_configfile)
        else:
            raise ValueError("SWARP configuration file does not exist.")
        
        # target_inpath setting
        if isinstance(target_path, (str, Path)):
            target_path = [Path(target_path)]
        else:
            target_path = [Path(img) for img in target_path]
        if not target_path:
            raise ValueError("No valid images provided for SWARP.")
        
        # target_outpath check
        target_outpath = Path(target_outpath) if target_outpath is not None else target_path[0].with_suffix('.com.fits')
        output_dir = target_outpath.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # weight_inpath check
        if isinstance(weight_inpath, (str, Path)):
            weight_inpath = [Path(weight_inpath)]
        elif isinstance(weight_inpath, list):
            weight_inpath = [Path(img) for img in weight_inpath]
        else:
            weight_inpath = None
            
        # weight_outpath check
        weight_outpath = Path(weight_outpath) if weight_outpath else None

        # center_ra/dec check
        iterator = tqdm(target_path, desc='Reading headers...') if verbose else target_path
        target_header = [fits.getheader(img) for img in iterator]
        if not center_ra or not center_dec:
            if 'OBJCTRA' in target_header[0].keys():
                center_ra = target_header[0]['OBJCTRA']
                center_dec = target_header[0]['OBJCTDEC']
                coord = self.to_skycoord(center_ra, center_dec)
                center_ra = coord.ra.to_string(unit=u.hourangle, sep=':')
                center_dec = coord.dec.to_string(unit=u.degree, sep=':', alwayssign=True)
                self.print(f'Center RA/Dec not provided. Using the mean of OBJCTRA/OBJCTDEC: {center_ra}/{center_dec}', verbose)    
            else:
                center_ra = np.mean([hdr['CRVAL1'] for hdr in target_header])
                center_dec = np.mean([hdr['CRVAL2'] for hdr in target_header])
                self.print(f'Center RA/Dec not provided. Using the mean of CRVAL1/CRVAL2: {center_ra}/{center_dec}', verbose)    
                center_coord = SkyCoord(center_ra, center_dec, unit='deg')
                center_ra = center_coord.ra.to_string(unit=u.hourangle, sep=':')
                center_dec = center_coord.dec.to_string(unit=u.degree, sep=':', alwayssign=True)

        if x_size and y_size:
            x_size = int(x_size)
            y_size = int(y_size)
        
        if not swarp_params:
            swarp_params = dict()
        
        # Input and output file settings
        all_params = self.load_config(swarp_configfile)
        swarp_params['CENTER_TYPE'] = 'MANUAL'
        swarp_params['CENTER'] = f'{center_ra},{center_dec}'
        if x_size and y_size:
            swarp_params['IMAGE_SIZE'] = f'{x_size},{y_size}'
        swarp_params['RESAMPLE'] = 'Y' if resample else 'N'
        swarp_params['RESAMPLE_DIR'] = str(output_dir)
        swarp_params['RESAMPLING_TYPE'] = resample_type.upper()
        if pixelscale:
            swarp_params['PIXEL_SCALE'] = str(pixelscale)
        
        swarp_params['IMAGEOUT_NAME'] = str(target_outpath)
        if weight_outpath is not None:
            swarp_params['WEIGHTOUT_NAME'] = weight_outpath
        else:
            swarp_params['WEIGHTOUT_NAME'] = str(Path(target_outpath).with_suffix('.weight.fits'))
        if weight_inpath is not None:
            swarp_params['WEIGHT_IMAGE'] = ','.join([str(img) for img in weight_inpath])
            swarp_params['WEIGHT_TYPE'] = weight_type.upper()
        else:
            swarp_params['WEIGHT_TYPE'] = 'NONE'
        
        # When combine is False, just resample the images to the specified coordinate
        if not combine:
            swarp_params['COMBINE'] = 'N'
            swarp_params['DELETE_TMPFILES'] = 'N'
            target_outlist = [Path(swarp_params['RESAMPLE_DIR']) / (file_.stem + all_params['RESAMPLE_SUFFIX']) for file_ in target_path]
            weights_outlist = [Path(swarp_params['RESAMPLE_DIR']) / (file_.stem + '_resamp.fits')for file_ in weight_inpath] if weight_inpath is not None else []
        # When combine is True, combine the images. If combine_type == 'weighted', use the weighted mean
        else:
            swarp_params['COMBINE'] = 'Y'
            swarp_params['COMBINE_TYPE'] = combine_type.upper()
            swarp_params['DELETE_TMPFILES'] = 'Y'      
            target_outlist = [swarp_params['IMAGEOUT_NAME']]
            weights_outlist = [swarp_params['WEIGHTOUT_NAME']]

        # Input and output file settings
        if subbkg:
            swarp_params['SUBTRACT_BACK'] = 'Y'
            swarp_params['BACK_SIZE'] = box_size
            swarp_params['BACK_FILTERSIZE'] = filter_size 
        
        # Command to run SWARP
        # fill_zero_tonan: SWarp reads copies of the inputs with the exact-0 pixels of 3x3 or larger all-zero blocks set to
        # NaN (empty areas; scattered zeros are valid data, e.g. raw - integer master bias - dark, and as NaN they would
        # leave weight-0 holes about 5 px wide in the output), written under the same file names (resampled outputs are
        # named after them) to a unique temporary subdirectory of the output directory and removed afterwards.
        # The input files are only read.
        tmp_dir = Path(tempfile.mkdtemp(prefix='.swarp_input_', dir=output_dir)) if fill_zero_tonan else None
        swarp_inputs = [tmp_dir / img.name for img in target_path] if fill_zero_tonan else target_path
        all_images_str = ' '.join([str(img) for img in swarp_inputs])
        command = ['SWarp', 
                   str(all_images_str), 
                   '-c', 
                   str(swarp_configfile)]
        
        for key, value in swarp_params.items():
            command.extend([f'-{key}', str(value)])
        command_str = ' '.join(command)
        
        try:
            if fill_zero_tonan:
                from scipy.ndimage import binary_opening
                header_suffix = str(swarp_params.get('HEADER_SUFFIX', all_params.get('HEADER_SUFFIX', '.head')))
                for path, copy_path in zip(target_path, swarp_inputs):
                    with fits.open(path) as image:
                        zero_block = binary_opening(image[0].data == 0, structure = np.ones((3, 3), dtype = bool))
                        image[0].data[zero_block] = np.nan
                        image.writeto(copy_path)   # no overwrite: two inputs with the same file name raise here
                    # SWarp also reads an external header <name><HEADER_SUFFIX> next to each image
                    external_header = Path(str(path.with_suffix('')) + header_suffix)
                    if external_header.is_file():
                        shutil.copy(external_header, tmp_dir / external_header.name)

            self.print(f'RUN COMMAND: {command_str}', verbose)
            result = self.run_command(command, cwd = None, timeout = 900)
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir)
        self.print("SWARP process finished=====================", verbose)
        return True, target_outlist, weights_outlist

        
    def run_command(self, command, cwd=None, timeout=900):
        import subprocess

        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                timeout=timeout,
                check=True,
                capture_output=True,
                text=True,
            )
            return result

        except subprocess.TimeoutExpired as e:
            raise ExternalToolError(
                f"Command timed out after {timeout}s\n"
                f"Command: {' '.join(command)}"
            )

        except subprocess.CalledProcessError as e:
            raise ExternalToolError(
                f"Command failed with exit code {e.returncode}\n"
                f"Command: {' '.join(command)}\n\n"
                f"STDOUT:\n{e.stdout}\n\n"
                f"STDERR:\n{e.stderr}"
            )

        except FileNotFoundError:
            raise ExternalToolError(
                f"Executable not found: {command[0]}"
            )

        except PermissionError:
            raise ExternalToolError(
                f"Permission denied when executing: {command[0]}"
            )

        except OSError as e:
            raise ExternalToolError(
                f"OS error while executing command:\n{e}"
            )

        except Exception as e:
            raise ExternalToolError(
                f"Unexpected error while executing command:\n{e}"
            )

    def open_file_editor(self, path):
        if sys.platform.startswith("darwin"):   # macOS
            subprocess.run(["open", path])
        elif sys.platform.startswith("win"):    # Windows
            os.startfile(path)                  # type: ignore
        elif sys.platform.startswith("linux"):  # Linux
            subprocess.run(["xdg-open", path])
        else:
            raise OSError("Unsupported OS")

    def run_ds9(self, filelist: Union[str, Path, List[Union[str, Path]], np.ndarray], shell: str = '/bin/bash'):
        '''
        Parameters
        ----------
        filelist : str, Path, list, or np.ndarray
            Path or list of paths to FITS files for visualization.

        shell : str
            Shell to execute the ds9 command.

        Returns
        -------
        None

        Notes
        -----
        Opens ds9 with given FITS files using zscale and image/frame locking options.
        '''

        ds9_options = "-scalemode zscale -scale lock yes -frame lock image "
        
        # Normalize input to a list of strings
        if isinstance(filelist, (str, Path, np.str_)):
            filelist = [filelist]

        filelist = [str(f) for f in filelist]  # Convert Path or np.str_ to string
        names = " ".join(filelist)

        ds9_command = f"ds9 {ds9_options}{names} &"
        print(f'Running "{ds9_command}" in the terminal...')

        subprocess.Popen([shell, "-i", "-c", ds9_command])
        
    def to_regions(self, 
                reg_x, 
                reg_y, 
                reg_a=None,
                reg_b=None,
                reg_theta=None,
                reg_size: float = 6.0, 
                output_file_path: str = None):
        import astropy.units as u
        from regions import CirclePixelRegion, EllipsePixelRegion, PixCoord, Regions

        # Normalize input
        if isinstance(reg_x, (int, float)) and isinstance(reg_y, (int, float)):
            x_list = [reg_x]
            y_list = [reg_y]
        elif isinstance(reg_x, list) and isinstance(reg_y, list):
            x_list = reg_x
            y_list = reg_y
        else:
            x_list = list(reg_x)
            y_list = list(reg_y)
            
        N = len(x_list)

        # Normalize ellipse parameters
        def normalize_param(p, default=1.0):
            if p is None:
                return [default] * N
            elif isinstance(p, (int, float)):
                return [p] * N
            elif isinstance(p, list):
                return p
            else:
                return list(p)

        use_ellipse = reg_a is not None and reg_b is not None and reg_theta is not None
        if use_ellipse:
            a_list = normalize_param(reg_a)
            b_list = normalize_param(reg_b)
            theta_list = normalize_param(reg_theta, default=0.0)

        # Create regions
        region_list = []
        for i, (x, y) in enumerate(zip(x_list, y_list)):
            center = PixCoord(x=x, y=y)

            if use_ellipse:
                a = reg_size * a_list[i]
                b = reg_size * b_list[i]
                theta = theta_list[i]
                region = EllipsePixelRegion(center=center, width=a, height=b, angle=theta * u.deg)
            else:
                radius = float(reg_size)
                region = CirclePixelRegion(center=center, radius=radius)

            region_list.append(region)

        # Write to file
        reg = Regions(region_list)
        if output_file_path is not None:
            reg.write(output_file_path, format='ds9', overwrite=True)
            return reg
        else:
            return reg
        

        
