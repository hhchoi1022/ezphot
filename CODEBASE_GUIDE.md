# ezphot codebase guide

This document is a maintainer-oriented map of the repository. It records how the
current code fits together, where state is stored, which workflows are intended,
and which parts need extra caution. It describes the repository at commit
`d19ff5e` on 2026-08-06, including three untracked analysis scripts present in
the working tree. It is a guide to the current implementation, not a promise
that every path is production-ready.

Changes since the previous review (`fd390a2`, 2026-08-05) are almost entirely in
`ezphot/analysis`: a new twelve-script LOAO SN2026kid pipeline family (described
below). Library changes were limited to a header-comment fix in
`PhotometricCalibration` — `SEEING` is documented as arcsec and `PEEING` as
pixels, matching the actual values — plus whitespace and an unused `Path` import
in `methods/stack.py`.

## What was reviewed

The review covered all first-party Python packages, the dated analysis scripts,
the telescope and external-tool configuration trees, packaged transmission data,
Sphinx source documentation, examples, packaging files, and the small vendored
PanStitch project. Generated HTML under `docs/_build`, bytecode caches, media,
and tabular/binary data were identified and inspected structurally rather than
treated as source code.

The most useful distinction in this repository is:

- `ezphot/{configuration,imageobjects,methods,dataobjects,skycatalog,utils,helper}`
  is the reusable library.
- `ezphot/analysis` is a research workspace of date- and target-specific scripts.
- `ezphot/methods/tract7dt` is an adapter around a separate Tract7DT installation.
- `ezphot/utils/PanStitch-main` is a vendored, mostly independent utility.
- `docs/_build` and `__pycache__` directories are generated artifacts.

## One-page mental model

`ezphot` is an astronomical FITS processing and photometry toolkit. A FITS image
is wrapped in an image object, telescope metadata selects a configuration, and
method objects transform the image or create associated products. Most users
should work through `ScienceImage`, `ReferenceImage`, or `ImageSet`; these expose
the lower-level method classes through convenience methods.

```mermaid
flowchart LR
    FITS[Input FITS] --> BI[BaseImage]
    CFG[Configuration + telescope info] --> BI
    BI --> SI[ScienceImage / ReferenceImage]
    BI --> CI[CalibrationImage / MasterImage]
    SI --> IM[ImageMethod facade]
    IM --> PROC[Preprocess, masks, background, errors]
    IM --> AST[Astrometry and reprojection]
    IM --> PHOT[Photometry and calibration]
    IM --> DIA[Reference selection and subtraction]
    SI --> SIDE[Sidecars: status, info, masks, maps, catalogs]
    SI --> SET[ImageSet]
    SET --> STACK[Preparation and stacking]
    PHOT --> CAT[Catalog / CatalogSet]
    CAT --> LC[LightCurve / PhotometricSpectrum]
    SKY[SkyCatalog and query utilities] --> PHOT
    SKY --> DIA
```

The dominant execution flow is:

1. Construct an image object from a FITS path.
2. Infer observatory, CCD, readout mode, binning, filter, sky position, and other
   metadata from the header.
3. Load common and telescope-specific configuration.
4. Apply calibration, masking, background/error estimation, and astrometry.
5. Extract a catalog and calibrate its photometry against a sky catalog.
6. Optionally prepare and stack many images or subtract a reference image.
7. Save the main FITS product plus JSON-like status/info and FITS/catalog sidecars.

## Repository map

| Path | Responsibility | Main entry points |
| --- | --- | --- |
| `ezphot/__init__.py` | Version and top-level initialization | `ezphot.initialize()` |
| `ezphot/configuration` | Runtime paths, tool templates, telescope registration | `Configuration` |
| `ezphot/imageobjects` | FITS wrappers, sidecars, collections, workflow facade | `ScienceImage`, `ReferenceImage`, `ImageSet` |
| `ezphot/methods` | Image-processing algorithms and external-tool orchestration | `Preprocess`, `Stack`, `Subtract`, photometry classes |
| `ezphot/dataobjects` | Source catalogs and time/spectral products | `Catalog`, `CatalogSet`, `LightCurve`, `Spectrum` |
| `ezphot/skycatalog` | Archived/query reference catalog normalization | `SkyCatalog`, `SkyCatalogUtility` |
| `ezphot/utils` | Data browsing, remote catalog/image query, tiling and sync | `DataBrowser`, `CatalogQuerier`, `ImageQuerier` |
| `ezphot/helper` | FITS/header helpers, math, conversions, external commands | `Helper`, `PhotometryHelper` |
| `ezphot/error` | Custom exceptions | `ExternalToolError`, `PlatesolveError` |
| `ezphot/analysis` | One-off observing and research programs | Run as scripts, not package APIs |
| `docs` | Sphinx API and usage documentation | `docs/index.rst` |
| `examples` | Notebook examples | Interactive use |

The package version is `0.5.0`, requires Python 3.9 or newer, and has no
installed command-line entry point. `setup.py` reads dependencies directly from
`requirements.txt`; `MANIFEST.in` includes configuration and utility resources
and the 7DT linearity files `ezphot/methods/data/linearity_function_7DT_20261228.csv`,
`ezphot/methods/data/linearity_function_FINAL_smooth.csv` and
`ezphot/methods/data/last_fig12_digitized.csv`, and excludes `ezphot/analysis` and generated documentation.

Root maintenance files need care:

- `scan_dependency.py` is a dependency scanner left over from the former `tippy`
  package name. As written, it scans `tippy/` and overwrites `requirements.txt`,
  so it must be corrected before use.
- `update_pypl.sh` bumps the patch version in place, recursively removes build
  artifacts, builds the package, and uploads to PyPI. It is a release operation,
  not a harmless validation script.
- `.readthedocs.yaml` installs the package and `docs/requirements.txt` on Python
  3.11. `docs/conf.py` still reports release `0.3.0`, so rendered version metadata
  is behind the package version.

## Configuration and runtime state

### First-use behavior

Creating `Configuration()` is not read-only. If the common configuration folder
does not exist, construction calls `initialize()` automatically. By default this
creates and populates:

```text
~/ezphot/
├── config/
│   ├── common/
│   └── specific/<TELKEY>/
├── data/
│   ├── calibdata/
│   ├── mcalibdata/
│   ├── obsdata/
│   ├── refdata/
│   ├── scidata/
│   ├── skycatalog/archive/
│   └── connecteddata/7DT/
└── log/
```

Use a temporary or explicit `configpath` when tests must not touch the user's
home directory:

```python
from ezphot.configuration import Configuration

config = Configuration(configpath="/tmp/my-ezphot/config")
```

`ezphot.initialize(configpath=...)` is a top-level convenience wrapper. The
current Sphinx getting-started page also calls `config.initialize()` explicitly,
but construction already initializes a missing tree.

### Telescope keys

A telescope key is either:

```text
OBSERVATORY_CCD_READOUTMODE_BINxBIN
OBSERVATORY_CCD_BINxBIN
```

The key is matched against `configuration/common/observatory_info.dat` using
observatory, CCD, optional readout mode, and integer binning. Header aliases used
to infer those fields live in `observatory_info_hint.yaml`. Supported packaged
profiles currently cover 7DT/C361K variants, CBNUO, HSC, KCT, LSGT, RASA36, SAO,
and SOAO.

Each profile produces tuned SExtractor, Astrometry.net-extraction, SCAMP, SWarp,
and PSFEx configuration files. Global JSON `.config` files hold the runtime
directory locations; telescope-specific `.config` files override relevant tool
paths.

### Important configuration behavior

- Initialization copies packaged defaults into the runtime configuration tree.
- Registering a telescope regenerates its tool configs from the common templates.
- `_ensure_dirs_exist()` silently ignores directory-creation failures. If a later
  path error is surprising, verify the configured directories first.
- `BaseImage` and most helpers inherit or instantiate `Configuration`, so merely
  constructing normal library objects can trigger initialization.
- Runtime config is distinct from the checked-in templates. Editing a packaged
  template does not update an already initialized `~/ezphot/config` tree until it
  is copied or regenerated.
- Since 0.12.3, each `*.config` file is read once per process and cached; only
  this process's own writes (`register_telescope`, `initialize`) clear the cache,
  so a `.config` edited externally while a process runs is seen only after restart.

## Image object model

### Base classes

`BaseImage` is the FITS-aware base for observational images. It lazily loads data
and headers, normalizes header aliases, estimates telescope information, exposes
WCS and image metadata, creates cutouts, displays images, and can launch DS9.
Frequently used properties include `data`, `header`, `wcs`, `center`,
`pixelscale`, `observatory`, `telname`, `ccd`, `imgtype`, `objname`, `filter`,
`obsdate`, `exptime`, `gain`, `egain`, `seeing`, `zp`, and `depth`.

`DummyImage` is a lighter FITS-like base used by derived pixel products. It keeps
lazy data/header loading and common visualization/WCS behavior without all of the
observational metadata logic.

### Primary images

`ScienceImage(BaseImage, ImageMethod)` is the central workflow object. It stores
processing status and metadata, determines an organized save directory, discovers
its sidecars lazily, and exposes high-level processing methods.

`ReferenceImage` is nearly parallel to `ScienceImage`, with conversion back to a
science image and `register()`/`deregister()` support for the reference summary
table under `REFDATA_DIR`.

`CalibrationImage` represents bias, dark, and flat exposures. `MasterImage`
represents combined calibration products. Masters used for correction are chosen
from the master map JSON (`CALIBDATA_MASTERMAP`, `methods/mastermap.py`), not from
a summary table; ezphot neither reads nor writes `CALIBDATA_MASTERDIR/summary.ascii_fixed_width`.

Default save layouts are:

```text
SCIDATA_DIR/<observatory>/<telkey>/<object>/<telescope>/<filter>/
REFDATA_DIR/<observatory>/<telkey>/<object>/<telescope>/<filter>/
CALIBDATA_DIR/<observatory>/<telkey>/<image-type>/<telescope>/
CALIBDATA_MASTERDIR/<observatory>/<telkey>/<image-type>/<telescope>/
```

When required metadata is missing, image classes fall back to the input file's
parent directory. A manually assigned `savedir` overrides the organized layout.

### Status, info, and filenames

Primary image status is a fixed set of timestamped flags:

```text
BIASCOR  DARKCOR  FLATCOR  ASTROMETRY  SCAMP  ASTROALIGN  REPROJECT
BKGSUB   ZPCALC   STACK    ZPSCALE     SUBTRACT  PHOTOMETRY  MASTER
```

The main FITS file is accompanied by `<filename>.status` and `<filename>.info`.
The classes contain separate, substantially duplicated `Status` and `Info`
implementations; they are not one shared type.

For a science/reference file named `image.fits`, the save-path namespace defines:

| Product | Naming convention |
| --- | --- |
| Generic/invalid/source/cosmic/bad-pixel/subtraction masks | `.mask`, `.invalidmask`, `.srcmask`, `.crmask`, `.bpmask`, `.submask` |
| Background and noise | `.bkgmap`, `.bkgrms`, `.srcrms` |
| Weights | `.bkgweight`, `.srcweight` |
| Catalogs | `.cat`, `.refcat`, `.stampcat`; forced photometry `.circ.cat` (aperture), `.psf.cat` (PSF); `.psfcat` (`savepath.psfcatalogpath`, written only by the pre-0.10.0 PSFPhotometry) |
| Aligned/combined/coadded | `align_`, `com_`, `coadd_` prefixes |
| Scaled/convolved/subtracted/inverted | `scale_`, `conv_`, `sub_`, `inv_` prefixes |

`Mask`, `Background`, and `Errormap` derive from `DummyImage`. Their status is an
event dictionary rather than the fixed primary-image steps, and each records a
link back to its target image. `Mask.combine_mask()` supports boolean combination.
`Errormap.to_weight()` converts RMS to inverse variance; `to_rms()` performs the
inverse square-root conversion.

### ImageMethod facade

`ImageMethod` avoids forcing users to instantiate every algorithm class. It
creates and delegates to the method objects behind calls such as:

- calibration: `correct_bias`, `correct_dark`, `correct_flat`, `correct_bdf`;
- masks/background/errors: `calculate_invalidmask`, `calculate_sourcemask`,
  `calculate_bkg`, `calculate_bkgrms`;
- astrometry: `platesolve`, `reproject`;
- photometry: `photometry_sex`, forced circular/elliptical photometry,
  `photometric_calibration`, and zero/color/magnitude-term application;
- references and difference imaging: `get_referenceframe`,
  `query_referenceframe`, and `DIA`.

The direct method classes remain useful when an operation is not exposed by the
facade or when processing many heterogeneous inputs.

### ImageSet

`ImageSet` wraps a list of images and maintains original IDs plus a selected
subset. It can build a metadata table in parallel, select/exclude/divide images,
load sidecars, select quality frames, prepare a stack, and stack it. `df` describes
all images and `target_df`/`target_images` describe the current selection.

Because multiprocessing workers reconstruct or inspect image objects, code using
`ImageSet`, `Stack`, or multiprocessing query helpers should be called behind an
`if __name__ == "__main__":` guard on spawn-based platforms.

## Processing methods

### Calibration: `methods/preprocess.py`

`Preprocess` locates master frames, creates master bias/dark/flat products, and
applies bias, dark, flat, bias+dark, or full BDF correction. The implementations
use `ccdproc`, propagate relevant headers and status, and return new image objects.
Masters that are not passed directly come from the master map (`methods/mastermap.py`):
a JSON table (path: config `CALIBDATA_MASTERMAP` or `master_map=`; nothing is used
in its place when the key is missing, and new configs and the `calibdata.config`
rewritten at telescope registration get this server's production map path) that
assigns each 7DT unit and night one bias, one 100 s dark and one flat per filter,
and lists excluded and waiting intervals (format `master_selection v1`, checked on
read). `lookup` is a pure function of the header values (TELESCOP, DATE-OBS,
FILTER, GAIN, XBINNING, CCD-TEMP, CAM_ID) that returns a status (`ok`, `excluded`,
`waiting`, `error`; only the rules of the requested kinds apply);
`masters_from_map` turns a non-`ok` status into `MasterMapError` before any image
data is read and returns the masters (opened at the map's absolute `path`, read
only) and the header cards `MMAPFILE`, `MMAPMD5`, `*DAYS`, `DARKFLAG`/`FLATFLAG`,
`MCAMERA`. The map is re-read when its file state (inode, size, mtime_ns) changes.
Frames outside the map (other telescopes, 7DT LOW or 2x2) need all masters passed
directly.
Full BDF correction (`correct_bdf`, `linearity=True` by default) also divides 7DT
GAIN 2750 1x1 frames, between the dark subtraction and the flat division, by a
linearity function r(raw - bias): `True`/`'common'` = the common 7DT function
(`methods/data/linearity_function_7DT_20261228.csv` as it is, read in `_common_function`;
only the 16 cameras of `_COMMON_CAMERAS`, camera found as for `'calibration'` below),
`'last'` = the LAST function (digitised
Fig. 12 of Ofek et al. 2023, `methods/data/last_fig12_digitized.csv`, smoothed,
continued below 25.7 ADU and normalised in `_last_function`; every such frame),
`'calibration'` = the camera's function from the package table
`methods/data/linearity_function_FINAL_smooth.csv` (camera = raw `CAM_ID`, else the
`_C<id>` of the master bias file name; only cameras in the table). It is not applied again
when the input has `LINCOR = T` and records `LINCOR`, `LINFUNC` and related `LIN*` header
cards; `linearity=False` turns it off, and the separate bias/dark/flat methods never apply it.

### Masks: `methods/maskgenerator.py`

`MaskGenerator` provides:

- invalid-pixel masking for NaNs and large connected zero regions;
- source masks built from photutils segmentation, with satellite-trail bands from
  `methods/trailfinder.py` (`find_trails`, Radon transform; not exported) OR-ed in by default (`mask_trails`);
- circular masks in pixel or sky coordinates;
- cosmic-ray masks through `astroscrappy`.

### Background and uncertainty

`BackgroundGenerator` estimates 2-D background and RMS with SEP, retains an older
photutils estimator, and subtracts background maps. `ErrormapGenerator` can build
background/source RMS maps either from the observed image/SEP statistics or by
propagating calibration-frame noise. A source RMS includes source shot noise;
background RMS does not. `Errormap` can be converted to a weight map for tools
that require inverse variance.

### Astrometry and reprojection

`Platesolve` wraps Astrometry.net `solve-field` for an initial WCS and SCAMP for
catalog-based refinement. SCAMP application removes stale SIP keywords before
installing the new TPV-style solution.

`Reproject.align()` uses astroalign. `Reproject.reproject()` uses SWarp, can carry
an error/weight map, and produces invalid-pixel masks for uncovered areas. From
0.9.0 it sets image pixels with SWarp output weight <= 0 (uncovered) to NaN instead
of SWarp's 0 (`weight0_tonan=True`; DIA and stack reprojections both).

### Aperture and PSF photometry

`AperturePhotometry` supports SExtractor detection/photometry, photutils-based
photometry, and forced circular or elliptical apertures in pixel or sky
coordinates. Inputs may include a background, RMS map, and mask. Outputs are
`Catalog` objects.

`PSFPhotometry` (rewritten in 0.10.0, exported from `ezphot.methods`) is forced
PSF photometry at given positions. `build_epsf()` makes an empirical PSF from
isolated, unsaturated Gaia stars of the image (stars whose box has a second
peak, e.g. a neighbour, or with EGAIN a one-pixel spike above twice the mean
of its 8 neighbours, e.g. a cosmic ray, are dropped; median of re-centred
cut-outs, optionally per tile of an N x N or nx x ny grid, or with
`model='poly'` a per-pixel polynomial (order 3 by default in `build_epsf`; the forced_photometry recipe uses 4)
in the position fitted to all stars of the whole image (no outlier rejection;
per-star inverse-variance weights from an unweighted start, one refit) and
evaluated at the tile centres; Moffat beta 3 fallback below 20 stars in a tile;
for `'poly'` `poly_order` is the highest order: an order needs 5 x coefficients
stars and a star in each of the 3 x 3 (orders 3 and higher) or 2 x 2 (orders 2, 1) zones of
the image, else the next lower order, else the single median ePSF
(`info['psf_model']`); too few stars at `snr_lower` are re-selected at
`snr_lower_fallback`; optional
`recenter_iter` rounds of PSF-fitted star centres with the PSF first moment kept
at the array centre),
`effective_psf()` convolves a PSF with a filter kernel (e.g. a decorrelation
filter of a difference image), `psf_photometry()` fits the PSF amplitude at fixed
positions (local annulus background by default, or a constant or plane fitted
with the amplitude within the fit radius (or `bkg_radius_fwhm`); uniform or
inverse-variance weights, a given variance plane or bkgrms + Poisson; optional `recenter`:
`'offset'` one smooth image offset from the position fits of the sources above
an S/N, added to all positions (recipe default), or `'each'` per source;
`DX_PSF`/`DY_PSF`, `FLAG_PSF` bit 16; optional neighbours at fixed 0-based positions
fitted together over the union of fit circles, `NNEIGHBOR_PSF`, bit 32) and writes
`<img>.fits.psf.cat` (0-based `X_IMAGE`/`Y_IMAGE`), and `calibrate_zp()` derives
`ZP_PSF` from the image's reference stars with `photometric_calibration` on
`MAG_PSF` without touching the header. The forced_photometry recipe runs it with
the `forced_photometry_psf` config section (off by default;
default `model='poly'` of order 4 on the automatic tiling, `recenter='offset'`); on a
`sub_` image the ePSF, `ZP_PSF` and offset come from `sci_` (`CONVOL00` TEMPLATE) or
`conv_` (IMAGE, `ref_` seeing in memory) with `sci_<name>.fits.refcat` (copied by dia),
and the targets are fitted on `sub_` at fixed shifted positions with the aperture
annulus radii, a PSF empty-position noise ratio and the `conv_` host Poisson term.
The pre-0.10.0 class (SExtractor/photutils ePSF and PSFEx paths) is in git history.

### Photometric calibration

`PhotometricCalibration.photometric_calibration()` obtains an archived or queried
reference catalog, sky-matches it to detections, selects suitable stars, computes
zero points per magnitude measurement, and estimates seeing, sky level,
ellipticity, and limiting depths. It updates the FITS header and adds calibrated
catalog columns. Separate methods fit or apply zero point, color, and magnitude
terms.

Reference-source selection uses magnitude, S/N, morphology, FWHM, flags, spatial
region, and isolation constraints. Dynamic magnitude-range selection tries to
find a stable unsaturated calibration interval.

`zp_map` (default `'plane+r2+r4'`: u, v, r², r⁴; 0.13.2) fits a per-column 2-D ZP map on stars of the
whole image (same cuts, no region cut; module helpers `_fit_zp_map`/`_eval_zp_map`)
and appends `ZPPOS_<k>`/`MAGPOS_<k>` columns plus `ZPM2D_*` header keys; `ZP_*` and
`MAGSKY_*` are unchanged. New column or header names must not start with `MAG_`,
`MAGSKY_` or `ZP_` (column-prefix loops in this module, `ZP_*` shift in `stack.py`).
With `zp_map` on, the `.zp_2d.png` figure is drawn by `_plot_zp_map` (before / map / after per column, read-only,
failures only warn); with `zp_map=None` it is the older Polynomial2D fit of the ZP stars.

### Stack

`Stack.prepare_images()` can perform, in order, background subtraction, zero-point
scaling, seeing convolution, and reprojection. `stack_multiprocess()` combines
image patches with shared memory and supports mean, median, sum, and weighted
combinations plus optional clipping. It returns a stacked image and, when supplied,
a combined background RMS map. `select_quality_images()` filters on seeing, depth,
and ellipticity.

`stack_swarp()` remains in the source and documentation but is currently labeled
obsolete in the usage guide and has internal API drift; see the risk section.

### Difference imaging: `methods/subtract.py`

`Subtract` obtains or accepts a reference, aligns/reprojects images, trims to their
overlap, calls HOTPANTS, performs subtraction-image aperture photometry, filters
candidates, and creates inspection plots. It also contains reference lookup,
remote query, and reference-quality selection logic. The high-level entry is
`ScienceImage.DIA()`.

## Catalogs and science products

### Catalog and CatalogSet

`Catalog` is a lazy Astropy `Table` wrapper associated with an image through its
info sidecar. Supported semantic types include all, reference, valid, transient,
candidate, forced, PSF, and stamp catalogs. It can select sources, apply masks or
zero points, write/remove itself, display sources, and create DS9 regions or
postage-stamp products.

`CatalogSet` wraps multiple catalogs, mirrors the select/exclude/divide pattern of
`ImageSet`, selects sources across epochs, and merges catalogs by sky coordinate
while suffixing measurement columns by catalog index and retaining per-catalog
metadata.

### LightCurve and PhotometricSpectrum

`LightCurve` finds a source near a requested sky coordinate in a `CatalogSet`,
assembles its measurements across exposures, and plots detections and limits over
time with filter-specific styling.

`PhotometricSpectrum` follows the same idea across filters/wavelengths to build
and plot a photometric spectral energy distribution.

### Spectrum

`SpectrumFile` reads ASCII or FITS spectra and heuristically identifies wavelength,
flux, and error columns/units. `Spectrum` wraps a `specutils.Spectrum1D`, exposes
f-lambda, f-nu, Jy, mJy, and AB-magnitude conversions, plots spectra, and performs
synthetic photometry using `pyphot` and the packaged transmission curves.

## Sky catalogs and remote data

`CatalogQuerier` is a Vizier/Skybot frontend. Its configured choices include Gaia,
Gaia XP, 2MASS, AllWISE, Pan-STARRS1, SDSS, and Solar System objects via Skybot.

`SkyCatalog` presents normalized reference sources from archive or query paths for
APASS, Gaia/GaiaXP, Pan-STARRS1, SDSS, SkyMapper, and corrected GaiaXP products.
`SkyCatalogUtility` locates archived catalog tiles overlapping an image, combines
them, and applies reference-star filters.

`ImageQuerier` uses MOC coverage checks and HiPS2FITS image queries for configured
surveys including SkyMapper, Pan-STARRS1, SDSS, DESI, DSS, ZTF, DECaLS, and DES.
Large requested images are divided into tiles and then recombined as a
`ReferenceImage`. `imagequerier_standalone.py` is an older duplicate implementation.

`Tiles` reads the packaged 7DT tile geometry and finds point or aperture overlaps.
It uses Astropy coordinates plus Shapely planar polygons and can visualize the
matching tiles. `SDTDataQuerier` discovers `7DT??` directories and invokes `rsync`
to synchronize observational or processed data. `SkyMapperStitch` is a legacy
SkyMapper download/mask/stitch workflow.

Smaller utility modules are less integrated with the public API:

- `ImageFormatter` subclasses `DataBrowser` to search FITS files and check or
  rewrite required header fields.
- `FilterRegister` in `update_new_transmission.py` reads, normalizes, plots, and
  describes local/pyphot filter curves.
- `timeout.py` provides a Unix `SIGALRM` decorator.
- `update_refinfo.py` is empty in this snapshot.
- PanStitch contains a Pan-STARRS1 downloader and a minimal SWarp list/stitch
  wrapper; its test directory is a usage sample rather than ezphot coverage.

`skycatalog/conversion.py` collects empirical color transformations among APASS,
Pan-STARRS1, SDSS, SkyMapper, and JH-style systems. Treat these as domain formulas
that need validation for a particular calibration range, not general-purpose
unit conversions.

## Helpers and external programs

`Helper` combines `PhotometryHelper` and `AnalysisHelper`. Despite the exports in
`helper/__init__.py`, it does not inherit `Queryhelper` or `SpectroscopyHelper`.

`PhotometryHelper` is the broad infrastructure layer: FITS/header normalization,
telescope inference, time/coordinate conversion, table matching/grouping,
convolution/alignment, memory reporting, DS9 regions, and wrappers for external
commands. `run_command()` centralizes subprocess execution, timeout handling, and
error reporting.

`AnalysisHelper` contains file-format adapters, HESMA/Polin readers, physical and
photometric conversions, interpolation, and a Planck function. `OperationHelper`
contains small numba-compiled array operations. `SpectroscopyHelper` and
`Queryhelper` are separate specialized helpers.

The following executables or external environments are expected by some paths and
are not supplied by `pip install ezphot`:

| Capability | External dependency |
| --- | --- |
| Initial WCS | Astrometry.net `solve-field` |
| Detection/catalog extraction | SExtractor / Source Extractor |
| Astrometric refinement | SCAMP |
| Resampling/coaddition | SWarp |
| PSF model generation | PSFEx |
| Difference imaging | HOTPANTS |
| Interactive FITS display | SAOImage DS9 |
| 7DT data transfer | `rsync` |
| Tractor multiband fitting | Conda plus separately installed `tract7dt` CLI |

Remote paths also require network access to services used by Astroquery, Vizier,
Skybot, HiPS2FITS/MOC, and survey-specific APIs.

## Tract7DT adapter

`methods/tract7dt/configuration.py` models the external pipeline's YAML using
dataclasses for input/output paths, scaling, crop/overlay checks, saturation and
bright masks, logging, ePSF construction, patching, fitting, Moffat behavior,
merge behavior, and zero-point handling.

`Formatter` writes an image list and creates the multiband target input CSV by
matching supplied target coordinates to per-filter catalogs. `Tract7DTRunner`
creates `~/tract7dt/<id>` by default, registers targets and a reference catalog,
writes YAML, invokes `conda run -n <env> tract7dt run --config ...`, and converts
the final output into an ezphot `.tract7dtcat`. `wrapper.py` is an older alternate
launcher.

The directory also contains sample/run artifacts (`sample.yaml`, input lists,
catalogs, and images). These are examples, not library resources required by the
runner.

## Analysis workspace

The 67 Python files in `ezphot/analysis` are research scripts in two styles: the
older files are notebook-style, commonly divided with `#%%` cells, while the
newer LOAO SN2026kid family (260805/260806) consists of argparse CLI scripts with
`__main__` guards. They are excluded from distribution by `MANIFEST.in`, are not
imported by the package, and frequently contain absolute paths, target names,
observation dates, and machine-specific assumptions.

The main families are:

- preprocessing, stacking, and photometry for named 7DT/LOAO/HSC targets;
- difference-imaging studies for S250206dm, S250725j, S250830bp, SN2021aefx,
  SN2025fvw, S251112cm, T01318, T02385, T06911, and T08803;
- GaiaXP/CALSPEC synthetic-photometry, shifted-catalog, and filter-zero-point
  experiments;
- Tract7DT version/test programs;
- catalog aggregation, variability/depth/seeing checks, target selection,
  visualizations, PNG/video generation, and calibration-frame diagnostics;
- the LOAO SN2026kid batch pipeline (see next subsection).

### LOAO SN2026kid pipeline (260805/260806 family)

Twelve scripts form a resumable batch pipeline for LOAO observations of
SN2026kid in NGC 5907. Unlike the older analysis files, all are argparse CLIs
(two small ones use module constants instead of argparse). The intended stage
order and its deliberate method choices are:

0. `260805_make_loao_masterframes.py` — nightly master bias/dark/flat for every
   observing night. Deliberately pure NumPy/Astropy (not the ezphot combiner);
   writes `loao_master_manifest.csv`, optionally registers into the
   `MasterImage` summary table under a portalocker lock.
1. `260805_process_loao_sn2026kid.py` — one-night preprocessing worker: resolves
   exact-night masters from the manifest, applies `Preprocess.correct_bdf`,
   writes science FITS plus `.bpmask` sidecars, renames `NGC5907`→`SN2026kid`
   while preserving provenance headers.
   `260805_preprocess_all_loao_sn2026kid.py` fans this out over all nights via
   subprocess; `260805_validate_loao_preprocess.py` is the QC gate.
2. `260805_astrometry_all_loao_sn2026kid.py` — plate-solves every image with
   Astrometry.net via `Helper.run_astrometry`. SCAMP and astroalign are
   deliberately NOT used for this dataset.
   `260805_validate_loao_astrometry.py` is the QC gate;
   `260805_scamp_recover_loao_astrometry.py` re-solved failures with SCAMP, and
   `260806_replace_scamp_with_astrometry_net.py` then rolled those back to
   astrometry.net so the astrometric method is homogeneous — read the pair as
   "SCAMP was tried, then reverted".
3. `260805_photometry_loao_sn2026kid.py` (~1900 lines) — the shared library of
   the family and its heaviest ezphot user. Per night: source and invalid
   masks plus an NGC 5907 host-galaxy ellipse mask (SIMBAD size × 1.25), SEP
   background and RMS maps computed per science image, SExtractor aperture
   photometry with annulus (apertures 3/5/7/10″, 7″ primary), photometric
   calibration against APASS or Pan-STARRS1 via `SkyCatalog` (GaiaXP
   deliberately not used; `save_fig=True`), per-filter stacks centered on fixed
   WCS CRVAL1/CRVAL2 via `Stack.prepare_images`/`stack_multiprocess`, then
   photometry and calibration on the stacks, and QC PNGs.
4. `260805_run_all_loao_sn2026kid.py` — end-to-end orchestrator fusing
   preprocess + photometry per night, resumable via report inspection and
   version-string constants; designed to be sharded into early/late date ranges
   which `260805_merge_loao_batch_reports.py` joins (it polls forever with no
   timeout).
5. `260805_plot_loao_sn2026kid_lightcurve.py` — final product: `LightCurve`
   over a `CatalogSet` found through `DataBrowser`, 10″ aperture, filter
   offsets disabled, and an `ascii.fixed_width` magnitude table with obsdate
   rows × filter columns.

Cross-cutting facts a maintainer needs:

- Every script hardcodes `/qso/data6/obsdata/LOAO` (raw, read-only) and
  `/home/hhchoi1022/ezphot/{data,log}` (products); the two validators pin a
  one-off timestamped log directory. These are host-specific, unrelated to the
  repo checkout.
- Three scripts (`astrometry_all`, `scamp_recover`, `replace_scamp`)
  `importlib`-load the photometry script by filename because a digit-leading
  name cannot be imported normally. Renaming or editing its module-level
  constants changes all three consumers, and `run_all` duplicates its
  `BACKGROUND_MASK_VERSION`/`STACK_CENTER_VERSION` constants — bumping one copy
  without the other silently disables resume-reuse.
- Shared idioms: atomic JSON report writes (tmp + `os.replace` — except
  `replace_scamp`, which writes non-atomically), FITS `CHECKSUM`/`DATASUM` on
  every product, raw files never mutated, resumability via header-provenance
  version strings.
- Workarounds encoding real upstream issues (see the risk section): the iKon
  pixel-scale registry patch, `/tmp` staging around spaces in `1.0-m KASI`,
  `solve_astrometry_safe` protecting inputs from an in-place solve-field
  failure path, and inline APASS→Cousins transforms duplicated from
  `skycatalog/conversion.py`.

Use these scripts as provenance and worked examples. Before reusing one, replace
absolute paths, inspect its current cell ordering, and run a syntax check. Several
files deliberately contain pasted tables or incomplete interactive cells and are
not valid standalone Python in the current snapshot.

## Practical starting points

### Load and inspect an image

```python
from ezphot.imageobjects import ScienceImage

image = ScienceImage("/data/example.fits")
print(image.info)
print(image.status)
print(image.wcs)
image.show()
```

Construction infers telescope configuration from the FITS header. If inference
is ambiguous, pass a compatible `telinfo` row or fix/register the header mapping.

### Discover organized data

```python
from ezphot.utils import DataBrowser

browser = DataBrowser("scidata")
browser.objname = "T00528"
browser.filter = "r"
images = browser.search("*.fits", return_type="science")
```

For `return_type="path"`, the result is grouped by telescope. Object return types
produce an `ImageSet`; catalog queries produce a `CatalogSet`; `imginfo` produces
an Astropy table.

### Typical single-image preparation

```python
from ezphot.imageobjects import ScienceImage

image = ScienceImage("/data/example.fits")
image = image.correct_bdf(save=True)
image = image.platesolve(save=True)
invalid = image.calculate_invalidmask(save=True)
sources = image.calculate_sourcemask(save=True)
background = image.calculate_bkg(
    target_ivpmask=invalid,
    target_srcmask=sources,
    save=True,
)
bkgrms = image.calculate_bkgrms(
    target_ivpmask=invalid,
    target_srcmask=sources,
    save=True,
)
catalog = image.photometry_sex(
    target_bkg=background,
    target_bkgrms=bkgrms,
    target_mask=invalid,
    save=True,
)
```

Signatures have evolved faster than the examples in places. Confirm a method's
current signature with `help(image.method_name)` or the source before launching a
large batch.

### Work with a set

```python
from ezphot.imageobjects import ImageSet

image_set = ImageSet(list_of_science_images)
print(image_set.df)
selected = image_set.select_images("FILTER", ["r"])
stacked, stacked_rms = selected.stack(n_proc=4)
```

Selection methods update or return the active subset according to their current
implementation; inspect `target_images` before a destructive or expensive step.

## Current risks and maintenance notes

These observations describe the reviewed snapshot and were not repaired as part
of writing this guide.

### Security

- `helper/queryhelper.py` no longer carries default ATLAS credentials (see
  `CHANGELOG.md`, Unreleased). `Queryhelper.query_atlas_lightcurve()` takes the token from
  the `token` argument, else the `ATLAS_TOKEN` environment variable, else
  `~/ezphot/config/atlas.config` (JSON: `{"ATLAS_TOKEN": "..."}`), and raises
  `ValueError` if none is set. The previously hard-coded username, password and
  token remain in the public git history and must be rotated on the service side.

### Known broken or stale paths

- `Stack.stack_swarp()` calls `prepare_images()` with keyword names that the
  current `prepare_images()` signature does not accept. `ImageQuerier.query()`
  also passes `pixel_scale` to `stack_swarp()`, whose explicit signature does not
  define it. The SWarp stacking/query-reassembly path therefore needs API repair
  and tests before use.
- `ErrormapGenerator.calculate_sourcerms_from_propagation()` contains a malformed
  numexpr expression around the flat-field term (`/fcf mflat_map`). That path is
  expected to fail when evaluated.
- `Errormap.target_img` imports `ScienceImage` from `tippy.imageobjects` instead of
  `ezphot.imageobjects`.
- `skycatalog/conversion.py` defines `PANSTARRS1_to_SDSS` twice; the second
  definition silently replaces the first.
- `imageobjects/imageset copy.py` and `utils/imagequerier_standalone.py` are stale
  duplicate implementations and can diverge from their active counterparts.
- Documentation calls the SWarp stacking route obsolete, while code still calls
  it from remote reference-image assembly.
- `ImageFormatter.search_files()` passes a `folder` keyword to `DataBrowser.search()`,
  but that method currently has no `folder` parameter.
- `update_new_transmission.py` runs example statements at import time, including
  constructing `FilterRegister`; do not import it as a passive utility until the
  example is protected by a main guard.

### Upstream issues surfaced by the LOAO SN2026kid scripts

The 260805 pipeline contains workarounds whose proper fixes live in the library
or configuration:

- `observatory_info.dat` reports the E2V 2x2 pixel scale (0.794″) for the LOAO
  iKon detector; the correct value is 0.356″. The photometry script patches the
  `Helper.get_telinfo` result at runtime. The real fix belongs in the registry.
- Telescope names containing spaces (`1.0-m KASI`) are truncated by SExtractor
  2.25, SWarp, and solve-field path handling. The scripts stage work into `/tmp`
  and copy products back; any library path that passes such directories to
  external tools is affected.
- The Astrometry.net wrapper had an in-place failure path that removed the
  input image when solve-field failed (up to 0.13.x). From 0.14.0 an in-place
  `Helper.run_astrometry` moves the input back from `<stem>_tmp.fits` unless
  the solve succeeded and wrote its output; a killed process can still leave
  the input under the `_tmp.fits` name. `solve_astrometry_safe` in the
  photometry script solves in a temp directory and `os.replace`s as protection.

### Mutation and deletion hazards

- `PhotometryHelper.run_swarp(fill_zero_tonan=True)` changes zero-valued pixels
  (from 0.9.0 only those in 3x3 or larger all-zero blocks; scattered zeros stay 0)
  to NaN in same-name copies of the inputs, written to a temporary `.swarp_input_*`
  directory under the output directory and removed after SWarp; the inputs are only
  read. Versions up to 0.7.10 rewrote the inputs in place, so files processed by
  them may already hold NaN where they had zeros. Still do not assume the SWarp
  wrappers are input-preserving: `Reproject.reproject(overwrite=True)` writes its
  output to the image's save path, which is the input file itself when the savedir
  is the input's folder.
- `BaseImage.rename()` unlinks an existing destination before renaming.
- `write()` methods generally use FITS overwrite behavior.
- `remove()` methods can delete the main object and connected sidecars. Inspect
  `connected_files` and the resolved save path first.
- Several stacking/preparation paths optionally clear or remove intermediates.
- Reference registration updates a shared summary file. Portalocker is a
  dependency, but review the exact registration path before concurrent writers.
  (Master registration was removed in 0.20.0; the master map is only read.)

### Robustness and maintainability

- Broad `except:`/`except Exception: pass` blocks occur throughout query,
  configuration, metadata, and processing code and can turn real failures into
  missing products or `None` values.
- Status/info/save-path logic is duplicated across image classes, increasing the
  chance of behavioral drift.
- There are mutable list/dict defaults in public APIs. Avoid mutating caller or
  default objects, and prefer fresh values when extending the code.
- Eager package exports plus local imports are used to manage circular dependency
  pressure among image and method classes. When adding imports, test a clean
  interpreter import rather than only a warmed notebook.
- `DataBrowser("mcalibdata")` and `MasterImage.savedir` should be compared before
  relying on discovery: their hierarchy construction has differed in code.
- Domain calculations mix pixels, arcseconds, degrees, ADU, electrons, and several
  flux conventions. Preserve units explicitly when changing an algorithm.

### Syntax and test state

There is no dedicated first-party unit-test suite or CI configuration in the
repository. The notebooks, Sphinx examples, PanStitch sample, and files with
`test` in `ezphot/analysis` are examples/experiments rather than regression tests.

A read-only AST parse (re-run 2026-08-06 over the 137 package Python files,
including analysis) found the same nine invalid analysis scripts as the previous
review:

```text
ezphot/analysis/250911_S250830bp_DIA.py
ezphot/analysis/251120_test_T00290.py
ezphot/analysis/260204_GaiaXP_corr_compare_with_calspec.py
ezphot/analysis/260209_compare_gaiaXP_and_gaiaXP_cor.py
ezphot/analysis/260615_calspec_process.py
ezphot/analysis/260618_calspec_process.py
ezphot/analysis/260630_new_filter_zp.py
ezphot/analysis/260720_process_dhkim.py
ezphot/analysis/260723_proces_images_for_Young.py
```

The reusable package files parsed successfully in that scan. It does not prove
imports or runtime workflows succeed, because imports may initialize user state
and many functions require external binaries, catalogs, network services, and
real astronomical data.

## Where to make a change

| Desired change | Start here | Also check |
| --- | --- | --- |
| Support a new FITS header spelling | `helper/photometryhelper.py` | `observatory_info_hint.yaml`, `BaseImage` |
| Add a telescope/camera | `configuration/common/observatory_info.dat` | `Configuration.register_telescope()`, specific templates |
| Change output organization | Relevant image object's `savedir`/`savepath` | `DataBrowser.searchpath`, summary registration |
| Add a processing step | `methods/<operation>.py` | `ImageMethod`, `Status.PROCESS_STEPS`, docs |
| Add a sidecar type | Primary image `savepath` and lazy property | sidecar class, copy/remove/connected-files logic |
| Change aperture catalog columns | `methods/aperturephotometry.py` | `Catalog`, calibration, analysis scripts |
| Change photometric calibration | `methods/photometriccalibration.py` | `SkyCatalog`, color conversions, header keys |
| Change stack preparation | `methods/stack.py` | `ImageSet`, `ImageQuerier`, error-map propagation |
| Change subtraction candidates | `methods/subtract.py` | `Catalog` types, masks, visualization |
| Add a survey catalog | `utils/catalogquerier.py` or `imagequerier.py` | `SkyCatalog`, normalization and coverage |
| Add a filter curve | `configuration/common/transmission` | `FilterRegister`, `Spectrum.synphot()` |
| Change Tract7DT YAML | `methods/tract7dt/configuration.py` | `Formatter`, runner, external version |
| Change the LOAO SN2026kid pipeline | `analysis/260805_photometry_loao_sn2026kid.py` | its `importlib` consumers, duplicated version constants in `260805_run_all_*` |

## Suggested verification strategy

Because the repository lacks regression tests, add narrow tests around the layer
being changed and isolate user state:

1. Parse all Python source with `ast.parse` without generating bytecode.
2. Initialize configuration under a temporary directory and assert generated
   common/specific paths.
3. Build minimal synthetic FITS headers for each supported telescope-key shape.
4. Exercise pure-Python masks, background, catalog, and conversion functions with
   small arrays/tables.
5. Mock external commands at `PhotometryHelper.run_command()` for wrapper tests.
6. Run opt-in integration tests only when the relevant binary and real reference
   data are available.
7. For end-to-end changes, verify the FITS output, status flag, info JSON, header
   provenance, sidecar paths, and cleanup behavior—not only the return object.

## Recommended reading order

For a new maintainer, this sequence gives the fastest accurate model:

1. `README.md`, `ezphot/__init__.py`, and `configuration/configuration.py`.
2. `imageobjects/baseimage.py`, then `scienceimage.py` and `imagemethod.py`.
3. The method module for the workflow being changed.
4. `helper/photometryhelper.py`, especially metadata normalization and external
   command wrappers.
5. `dataobjects/catalog.py` and `skycatalog/skycatalog.py` for photometric work.
6. `imageobjects/imageset.py` and `methods/stack.py` for batch work.
7. `methods/subtract.py` for difference imaging.
8. Relevant Sphinx usage pages and dated analysis scripts as examples, checking
   them against current signatures rather than treating them as authoritative.
