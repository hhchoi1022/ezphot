Preprocess
==========

.. autoclass:: ezphot.methods.preprocess.Preprocess

.. note:: From 0.20.0 masters come from the master map (``ezphot.methods.mastermap``, config ``CALIBDATA_MASTERMAP``): ``get_masterframe_from_image`` and ``get_masterframe`` of an image return one ``MasterImage`` and take no ``max_days``; ``Preprocess.get_masterframe`` is removed. The notebooks in ``docs/example`` still show the old calls (``max_days=…``, ``[0]``).

.. note:: From 0.21.0 the 7DT linearity correction of ``correct_bdf`` uses the LAST function by default (``linearity=True`` or ``'last'``; digitised Fig. 12 of Ofek et al. 2023, every 7DT GAIN 2750 1x1 frame). ``linearity='calibration'`` gives the 0.19.0 per-camera table, ``linearity=False`` turns the correction off; the header card ``LINFUNC`` records the function used.

.. note:: From 0.22.0 the default 7DT linearity function of ``correct_bdf`` is the common 7DT function (``linearity=True`` or ``'common'``; the 2026-12-28 table ``ezphot/methods/data/linearity_function_7DT_20261228.csv``, one function for 16 cameras, other cameras and frames without a camera ID not corrected). ``linearity='last'`` gives the 0.21.0 default and ``'calibration'`` the 0.19.0 per-camera table; ``LINFUNC = 'common'`` and ``LINTAB`` = the table's sha256 record it.

Methods
-------

.. autofunction:: ezphot.methods.Preprocess.correct_bias
.. autofunction:: ezphot.methods.Preprocess.correct_dark
.. autofunction:: ezphot.methods.Preprocess.correct_flat
.. autofunction:: ezphot.methods.Preprocess.correct_bd
.. autofunction:: ezphot.methods.Preprocess.correct_bdf
.. autofunction:: ezphot.methods.Preprocess.get_masterframe_from_image
.. autofunction:: ezphot.methods.Preprocess.generate_masterframe

