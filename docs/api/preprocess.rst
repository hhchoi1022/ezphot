Preprocess
==========

.. autoclass:: ezphot.methods.preprocess.Preprocess

.. note:: From 0.20.0 masters come from the master map (``ezphot.methods.mastermap``, config ``CALIBDATA_MASTERMAP``): ``get_masterframe_from_image`` and ``get_masterframe`` of an image return one ``MasterImage`` and take no ``max_days``; ``Preprocess.get_masterframe`` is removed. The notebooks in ``docs/example`` still show the old calls (``max_days=…``, ``[0]``).

Methods
-------

.. autofunction:: ezphot.methods.Preprocess.correct_bias
.. autofunction:: ezphot.methods.Preprocess.correct_dark
.. autofunction:: ezphot.methods.Preprocess.correct_flat
.. autofunction:: ezphot.methods.Preprocess.correct_bd
.. autofunction:: ezphot.methods.Preprocess.correct_bdf
.. autofunction:: ezphot.methods.Preprocess.get_masterframe_from_image
.. autofunction:: ezphot.methods.Preprocess.generate_masterframe

