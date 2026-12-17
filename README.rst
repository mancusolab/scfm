scFM
====

**Joint fine-mapping of molecular QTLs across cell types**

scFM uses matched donor genotypes and single-cell expression data to identify
candidate regulatory variants and the cell types in which each genetic effect
is active. For each gene, scFM models expression across cell types as a sum of
single effects. Each effect selects one variant and allows its effect size to
vary across cell types.

`Documentation <https://mancusolab.github.io/scfm/>`_ ·
`Python API <https://mancusolab.github.io/scfm/#api>`_ ·
`Cell-type activity <https://mancusolab.github.io/scfm/#api--active-cell-types>`_ ·
`Citation <https://mancusolab.github.io/scfm/#cite>`_

.. image:: https://raw.githubusercontent.com/mancusolab/scfm/main/docs/_static/scfm-model-overview.png
   :alt: scFM models expression as a sum of single effects and identifies credible sets and active cell types.

What scFM reports
-----------------

* **Variant fine-mapping.** ``finemap`` estimates posterior inclusion
  probabilities (PIPs) for individual variants and constructs credible sets
  for the underlying signals.
* **Cell-type activity.** For each effect with a retained credible set,
  ``active_cell_types`` uses the fitted effect covariance to calculate
  cell-type loadings and identify active cell types. An effect can be shared
  across all cell types, shared by a subset, or specific to one.

Installation
------------

In an existing `uv <https://docs.astral.sh/uv/>`_ project, install scFM
from PyPI with Python 3.9 or later.

.. code-block:: bash

   uv add scfm-qtl

The `scfm-qtl <https://pypi.org/project/scfm-qtl/>`_ package uses the import name
``scfm`` in Python.

.. code-block:: python

   from scfm.infer import finemap, active_cell_types

For each gene, prepare a donor-by-variant genotype matrix and a donor-by-cell-type
expression matrix with donors in the same order. See the
`finemap reference <https://mancusolab.github.io/scfm/#api--finemap>`_ for input
dimensions and model parameters, and the
`fit diagnostics <https://mancusolab.github.io/scfm/#api--fit-diagnostics>`_
for guidance on checking convergence.

Citing scFM
-----------

If you use scFM in your research, please cite the following preprint.

   Xinyue Rui, Zeyun Lu, Zixuan Eleanor Zhang, Yifei Dai, Nicholas Mancuso
   & Steven Gazal. **Joint fine-mapping of single-cell eQTLs resolves
   disease-relevant regulatory sharing.** *bioRxiv* (2026).

Support
-------

Report bugs and request features in the
`issue tracker <https://github.com/mancusolab/scfm/issues>`_.
For questions, contact `Camellia Rui <mailto:crui@usc.edu>`_ or
`Nicholas Mancuso <mailto:nmancuso@usc.edu>`_.

Related software
----------------

This work is developed jointly by `Mancuso Lab`_ and `Gazal Lab`_. Feel free to use other software developed by `Mancuso Lab`_:

* `SuShiE <https://github.com/mancusolab/sushie>`_ for multi-ancestry fine-mapping
* `jaxQTL <https://github.com/mancusolab/jaxqtl>`_ for count-based eQTL mapping
* `PerturbVI <https://github.com/mancusolab/perturbvi>`_ for learning gene programs from perturbation screens

.. _Mancuso Lab: https://mancusolab.github.io/
.. _Gazal Lab: https://gazal-lab.org/

scFM is distributed under the `MIT license <https://github.com/mancusolab/scfm/blob/main/LICENSE>`_.
