Contributing
============

Bug reports, feature requests and pull requests are welcome on
`GitHub <https://github.com/voto-ocean-knowledge/glider_dashboard>`_.

Development setup
-----------------

Install the package in editable mode with the development tools, then
enable the git hooks:

.. code-block:: bash

   git clone https://github.com/voto-ocean-knowledge/glider_dashboard.git
   cd glider_dashboard
   pip install -e ".[dev]"
   pre-commit install

Conda users get ``pre-commit`` from ``environment.yml`` and only need
``pip install --no-deps -e .`` followed by ``pre-commit install``.

Tests
-----

.. code-block:: bash

   pytest
   pytest --cov --cov-report=term-missing   # with a coverage report

The tests use small synthetic datasets and need no network access.

Linting and formatting
----------------------

Code is checked and formatted with `ruff <https://docs.astral.sh/ruff/>`_,
configured in ``pyproject.toml``. After ``pre-commit install``, ruff runs
on the changed files at every commit; safe fixes and formatting are
applied automatically, so re-stage the files and commit again. To check
the whole repository, as CI does:

.. code-block:: bash

   pre-commit run --all-files

