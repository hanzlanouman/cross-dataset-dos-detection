from __future__ import annotations

import pytest

from slowdos_rbf import plots


@pytest.fixture(autouse=True)
def _headless_figures():
    """Run the whole test suite headless.

    Figure rendering is incidental to the numeric behavior under test and pulls in matplotlib's
    native rendering stack, which can be unavailable/broken on CI or some dev hosts. Disabling it
    keeps the tests focused on data/model correctness and portable.
    """
    plots.set_figures_enabled(False)
    yield
    plots.set_figures_enabled(True)
