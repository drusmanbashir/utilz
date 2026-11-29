"""Lazy debugger entry: `tr()` imports ipdb (and so IPython) only when a breakpoint is hit."""

import sys


def tr():
    import ipdb

    ipdb.set_trace(frame=sys._getframe(1))


def ipython_shell():
    """Running IPython shell, or None. No shell can run unless IPython is already imported."""
    if "IPython" not in sys.modules:
        return None
    shell = sys.modules["IPython"].get_ipython()
    return shell
