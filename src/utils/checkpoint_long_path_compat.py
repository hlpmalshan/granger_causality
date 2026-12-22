"""Windows filename compatibility for frozen research checkpoint functions.

Only the spelling passed to the filesystem changes. The extended-length path
addresses the same file; pickle content, atomic replace and digest checks are
the original implementations. Install before importing experiment workflows.
"""
import functools
import ntpath
import os


def windows_checkpoint_path(path):
    value = os.fspath(path)
    if value.startswith("\\\\?\\"):
        return value
    absolute = ntpath.abspath(value)
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


def enable_windows_checkpoint_paths():
    if os.name != "nt":
        return False
    from src.utils import edge_uq_experiment_support as support

    def adapt(function, path_position):
        if getattr(function, "_extended_checkpoint_paths", False):
            return function

        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            arguments = list(args)
            if len(arguments) > path_position:
                arguments[path_position] = windows_checkpoint_path(arguments[path_position])
            else:
                kwargs["path"] = windows_checkpoint_path(kwargs["path"])
            return function(*arguments, **kwargs)

        wrapped._extended_checkpoint_paths = True
        return wrapped

    # checkpoint_save resolves atomic_pickle dynamically, including aliases
    # already imported by other modules. Later workflow imports also receive
    # the adapted loader, so long final names retain the frozen digest checks.
    support.atomic_pickle = adapt(support.atomic_pickle, 1)
    support.checkpoint_load = adapt(support.checkpoint_load, 0)
    return True
