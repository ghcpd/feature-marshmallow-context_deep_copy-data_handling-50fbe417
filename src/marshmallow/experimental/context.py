"""Helper API for setting serialization/deserialization context.

Example usage:

.. code-block:: python

    import typing

    from marshmallow import Schema, fields
    from marshmallow.experimental.context import Context


    class UserContext(typing.TypedDict):
        suffix: str


    UserSchemaContext = Context[UserContext]


    class UserSchema(Schema):
        name_suffixed = fields.Function(
            lambda user: user["name"] + UserSchemaContext.get()["suffix"]
        )


    with UserSchemaContext({"suffix": "bar"}):
        print(UserSchema().dump({"name": "foo"}))
        # {'name_suffixed': 'foobar'}

Nested contexts with mapping values are automatically merged so that inner
contexts inherit keys from the outer scope:

.. code-block:: python

    AppContext = Context[dict]

    with AppContext({"locale": "en", "debug": False}):
        with AppContext({"debug": True}):
            ctx = AppContext.get()
            # ctx == {"locale": "en", "debug": True}

Context snapshots can be used to safely pass context across thread
boundaries:

.. code-block:: python

    import threading

    AppContext = Context[dict]

    with AppContext({"user": "alice"}):
        snap = AppContext.snapshot()

        def worker():
            with AppContext.restore(snap):
                print(AppContext.get())  # {"user": "alice"}

        t = threading.Thread(target=worker)
        t.start()
        t.join()
"""

from __future__ import annotations

import contextlib
import contextvars
import typing
from collections.abc import Mapping

from marshmallow.utils import merge_dicts

try:
    from types import EllipsisType
except ImportError:  # Python<3.10
    EllipsisType = type(Ellipsis)  # type: ignore[misc]

_ContextT = typing.TypeVar("_ContextT")
_DefaultT = typing.TypeVar("_DefaultT")


def _copy_context_value(
    value: typing.Any, *, _memo: dict[int, typing.Any] | None = None
) -> typing.Any:
    """Recursively copy builtin containers while preserving arbitrary objects."""
    if _memo is None:
        _memo = {}

    value_id = id(value)
    if value_id in _memo:
        return _memo[value_id]

    if isinstance(value, dict):
        copied: dict[typing.Any, typing.Any] = {}
        _memo[value_id] = copied
        copied.update(
            {
                key: _copy_context_value(item, _memo=_memo)
                for key, item in value.items()
            }
        )
        return copied
    if isinstance(value, list):
        copied = []
        _memo[value_id] = copied
        copied.extend(_copy_context_value(item, _memo=_memo) for item in value)
        return copied
    if isinstance(value, tuple):
        copied = tuple(_copy_context_value(item, _memo=_memo) for item in value)
        _memo[value_id] = copied
        return copied
    if isinstance(value, set):
        copied = {_copy_context_value(item, _memo=_memo) for item in value}
        _memo[value_id] = copied
        return copied
    return value


class Context(contextlib.AbstractContextManager, typing.Generic[_ContextT]):
    """Context manager for setting and retrieving context.

    :param context: The context to use within the context manager scope.
    :param merge: If ``True`` (the default) and both the current and new
        context values are mappings, the new context will be merged on top
        of the existing one so that unset keys are inherited from the outer
        scope.  Set to ``False`` to fully replace the context instead.

    .. note::
        When the context value is a ``dict``, builtin container values are
        copied on entry so that external mutations to the original mapping
        do not affect the active context scope.
    """

    _context_var: typing.ClassVar[contextvars.ContextVar] = contextvars.ContextVar(
        "context"
    )

    def __init_subclass__(cls, **kwargs: typing.Any) -> None:
        super().__init_subclass__(**kwargs)
        # Each subclass gets its own ContextVar for isolation.
        cls._context_var = contextvars.ContextVar(f"context_{cls.__qualname__}")

    def __init__(self, context: _ContextT, *, merge: bool = True) -> None:
        self.context = context
        self._merge = merge
        self.token: contextvars.Token | None = None

    def __enter__(self) -> Context[_ContextT]:
        effective_context: typing.Any = self.context
        if self._merge and isinstance(self.context, Mapping):
            try:
                parent = self._context_var.get()
            except LookupError:
                parent = None
            if parent is not None and isinstance(parent, Mapping):
                effective_context = merge_dicts(parent, self.context)
        # Copy builtin container values to isolate the active context from
        # external mutations without duplicating arbitrary service objects.
        if isinstance(effective_context, dict):
            effective_context = _copy_context_value(effective_context)
        self.token = self._context_var.set(effective_context)
        return self

    def __exit__(self, *args, **kwargs) -> None:
        self._context_var.reset(typing.cast("contextvars.Token", self.token))

    @classmethod
    def exists(cls) -> bool:
        """Return ``True`` if a context value is currently set.

        Unlike :meth:`get`, this never raises :exc:`LookupError`.
        """
        try:
            cls._context_var.get()
        except LookupError:
            return False
        return True

    @classmethod
    def snapshot(cls) -> _ContextT:
        """Capture the current context value.

        This is useful for propagating context across thread or async
        boundaries.  The returned value can later be passed to
        :meth:`restore` to re-establish the context in another scope.

        :raises LookupError: If no context is currently set.
        """
        return cls._context_var.get()

    @classmethod
    def restore(cls, value: _ContextT, *, merge: bool = False) -> Context[_ContextT]:
        """Create a new :class:`Context` from a previously captured *value*.

        Intended for use with :meth:`snapshot`::

            snap = MyContext.snapshot()
            with MyContext.restore(snap):
                ...

        :param value: A context value, typically obtained from :meth:`snapshot`.
        :param merge: Whether to merge with a surrounding context.
        """
        return cls(value, merge=merge)

    @classmethod
    def get(cls, default: _DefaultT | EllipsisType = ...) -> _ContextT | _DefaultT:
        """Get the current context.

        :param default: Default value to return if no context is set.
            If not provided and no context is set, a :exc:`LookupError` is raised.
        """
        if default is not ...:
            return cls._context_var.get(default)
        return cls._context_var.get()
