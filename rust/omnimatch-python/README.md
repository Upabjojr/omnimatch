# omnimatch-native

Python bindings for the [Rust port](../README.md) of omnimatch. The
`omnimatch_native` module has the matchers of the `omnimatch` package,
implemented in Rust. They take the same expression, pattern and constraint
objects and return the same substitutions:

```python
from omnimatch import Arity, NamedAtom, Operation, Pattern, Wildcard
from omnimatch_native import ManyToOneMatcher, match

f = Operation.new('f', Arity.binary)
a, b = NamedAtom('a'), NamedAtom('b')
pattern = Pattern(f(a, Wildcard.dot('x')))

print(next(match(f(a, b), pattern)))        # {x ↦ b}

matcher = ManyToOneMatcher(pattern)
matcher.add(Pattern(f(Wildcard.dot('y'), b)), label='second')
for label, substitution in matcher.match(f(a, b)):
    print(label, substitution)
```

It provides `match`, `match_anywhere`, `is_match`, `first_match` and
`ManyToOneMatcher` (`add`, `match`, `first_match`, `is_match`, `clear`, `len`).

## Building

Needs Rust 1.85 or newer (PyO3's minimum; the other crates support 1.70, so
this one is not part of their workspace). From the repository root:

```
pip install -e ".[tests]"
pip install ./rust/omnimatch-python
python -m pytest tests rust/omnimatch-python/tests
```

The main test suite also runs its matching tests through `omnimatch_native`
when it is installed. One wheel works for every CPython from 3.10 on.

## When it is faster

`benches/bench.py` compares the two implementations. Each call converts the
subject to Rust (and, in one-to-one matching, the pattern), so what counts is how
much searching there is to do. Typical results: 3 to 6 times faster for sequence
wildcards and for many patterns, 6 to 11 times for commutative operations. For
a large subject and a pattern that hardly looks at it, the conversion dominates
and the Python matcher can be faster.

## Differences from the Python matchers

* **Expressions.** `NamedAtom`, `SymbolWrapper`, `Wildcard` and `Operation` are
  supported. Other classes raise a `TypeError`, as do subclasses with their own
  `__eq__`.
* **Wrapped Python objects** (such as the numbers in `f(1, 2)`) are equal if they
  are equal in Python and have the same name. So `f(x_, x_)` does not match
  `f(1, 1.0)`, which the Python matchers accept.
* **Not lazy.** `match` computes all matches before returning an iterator. Use
  `first_match` or `is_match` when one is enough.
* **Constraints.** `FreeOf` and `EqualVariablesConstraint` run in Rust, others
  call back into Python. In `ManyToOneMatcher` a constraint with `variables`
  only receives those variables, under the names it was written with
  (`with_renamed_vars` is not called). It may be called more often than by the
  Python matchers.
* **Size limits.** Expressions nested more than 500 levels deep and patterns
  with more than 500 nodes raise a `RecursionError`.
* **Fixed-size wildcards of length other than 1** raise a `ValueError` where
  they are not supported (Python: an `AssertionError` while matching).
* **Threads.** A `ManyToOneMatcher` can be shared: calls from several threads run
  one at a time. A constraint may use other matchers, but not the one calling it.
* **Not included.** The replacement functions, `ManyToOneReplacer`, `grouped()`,
  code generation and JSON serialization.
