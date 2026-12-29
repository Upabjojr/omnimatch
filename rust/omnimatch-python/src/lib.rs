//! Python bindings: the matchers of the Rust port for the expression, pattern
//! and constraint objects of the `omnimatch` Python package. See `README.md`.

mod convert;
mod search;
mod values;

use std::cell::RefCell;
use std::sync::{Arc, Mutex, MutexGuard};

use omnimatch::{MatchError, Pattern, Substitution};
use pyo3::exceptions::{PyRecursionError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyList, PyTuple};

use convert::{Objects, PatternInfo, Types};
use search::{convert_constraint, ConstraintIds, Search, MAX_PATTERN_NODES};
use values::Values;

fn convert_pattern(
    pattern: &Bound<'_, PyAny>,
    objects: &mut Objects,
    values: &mut Values,
    ids: &mut ConstraintIds,
) -> PyResult<(Pattern, PatternInfo)> {
    let py = pattern.py();
    if !pattern.is_instance(Types::get(py)?.pattern.bind(py))? {
        return Err(PyTypeError::new_err(format!("expected a Pattern, got {}", pattern.get_type().name()?)));
    }
    let (expression, info) = objects.pattern(&pattern.getattr(intern!(py, "expression"))?, values)?;
    if info.nodes > MAX_PATTERN_NODES {
        return Err(PyRecursionError::new_err(format!("pattern has more than {MAX_PATTERN_NODES} nodes")));
    }
    let constraints = pattern
        .getattr(intern!(py, "constraints"))?
        .try_iter()?
        .map(|c| convert_constraint(&c?, ids))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((Pattern::with_constraints(expression, constraints), info))
}

fn match_error(error: MatchError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

// ─── one-to-one ──────────────────────────────────────────────────────────────

/// Convert the arguments and run `body` on them.
fn one_to_one<R>(
    subject: &Bound<'_, PyAny>,
    pattern: &Bound<'_, PyAny>,
    body: impl FnOnce(&Search, &omnimatch::Expr, &Pattern) -> PyResult<R>,
) -> PyResult<R> {
    let (mut objects, mut values) = (Objects::default(), Values::default());
    // the subject first: its objects take precedence in the results
    let subject = objects.subject(subject, &mut values)?;
    let (pattern, info) = convert_pattern(pattern, &mut objects, &mut values, &mut ConstraintIds::default())?;
    if info.long_fixed_named_commutative {
        return Err(PyValueError::new_err(
            "named fixed-size wildcards with length != 1 are not supported in commutative operations",
        ));
    }
    Search::run(None, objects, info.nodes, |search| body(search, &subject, &pattern))
}

/// Call `f` with every match until it returns false.
fn for_each_match(
    subject: &Bound<'_, PyAny>,
    pattern: &Bound<'_, PyAny>,
    mut f: impl FnMut(&Search, Substitution) -> PyResult<bool>,
) -> PyResult<()> {
    let py = subject.py();
    one_to_one(subject, pattern, |search, subject, pattern| {
        omnimatch::for_each_match(subject, pattern, &mut |s| search.on_match(py, || f(search, s)))
            .map(|_| ())
            .map_err(match_error)
    })
}

/// Iterate over the substitutions with which the pattern matches the subject.
///
/// All matches are computed before the first one is returned; use first_match
/// or is_match if one is enough.
#[pyfunction]
#[pyo3(name = "match")]
fn match_<'py>(subject: &Bound<'py, PyAny>, pattern: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = subject.py();
    let out = PyList::empty(py);
    for_each_match(subject, pattern, |search, s| {
        out.append(search.to_python().substitution(py, &s)?)?;
        Ok(true)
    })?;
    Ok(out.try_iter()?.into_any())
}

/// The first match of the pattern, or None.
#[pyfunction]
fn first_match<'py>(subject: &Bound<'py, PyAny>, pattern: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let mut found = None;
    for_each_match(subject, pattern, |search, s| {
        found = Some(search.to_python().substitution(subject.py(), &s)?);
        Ok(false)
    })?;
    Ok(found)
}

/// True if the pattern matches the subject.
#[pyfunction]
fn is_match(subject: &Bound<'_, PyAny>, pattern: &Bound<'_, PyAny>) -> PyResult<bool> {
    let mut found = false;
    for_each_match(subject, pattern, |_, _| {
        found = true;
        Ok(false)
    })?;
    Ok(found)
}

/// Iterate over the matches of the pattern with any subexpression of the
/// subject, as (substitution, position) pairs.
#[pyfunction]
fn match_anywhere<'py>(subject: &Bound<'py, PyAny>, pattern: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = subject.py();
    let out = one_to_one(subject, pattern, |search, subject, pattern| {
        let out = PyList::empty(py);
        for (s, position) in omnimatch::match_anywhere(subject, pattern).map_err(match_error)? {
            out.append((search.to_python().substitution(py, &s)?, PyTuple::new(py, position)?))?;
        }
        Ok(out)
    })?;
    Ok(out.try_iter()?.into_any())
}

// ─── many-to-one ─────────────────────────────────────────────────────────────

/// A pattern's label, compared with Python's `==`.
struct Label(Py<PyAny>);

impl PartialEq for Label {
    fn eq(&self, other: &Self) -> bool {
        // labels whose comparison fails are kept apart
        Python::attach(|py| self.0.is(&other.0) || self.0.bind(py).eq(other.0.bind(py)).unwrap_or(false))
    }
}

struct Inner {
    matcher: omnimatch::ManyToOneMatcher<Label>,
    objects: Arc<Objects>,
    values: Values,
    constraint_ids: ConstraintIds,
    /// Size of the largest pattern.
    pattern_nodes: usize,
}

impl Inner {
    fn clear(&mut self) {
        self.matcher.clear();
        self.values.forget_subjects();
    }
}

thread_local! {
    /// Addresses of the matchers this thread is using.
    static IN_USE: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

struct InUse;

impl Drop for InUse {
    fn drop(&mut self) {
        IN_USE.with(|u| u.borrow_mut().pop());
    }
}

/// Matches a subject against many patterns at once.
///
/// ManyToOneMatcher(*patterns, rename=True)
#[pyclass(frozen, module = "omnimatch_native")]
struct ManyToOneMatcher {
    inner: Mutex<Inner>,
}

impl ManyToOneMatcher {
    /// Lock the matcher: its caches are not safe to share. Other threads wait;
    /// a constraint using the matcher that is calling it gets an exception.
    fn lock<'a>(&'a self, py: Python<'_>) -> PyResult<(MutexGuard<'a, Inner>, InUse)> {
        let address = self as *const Self as usize;
        if IN_USE.with(|u| u.borrow().contains(&address)) {
            return Err(PyRuntimeError::new_err("the matcher is already in use by the constraint's caller"));
        }
        let guard = self
            .inner
            .lock_py_attached(py)
            .map_err(|_| PyRuntimeError::new_err("the matcher is unusable after an internal error"))?;
        IN_USE.with(|u| u.borrow_mut().push(address));
        Ok((guard, InUse))
    }

    /// Call `f` with every match until it returns false.
    fn for_each_match(
        &self,
        subject: &Bound<'_, PyAny>,
        mut f: impl FnMut(&Search, &Label, Substitution) -> PyResult<bool>,
    ) -> PyResult<()> {
        let py = subject.py();
        let (mut inner, _in_use) = self.lock(py)?;
        let inner = &mut *inner;
        if inner.values.is_full() {
            inner.clear();
        }
        let mut own = Objects::default();
        let subject = own.subject(subject, &mut inner.values)?;
        let result = Search::run(Some(inner.objects.clone()), own, inner.pattern_nodes, |search| {
            let _ = inner.matcher.for_each_match(&subject, &mut |label, s| search.on_match(py, || f(search, label, s)));
            Ok(())
        });
        if result.is_err() {
            // operand matches cached after a constraint failed are incomplete
            inner.matcher.clear();
        }
        result
    }
}

#[pymethods]
impl ManyToOneMatcher {
    #[new]
    #[pyo3(signature = (*patterns, rename = true))]
    fn new(patterns: &Bound<'_, PyTuple>, rename: bool) -> PyResult<Self> {
        let matcher =
            if rename { omnimatch::ManyToOneMatcher::new() } else { omnimatch::ManyToOneMatcher::without_renaming() };
        let matcher = ManyToOneMatcher {
            inner: Mutex::new(Inner {
                matcher,
                objects: Arc::default(),
                values: Values::default(),
                constraint_ids: ConstraintIds::default(),
                pattern_nodes: 0,
            }),
        };
        for pattern in patterns {
            matcher.add(&pattern, None)?;
        }
        Ok(matcher)
    }

    /// Add a pattern. The label, by default the pattern itself, is returned with its matches.
    #[pyo3(signature = (pattern, label = None))]
    fn add(&self, pattern: &Bound<'_, PyAny>, label: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        let (mut inner, _in_use) = self.lock(pattern.py())?;
        let inner = &mut *inner;
        let objects = Arc::get_mut(&mut inner.objects).expect("no search is running");
        let (converted, info) = convert_pattern(pattern, objects, &mut inner.values, &mut inner.constraint_ids)?;
        if info.long_fixed {
            return Err(PyValueError::new_err(
                "fixed-size wildcards with length != 1 are not supported by ManyToOneMatcher",
            ));
        }
        let label = label.unwrap_or_else(|| pattern.clone());
        inner.matcher.add_with_label(converted, Label(label.unbind()));
        inner.pattern_nodes = inner.pattern_nodes.max(info.nodes);
        Ok(())
    }

    /// Iterate over the (label, substitution) pairs of all matches.
    ///
    /// All matches are computed before the first one is returned; use
    /// first_match or is_match if one is enough.
    #[pyo3(name = "match")]
    fn match_<'py>(&self, subject: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = subject.py();
        let out = PyList::empty(py);
        self.for_each_match(subject, |search, label, s| {
            out.append((label.0.bind(py), search.to_python().substitution(py, &s)?))?;
            Ok(true)
        })?;
        Ok(out.try_iter()?.into_any())
    }

    /// The first match as a (label, substitution) pair, or None.
    fn first_match<'py>(&self, subject: &Bound<'py, PyAny>) -> PyResult<Option<(Py<PyAny>, Bound<'py, PyAny>)>> {
        let py = subject.py();
        let mut found = None;
        self.for_each_match(subject, |search, label, s| {
            found = Some((label.0.clone_ref(py), search.to_python().substitution(py, &s)?));
            Ok(false)
        })?;
        Ok(found)
    }

    /// True if any of the patterns matches the subject.
    fn is_match(&self, subject: &Bound<'_, PyAny>) -> PyResult<bool> {
        let mut found = false;
        self.for_each_match(subject, |_, _, _| {
            found = true;
            Ok(false)
        })?;
        Ok(found)
    }

    /// Forget the subjects cached by earlier matches.
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.lock(py)?.0.clear();
        Ok(())
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.lock(py)?.0.matcher.len())
    }
}

/// The Rust implementation of omnimatch's matchers.
#[pymodule]
fn omnimatch_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    Types::get(m.py())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(match_, m)?)?;
    m.add_function(wrap_pyfunction!(match_anywhere, m)?)?;
    m.add_function(wrap_pyfunction!(first_match, m)?)?;
    m.add_function(wrap_pyfunction!(is_match, m)?)?;
    m.add_class::<ManyToOneMatcher>()?;
    Ok(())
}
