//! Numbers for the Python objects wrapped in `SymbolWrapper`s.
//!
//! In Rust such an atom is its name and a tag. Equal objects get the same tag
//! for as long as the matcher may have cached results mentioning it.

use std::collections::HashMap;
use std::num::NonZeroU64;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Number of objects known only from subjects after which a matcher's caches are dropped.
const MAX_FROM_SUBJECTS: usize = 100_000;

#[derive(Default)]
struct Table {
    /// Tags by object.
    hashable: Option<Py<PyDict>>,
    /// Objects that cannot be hashed, by the atom's name.
    unhashable: HashMap<String, Vec<(NonZeroU64, Py<PyAny>)>>,
    len: usize,
}

impl Table {
    fn get(&self, name: &str, value: &Bound<'_, PyAny>, hashable: bool) -> PyResult<Option<NonZeroU64>> {
        let py = value.py();
        if hashable {
            let Some(table) = &self.hashable else { return Ok(None) };
            return table.bind(py).get_item(value)?.map(|tag| tag.extract()).transpose();
        }
        for (tag, known) in self.unhashable.get(name).into_iter().flatten() {
            if known.is(value) || known.bind(py).eq(value)? {
                return Ok(Some(*tag));
            }
        }
        Ok(None)
    }

    fn insert(&mut self, name: &str, value: &Bound<'_, PyAny>, hashable: bool, tag: NonZeroU64) -> PyResult<()> {
        let py = value.py();
        if hashable {
            self.hashable.get_or_insert_with(|| PyDict::new(py).unbind()).bind(py).set_item(value, tag)?;
        } else {
            self.unhashable.entry(name.to_owned()).or_default().push((tag, value.clone().unbind()));
        }
        self.len += 1;
        Ok(())
    }
}

#[derive(Default)]
pub struct Values {
    /// Objects in patterns, which are kept.
    patterns: Table,
    /// Other objects seen in subjects.
    subjects: Table,
    last_tag: u64,
}

impl Values {
    pub fn tag(&mut self, name: &str, value: &Bound<'_, PyAny>, in_pattern: bool) -> PyResult<NonZeroU64> {
        let hashable = match value.hash() {
            Ok(_) => true,
            Err(e) if e.is_instance_of::<PyTypeError>(value.py()) => false,
            Err(e) => return Err(e),
        };
        if let Some(tag) = self.patterns.get(name, value, hashable)? {
            return Ok(tag);
        }
        let known = self.subjects.get(name, value, hashable)?;
        let tag = known.unwrap_or_else(|| {
            self.last_tag += 1;
            NonZeroU64::new(self.last_tag).expect("positive")
        });
        if in_pattern {
            self.patterns.insert(name, value, hashable, tag)?;
        } else if known.is_none() {
            self.subjects.insert(name, value, hashable, tag)?;
        }
        Ok(tag)
    }

    /// True if [`Values::forget_subjects`] should be called (along with dropping the caches).
    pub fn is_full(&self) -> bool {
        self.subjects.len >= MAX_FROM_SUBJECTS
    }

    /// Forget the objects that are in no pattern. Their tags are not used again.
    pub fn forget_subjects(&mut self) {
        self.subjects = Table::default();
    }
}
