//! Typed reads of metadata. As in llama.cpp, an integer of another width is
//! an error.

use gguf::{Array, Gguf, Value};

use crate::Error;

fn read<'a, T>(
    gguf: &Gguf<'a>,
    key: &'static str,
    expected: &'static str,
    convert: impl Fn(Value<'a>) -> Option<T>,
) -> Result<Option<T>, Error> {
    gguf.get(key)
        .map(|value| convert(value).ok_or(Error::WrongType { key, expected }))
        .transpose()
}

pub(crate) fn string<'a>(gguf: &Gguf<'a>, key: &'static str) -> Result<Option<&'a str>, Error> {
    read(gguf, key, "a string", |v| v.as_str())
}

pub(crate) fn boolean(gguf: &Gguf<'_>, key: &'static str) -> Result<Option<bool>, Error> {
    read(gguf, key, "a bool", |v| v.as_bool())
}

pub(crate) fn token_id(gguf: &Gguf<'_>, key: &'static str) -> Result<Option<u32>, Error> {
    read(gguf, key, "a u32", |v| match v {
        Value::U32(id) => Some(id),
        _ => None,
    })
}

/// The strings of an array that has to be there.
pub(crate) fn strings<'a>(
    gguf: &Gguf<'a>,
    key: &'static str,
) -> Result<impl Iterator<Item = &'a str>, Error> {
    read(gguf, key, "an array of strings", |v| {
        v.as_array()?.strings()
    })?
    .ok_or(Error::MissingKey(key))
}

/// One element per token, or `None` without the key. `convert` gets the array.
pub(crate) fn per_token<'a, T>(
    gguf: &Gguf<'a>,
    key: &'static str,
    expected: &'static str,
    n_tokens: usize,
    convert: impl Fn(Array<'a>) -> Option<Vec<T>>,
) -> Result<Option<Vec<T>>, Error> {
    let elements = read(gguf, key, expected, |v| convert(v.as_array()?))?;
    match &elements {
        Some(e) if e.len() != n_tokens => Err(Error::ArrayLength {
            key,
            len: e.len() as u64,
            n_tokens,
        }),
        _ => Ok(elements),
    }
}
