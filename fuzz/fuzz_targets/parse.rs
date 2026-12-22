//! Parses the input. If that succeeds, reads each metadata value and array
//! element, looks up each tensor's bytes and renders the header card.
#![no_main]

use std::hint::black_box;

use gguf::{Array, Gguf, Value, card};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(model) = Gguf::parse(data) else {
        return;
    };
    for (_, value) in model.kvs() {
        black_box((
            value.as_str(),
            value.as_u64(),
            value.as_f32(),
            value.as_bool(),
        ));
        if let Value::Array(array) = value {
            read_array(array);
        }
    }
    // Each lookup searches by name, so this is quadratic. The weekly job's
    // inputs of up to 4 KiB hold too few tensors for that to matter.
    for tensor in model.tensors() {
        let bytes = model
            .tensor_bytes(data, tensor.name)
            .expect("parse checked that the data is in bounds");
        let ty = tensor.ggml_type;
        let size = tensor.n_elements() / ty.block_size() * ty.type_size();
        assert_eq!(bytes.len() as u64, size);
    }
    black_box(card::to_json(&model));
});

/// Tries every typed accessor. Only the one for the element type may answer,
/// and it must yield as many elements as the array has.
fn read_array(array: &Array<'_>) {
    let read = [
        array.u8s().map(read_all),
        array.i8s().map(read_all),
        array.u16s().map(read_all),
        array.i16s().map(read_all),
        array.u32s().map(read_all),
        array.i32s().map(read_all),
        array.f32s().map(read_all),
        array.u64s().map(read_all),
        array.i64s().map(read_all),
        array.f64s().map(read_all),
        array.bools().map(read_all),
        array.strings().map(read_all),
    ];
    assert!(read.into_iter().flatten().eq([array.len()]));
}

fn read_all<T>(items: impl Iterator<Item = T>) -> u64 {
    items.map(black_box).count() as u64
}
