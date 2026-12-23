//! Parses the input as a slice and through a reader, which must agree. If that
//! succeeds, reads each metadata value and array element, looks up each
//! tensor's bytes and renders the header card.
#![no_main]

use std::hint::black_box;

use gguf::{Array, Gguf, GgufHeader, Limits, Value, card};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let slice = Gguf::parse(data);
    let header = GgufHeader::from_reader(data, data.len() as u64, Limits::default());
    let (model, header) = match (slice, header) {
        (Ok(model), Ok(header)) => (model, header),
        (slice, header) => {
            assert_eq!(slice.err(), header.err());
            return;
        }
    };
    let header = header.parsed().expect("the header was checked");
    assert_eq!(header.tensors(), model.tensors());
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
    for tensor in model.tensors() {
        let bytes = model
            .tensor_bytes(tensor.name)
            .expect("parse checked that the data is in bounds");
        let ty = tensor.ggml_type;
        let size = tensor.n_elements() / ty.block_size() * ty.type_size();
        assert_eq!(bytes.len() as u64, size);
    }
    assert_eq!(card::to_json(&header), card::to_json(&model));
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
