// Fixture indices are tiny constants, so the u64 -> usize casts are exact.
#![allow(clippy::cast_possible_truncation)]

use super::*;
use crate::checkpoint::fixture::{Scratch, kv_str, tensor, write_gguf};
use std::io::Write;

/// Values per row (`IQ4_NL` block) and the payload bytes they occupy.
const VALUES: u64 = 32;
const ROW_BYTES: u64 = 18;

fn payload_byte(row: u64, byte: u64) -> u8 {
    ((row * ROW_BYTES + byte) % 251) as u8
}

fn open(rows: u64) -> (Scratch, GgufMap, SparseRows) {
    let scratch = Scratch::new("sparse-rows");
    let payload: Vec<u8> = (0..rows)
        .flat_map(|row| (0..ROW_BYTES).map(move |byte| payload_byte(row, byte)))
        .collect();
    write_gguf(
        &scratch.path,
        &[kv_str("general.architecture", "test")],
        &[tensor("table", &[VALUES, rows], 20, payload)],
    );
    let map = GgufMap::read(&scratch.path).expect("map");
    let table = SparseRows::open(&scratch.path, &map, "table", ROW_BYTES).expect("rows");
    (scratch, map, table)
}

#[test]
fn sparse_rows_reads_any_row_and_range() {
    let (_scratch, _map, table) = open(64);
    assert_eq!(table.rows(), 64);
    assert_eq!(table.row_bytes(), ROW_BYTES);
    let mut staging = [0_u8; ROW_BYTES as usize * 3];
    table.read_rows(&[63u64, 0, 5], &mut staging).expect("rows");
    for (slot, row) in [63u64, 0, 5].iter().enumerate() {
        for byte in 0..ROW_BYTES {
            assert_eq!(
                staging[slot * ROW_BYTES as usize + byte as usize],
                payload_byte(*row, byte),
                "row {row} byte {byte}"
            );
        }
    }
    let mut range = [0_u8; 4];
    table
        .read_range(5 * ROW_BYTES + 2, &mut range)
        .expect("range");
    for (offset, byte) in range.iter().enumerate() {
        assert_eq!(*byte, payload_byte(5, 2 + offset as u64));
    }
    let mut one = [0_u8; ROW_BYTES as usize];
    assert!(table.read_rows(&[64], &mut one).is_err());
    assert!(table.read_rows(&[0], &mut one[..4]).is_err());
    assert!(table.read_range(64 * ROW_BYTES, &mut one).is_err());
    assert!(table.read_range(64 * ROW_BYTES - 1, &mut one).is_err());
}

#[test]
fn sparse_rows_keeps_no_tensor_payload() {
    // A hundred thousand rows declare a ~1.8 MB tensor, yet the reader is
    // metadata-sized: only the staging of the rows actually read is allocated.
    let (_scratch, _map, table) = open(100_000);
    assert_eq!(table.rows(), 100_000);
    assert!(std::mem::size_of_val(&table) < 256);
    let mut staging = [0_u8; ROW_BYTES as usize];
    table.read_rows(&[99_999], &mut staging).expect("last row");
    for byte in 0..ROW_BYTES {
        assert_eq!(staging[byte as usize], payload_byte(99_999, byte));
    }
}

#[test]
fn sparse_rows_rejects_a_changed_file() {
    let (scratch, _map, table) = open(4);
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&scratch.path)
        .expect("open");
    file.write_all(&[0]).expect("append");
    let mut staging = [0_u8; ROW_BYTES as usize];
    assert!(table.read_rows(&[0], &mut staging).is_err());
    assert!(table.read_range(0, &mut staging).is_err());
}

#[test]
fn sparse_rows_reads_are_read_only() {
    let (scratch, _map, table) = open(16);
    let before = std::fs::read(&scratch.path).expect("checkpoint");
    let mut staging = [0_u8; ROW_BYTES as usize * 2];
    table.read_rows(&[3u64, 4], &mut staging).expect("rows");
    let mut range = [0_u8; ROW_BYTES as usize];
    table.read_range(7 * ROW_BYTES, &mut range).expect("range");
    let after = std::fs::read(&scratch.path).expect("checkpoint");
    assert_eq!(before, after, "reads must never modify the checkpoint");
    // One read stages exactly the requested rows, never the whole payload.
    assert_eq!(staging.len() as u64, 2 * table.row_bytes());
}
