use super::*;

fn stl(vertices: &[[f32; 3]]) -> Vec<u8> {
    let mut bytes = vec![0; 84 + vertices.len() / 3 * 50];
    let triangles = u32::try_from(vertices.len() / 3).expect("triangle count fits u32");
    bytes[80..84].copy_from_slice(&triangles.to_le_bytes());
    for (triangle, record) in bytes[84..].as_chunks_mut::<50>().0.iter_mut().enumerate() {
        for vertex in 0..3 {
            let source = vertices[triangle * 3 + vertex];
            for (axis, value) in source.into_iter().enumerate() {
                let offset = vertex * 12 + axis * 4;
                record[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    bytes
}

#[test]
fn parses_openscad_version_and_rejects_other_output() {
    assert_eq!(
        parse_version("OpenSCAD version 2021.01\n"),
        Some("2021.01".to_owned())
    );
    assert_eq!(
        parse_version("  OpenSCAD 2024.05.1 LTS\n"),
        Some("2024.05.1".to_owned())
    );
    for output in [
        "",
        "OpenSCAD version unknown",
        "Blender 4.2.1",
        "OpenSCAD version 2021..01",
    ] {
        assert_eq!(parse_version(output), None, "{output:?}");
    }
}

#[test]
fn validates_binary_stl_and_measures_all_vertices() {
    let bytes = stl(&[
        [0.0, 1.0, 2.0],
        [3.0, -1.0, 4.0],
        [-2.0, 5.0, 0.0],
        [10.0, 10.0, 10.0],
        [10.0, 10.0, 10.0],
        [10.0, 10.0, 10.0],
    ]);
    assert_eq!(
        validate_binary_stl(&bytes, u64::MAX, 2).expect("valid STL"),
        StlStats {
            triangles: 2,
            min_mm: [-2.0, -1.0, 0.0],
            max_mm: [10.0, 10.0, 10.0],
        }
    );
}

#[test]
fn rejects_empty_truncated_trailing_and_malformed_stl() {
    let valid = stl(&[[0.0; 3]; 3]);
    assert_eq!(
        validate_binary_stl(&[], u64::MAX, 1),
        Err(OpenScadError::Empty)
    );
    assert_eq!(
        validate_binary_stl(b"solid not-binary", u64::MAX, 1),
        Err(OpenScadError::LengthMismatch {
            expected: 84,
            actual: 16,
        })
    );
    assert_eq!(
        validate_binary_stl(&valid[..valid.len() - 1], u64::MAX, 1),
        Err(OpenScadError::LengthMismatch {
            expected: valid.len() as u64,
            actual: valid.len() as u64 - 1,
        })
    );
    let mut trailing = valid.clone();
    trailing.push(0);
    assert_eq!(
        validate_binary_stl(&trailing, u64::MAX, 1),
        Err(OpenScadError::LengthMismatch {
            expected: valid.len() as u64,
            actual: trailing.len() as u64,
        })
    );
    let mut wrong_count = valid;
    wrong_count[80..84].copy_from_slice(&2_u32.to_le_bytes());
    assert!(matches!(
        validate_binary_stl(&wrong_count, u64::MAX, 2),
        Err(OpenScadError::LengthMismatch { .. })
    ));
}

#[test]
fn rejects_empty_mesh_and_oversize_artifacts() {
    let bytes = stl(&[[0.0; 3]; 3]);
    assert_eq!(
        validate_binary_stl(&bytes, bytes.len() as u64 - 1, 1),
        Err(OpenScadError::TooLarge {
            actual: bytes.len() as u64,
            max: bytes.len() as u64 - 1,
        })
    );
    assert_eq!(
        validate_binary_stl(&bytes, u64::MAX, 0),
        Err(OpenScadError::TooManyTriangles { actual: 1, max: 0 })
    );
    assert_eq!(
        validate_binary_stl(&stl(&[]), u64::MAX, 1),
        Err(OpenScadError::EmptyMesh)
    );
}

#[test]
fn rejects_non_finite_and_out_of_bounds_vertices() {
    let non_finite = stl(&[[f32::NAN, 0.0, 0.0]; 3]);
    assert_eq!(
        validate_binary_stl(&non_finite, u64::MAX, 1),
        Err(OpenScadError::NonFiniteVertex { triangle: 0 })
    );
    let infinite = stl(&[[0.0, f32::INFINITY, 0.0]; 3]);
    assert_eq!(
        validate_binary_stl(&infinite, u64::MAX, 1),
        Err(OpenScadError::NonFiniteVertex { triangle: 0 })
    );
    #[allow(
        clippy::cast_possible_truncation,
        reason = "10_000.0 mm bound is exact in f32"
    )]
    let out_of_bounds = stl(&[[0.0, 0.0, MAX_COORDINATE_MM as f32 + 1.0]; 3]);
    assert_eq!(
        validate_binary_stl(&out_of_bounds, u64::MAX, 1),
        Err(OpenScadError::CoordinateOutOfBounds { triangle: 0 })
    );
}

#[test]
fn validates_ascii_stl() {
    let ascii = br#"solid test
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid test
"#;
    assert_eq!(
        validate_binary_stl(ascii, u64::MAX, 1).expect("valid ASCII STL"),
        StlStats {
            triangles: 1,
            min_mm: [0.0, 0.0, 0.0],
            max_mm: [1.0, 1.0, 0.0],
        }
    );
}

#[test]
fn rejects_out_of_bounds_ascii_stl() {
    let ascii = br#"solid test
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 0 10001
    endloop
  endfacet
endsolid test
"#;
    assert_eq!(
        validate_binary_stl(ascii, u64::MAX, 1),
        Err(OpenScadError::CoordinateOutOfBounds { triangle: 0 })
    );
}
