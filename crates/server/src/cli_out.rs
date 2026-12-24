//! EPIPE-safe CLI human output, shared by every command handler.
//!
//! Split out of [`crate::models_cmds`] (which fixed `models` first,
//! 959e4ed8) so the whole CLI uses one convention: print one line,
//! ignore a closed pipe (`honkbox ... | head`), never panic.

/// Print one line to stdout, ignoring a closed pipe (`honkbox ... | head`)
/// instead of panicking like [`println!`]. The `BrokenPipe` is swallowed by
/// [`write_line`]; any other IO error is dropped here because this is CLI
/// product output with no recovery path left for the caller.
macro_rules! outln {
    (to: $out:expr, $($arg:tt)*) => {{
        let _ = $crate::cli_out::write_line($out, format_args!($($arg)*));
    }};
    ($($arg:tt)*) => {{
        let _ = $crate::cli_out::write_line(&mut std::io::stdout().lock(), format_args!($($arg)*));
    }};
}

pub(crate) use outln;

/// Print one line to stderr with the same [`write_line`] semantics as
/// [`outln!`]: a closed pipe (e.g. `2>&1 | head`) is ignored, not a panic.
macro_rules! errln {
    (to: $out:expr, $($arg:tt)*) => {{
        let _ = $crate::cli_out::write_line($out, format_args!($($arg)*));
    }};
    ($($arg:tt)*) => {{
        let _ = $crate::cli_out::write_line(&mut std::io::stderr().lock(), format_args!($($arg)*));
    }};
}

pub(crate) use errln;

/// Write one formatted line to `out`: a `BrokenPipe` (the reader of a pipe
/// such as `| head` is gone) is ignored, every other IO error is returned.
pub(crate) fn write_line(
    out: &mut impl std::io::Write,
    args: std::fmt::Arguments<'_>,
) -> std::io::Result<()> {
    match writeln!(out, "{args}") {
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ClosedPipe;
    impl std::io::Write for ClosedPipe {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn write_line_ignores_broken_pipe() {
        assert!(write_line(&mut ClosedPipe, format_args!("line")).is_ok());
    }

    #[test]
    fn write_line_propagates_other_errors() {
        struct FullDisk;
        impl std::io::Write for FullDisk {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("disk full"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let err = write_line(&mut FullDisk, format_args!("line")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Other);
        assert_eq!(err.to_string(), "disk full");
    }

    #[test]
    fn write_line_writes_a_line() {
        let mut buf = Vec::new();
        write_line(&mut buf, format_args!("a={}", 1)).unwrap();
        assert_eq!(buf, b"a=1\n");
    }

    #[test]
    fn outln_macro_stops_cleanly_on_broken_pipe() {
        // Panics like `println!` would if the pipe error escaped; must not.
        outln!(to: &mut ClosedPipe, "line {}", 1);
        errln!(to: &mut ClosedPipe, "line {}", 1);
    }
}
