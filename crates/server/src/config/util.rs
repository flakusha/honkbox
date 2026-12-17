use std::path::PathBuf;

/// Trim whitespace and drop empty entries from a configured slug list.
pub(super) fn clean_slugs<I: IntoIterator<Item = S>, S: AsRef<str>>(slugs: I) -> Vec<String> {
    slugs
        .into_iter()
        .map(|slug| slug.as_ref().trim().to_owned())
        .filter(|slug| !slug.is_empty())
        .collect()
}

/// A leading `~` expands to `$HOME`; anything else passes through.
pub(super) fn expand_home(value: &str) -> PathBuf {
    if let Some(rest) = value.strip_prefix("~/") {
        return match home::home_dir() {
            Some(h) => h.join(rest),
            None => PathBuf::from(value),
        };
    }
    if value == "~" {
        return home::home_dir().unwrap_or_else(|| PathBuf::from("~"));
    }
    PathBuf::from(value)
}

#[cfg(test)]
mod tests {
    use super::{clean_slugs, expand_home};
    use std::path::PathBuf;

    #[test]
    fn clean_slugs_trims_and_drops_empty_entries() {
        assert_eq!(
            clean_slugs(vec![" a ", "", "  ", "b"]),
            vec!["a".to_owned(), "b".to_owned()]
        );
    }

    #[test]
    fn clean_slugs_all_blank_yields_empty() {
        assert_eq!(clean_slugs(vec!["", " ", "\t", "\n"]), Vec::<String>::new());
    }

    #[test]
    fn clean_slugs_clean_input_is_unchanged() {
        assert_eq!(
            clean_slugs(vec!["a", "b", "c"]),
            vec!["a".to_owned(), "b".to_owned(), "c".to_owned()]
        );
    }

    #[test]
    fn clean_slugs_keeps_interior_whitespace() {
        assert_eq!(clean_slugs(vec!["a b"]), vec!["a b".to_owned()]);
    }

    #[test]
    fn clean_slugs_empty_input_yields_empty() {
        let empty: Vec<&str> = Vec::new();
        assert_eq!(clean_slugs(empty), Vec::<String>::new());
    }

    #[test]
    fn clean_slugs_strips_unicode_whitespace() {
        // U+00A0 (no-break space) is Unicode White_Space, so str::trim strips it.
        assert_eq!(clean_slugs(vec![" \u{a0}a\u{a0} "]), vec!["a".to_owned()]);
    }

    #[test]
    fn expand_home_passes_absolute_through() {
        assert_eq!(expand_home("/abs/path"), PathBuf::from("/abs/path"));
    }

    #[test]
    fn expand_home_passes_relative_through() {
        assert_eq!(expand_home("rel/path"), PathBuf::from("rel/path"));
    }

    #[test]
    fn expand_home_ignores_interior_tilde() {
        assert_eq!(expand_home("not~home"), PathBuf::from("not~home"));
        assert_eq!(expand_home("/a/~b"), PathBuf::from("/a/~b"));
    }

    #[test]
    fn expand_home_empty_is_empty_pathbuf() {
        assert_eq!(expand_home(""), PathBuf::from(""));
    }

    #[test]
    fn expand_home_tilde_slash_yields_absolute_path_ending_in_component() {
        // Only robust, environment-independent assertions: any real home dir is
        // absolute and joining "x" keeps it as the final component.
        let expanded = expand_home("~/x");
        assert!(expanded.is_absolute());
        assert_eq!(expanded.file_name(), Some(std::ffi::OsStr::new("x")));
    }
}
