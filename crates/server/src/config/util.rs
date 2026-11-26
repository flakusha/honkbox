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
