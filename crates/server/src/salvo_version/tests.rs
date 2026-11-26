use super::*;

#[test]
fn served_paths_come_from_router_filters() {
    assert_eq!(served_paths(), vec!["/api/version"]);
}
