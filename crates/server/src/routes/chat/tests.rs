use super::*;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn job_cancel_watcher_sets_only_its_request_cancel() {
    let token = CancellationToken::new();
    let request_cancel = RequestCancel::new();
    let sibling = RequestCancel::new();
    let handle = watch_job_cancel(token.clone(), request_cancel.clone());

    token.cancel();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
    while !request_cancel.is_cancelled() && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    assert!(
        request_cancel.is_cancelled(),
        "job cancel did not reach the reader"
    );
    assert!(!sibling.is_cancelled(), "sibling request was cancelled");
    handle.abort();
}
