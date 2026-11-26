use bytes::Bytes;

use super::MeshError;

/// A stream wrapper enforcing the response byte cap MID-STREAM: once the
/// cap is crossed the stream yields [`MeshError::StreamLimitExceeded`] and
/// terminates — rejected, never silently truncated.
pub(super) struct CappedStream<S> {
    inner: S,
    /// The configured cap (kept for the error message).
    limit: u64,
    /// Bytes still allowed.
    remaining: u64,
    /// Set after the cap error fires; the stream then ends.
    done: bool,
}

impl<S> CappedStream<S> {
    pub(super) fn new(inner: S, limit: u64) -> Self {
        Self {
            inner,
            limit,
            remaining: limit,
            done: false,
        }
    }
}

impl<S> tokio_stream::Stream for CappedStream<S>
where
    S: tokio_stream::Stream<Item = Result<Bytes, MeshError>> + Unpin,
{
    type Item = Result<Bytes, MeshError>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.done {
            return std::task::Poll::Ready(None);
        }
        match std::pin::Pin::new(&mut self.inner).poll_next(cx) {
            std::task::Poll::Ready(Some(Ok(chunk))) => {
                let len = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
                if len > self.remaining {
                    self.done = true;
                    return std::task::Poll::Ready(Some(Err(MeshError::StreamLimitExceeded(
                        self.limit,
                    ))));
                }
                self.remaining -= len;
                std::task::Poll::Ready(Some(Ok(chunk)))
            }
            other => other,
        }
    }
}
