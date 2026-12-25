//! Negotiate gzip only for explicitly tagged ListObjectsV2 requests. S3
//! objects can themselves have Content-Encoding: gzip. Transparently decoding
//! object reads would invalidate byte offsets, lengths and integrity checks.
use flate2::read::MultiGzDecoder;
use futures::TryStreamExt;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpResponse, HttpService,
    ReqwestConnector,
};
use object_store::ClientOptions;
use std::io::{self, Read};

// A head page contains at most 1,000 S3 keys of at most 1,024 bytes each.
// Allow for XML escaping and metadata. Cap both wire and decoded buffers.
const MAX_PAGE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
pub(super) struct HeadPageRequest;

#[derive(Debug)]
pub(super) struct HeadConnector;

impl HttpConnector for HeadConnector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        let inner = ReqwestConnector::default().connect(options)?;
        Ok(HttpClient::new(HeadService(inner)))
    }
}

#[derive(Debug)]
struct HeadService(HttpClient);

fn invalid(reason: &str) -> HttpError {
    HttpError::new(
        HttpErrorKind::Decode,
        io::Error::new(io::ErrorKind::InvalidData, reason),
    )
}

#[async_trait::async_trait]
impl HttpService for HeadService {
    async fn call(&self, mut request: HttpRequest) -> Result<HttpResponse, HttpError> {
        if request
            .extensions_mut()
            .remove::<HeadPageRequest>()
            .is_none()
        {
            return self.0.execute(request).await;
        }
        request.headers_mut().insert(
            "accept-encoding",
            "gzip"
                .try_into()
                .map_err(|e| HttpError::new(HttpErrorKind::Request, e))?,
        );
        let response = self.0.execute(request).await?;
        if !response.status().is_success() {
            return Ok(response);
        }
        let (mut parts, body) = response.into_parts();
        let mut encodings = parts.headers.get_all("content-encoding").iter();
        let gzip = match encodings.next().map(|v| v.as_bytes()) {
            None => false,
            Some(v) if v.eq_ignore_ascii_case(b"identity") => false,
            Some(v) if v.eq_ignore_ascii_case(b"gzip") => true,
            _ => return Err(invalid("unsupported S3 head encoding")),
        };
        if encodings.next().is_some() {
            return Err(invalid("multiple S3 head encodings"));
        }
        let mut stream = body.bytes_stream();
        let mut wire = Vec::new();
        while let Some(chunk) = stream.try_next().await? {
            if chunk.len() > MAX_PAGE_BYTES - wire.len() {
                return Err(invalid("oversized S3 head response"));
            }
            wire.extend_from_slice(&chunk);
        }
        if !gzip {
            return Ok(HttpResponse::from_parts(parts, wire.into()));
        }
        let mut xml = Vec::new();
        // Read to EOF so a truncated stream or damaged CRC cannot yield a
        // seemingly complete list. The extra byte distinguishes excess data.
        let start = std::time::Instant::now();
        MultiGzDecoder::new(wire.as_slice())
            .take(MAX_PAGE_BYTES as u64 + 1)
            .read_to_end(&mut xml)
            .map_err(|e| HttpError::new(HttpErrorKind::Decode, e))?;
        if xml.len() > MAX_PAGE_BYTES {
            return Err(invalid("oversized decoded S3 head response"));
        }
        if let Some(profile) = crate::runtime::current_profile() {
            profile.record_head_gzip(start.elapsed().as_nanos() as u64, wire.len() as u64);
        }
        parts.headers.remove("content-encoding");
        parts.headers.remove("content-length");
        Ok(HttpResponse::from_parts(parts, xml.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{write::GzEncoder, Compression};
    use object_store::client::HttpRequestBody;
    use std::io::Write;

    #[derive(Debug)]
    struct Reply(&'static str, Vec<u8>, bool);

    #[async_trait::async_trait]
    impl HttpService for Reply {
        async fn call(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            assert_eq!(
                request
                    .headers()
                    .get("accept-encoding")
                    .map(|v| v.as_bytes()),
                self.2.then_some(b"gzip".as_slice())
            );
            let mut response = HttpResponse::new(self.1.clone().into());
            response
                .headers_mut()
                .insert("content-length", self.1.len().into());
            if !self.0.is_empty() {
                response
                    .headers_mut()
                    .insert("content-encoding", self.0.parse().unwrap());
            }
            Ok(response)
        }
    }

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut out = GzEncoder::new(Vec::new(), Compression::fast());
        out.write_all(bytes).unwrap();
        out.finish().unwrap()
    }

    async fn fetch(
        encoding: &'static str,
        body: Vec<u8>,
        head: bool,
    ) -> Result<HttpResponse, HttpError> {
        let mut req = HttpRequest::new(HttpRequestBody::empty());
        if head {
            req.extensions_mut().insert(HeadPageRequest);
        } else {
            req.headers_mut()
                .insert("range", "bytes=0-19".parse().unwrap());
        }
        HeadService(HttpClient::new(Reply(encoding, body, head)))
            .call(req)
            .await
    }

    #[tokio::test]
    async fn only_tagged_list_pages_negotiate_and_decode_gzip() {
        let xml = b"<ListBucketResult/>";
        let wire = gzip(xml);
        let res = fetch("GZip", wire.clone(), true).await.unwrap();
        assert!(!res.headers().contains_key("content-length"));
        assert!(!res.headers().contains_key("content-encoding"));
        assert_eq!(res.into_body().bytes().await.unwrap(), &xml[..]);
        for encoding in ["", "identity"] {
            let res = fetch(encoding, xml.to_vec(), true).await.unwrap();
            assert_eq!(res.into_body().bytes().await.unwrap(), &xml[..]);
        }
        let res = fetch("gzip", wire.clone(), false).await.unwrap();
        assert_eq!(res.headers()["content-encoding"], "gzip");
        assert_eq!(res.into_body().bytes().await.unwrap(), wire);
    }

    #[tokio::test]
    async fn corrupt_or_oversized_pages_cannot_authorize_cache_reuse() {
        let mut bad_crc = gzip(b"<ListBucketResult/>");
        let trailer = bad_crc.len() - 8;
        bad_crc[trailer] ^= 1;
        for (encoding, body) in [
            ("gzip", bad_crc[..trailer].to_vec()),
            ("gzip", bad_crc),
            ("gzip", gzip(&vec![0; MAX_PAGE_BYTES + 1])),
            ("identity", vec![0; MAX_PAGE_BYTES + 1]),
            ("br", b"<ListBucketResult/>".to_vec()),
        ] {
            let err = fetch(encoding, body, true).await.unwrap_err();
            assert!(matches!(err.kind(), HttpErrorKind::Decode));
        }
    }
}
