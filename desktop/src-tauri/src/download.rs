use super::*;
use reqwest::{blocking::Client, header::*, redirect::Policy};
use std::{io::Write, time::Duration};

fn network(_: reqwest::Error) -> String {
    "Download interrupted. Check your connection and resume.".into()
}
pub(super) fn fetch(dir: &Path, f: &FileSpec, offset: u64) -> Result<(), String> {
    let m = &CATALOG[1];
    let path = dir.join(f.name);
    let tag = path.with_extension("etag");
    let client = Client::builder()
        .timeout(Duration::from_secs(1800))
        .connect_timeout(Duration::from_secs(20))
        .redirect(Policy::custom(|a| {
            let host = a.url().host_str().unwrap_or_default();
            if a.previous().len() < 6
                && a.url().scheme() == "https"
                && (host == "huggingface.co"
                    || host.ends_with(".huggingface.co")
                    || host.ends_with(".hf.co"))
            {
                a.follow()
            } else {
                a.stop()
            }
        }))
        .build()
        .map_err(network)?;
    for attempt in 0..3 {
        check_control()?;
        let start = size(&path)?;
        if start == f.bytes {
            return Ok(());
        }
        if fs2::available_space(dir).map_err(storage)? < f.bytes.saturating_sub(start) + 256_000_000
        {
            return Err("Free more disk space and resume.".into());
        }
        let validator = fs::read_to_string(&tag).unwrap_or_default();
        let mut request = client.get(format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            m.repository, m.revision, f.name
        ));
        if start > 0 && validator.starts_with('"') {
            request = request
                .header(RANGE, format!("bytes={start}-"))
                .header(IF_RANGE, &validator);
        }
        let mut response = match request.send() {
            Ok(r) => r,
            Err(_) if attempt < 2 => {
                std::thread::sleep(Duration::from_secs(1 << attempt));
                continue;
            }
            Err(e) => return Err(network(e)),
        };
        let etag = response
            .headers()
            .get(ETAG)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        let append = response.status() == 206;
        if append
            && (validator.is_empty()
                || etag != validator
                || response
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|h| h.to_str().ok())
                    != Some(&format!("bytes {start}-{}/{}", f.bytes - 1, f.bytes)))
            || response.status() == 416
        {
            let _ = fs::remove_file(&tag);
            continue;
        }
        if !append && response.status() != 200 {
            if response.status().is_server_error() {
                std::thread::sleep(Duration::from_secs(1 << attempt));
                continue;
            }
            return Err(format!(
                "Download failed (HTTP {}). Retry later.",
                response.status()
            ));
        }
        let mut file = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(&path)
            .map_err(storage)?;
        let _ = fs::remove_file(&tag);
        fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tag)
            .and_then(|mut t| t.write_all(etag.as_bytes()))
            .map_err(storage)?;
        let mut count = if append { start } else { 0 };
        let mut buf = [0; 131072];
        while let Ok(n) = response.read(&mut buf) {
            check_control()?;
            if n == 0 {
                break;
            }
            count += n as u64;
            if count > f.bytes {
                return Err("Unexpected download size.".into());
            }
            file.write_all(&buf[..n]).map_err(storage)?;
            BYTES.store(offset + count, SeqCst);
        }
        if count == f.bytes {
            file.sync_all().map_err(storage)?;
            return Ok(());
        }
    }
    Err("Incomplete download. Resume to retry.".into())
}
