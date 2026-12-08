//! Random-access per-page and whole-object `AES-256-GCM` storage container.
//!
//! Binary layout (all integers unsigned big-endian, offsets from byte 0):
//!
//! 1. `magic` (4 ASCII bytes, default `OXIS`)
//! 2. `version` (`u16`, default `1`)
//! 3. `document_sha256` (32 raw bytes)
//! 4. `rendition_len` (`u8`, `1..=32`)
//! 5. `rendition` (`rendition_len` ASCII bytes)
//! 6. `page_count` (`u32`, `>= 1`)
//! 7. `page_index` (`page_count * (offset: u64, length: u32)`)
//! 8. `records` (contiguous `nonce(12) || ciphertext || tag(16)` per page)

//! # Example
//!
//! ```
//! use oxiseal::container::{
//!     ContainerHeader, ContainerProfile, ContainerWriter, ExpectedContainer, Key256, Sha256Digest,
//! };
//!
//! let profile = ContainerProfile::default();
//! let dek = Key256::generate()?;
//! let doc = Sha256Digest::digest(b"sample document");
//! let expected = ExpectedContainer {
//!     document_sha256: &doc,
//!     object_name: "pages.oxis",
//!     rendition: "avif-1600",
//! };
//! let mut writer = ContainerWriter::new(Vec::new(), profile.clone(), &dek, &expected, &[5])?;
//! writer.write_page(b"hello")?;
//! let (bytes, _) = writer.finish()?;
//! let header = ContainerHeader::parse(&profile, &bytes)?;
//! let entry = header.page(0)?;
//! let rec = &bytes[entry.range().start as usize..entry.range().end as usize];
//! assert_eq!(header.open_page(&profile, &dek, &expected, 0, rec)?, b"hello");
//! # Ok::<(), oxiseal::container::ContainerError>(())
//! ```

use std::collections::HashSet;
use std::fmt;
use std::io::Write;
use std::ops::Range;

use aes_gcm::{
    Aes256Gcm, Nonce,
    aead::{Aead, KeyInit, Payload},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::{Choice, ConstantTimeEq};
use thiserror::Error;
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Default 4-byte container magic (`OXIS`).
pub const DEFAULT_MAGIC: [u8; 4] = *b"OXIS";
/// Default container format version (`1`).
pub const DEFAULT_VERSION: u16 = 1;
/// Default canonical JSON AAD domain for storage records.
pub const DEFAULT_AAD_DOMAIN: &str = "oxiseal.container.v1";
/// Default canonical JSON AAD domain for KEK/DEK key wrapping.
pub const DEFAULT_WRAP_DOMAIN: &str = "oxiseal.dek.v1";
/// AES-256-GCM nonce length in bytes (96 bits).
pub const NONCE_LEN: usize = 12;
/// AES-256-GCM authentication tag length in bytes (128 bits).
pub const TAG_LEN: usize = 16;
/// Overhead bytes per sealed record (`NONCE_LEN + TAG_LEN = 28`).
pub const RECORD_OVERHEAD: usize = NONCE_LEN + TAG_LEN;
/// Length of a wrapped 256-bit DEK (`NONCE_LEN + 32 + TAG_LEN = 60`).
pub const WRAPPED_KEY_LEN: usize = NONCE_LEN + 32 + TAG_LEN;
/// Maximum rendition name length in bytes.
pub const MAX_RENDITION_LEN: usize = 32;
/// Maximum object name length in bytes.
pub const MAX_OBJECT_NAME_LEN: usize = 128;
/// Maximum domain string length in bytes.
pub const MAX_DOMAIN_LEN: usize = 128;
/// Bytes per page index entry (`u64` offset + `u32` length = 12).
pub const INDEX_ENTRY_LEN: usize = 12;
/// Bytes before the rendition string: magic (4) + version (2) + document SHA-256 (32) + len (1).
const FIXED_PREFIX_LEN: usize = 4 + 2 + 32 + 1;
/// Prefix length guaranteed to contain `page_count` for any valid rendition (`75` bytes).
pub const MAX_PREFIX_LEN: usize = FIXED_PREFIX_LEN + MAX_RENDITION_LEN + 4;

/// Errors returned by container parsing, sealing, opening, and key wrapping.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ContainerError {
    /// AAD or wrap domain string was invalid or collided with the other domain.
    #[error("invalid container domain configuration")]
    InvalidDomain,
    /// SHA-256 digest was not 64 lowercase hexadecimal characters.
    #[error("invalid SHA-256 digest")]
    InvalidSha256,
    /// Object name violated the allowed character set, length, or path-segment rules.
    #[error("invalid object name")]
    InvalidObjectName,
    /// Rendition name was not 1..=32 bytes of lowercase ASCII words joined by single hyphens.
    #[error("invalid rendition")]
    InvalidRendition,
    /// Key-wrap context string was empty or contained invalid characters.
    #[error("invalid key-wrap context")]
    InvalidWrapContext,
    /// Container magic bytes did not match the configured profile.
    #[error("wrong container magic")]
    WrongMagic,
    /// Container version did not match the configured profile.
    #[error("unsupported container version {0}")]
    UnsupportedVersion(u16),
    /// Input ended before the declared header or record boundary.
    #[error("truncated container input")]
    Truncated,
    /// Page index violated contiguity, minimum record length, non-empty, or overflow rules.
    #[error("invalid page index: {0}")]
    InvalidIndex(&'static str),
    /// Requested zero-based page index was out of range.
    #[error("page index {0} is out of range")]
    PageOutOfRange(u32),
    /// Header metadata did not match the caller-supplied expected document or rendition.
    #[error("header does not match expected {0}")]
    HeaderMismatch(&'static str),
    /// Writer was given a nonce that was already used in this container.
    #[error("repeated nonce refused")]
    RepeatedNonce,
    /// Page count or plaintext length did not match the header declared at writer creation.
    #[error("page {0} does not match declared container layout")]
    LayoutMismatch(u32),
    /// Wrapped key length was invalid (expected 60 bytes).
    #[error("invalid wrapped key length")]
    InvalidWrappedKey,
    /// AES-256-GCM authentication tag verification failed; no plaintext was released.
    #[error("authentication failed")]
    AuthenticationFailed,
    /// Operating system random number generator failed.
    #[error("operating system random source failed")]
    RandomnessFailed,
    /// Underlying writer I/O error.
    #[error("write failed: {0}")]
    Io(String),
}

/// Configurable container wire profile (magic, version, and AAD domains).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerProfile {
    /// 4-byte ASCII file magic (default `OXIS`).
    pub magic: [u8; 4],
    /// Big-endian 16-bit container version (default `1`).
    pub version: u16,
    /// First element of canonical JSON AAD arrays for page and whole-object records.
    pub aad_domain: String,
    /// Distinct first element of canonical JSON AAD arrays for KEK/DEK key wrapping.
    pub wrap_domain: String,
}

impl Default for ContainerProfile {
    fn default() -> Self {
        Self {
            magic: DEFAULT_MAGIC,
            version: DEFAULT_VERSION,
            aad_domain: DEFAULT_AAD_DOMAIN.to_owned(),
            wrap_domain: DEFAULT_WRAP_DOMAIN.to_owned(),
        }
    }
}

impl ContainerProfile {
    /// Creates a validated container profile with distinct `aad_domain` and `wrap_domain`.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::InvalidDomain`] if either domain is invalid or they are equal.
    pub fn new(
        magic: [u8; 4],
        version: u16,
        aad_domain: impl Into<String>,
        wrap_domain: impl Into<String>,
    ) -> Result<Self, ContainerError> {
        let aad_domain = aad_domain.into();
        let wrap_domain = wrap_domain.into();
        validate_domain(&aad_domain)?;
        validate_domain(&wrap_domain)?;
        if aad_domain == wrap_domain {
            return Err(ContainerError::InvalidDomain);
        }
        Ok(Self {
            magic,
            version,
            aad_domain,
            wrap_domain,
        })
    }

    /// Canonical no-whitespace UTF-8 JSON AAD for a zero-based page record:
    /// `[aad_domain, doc_sha256_hex, object_name, page_index, rendition]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `aad_domain`, `object_name`, or `rendition` is invalid.
    pub fn page_aad(
        &self,
        document_sha256: &Sha256Digest,
        object_name: &str,
        page_index: u32,
        rendition: &str,
    ) -> Result<Vec<u8>, ContainerError> {
        validate_domain(&self.aad_domain)?;
        validate_object_name(object_name)?;
        validate_rendition(rendition)?;
        serde_json::to_vec(&(
            &self.aad_domain,
            document_sha256.to_hex(),
            object_name,
            page_index,
            rendition,
        ))
        .map_err(|_| ContainerError::InvalidDomain)
    }

    /// Canonical no-whitespace UTF-8 JSON AAD for a whole sealed object:
    /// `[aad_domain, doc_sha256_hex, object_name, null, null]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `aad_domain` or `object_name` is invalid.
    pub fn object_aad(
        &self,
        document_sha256: &Sha256Digest,
        object_name: &str,
    ) -> Result<Vec<u8>, ContainerError> {
        validate_domain(&self.aad_domain)?;
        validate_object_name(object_name)?;
        serde_json::to_vec(&(
            &self.aad_domain,
            document_sha256.to_hex(),
            object_name,
            Option::<u32>::None,
            Option::<&str>::None,
        ))
        .map_err(|_| ContainerError::InvalidDomain)
    }

    /// Canonical no-whitespace UTF-8 JSON AAD for KEK/DEK key wrapping:
    /// `[wrap_domain, context]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `wrap_domain` is invalid, equals `aad_domain`, or `context` is invalid.
    pub fn wrap_aad(&self, context: &str) -> Result<Vec<u8>, ContainerError> {
        validate_domain(&self.wrap_domain)?;
        if self.wrap_domain == self.aad_domain {
            return Err(ContainerError::InvalidDomain);
        }
        validate_wrap_context(context)?;
        serde_json::to_vec(&(&self.wrap_domain, context))
            .map_err(|_| ContainerError::InvalidWrapContext)
    }
}

/// 256-bit symmetric key that zeroizes on drop, redacts [`fmt::Debug`], and compares in constant time.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct Key256([u8; 32]);

impl Key256 {
    /// Generates a fresh 256-bit key from the operating system's CSPRNG.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::RandomnessFailed`] if OS randomness fails.
    pub fn generate() -> Result<Self, ContainerError> {
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes).map_err(|_| ContainerError::RandomnessFailed)?;
        Ok(Self(bytes))
    }

    /// Wraps raw 32-byte key material.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Exposes the raw 32-byte key slice.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Debug for Key256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Key256([REDACTED])")
    }
}

impl ConstantTimeEq for Key256 {
    fn ct_eq(&self, other: &Self) -> Choice {
        self.0.ct_eq(&other.0)
    }
}

impl PartialEq for Key256 {
    fn eq(&self, other: &Self) -> bool {
        bool::from(self.ct_eq(other))
    }
}

impl Eq for Key256 {}

/// Generates 96 fresh random bits from the operating system's CSPRNG.
///
/// # Errors
///
/// Returns [`ContainerError::RandomnessFailed`] if OS randomness fails.
pub fn random_nonce() -> Result<[u8; NONCE_LEN], ContainerError> {
    let mut nonce = [0u8; NONCE_LEN];
    getrandom::fill(&mut nonce).map_err(|_| ContainerError::RandomnessFailed)?;
    Ok(nonce)
}

/// A 32-byte SHA-256 digest serialized as 64 lowercase hexadecimal characters.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Sha256Digest([u8; 32]);

impl Sha256Digest {
    /// Computes the SHA-256 digest of `data`.
    #[must_use]
    pub fn digest(data: &[u8]) -> Self {
        Self(Sha256::digest(data).into())
    }

    /// Parses exactly 64 lowercase hexadecimal characters.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::InvalidSha256`] for any other input.
    pub fn parse(hex_digest: &str) -> Result<Self, ContainerError> {
        let raw = parse_lower_hex_32(hex_digest).ok_or(ContainerError::InvalidSha256)?;
        Ok(Self(raw))
    }

    /// Wraps raw 32-byte digest bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Raw 32-byte digest bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase 64-character hexadecimal string representation.
    #[must_use]
    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }
}

impl TryFrom<String> for Sha256Digest {
    type Error = ContainerError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<Sha256Digest> for String {
    fn from(value: Sha256Digest) -> Self {
        value.to_hex()
    }
}

impl fmt::Debug for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sha256Digest({})", self.to_hex())
    }
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Parses exactly 64 lowercase hexadecimal characters into 32 bytes.
pub(crate) fn parse_lower_hex_32(value: &str) -> Option<[u8; 32]> {
    let lower = value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
    if !lower {
        return None;
    }
    hex::decode(value).ok()?.try_into().ok()
}

/// Validates an AAD or wrap domain string (`1..=128` bytes of `[a-z0-9._-]`, starts alphanumeric).
///
/// # Errors
///
/// Returns [`ContainerError::InvalidDomain`] if invalid.
pub fn validate_domain(domain: &str) -> Result<(), ContainerError> {
    let starts_ok = domain
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    let chars_ok = domain
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b));
    if !domain.is_empty() && domain.len() <= MAX_DOMAIN_LEN && starts_ok && chars_ok {
        Ok(())
    } else {
        Err(ContainerError::InvalidDomain)
    }
}

/// Validates a container object name (`1..=128` bytes of `[a-z0-9._-/]`, starts alphanumeric,
/// with no empty, `.`, or `..` path segments).
///
/// # Errors
///
/// Returns [`ContainerError::InvalidObjectName`] if invalid.
pub fn validate_object_name(name: &str) -> Result<(), ContainerError> {
    let charset = name
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b".-_/".contains(&b));
    let segments_ok = name
        .split('/')
        .all(|segment| !segment.is_empty() && segment != "." && segment != "..");
    let starts_ok = name
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    if !name.is_empty() && name.len() <= MAX_OBJECT_NAME_LEN && charset && segments_ok && starts_ok
    {
        Ok(())
    } else {
        Err(ContainerError::InvalidObjectName)
    }
}

/// Validates a rendition name (`1..=32` bytes of lowercase ASCII alphanumeric words joined by
/// single `-` hyphens).
///
/// # Errors
///
/// Returns [`ContainerError::InvalidRendition`] if invalid.
pub fn validate_rendition(rendition: &str) -> Result<(), ContainerError> {
    let words_ok = rendition.split('-').all(|word| {
        !word.is_empty()
            && word
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    });
    if !rendition.is_empty() && rendition.len() <= MAX_RENDITION_LEN && words_ok {
        Ok(())
    } else {
        Err(ContainerError::InvalidRendition)
    }
}

fn validate_wrap_context(context: &str) -> Result<(), ContainerError> {
    if !context.is_empty()
        && context.len() <= 256
        && context.bytes().all(|b| (0x20..=0x7e).contains(&b))
    {
        Ok(())
    } else {
        Err(ContainerError::InvalidWrapContext)
    }
}

fn make_cipher(key: &Key256) -> Aes256Gcm {
    Aes256Gcm::new_from_slice(key.as_bytes()).unwrap_or_else(|_| unreachable!("key is 32 bytes"))
}

fn seal_with_cipher(
    cipher: &Aes256Gcm,
    nonce: [u8; NONCE_LEN],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, ContainerError> {
    let sealed = cipher
        .encrypt(
            &Nonce::from(nonce),
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| ContainerError::AuthenticationFailed)?;
    let mut record = Vec::with_capacity(NONCE_LEN + sealed.len());
    record.extend_from_slice(&nonce);
    record.extend_from_slice(&sealed);
    Ok(record)
}

/// Seals `plaintext` into `nonce(12) || ciphertext || tag(16)` using a fresh 96-bit OS nonce.
///
/// # Errors
///
/// Returns [`ContainerError::RandomnessFailed`] if OS randomness fails.
pub fn seal_record(key: &Key256, aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, ContainerError> {
    let nonce = random_nonce()?;
    seal_record_with_nonce(key, nonce, aad, plaintext)
}

/// Seals `plaintext` into `nonce(12) || ciphertext || tag(16)` with an explicit 96-bit nonce.
///
/// Production callers should prefer [`seal_record`]; this function exists for deterministic
/// test vectors and caller-managed nonce generators.
///
/// # Errors
///
/// Returns [`ContainerError::AuthenticationFailed`] if AES-GCM encryption fails (e.g., plaintext
/// exceeds the 64 GiB GCM limit).
pub fn seal_record_with_nonce(
    key: &Key256,
    nonce: [u8; NONCE_LEN],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, ContainerError> {
    seal_with_cipher(&make_cipher(key), nonce, aad, plaintext)
}

/// Opens a sealed record `nonce(12) || ciphertext || tag(16)`, releasing plaintext only after
/// AES-256-GCM tag verification succeeds.
///
/// # Errors
///
/// Returns [`ContainerError::Truncated`] if `record.len() < 28` or
/// [`ContainerError::AuthenticationFailed`] if authentication fails.
pub fn open_record(key: &Key256, aad: &[u8], record: &[u8]) -> Result<Vec<u8>, ContainerError> {
    if record.len() < RECORD_OVERHEAD {
        return Err(ContainerError::Truncated);
    }
    let (nonce_bytes, sealed) = record.split_at(NONCE_LEN);
    let nonce: [u8; NONCE_LEN] = nonce_bytes
        .try_into()
        .map_err(|_| ContainerError::Truncated)?;
    make_cipher(key)
        .decrypt(&Nonce::from(nonce), Payload { msg: sealed, aad })
        .map_err(|_| ContainerError::AuthenticationFailed)
}

/// Wraps a 256-bit DEK under a 256-bit KEK with a fresh OS nonce and domain-separated `wrap_domain` AAD.
///
/// # Errors
///
/// Returns [`ContainerError`] if domain/context validation or OS randomness fails.
pub fn wrap_key(
    profile: &ContainerProfile,
    kek: &Key256,
    dek: &Key256,
    context: &str,
) -> Result<Vec<u8>, ContainerError> {
    let nonce = random_nonce()?;
    wrap_key_with_nonce(profile, kek, dek, nonce, context)
}

/// Wraps a 256-bit DEK under a 256-bit KEK with an explicit nonce and domain-separated `wrap_domain` AAD.
///
/// # Errors
///
/// Returns [`ContainerError`] if domain/context validation or encryption fails.
pub fn wrap_key_with_nonce(
    profile: &ContainerProfile,
    kek: &Key256,
    dek: &Key256,
    nonce: [u8; NONCE_LEN],
    context: &str,
) -> Result<Vec<u8>, ContainerError> {
    let aad = profile.wrap_aad(context)?;
    seal_record_with_nonce(kek, nonce, &aad, dek.as_bytes())
}

/// Unwraps a 60-byte wrapped DEK using `kek` and the expected `context` under `profile.wrap_domain`.
///
/// # Errors
///
/// Returns [`ContainerError::Truncated`] for `< 28` bytes, [`ContainerError::InvalidWrappedKey`]
/// if length is not `60` bytes, or [`ContainerError::AuthenticationFailed`] on tag mismatch.
pub fn unwrap_key(
    profile: &ContainerProfile,
    kek: &Key256,
    context: &str,
    wrapped: &[u8],
) -> Result<Key256, ContainerError> {
    if wrapped.len() < RECORD_OVERHEAD {
        return Err(ContainerError::Truncated);
    }
    if wrapped.len() != WRAPPED_KEY_LEN {
        return Err(ContainerError::InvalidWrappedKey);
    }
    let aad = profile.wrap_aad(context)?;
    let mut raw = open_record(kek, &aad, wrapped)?;
    let key_bytes: [u8; 32] = raw
        .as_slice()
        .try_into()
        .map_err(|_| ContainerError::InvalidWrappedKey)?;
    raw.zeroize();
    Ok(Key256::from_bytes(key_bytes))
}

/// Validated location of a sealed page record inside the container file.
///
/// Construction guarantees `length >= RECORD_OVERHEAD` (28 bytes) and that `offset + length`
/// does not overflow `u64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageEntry {
    offset: u64,
    length: u32,
}

impl PageEntry {
    /// Creates a validated page entry whose length is at least [`RECORD_OVERHEAD`] (28 bytes)
    /// and whose end offset (`offset + length`) fits within `u64`.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::InvalidIndex`] if `length < RECORD_OVERHEAD` or `offset + length`
    /// overflows `u64`.
    pub const fn new(offset: u64, length: u32) -> Result<Self, ContainerError> {
        if (length as usize) < RECORD_OVERHEAD {
            return Err(ContainerError::InvalidIndex(
                "record shorter than nonce and tag",
            ));
        }
        if offset.checked_add(length as u64).is_none() {
            return Err(ContainerError::InvalidIndex("container length overflows"));
        }
        Ok(Self { offset, length })
    }

    /// Absolute byte offset from the start of the container file.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// Total sealed record length in bytes (`nonce + ciphertext + tag`).
    #[must_use]
    pub const fn length(&self) -> u32 {
        self.length
    }

    /// Half-open byte range `offset..(offset + length)` in the container file.
    #[must_use]
    pub const fn range(&self) -> Range<u64> {
        self.offset..self.offset + self.length as u64
    }

    /// Inclusive HTTP `Range` header value (`bytes=start-end`) for single-request page reads.
    #[must_use]
    pub fn http_range_header(&self) -> String {
        let end = self.offset + u64::from(self.length) - 1;
        format!("bytes={}-{end}", self.offset)
    }
}

/// Caller-supplied container expectations used to verify the header and construct page AAD.
#[derive(Debug, Clone, Copy)]
pub struct ExpectedContainer<'a> {
    /// Expected source document SHA-256 digest.
    pub document_sha256: &'a Sha256Digest,
    /// Expected object name (for example `pages.oxis`).
    pub object_name: &'a str,
    /// Expected rendition identifier (for example `avif-1600`).
    pub rendition: &'a str,
}

/// Parsed and validated storage container header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerHeader {
    /// Source document SHA-256 digest stored in the header.
    pub document_sha256: Sha256Digest,
    /// ASCII rendition identifier stored in the header.
    pub rendition: String,
    /// Contiguous page index entries following the header.
    pub pages: Vec<PageEntry>,
}

impl ContainerHeader {
    /// Computes header byte length in `u64` arithmetic so it cannot wrap on 32-bit platforms.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::InvalidIndex`] on overflow.
    pub fn encoded_len(rendition_len: usize, page_count: usize) -> Result<u64, ContainerError> {
        let overflow = ContainerError::InvalidIndex("header length overflows");
        let index_bytes = u64::try_from(page_count)
            .ok()
            .and_then(|count| count.checked_mul(INDEX_ENTRY_LEN as u64))
            .ok_or_else(|| overflow.clone())?;
        u64::try_from(rendition_len)
            .ok()
            .and_then(|rlen| rlen.checked_add((FIXED_PREFIX_LEN + 4) as u64))
            .and_then(|fixed| fixed.checked_add(index_bytes))
            .ok_or(overflow)
    }

    /// Computes a contiguous container header layout for pages with the given plaintext lengths.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid rendition, zero pages, `> u32::MAX` pages, record length
    /// exceeding `u32`, or container length exceeding `u64`.
    pub fn for_plaintext_lengths(
        document_sha256: Sha256Digest,
        rendition: &str,
        plaintext_lengths: &[u32],
    ) -> Result<Self, ContainerError> {
        validate_rendition(rendition)?;
        if plaintext_lengths.is_empty() {
            return Err(ContainerError::InvalidIndex(
                "container must hold at least one page",
            ));
        }
        if u32::try_from(plaintext_lengths.len()).is_err() {
            return Err(ContainerError::InvalidIndex("page count exceeds u32"));
        }
        let mut offset = Self::encoded_len(rendition.len(), plaintext_lengths.len())?;
        let mut pages = Vec::with_capacity(plaintext_lengths.len());
        for &plaintext_len in plaintext_lengths {
            let length = plaintext_len.checked_add(RECORD_OVERHEAD as u32).ok_or(
                ContainerError::InvalidIndex("page record length exceeds u32"),
            )?;
            let entry = PageEntry::new(offset, length)?;
            offset = entry.range().end;
            pages.push(entry);
        }
        Ok(Self {
            document_sha256,
            rendition: rendition.to_owned(),
            pages,
        })
    }

    /// Encodes the header bytes using `profile.magic` and `profile.version`.
    #[must_use]
    pub fn encode(&self, profile: &ContainerProfile) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            FIXED_PREFIX_LEN + self.rendition.len() + 4 + self.pages.len() * INDEX_ENTRY_LEN,
        );
        out.extend_from_slice(&profile.magic);
        out.extend_from_slice(&profile.version.to_be_bytes());
        out.extend_from_slice(self.document_sha256.as_bytes());
        out.push(self.rendition.len() as u8);
        out.extend_from_slice(self.rendition.as_bytes());
        out.extend_from_slice(&(self.pages.len() as u32).to_be_bytes());
        for page in &self.pages {
            out.extend_from_slice(&page.offset.to_be_bytes());
            out.extend_from_slice(&page.length.to_be_bytes());
        }
        out
    }

    /// Computes full header length from a file prefix (a [`MAX_PREFIX_LEN`] = 75-byte prefix always
    /// suffices for any valid rendition).
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::WrongMagic`], [`ContainerError::UnsupportedVersion`],
    /// [`ContainerError::Truncated`], [`ContainerError::InvalidRendition`], or
    /// [`ContainerError::InvalidIndex`].
    pub fn len_from_prefix(
        profile: &ContainerProfile,
        prefix: &[u8],
    ) -> Result<u64, ContainerError> {
        check_magic_and_version(profile, prefix)?;
        let rendition_len = usize::from(
            *prefix
                .get(FIXED_PREFIX_LEN - 1)
                .ok_or(ContainerError::Truncated)?,
        );
        if !(1..=MAX_RENDITION_LEN).contains(&rendition_len) {
            return Err(ContainerError::InvalidRendition);
        }
        let count_at = FIXED_PREFIX_LEN + rendition_len;
        let count_bytes = prefix
            .get(count_at..count_at + 4)
            .ok_or(ContainerError::Truncated)?;
        let count = u32::from_be_bytes(
            count_bytes
                .try_into()
                .map_err(|_| ContainerError::Truncated)?,
        );
        if count == 0 {
            return Err(ContainerError::InvalidIndex(
                "container must hold at least one page",
            ));
        }
        Self::encoded_len(rendition_len, count as usize)
    }

    /// Parses and validates a storage container header from `bytes`. Trailing record bytes are
    /// ignored so a header-only HTTP Range read can be parsed directly.
    ///
    /// # Errors
    ///
    /// Returns an error for wrong magic, unsupported version, truncation, invalid rendition,
    /// zero pages, records shorter than 28 bytes, non-contiguous offsets, or overflow.
    pub fn parse(profile: &ContainerProfile, bytes: &[u8]) -> Result<Self, ContainerError> {
        let header_len = Self::len_from_prefix(profile, bytes)?;
        let header = usize::try_from(header_len)
            .ok()
            .and_then(|len| bytes.get(..len))
            .ok_or(ContainerError::Truncated)?;
        let doc_bytes: [u8; 32] = header[6..38]
            .try_into()
            .map_err(|_| ContainerError::Truncated)?;
        let rendition_len = usize::from(header[38]);
        let rendition = std::str::from_utf8(&header[39..39 + rendition_len])
            .map_err(|_| ContainerError::InvalidRendition)?;
        validate_rendition(rendition)?;

        let index = &header[39 + rendition_len + 4..];
        let mut expected_offset = header_len;
        let mut pages = Vec::with_capacity(index.len() / INDEX_ENTRY_LEN);
        for chunk in index.as_chunks::<INDEX_ENTRY_LEN>().0 {
            let (offset_bytes, length_bytes) = chunk.split_at(8);
            let offset = u64::from_be_bytes(
                offset_bytes
                    .try_into()
                    .map_err(|_| ContainerError::Truncated)?,
            );
            let length = u32::from_be_bytes(
                length_bytes
                    .try_into()
                    .map_err(|_| ContainerError::Truncated)?,
            );
            if offset != expected_offset {
                return Err(ContainerError::InvalidIndex(
                    "records must follow the header contiguously",
                ));
            }
            let entry = PageEntry::new(offset, length)?;
            expected_offset = entry.range().end;
            pages.push(entry);
        }

        Ok(Self {
            document_sha256: Sha256Digest::from_bytes(doc_bytes),
            rendition: rendition.to_owned(),
            pages,
        })
    }

    /// Total expected container file length in bytes (header plus all indexed records).
    #[must_use]
    pub fn total_len(&self) -> u64 {
        self.pages.last().map_or(0, |page| page.range().end)
    }

    /// Returns the [`PageEntry`] for a zero-based `page_index`.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::PageOutOfRange`] if `page_index >= self.pages.len()`.
    pub fn page(&self, page_index: u32) -> Result<PageEntry, ContainerError> {
        self.pages
            .get(page_index as usize)
            .copied()
            .ok_or(ContainerError::PageOutOfRange(page_index))
    }

    /// Opens one sealed page record after verifying the header against `expected` and binding
    /// AAD strictly from caller-supplied `expected` fields.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::HeaderMismatch`], [`ContainerError::PageOutOfRange`],
    /// [`ContainerError::Truncated`], or [`ContainerError::AuthenticationFailed`].
    pub fn open_page(
        &self,
        profile: &ContainerProfile,
        key: &Key256,
        expected: &ExpectedContainer<'_>,
        page_index: u32,
        record: &[u8],
    ) -> Result<Vec<u8>, ContainerError> {
        if self.document_sha256 != *expected.document_sha256 {
            return Err(ContainerError::HeaderMismatch("document"));
        }
        if self.rendition != expected.rendition {
            return Err(ContainerError::HeaderMismatch("rendition"));
        }
        let entry = self.page(page_index)?;
        if record.len() != entry.length as usize {
            return Err(ContainerError::Truncated);
        }
        let aad = profile.page_aad(
            expected.document_sha256,
            expected.object_name,
            page_index,
            expected.rendition,
        )?;
        open_record(key, &aad, record)
    }
}

fn check_magic_and_version(
    profile: &ContainerProfile,
    prefix: &[u8],
) -> Result<(), ContainerError> {
    let magic = prefix.get(..4).ok_or(ContainerError::Truncated)?;
    if magic != profile.magic {
        return Err(ContainerError::WrongMagic);
    }
    let version_bytes = prefix.get(4..6).ok_or(ContainerError::Truncated)?;
    let version = u16::from_be_bytes([version_bytes[0], version_bytes[1]]);
    if version == profile.version {
        Ok(())
    } else {
        Err(ContainerError::UnsupportedVersion(version))
    }
}

/// Streaming storage container writer that seals one page at a time without buffering the full file.
pub struct ContainerWriter<W: Write> {
    output: W,
    profile: ContainerProfile,
    cipher: Aes256Gcm,
    object_name: String,
    header: ContainerHeader,
    next_page: u32,
    nonces: HashSet<[u8; NONCE_LEN]>,
}

impl<W: Write> fmt::Debug for ContainerWriter<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContainerWriter")
            .field("profile", &self.profile)
            .field("object_name", &self.object_name)
            .field("header", &self.header)
            .field("next_page", &self.next_page)
            .finish_non_exhaustive()
    }
}

impl<W: Write> ContainerWriter<W> {
    /// Writes the container header for `plaintext_lengths` and prepares to stream sealed pages.
    ///
    /// # Errors
    ///
    /// Returns an error if the profile, object name, rendition, or layout is invalid, or on I/O error.
    pub fn new(
        mut output: W,
        profile: ContainerProfile,
        key: &Key256,
        expected: &ExpectedContainer<'_>,
        plaintext_lengths: &[u32],
    ) -> Result<Self, ContainerError> {
        validate_domain(&profile.aad_domain)?;
        validate_object_name(expected.object_name)?;
        let header = ContainerHeader::for_plaintext_lengths(
            *expected.document_sha256,
            expected.rendition,
            plaintext_lengths,
        )?;
        output
            .write_all(&header.encode(&profile))
            .map_err(|err| ContainerError::Io(err.to_string()))?;
        Ok(Self {
            output,
            profile,
            cipher: make_cipher(key),
            object_name: expected.object_name.to_owned(),
            header,
            next_page: 0,
            nonces: HashSet::new(),
        })
    }

    /// Seals and writes the next page with a fresh 96-bit OS nonce, returning the sealed record's SHA-256.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::RandomnessFailed`], [`ContainerError::RepeatedNonce`],
    /// [`ContainerError::LayoutMismatch`], or [`ContainerError::Io`].
    pub fn write_page(&mut self, plaintext: &[u8]) -> Result<Sha256Digest, ContainerError> {
        let nonce = random_nonce()?;
        self.write_page_with_nonce(nonce, plaintext)
    }

    /// Seals and writes the next page with an explicit 96-bit nonce, refusing any nonce already
    /// used in this container, and returns the sealed record's SHA-256 digest.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::LayoutMismatch`], [`ContainerError::RepeatedNonce`], or
    /// [`ContainerError::Io`].
    pub fn write_page_with_nonce(
        &mut self,
        nonce: [u8; NONCE_LEN],
        plaintext: &[u8],
    ) -> Result<Sha256Digest, ContainerError> {
        let page_index = self.next_page;
        let entry = self
            .header
            .page(page_index)
            .map_err(|_| ContainerError::LayoutMismatch(page_index))?;
        let expected_record_len = plaintext
            .len()
            .checked_add(RECORD_OVERHEAD)
            .ok_or(ContainerError::LayoutMismatch(page_index))?;
        if expected_record_len != entry.length as usize {
            return Err(ContainerError::LayoutMismatch(page_index));
        }
        if !self.nonces.insert(nonce) {
            return Err(ContainerError::RepeatedNonce);
        }
        let aad = self.profile.page_aad(
            &self.header.document_sha256,
            &self.object_name,
            page_index,
            &self.header.rendition,
        )?;
        let record = seal_with_cipher(&self.cipher, nonce, &aad, plaintext)?;
        let digest = Sha256Digest::digest(&record);
        self.output
            .write_all(&record)
            .map_err(|err| ContainerError::Io(err.to_string()))?;
        self.next_page += 1;
        Ok(digest)
    }

    /// Verifies that every declared page was written, flushes the writer, and returns `(W, header)`.
    ///
    /// # Errors
    ///
    /// Returns [`ContainerError::LayoutMismatch`] if pages are missing, or [`ContainerError::Io`].
    pub fn finish(mut self) -> Result<(W, ContainerHeader), ContainerError> {
        if self.next_page as usize != self.header.pages.len() {
            return Err(ContainerError::LayoutMismatch(self.next_page));
        }
        self.output
            .flush()
            .map_err(|err| ContainerError::Io(err.to_string()))?;
        Ok((self.output, self.header))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key256_redacts_debug_and_compares_constant_time() {
        let k1 = Key256::from_bytes([0x5a; 32]);
        let k2 = Key256::from_bytes([0x5a; 32]);
        let k3 = Key256::from_bytes([0x5b; 32]);
        assert_eq!(format!("{k1:?}"), "Key256([REDACTED])");
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
        let generated = Key256::generate().unwrap();
        assert_ne!(generated.as_bytes(), &[0u8; 32]);
    }

    #[test]
    fn wrap_and_unwrap_key_enforce_distinct_domain_and_context() {
        let profile = ContainerProfile::default();
        let kek = Key256::from_bytes([0x11; 32]);
        let dek = Key256::from_bytes([0x22; 32]);
        let wrapped = wrap_key(&profile, &kek, &dek, "doc-0001").unwrap();
        assert_eq!(wrapped.len(), WRAPPED_KEY_LEN);
        assert_eq!(
            unwrap_key(&profile, &kek, "doc-0001", &wrapped).unwrap(),
            dek
        );

        // Wrong context or wrong KEK fails authentication.
        assert_eq!(
            unwrap_key(&profile, &kek, "doc-0002", &wrapped),
            Err(ContainerError::AuthenticationFailed)
        );
        let other_kek = Key256::from_bytes([0x12; 32]);
        assert_eq!(
            unwrap_key(&profile, &other_kek, "doc-0001", &wrapped),
            Err(ContainerError::AuthenticationFailed)
        );

        // Tampered tag fails authentication.
        let mut tampered = wrapped.clone();
        *tampered.last_mut().unwrap() ^= 1;
        assert_eq!(
            unwrap_key(&profile, &kek, "doc-0001", &tampered),
            Err(ContainerError::AuthenticationFailed)
        );

        // Wrong length fails before decrypt.
        assert_eq!(
            unwrap_key(&profile, &kek, "doc-0001", &[0u8; 10]),
            Err(ContainerError::Truncated)
        );
        assert_eq!(
            unwrap_key(&profile, &kek, "doc-0001", &[0u8; 40]),
            Err(ContainerError::InvalidWrappedKey)
        );

        // Colliding aad_domain and wrap_domain rejected.
        assert_eq!(
            ContainerProfile::new(*b"OXIS", 1, "same.domain.v1", "same.domain.v1"),
            Err(ContainerError::InvalidDomain)
        );
    }

    #[test]
    fn writer_and_header_round_trip_and_reject_anomalies() {
        let profile = ContainerProfile::default();
        let dek = Key256::from_bytes([0x44; 32]);
        let doc = Sha256Digest::digest(b"synthetic document");
        let expected = ExpectedContainer {
            document_sha256: &doc,
            object_name: "pages.oxis",
            rendition: "avif-1600",
        };
        let p0 = b"first page bytes";
        let p1 = b"second page bytes, slightly longer";
        let lengths = [p0.len() as u32, p1.len() as u32];

        let mut writer =
            ContainerWriter::new(Vec::new(), profile.clone(), &dek, &expected, &lengths).unwrap();
        let d0 = writer.write_page(p0).unwrap();
        let d1 = writer.write_page(p1).unwrap();
        let (bytes, header) = writer.finish().unwrap();

        assert_eq!(bytes.len() as u64, header.total_len());
        let prefix_len = bytes.len().min(MAX_PREFIX_LEN);
        assert_eq!(
            ContainerHeader::len_from_prefix(&profile, &bytes[..prefix_len]).unwrap(),
            header.encode(&profile).len() as u64
        );
        let parsed = ContainerHeader::parse(&profile, &bytes).unwrap();
        assert_eq!(parsed, header);

        for (idx, (plain, digest)) in [(p0.as_slice(), d0), (p1.as_slice(), d1)]
            .into_iter()
            .enumerate()
        {
            let entry = parsed.page(idx as u32).unwrap();
            let rec = &bytes[entry.range().start as usize..entry.range().end as usize];
            assert_eq!(Sha256Digest::digest(rec), digest);
            assert_eq!(
                parsed
                    .open_page(&profile, &dek, &expected, idx as u32, rec)
                    .unwrap(),
                plain
            );
        }

        // Duplicate nonce refused.
        let mut dup_writer =
            ContainerWriter::new(Vec::new(), profile.clone(), &dek, &expected, &lengths).unwrap();
        dup_writer.write_page_with_nonce([0x99; 12], p0).unwrap();
        assert_eq!(
            dup_writer.write_page_with_nonce([0x99; 12], p1),
            Err(ContainerError::RepeatedNonce)
        );

        // Missing page on finish refused.
        let mut short_writer =
            ContainerWriter::new(Vec::new(), profile.clone(), &dek, &expected, &lengths).unwrap();
        short_writer.write_page(p0).unwrap();
        assert!(matches!(
            short_writer.finish(),
            Err(ContainerError::LayoutMismatch(1))
        ));
    }

    #[test]
    fn validates_names_renditions_and_overflow_bounds() {
        for ok in ["pages.oxis", "cover/w320.avif", "a0._-b/c.zst"] {
            assert!(validate_object_name(ok).is_ok());
        }
        for bad in [
            "",
            ".hidden",
            "/leading",
            "trailing/",
            "a//b",
            "a/./b",
            "a/../b",
            "UPPER.oxis",
            &"a".repeat(MAX_OBJECT_NAME_LEN + 1),
        ] {
            assert_eq!(
                validate_object_name(bad),
                Err(ContainerError::InvalidObjectName)
            );
        }

        for ok in ["avif-1600", "webp", "p2-1200-a"] {
            assert!(validate_rendition(ok).is_ok());
        }
        for bad in [
            "",
            "-leading",
            "trailing-",
            "double--hyphen",
            "Upper-Case",
            "under_score",
            &"a".repeat(MAX_RENDITION_LEN + 1),
        ] {
            assert_eq!(
                validate_rendition(bad),
                Err(ContainerError::InvalidRendition)
            );
        }

        assert!(matches!(
            ContainerHeader::encoded_len(1, usize::MAX),
            Err(ContainerError::InvalidIndex(_))
        ));
        assert!(matches!(
            ContainerHeader::for_plaintext_lengths(
                Sha256Digest::from_bytes([0; 32]),
                "avif-1600",
                &[]
            ),
            Err(ContainerError::InvalidIndex(_))
        ));
        assert!(matches!(
            ContainerHeader::for_plaintext_lengths(
                Sha256Digest::from_bytes([0; 32]),
                "avif-1600",
                &[u32::MAX]
            ),
            Err(ContainerError::InvalidIndex(_))
        ));
    }

    #[test]
    fn page_entry_is_overflow_proof_by_construction() {
        assert_eq!(
            PageEntry::new(u64::MAX, RECORD_OVERHEAD as u32),
            Err(ContainerError::InvalidIndex("container length overflows"))
        );
        assert_eq!(
            PageEntry::new(
                u64::MAX - (RECORD_OVERHEAD as u64) + 1,
                RECORD_OVERHEAD as u32
            ),
            Err(ContainerError::InvalidIndex("container length overflows"))
        );
        assert_eq!(
            PageEntry::new(0, (RECORD_OVERHEAD - 1) as u32),
            Err(ContainerError::InvalidIndex(
                "record shorter than nonce and tag"
            ))
        );
        assert_eq!(
            PageEntry::new(0, 0),
            Err(ContainerError::InvalidIndex(
                "record shorter than nonce and tag"
            ))
        );

        let max_valid_offset = u64::MAX - (RECORD_OVERHEAD as u64);
        let entry = PageEntry::new(max_valid_offset, RECORD_OVERHEAD as u32).unwrap();
        assert_eq!(entry.offset(), max_valid_offset);
        assert_eq!(entry.length(), RECORD_OVERHEAD as u32);
        assert_eq!(entry.range(), max_valid_offset..u64::MAX);
        assert_eq!(
            entry.http_range_header(),
            format!("bytes={max_valid_offset}-{}", u64::MAX - 1)
        );
    }
}
