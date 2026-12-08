//! Device-bound Ed25519-signed offline lease container.
//!
//! Binary layout (all integers unsigned big-endian):
//!
//! 1. `magic` (4 ASCII bytes, default `OXIS`)
//! 2. `version` (`u16`, default `2`)
//! 3. `manifest_len` (`u32`, count of UTF-8 JSON bytes)
//! 4. `manifest_utf8_json` (`manifest_len` bytes)
//! 5. `ed25519_sig` (64 raw Ed25519 bytes signing exact fields `1..=4`)
//! 6. `body` (contiguous `nonce(12) || ciphertext || tag(16)` page records)
//!
//! [`LeaseContainer::parse_and_verify`] strictly verifies the Ed25519 signature over the
//! exact raw header bytes **before** parsing any manifest JSON.

//! # Example
//!
//! ```
//! use ed25519_dalek::SigningKey;
//! use oxiseal::container::Key256;
//! use oxiseal::lease::{
//!     EmptyMetadata, ExpectedLeaseContext, LeaseBuilder, LeaseContainer, LeaseProfile,
//!     MonotonicLeaseCheck,
//! };
//!
//! let profile = LeaseProfile::default();
//! let signing_key = SigningKey::from_bytes(&[0x24; 32]);
//! let dek = Key256::generate()?;
//! let user = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
//! let device = "00000000-0000-4000-8000-000000000001";
//! let asset = "00000000-0000-4000-8000-000000000002";
//! let issuance = "00000000-0000-4000-8000-000000000003";
//! let mut builder = LeaseBuilder::<EmptyMetadata>::new(
//!     profile, &signing_key, &dek, user, device, asset, issuance, 1000, 2000,
//! )?;
//! builder.add_page(1, b"page 1", EmptyMetadata {})?;
//! let bytes = builder.build()?;
//! let lease = LeaseContainer::<EmptyMetadata>::parse_and_verify(
//!     profile, &signing_key.verifying_key(), &bytes,
//! )?;
//! assert!(!MonotonicLeaseCheck::is_expired_for_manifest(999_999, lease.manifest()));
//! assert!(MonotonicLeaseCheck::is_expired_for_manifest(1_000_000, lease.manifest()));
//! let ctx = ExpectedLeaseContext { user_id_hash: user, device_id: device };
//! assert_eq!(lease.open_page(1, &dek, &ctx)?, b"page 1");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::HashSet;
use std::fmt;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use subtle::ConstantTimeEq;
use thiserror::Error;

use crate::container::{
    ContainerError, Key256, NONCE_LEN, RECORD_OVERHEAD, open_record, parse_lower_hex_32,
    random_nonce, seal_record_with_nonce,
};

/// Default 4-byte lease container magic (`OXIS`).
pub const DEFAULT_MAGIC: [u8; 4] = *b"OXIS";
/// Default lease container format version (`2`).
pub const DEFAULT_VERSION: u16 = 2;
/// Ed25519 raw signature length in bytes.
pub const SIGNATURE_LEN: usize = 64;
/// Fixed header prefix length before manifest bytes: magic (4) + version (2) + manifest_len (4).
pub const FIXED_HEADER_PREFIX_LEN: usize = 4 + 2 + 4;

/// Errors returned by offline lease signing, verification, and page decryption.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LeaseError {
    /// Magic bytes did not match the configured lease profile.
    #[error("wrong lease container magic")]
    WrongMagic,
    /// Container version did not match the configured lease profile.
    #[error("unsupported lease container version {0}")]
    UnsupportedVersion(u16),
    /// Input bytes ended before the header or signature boundary.
    #[error("truncated lease container")]
    Truncated,
    /// Ed25519 strict header signature verification failed before manifest parsing.
    #[error("invalid Ed25519 header signature")]
    InvalidSignature,
    /// Signed manifest was not valid UTF-8 JSON matching the expected schema.
    #[error("invalid lease manifest: {0}")]
    InvalidManifest(String),
    /// A mandatory identity field (`user_id_hash`, `device_id`, `asset_id`, `issuance_id`) was malformed.
    #[error("invalid lease identity field: {0}")]
    InvalidIdentity(&'static str),
    /// Lease timestamps were invalid (`lease_expires_at <= issued_at`).
    #[error("lease expiry must be strictly greater than issued_at")]
    InvalidTimestamps,
    /// Page table was empty, out of order, had duplicate page numbers, overlapping ranges, or escaped body bounds.
    #[error("invalid lease page table: {0}")]
    InvalidPageTable(&'static str),
    /// Expected caller `user_id_hash` or `device_id` did not match the verified manifest.
    #[error("lease context mismatch for {0}")]
    ContextMismatch(&'static str),
    /// Requested one-based page number does not exist in the manifest.
    #[error("page {0} not found in lease manifest")]
    PageNotFound(u32),
    /// Builder was given a nonce already used for another page in this lease.
    #[error("repeated nonce refused")]
    RepeatedNonce,
    /// Per-page AES-256-GCM tag verification failed; no plaintext was released.
    #[error("authentication failed")]
    AuthenticationFailed,
    /// Operating system random number generator failed.
    #[error("operating system random source failed")]
    RandomnessFailed,
}

/// Configurable wire profile for offline lease containers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaseProfile {
    /// 4-byte ASCII magic (default `OXIS`).
    pub magic: [u8; 4],
    /// Big-endian 16-bit container version (default `2`).
    pub version: u16,
}

impl Default for LeaseProfile {
    fn default() -> Self {
        Self {
            magic: DEFAULT_MAGIC,
            version: DEFAULT_VERSION,
        }
    }
}

impl LeaseProfile {
    /// Creates a custom lease wire profile.
    #[must_use]
    pub const fn new(magic: [u8; 4], version: u16) -> Self {
        Self { magic, version }
    }
}

/// Empty caller metadata marker for [`LeaseManifest<EmptyMetadata>`] when no custom page fields are attached.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmptyMetadata {}

/// Signed lease manifest describing the recipient, expiry window, and page index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseManifest<M = serde_json::Value> {
    /// 64 lowercase hexadecimal characters identifying the user.
    pub user_id_hash: String,
    /// Canonical lowercase UUID identifying the target device.
    pub device_id: String,
    /// Canonical lowercase UUID identifying the leased asset.
    pub asset_id: String,
    /// Canonical lowercase UUID identifying this specific lease issuance.
    pub issuance_id: String,
    /// Lease issuance timestamp in UTC Unix seconds.
    pub issued_at: u64,
    /// Lease expiry timestamp in UTC Unix seconds (`lease_expires_at > issued_at`).
    pub lease_expires_at: u64,
    /// Ordered one-based page entries addressing sealed records inside the body.
    pub pages: Vec<LeasePageEntry<M>>,
}

/// One page record descriptor inside a [`LeaseManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeasePageEntry<M = serde_json::Value> {
    /// One-based page number (`>= 1`).
    pub page_number: u32,
    /// Zero-based byte offset relative to the start of the container body.
    pub offset: u64,
    /// Total sealed record length in bytes (`nonce + ciphertext + tag >= 28`).
    pub length: u32,
    /// Caller-extensible flattened page metadata.
    #[serde(flatten)]
    pub metadata: M,
}

/// Expected recipient identity verified against the signed manifest and bound into page AAD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpectedLeaseContext<'a> {
    /// Expected 64-character lowercase hex user hash.
    pub user_id_hash: &'a str,
    /// Expected canonical lowercase device UUID.
    pub device_id: &'a str,
}

/// Validates a 64-character lowercase hexadecimal user hash.
///
/// # Errors
///
/// Returns [`LeaseError::InvalidIdentity`] if malformed.
pub fn validate_user_id_hash(value: &str) -> Result<(), LeaseError> {
    if parse_lower_hex_32(value).is_some() {
        Ok(())
    } else {
        Err(LeaseError::InvalidIdentity("user_id_hash"))
    }
}

/// Validates a canonical lowercase hyphenated UUID (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`).
///
/// # Errors
///
/// Returns [`LeaseError::InvalidIdentity`] with `field` if malformed.
pub fn validate_canonical_uuid(value: &str, field: &'static str) -> Result<(), LeaseError> {
    let bytes = value.as_bytes();
    if bytes.len() != 36 {
        return Err(LeaseError::InvalidIdentity(field));
    }
    for (idx, &b) in bytes.iter().enumerate() {
        let is_hyphen = matches!(idx, 8 | 13 | 18 | 23);
        if is_hyphen {
            if b != b'-' {
                return Err(LeaseError::InvalidIdentity(field));
            }
        } else if !(b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Err(LeaseError::InvalidIdentity(field));
        }
    }
    Ok(())
}

/// Builds the canonical no-whitespace UTF-8 JSON AAD for one leased page:
/// `[user_id_hash, device_id, asset_id, issuance_id, page_number, lease_expires_at]`.
///
/// # Errors
///
/// Returns [`LeaseError::InvalidIdentity`] if any identity field is malformed or
/// [`LeaseError::InvalidPageTable`] if `page_number == 0`.
pub fn lease_page_aad(
    user_id_hash: &str,
    device_id: &str,
    asset_id: &str,
    issuance_id: &str,
    page_number: u32,
    lease_expires_at: u64,
) -> Result<Vec<u8>, LeaseError> {
    validate_user_id_hash(user_id_hash)?;
    validate_canonical_uuid(device_id, "device_id")?;
    validate_canonical_uuid(asset_id, "asset_id")?;
    validate_canonical_uuid(issuance_id, "issuance_id")?;
    if page_number == 0 {
        return Err(LeaseError::InvalidPageTable("page_number must be >= 1"));
    }
    serde_json::to_vec(&(
        user_id_hash,
        device_id,
        asset_id,
        issuance_id,
        page_number,
        lease_expires_at,
    ))
    .map_err(|err| LeaseError::InvalidManifest(err.to_string()))
}

/// Verified zero-copy handle to an offline lease container.
#[derive(Debug, Clone)]
pub struct LeaseContainer<'a, M = serde_json::Value> {
    manifest: LeaseManifest<M>,
    header: &'a [u8],
    signature: &'a [u8; SIGNATURE_LEN],
    body: &'a [u8],
}

impl<'a, M: DeserializeOwned> LeaseContainer<'a, M> {
    /// Parses a lease container after verifying the Ed25519 signature over the exact raw header
    /// bytes **before** parsing any manifest JSON.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::WrongMagic`], [`LeaseError::UnsupportedVersion`],
    /// [`LeaseError::Truncated`], [`LeaseError::InvalidSignature`],
    /// [`LeaseError::InvalidManifest`], [`LeaseError::InvalidIdentity`],
    /// [`LeaseError::InvalidTimestamps`], or [`LeaseError::InvalidPageTable`].
    pub fn parse_and_verify(
        profile: LeaseProfile,
        verifying_key: &VerifyingKey,
        bytes: &'a [u8],
    ) -> Result<Self, LeaseError> {
        let magic = bytes.get(..4).ok_or(LeaseError::Truncated)?;
        if magic != profile.magic {
            return Err(LeaseError::WrongMagic);
        }
        let version_bytes = bytes.get(4..6).ok_or(LeaseError::Truncated)?;
        let version = u16::from_be_bytes([version_bytes[0], version_bytes[1]]);
        if version != profile.version {
            return Err(LeaseError::UnsupportedVersion(version));
        }
        let len_bytes = bytes.get(6..10).ok_or(LeaseError::Truncated)?;
        let manifest_len =
            u32::from_be_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]);
        if manifest_len == 0 {
            return Err(LeaseError::Truncated);
        }

        let signature_at_u64 = (FIXED_HEADER_PREFIX_LEN as u64)
            .checked_add(u64::from(manifest_len))
            .ok_or(LeaseError::Truncated)?;
        let header_end_u64 = signature_at_u64
            .checked_add(SIGNATURE_LEN as u64)
            .ok_or(LeaseError::Truncated)?;
        let signature_at = usize::try_from(signature_at_u64).map_err(|_| LeaseError::Truncated)?;
        let header_end = usize::try_from(header_end_u64).map_err(|_| LeaseError::Truncated)?;

        let header = bytes.get(..header_end).ok_or(LeaseError::Truncated)?;
        let signed_payload = &header[..signature_at];
        let sig_slice = &header[signature_at..header_end];
        let signature_arr: &'a [u8; SIGNATURE_LEN] =
            sig_slice.try_into().map_err(|_| LeaseError::Truncated)?;
        let signature = Signature::from_bytes(signature_arr);

        // Hard security invariant: verify Ed25519 strictly BEFORE parsing any untrusted JSON.
        verifying_key
            .verify_strict(signed_payload, &signature)
            .map_err(|_| LeaseError::InvalidSignature)?;

        let manifest: LeaseManifest<M> =
            serde_json::from_slice(&header[FIXED_HEADER_PREFIX_LEN..signature_at])
                .map_err(|err| LeaseError::InvalidManifest(err.to_string()))?;

        let body = &bytes[header_end..];
        validate_manifest(&manifest, body.len() as u64)?;

        Ok(Self {
            manifest,
            header,
            signature: signature_arr,
            body,
        })
    }
}

impl<'a, M> LeaseContainer<'a, M> {
    /// Verified lease manifest.
    #[must_use]
    pub const fn manifest(&self) -> &LeaseManifest<M> {
        &self.manifest
    }

    /// Complete raw header bytes including the trailing 64-byte Ed25519 signature.
    #[must_use]
    pub const fn header_bytes(&self) -> &'a [u8] {
        self.header
    }

    /// Raw 64-byte Ed25519 header signature.
    #[must_use]
    pub const fn signature_bytes(&self) -> &'a [u8; SIGNATURE_LEN] {
        self.signature
    }

    /// Raw body bytes containing all sealed page records.
    #[must_use]
    pub const fn body_bytes(&self) -> &'a [u8] {
        self.body
    }

    /// Verifies that the signed manifest matches the caller's expected user and device context.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::ContextMismatch`] if either field differs.
    pub fn verify_context(&self, expected: &ExpectedLeaseContext<'_>) -> Result<(), LeaseError> {
        let user_eq: bool = self
            .manifest
            .user_id_hash
            .as_bytes()
            .ct_eq(expected.user_id_hash.as_bytes())
            .into();
        if !user_eq {
            return Err(LeaseError::ContextMismatch("user_id_hash"));
        }
        let device_eq: bool = self
            .manifest
            .device_id
            .as_bytes()
            .ct_eq(expected.device_id.as_bytes())
            .into();
        if !device_eq {
            return Err(LeaseError::ContextMismatch("device_id"));
        }
        Ok(())
    }

    /// Looks up a verified one-based page entry.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::PageNotFound`] if the page is absent.
    pub fn page_entry(&self, page_number: u32) -> Result<&LeasePageEntry<M>, LeaseError> {
        let idx = self
            .manifest
            .pages
            .binary_search_by_key(&page_number, |entry| entry.page_number)
            .map_err(|_| LeaseError::PageNotFound(page_number))?;
        Ok(&self.manifest.pages[idx])
    }

    /// Opens one sealed page using `key` and the caller's expected `user_id_hash` and `device_id`.
    ///
    /// Plaintext is released only after AES-256-GCM tag verification succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::ContextMismatch`], [`LeaseError::PageNotFound`],
    /// [`LeaseError::Truncated`], or [`LeaseError::AuthenticationFailed`].
    pub fn open_page(
        &self,
        page_number: u32,
        key: &Key256,
        expected: &ExpectedLeaseContext<'_>,
    ) -> Result<Vec<u8>, LeaseError> {
        self.verify_context(expected)?;
        let entry = self.page_entry(page_number)?;
        let start = usize::try_from(entry.offset).map_err(|_| LeaseError::Truncated)?;
        let end = start
            .checked_add(entry.length as usize)
            .ok_or(LeaseError::Truncated)?;
        let record = self.body.get(start..end).ok_or(LeaseError::Truncated)?;
        let aad = lease_page_aad(
            expected.user_id_hash,
            expected.device_id,
            &self.manifest.asset_id,
            &self.manifest.issuance_id,
            page_number,
            self.manifest.lease_expires_at,
        )?;
        open_record(key, &aad, record).map_err(map_container_err)
    }
}

fn validate_manifest<M>(manifest: &LeaseManifest<M>, body_len: u64) -> Result<(), LeaseError> {
    validate_user_id_hash(&manifest.user_id_hash)?;
    validate_canonical_uuid(&manifest.device_id, "device_id")?;
    validate_canonical_uuid(&manifest.asset_id, "asset_id")?;
    validate_canonical_uuid(&manifest.issuance_id, "issuance_id")?;
    if manifest.lease_expires_at <= manifest.issued_at {
        return Err(LeaseError::InvalidTimestamps);
    }
    if manifest.pages.is_empty() {
        return Err(LeaseError::InvalidPageTable(
            "lease manifest must contain at least one page",
        ));
    }

    let mut prev_page = 0u32;
    let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(manifest.pages.len());
    for entry in &manifest.pages {
        if entry.page_number == 0 || entry.page_number <= prev_page {
            return Err(LeaseError::InvalidPageTable(
                "page numbers must be >= 1 and strictly ascending",
            ));
        }
        prev_page = entry.page_number;

        if (entry.length as usize) < RECORD_OVERHEAD {
            return Err(LeaseError::InvalidPageTable(
                "page record shorter than nonce and tag",
            ));
        }
        let end = entry
            .offset
            .checked_add(u64::from(entry.length))
            .ok_or(LeaseError::InvalidPageTable("page range overflows u64"))?;
        if end > body_len {
            return Err(LeaseError::InvalidPageTable(
                "page range exceeds container body",
            ));
        }
        ranges.push((entry.offset, end));
    }

    ranges.sort_unstable_by_key(|&(start, _)| start);
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(LeaseError::InvalidPageTable("page ranges overlap"));
        }
    }
    Ok(())
}

fn map_container_err(err: ContainerError) -> LeaseError {
    match err {
        ContainerError::Truncated => LeaseError::Truncated,
        ContainerError::RandomnessFailed => LeaseError::RandomnessFailed,
        ContainerError::RepeatedNonce => LeaseError::RepeatedNonce,
        _ => LeaseError::AuthenticationFailed,
    }
}

/// Builder that seals pages with AES-256-GCM and signs the header with Ed25519.
pub struct LeaseBuilder<'a, M = serde_json::Value> {
    profile: LeaseProfile,
    signing_key: &'a SigningKey,
    dek: &'a Key256,
    manifest: LeaseManifest<M>,
    body: Vec<u8>,
    nonces: HashSet<[u8; NONCE_LEN]>,
}

impl<M: fmt::Debug> fmt::Debug for LeaseBuilder<'_, M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LeaseBuilder")
            .field("profile", &self.profile)
            .field("manifest", &self.manifest)
            .field("body_len", &self.body.len())
            .finish_non_exhaustive()
    }
}

impl<'a, M: Serialize> LeaseBuilder<'a, M> {
    /// Starts building a signed offline lease container after validating identity fields and timestamps.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::InvalidIdentity`] or [`LeaseError::InvalidTimestamps`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        profile: LeaseProfile,
        signing_key: &'a SigningKey,
        dek: &'a Key256,
        user_id_hash: impl Into<String>,
        device_id: impl Into<String>,
        asset_id: impl Into<String>,
        issuance_id: impl Into<String>,
        issued_at: u64,
        lease_expires_at: u64,
    ) -> Result<Self, LeaseError> {
        let user_id_hash = user_id_hash.into();
        let device_id = device_id.into();
        let asset_id = asset_id.into();
        let issuance_id = issuance_id.into();
        validate_user_id_hash(&user_id_hash)?;
        validate_canonical_uuid(&device_id, "device_id")?;
        validate_canonical_uuid(&asset_id, "asset_id")?;
        validate_canonical_uuid(&issuance_id, "issuance_id")?;
        if lease_expires_at <= issued_at {
            return Err(LeaseError::InvalidTimestamps);
        }
        Ok(Self {
            profile,
            signing_key,
            dek,
            manifest: LeaseManifest {
                user_id_hash,
                device_id,
                asset_id,
                issuance_id,
                issued_at,
                lease_expires_at,
                pages: Vec::new(),
            },
            body: Vec::new(),
            nonces: HashSet::new(),
        })
    }

    /// Seals and appends one page using a fresh 96-bit OS nonce.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::InvalidPageTable`], [`LeaseError::RandomnessFailed`], or
    /// [`LeaseError::RepeatedNonce`].
    pub fn add_page(
        &mut self,
        page_number: u32,
        plaintext: &[u8],
        metadata: M,
    ) -> Result<(), LeaseError> {
        let nonce = random_nonce().map_err(map_container_err)?;
        self.add_page_with_nonce(page_number, nonce, plaintext, metadata)
    }

    /// Seals and appends one page with an explicit 96-bit nonce (refusing duplicate nonces).
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::InvalidPageTable`] if `page_number` is `0` or not strictly greater
    /// than the previous page, or [`LeaseError::RepeatedNonce`] if `nonce` was already used.
    pub fn add_page_with_nonce(
        &mut self,
        page_number: u32,
        nonce: [u8; NONCE_LEN],
        plaintext: &[u8],
        metadata: M,
    ) -> Result<(), LeaseError> {
        let prev = self.manifest.pages.last().map_or(0, |p| p.page_number);
        if page_number == 0 || page_number <= prev {
            return Err(LeaseError::InvalidPageTable(
                "page numbers must be >= 1 and strictly ascending",
            ));
        }
        if !self.nonces.insert(nonce) {
            return Err(LeaseError::RepeatedNonce);
        }
        let aad = lease_page_aad(
            &self.manifest.user_id_hash,
            &self.manifest.device_id,
            &self.manifest.asset_id,
            &self.manifest.issuance_id,
            page_number,
            self.manifest.lease_expires_at,
        )?;
        let record =
            seal_record_with_nonce(self.dek, nonce, &aad, plaintext).map_err(map_container_err)?;
        let length = u32::try_from(record.len())
            .map_err(|_| LeaseError::InvalidPageTable("sealed page exceeds u32 length"))?;
        let offset = u64::try_from(self.body.len())
            .map_err(|_| LeaseError::InvalidPageTable("body offset exceeds u64"))?;
        self.body.extend_from_slice(&record);
        self.manifest.pages.push(LeasePageEntry {
            page_number,
            offset,
            length,
            metadata,
        });
        Ok(())
    }

    /// Serializes the canonical manifest JSON, signs `magic || version || manifest_len || manifest`,
    /// and returns the complete lease container bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::InvalidPageTable`] if no pages were added or
    /// [`LeaseError::InvalidManifest`] if manifest serialization fails or exceeds `u32`.
    pub fn build(self) -> Result<Vec<u8>, LeaseError> {
        if self.manifest.pages.is_empty() {
            return Err(LeaseError::InvalidPageTable(
                "lease container must hold at least one page",
            ));
        }
        // Convert through serde_json::Value so object keys serialize in canonical sorted order.
        let value = serde_json::to_value(&self.manifest)
            .map_err(|err| LeaseError::InvalidManifest(err.to_string()))?;
        let manifest_bytes = serde_json::to_vec(&value)
            .map_err(|err| LeaseError::InvalidManifest(err.to_string()))?;
        let manifest_len = u32::try_from(manifest_bytes.len())
            .map_err(|_| LeaseError::InvalidManifest("manifest exceeds u32 bytes".to_owned()))?;

        let mut out = Vec::with_capacity(
            FIXED_HEADER_PREFIX_LEN + manifest_bytes.len() + SIGNATURE_LEN + self.body.len(),
        );
        out.extend_from_slice(&self.profile.magic);
        out.extend_from_slice(&self.profile.version.to_be_bytes());
        out.extend_from_slice(&manifest_len.to_be_bytes());
        out.extend_from_slice(&manifest_bytes);

        let signature = self.signing_key.sign(&out).to_bytes();
        out.extend_from_slice(&signature);
        out.extend_from_slice(&self.body);
        Ok(out)
    }
}

/// Sleep-inclusive monotonic clock expiry evaluator for offline leases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonotonicLeaseCheck;

impl MonotonicLeaseCheck {
    /// Returns `true` when `elapsed_ms >= lease_duration_secs * 1_000`.
    ///
    /// Exact boundary (`elapsed_ms == lease_duration_secs * 1_000`) evaluates as expired (`true`).
    #[must_use]
    pub const fn is_expired(elapsed_ms: u64, lease_duration_secs: u64) -> bool {
        match lease_duration_secs.checked_mul(1_000) {
            Some(limit_ms) => elapsed_ms >= limit_ms,
            None => false,
        }
    }

    /// Evaluates monotonic expiry using `manifest.lease_expires_at - manifest.issued_at`.
    ///
    /// Fails closed (`true`) if `lease_expires_at <= issued_at`.
    #[must_use]
    pub const fn is_expired_for_manifest<M>(elapsed_ms: u64, manifest: &LeaseManifest<M>) -> bool {
        let duration_secs = manifest.lease_expires_at.saturating_sub(manifest.issued_at);
        Self::is_expired(elapsed_ms, duration_secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const USER: &str = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const DEVICE: &str = "00000000-0000-4000-8000-000000000001";
    const ASSET: &str = "00000000-0000-4000-8000-000000000002";
    const ISSUANCE: &str = "00000000-0000-4000-8000-000000000003";

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct CustomMeta {
        width: u32,
        height: u32,
        crop_box: [u32; 4],
        page_class: String,
        expected_seconds: u32,
    }

    #[test]
    fn round_trip_with_typed_metadata_and_strict_rejections() {
        let profile = LeaseProfile::default();
        let signing_key = SigningKey::from_bytes(&[0x24; 32]);
        let verifying_key = signing_key.verifying_key();
        let dek = Key256::from_bytes([0x42; 32]);

        let meta = CustomMeta {
            width: 1200,
            height: 1600,
            crop_box: [0, 0, 1200, 1600],
            page_class: "TEXT".to_owned(),
            expected_seconds: 30,
        };

        let mut builder = LeaseBuilder::<CustomMeta>::new(
            profile,
            &signing_key,
            &dek,
            USER,
            DEVICE,
            ASSET,
            ISSUANCE,
            1_800_000_000,
            1_800_604_800,
        )
        .unwrap();
        builder
            .add_page_with_nonce(1, [0x11; 12], b"page one", meta.clone())
            .unwrap();
        builder
            .add_page_with_nonce(2, [0x22; 12], b"page two content", meta.clone())
            .unwrap();
        let container = builder.build().unwrap();

        let parsed =
            LeaseContainer::<CustomMeta>::parse_and_verify(profile, &verifying_key, &container)
                .unwrap();
        assert_eq!(parsed.manifest().pages[0].metadata, meta);

        let ctx = ExpectedLeaseContext {
            user_id_hash: USER,
            device_id: DEVICE,
        };
        assert_eq!(
            parsed.open_page(2, &dek, &ctx).unwrap(),
            b"page two content"
        );
        assert_eq!(parsed.open_page(1, &dek, &ctx).unwrap(), b"page one");

        // Wrong device context fails cleanly.
        let wrong_ctx = ExpectedLeaseContext {
            user_id_hash: USER,
            device_id: "00000000-0000-4000-8000-000000000099",
        };
        assert_eq!(
            parsed.open_page(1, &dek, &wrong_ctx),
            Err(LeaseError::ContextMismatch("device_id"))
        );

        // Wrong magic and wrong version reject before verification.
        let mut wrong_magic = container.clone();
        wrong_magic[0] ^= 1;
        assert_eq!(
            LeaseContainer::<CustomMeta>::parse_and_verify(profile, &verifying_key, &wrong_magic)
                .unwrap_err(),
            LeaseError::WrongMagic
        );
        let mut wrong_ver = container.clone();
        wrong_ver[5] ^= 1;
        assert_eq!(
            LeaseContainer::<CustomMeta>::parse_and_verify(profile, &verifying_key, &wrong_ver)
                .unwrap_err(),
            LeaseError::UnsupportedVersion(3)
        );

        // Header byte flip rejects with InvalidSignature (never parses modified manifest).
        let mut bad_hdr = container.clone();
        bad_hdr[10] ^= 1;
        assert_eq!(
            LeaseContainer::<CustomMeta>::parse_and_verify(profile, &verifying_key, &bad_hdr)
                .unwrap_err(),
            LeaseError::InvalidSignature
        );

        // Body ciphertext flip rejects page 1 but leaves page 2 intact.
        let mut bad_body = container.clone();
        let flip_pos = parsed.header_bytes().len() + NONCE_LEN;
        bad_body[flip_pos] ^= 1;
        let parsed_tampered =
            LeaseContainer::<CustomMeta>::parse_and_verify(profile, &verifying_key, &bad_body)
                .unwrap();
        assert_eq!(
            parsed_tampered.open_page(1, &dek, &ctx),
            Err(LeaseError::AuthenticationFailed)
        );
        assert_eq!(
            parsed_tampered.open_page(2, &dek, &ctx).unwrap(),
            b"page two content"
        );
    }

    #[test]
    fn signature_is_verified_before_manifest_json_parsing() {
        let profile = LeaseProfile::default();
        let verifying_key = SigningKey::from_bytes(&[0x24; 32]).verifying_key();
        let garbage_json = b"{{{not valid json at all";
        let mut forged = Vec::new();
        forged.extend_from_slice(&profile.magic);
        forged.extend_from_slice(&profile.version.to_be_bytes());
        forged.extend_from_slice(&(garbage_json.len() as u32).to_be_bytes());
        forged.extend_from_slice(garbage_json);
        forged.extend_from_slice(&[0u8; SIGNATURE_LEN]);

        assert_eq!(
            LeaseContainer::<serde_json::Value>::parse_and_verify(profile, &verifying_key, &forged)
                .unwrap_err(),
            LeaseError::InvalidSignature
        );
    }

    #[test]
    fn rejects_overlapping_and_out_of_bounds_signed_page_ranges() {
        let profile = LeaseProfile::default();
        let signing_key = SigningKey::from_bytes(&[0x33; 32]);
        let verifying_key = signing_key.verifying_key();

        let sign_manifest = |manifest_json: &[u8], body: &[u8]| {
            let mut buf = Vec::new();
            buf.extend_from_slice(&profile.magic);
            buf.extend_from_slice(&profile.version.to_be_bytes());
            buf.extend_from_slice(&(manifest_json.len() as u32).to_be_bytes());
            buf.extend_from_slice(manifest_json);
            let sig = signing_key.sign(&buf).to_bytes();
            buf.extend_from_slice(&sig);
            buf.extend_from_slice(body);
            buf
        };

        // Overlapping ranges: [0..40) and [30..70) inside 80-byte body.
        let overlapping = serde_json::json!({
            "user_id_hash": USER,
            "device_id": DEVICE,
            "asset_id": ASSET,
            "issuance_id": ISSUANCE,
            "issued_at": 100,
            "lease_expires_at": 200,
            "pages": [
                { "page_number": 1, "offset": 0, "length": 40 },
                { "page_number": 2, "offset": 30, "length": 40 }
            ]
        });
        let raw_overlap = sign_manifest(&serde_json::to_vec(&overlapping).unwrap(), &[0u8; 80]);
        assert!(matches!(
            LeaseContainer::<serde_json::Value>::parse_and_verify(
                profile,
                &verifying_key,
                &raw_overlap
            ),
            Err(LeaseError::InvalidPageTable("page ranges overlap"))
        ));

        // Out-of-bounds range: [0..40) inside 39-byte body.
        let oob = serde_json::json!({
            "user_id_hash": USER,
            "device_id": DEVICE,
            "asset_id": ASSET,
            "issuance_id": ISSUANCE,
            "issued_at": 100,
            "lease_expires_at": 200,
            "pages": [
                { "page_number": 1, "offset": 0, "length": 40 }
            ]
        });
        let raw_oob = sign_manifest(&serde_json::to_vec(&oob).unwrap(), &[0u8; 39]);
        assert!(matches!(
            LeaseContainer::<serde_json::Value>::parse_and_verify(
                profile,
                &verifying_key,
                &raw_oob
            ),
            Err(LeaseError::InvalidPageTable(
                "page range exceeds container body"
            ))
        ));
    }

    #[test]
    fn monotonic_expiry_exact_boundaries() {
        let seven_days_secs = 604_800u64;
        assert!(!MonotonicLeaseCheck::is_expired(
            604_799_999,
            seven_days_secs
        ));
        assert!(MonotonicLeaseCheck::is_expired(
            604_800_000,
            seven_days_secs
        ));
        assert!(MonotonicLeaseCheck::is_expired(
            604_800_001,
            seven_days_secs
        ));
        assert!(MonotonicLeaseCheck::is_expired(0, 0));
        assert!(!MonotonicLeaseCheck::is_expired(u64::MAX, u64::MAX));
    }
}
