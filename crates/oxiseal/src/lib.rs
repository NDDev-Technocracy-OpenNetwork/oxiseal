//! Pure-Rust copyright protection primitives: zero-copy pixel views, random-access
//! AES-256-GCM containers, Ed25519-signed offline leases, and versioned perceptual
//! pixel fingerprints.
//!
//! Built by [NDDev](https://nddev.ai). All code in this crate compiles under
//! `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod pixel;

#[cfg(feature = "container")]
pub mod container;

#[cfg(feature = "lease")]
pub mod lease;

#[cfg(feature = "fingerprint")]
pub mod fingerprint;
