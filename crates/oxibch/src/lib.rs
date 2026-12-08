//! Pure-Rust binary BCH error-correcting codes over `GF(2^7)` and the 100-bit BCH-5
//! watermark payload envelope.
//!
//! The `GF(2^7)` field (`POLYNOMIAL = 137`, `m = 7`, `n = 127`), 100-bit codeword layout
//! (61-bit payload + 35-bit BCH-5 parity + 4-bit schema header, default schema `0b0001`),
//! and reference test vectors follow Adobe TrustMark (`https://github.com/adobe/trustmark`,
//! MIT License).
//!
//! Decoding is fail-closed bounded-distance BCH decoding (`t = 5`, minimum Hamming distance
//! `d_min = 11`):
//!
//! - Every `0..=5` bit-flip pattern is guaranteed to recover the exact original 61-bit payload.
//! - Any received word outside every radius-5 Hamming ball, whose correction would flip a
//!   canonical zero-padding bit, whose re-encoded syndrome is non-zero, or whose schema differs
//!   in strict mode returns an error with zero nearest-neighbor fallback.
//! - Because binary BCH(`t = 5`) has minimum distance `d_min = 11`, specific 6-bit error
//!   patterns can land at Hamming distance 5 from a distinct valid codeword (`5 + 6 = 11`).
//!   Forensic systems should pair sparse random 61-bit identifiers with content fingerprinting
//!   rather than treating BCH parity alone as a cryptographic MAC.

//! # Example
//!
//! ```
//! use oxibch::{Bch5Codec, MAX_PAYLOAD_61};
//!
//! let codec = Bch5Codec::new();
//! let payload = 0x1234_5678_9abc_def0 & MAX_PAYLOAD_61;
//! let mut codeword = codec.encode(payload)?;
//! for pos in [0, 30, 60, 61, 99] {
//!     codeword[pos] ^= 1;
//! }
//! let decoded = codec.decode(&codeword)?;
//! assert_eq!(decoded.payload, payload);
//! assert_eq!(decoded.corrected_bits, 5);
//! # Ok::<(), oxibch::BchError>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod bch;

use thiserror::Error;

pub use bch::{BchCodec, FIELD_DEGREE, FIELD_N, MAX_T, POLYNOMIAL};

/// Error-correction capacity of the 100-bit BCH-5 watermark envelope.
pub const BCH5_T: usize = 5;
/// Number of payload bits in the 100-bit BCH-5 watermark envelope.
pub const PAYLOAD_BITS: usize = 61;
/// Number of BCH-5 parity bits in the 100-bit watermark envelope.
pub const PARITY_BITS: usize = 35;
/// Number of trailing schema header bits in the 100-bit watermark envelope.
pub const SCHEMA_BITS: usize = 4;
/// Total bits in a BCH-5 watermark codeword (`61 + 35 + 4`).
pub const CODEWORD_BITS: usize = PAYLOAD_BITS + PARITY_BITS + SCHEMA_BITS;
/// Default 4-bit schema identifier (`0b0001` = BCH-5).
pub const DEFAULT_SCHEMA: u8 = 0b0001;
/// Maximum valid 4-bit schema identifier (`0b1111`).
pub const MAX_SCHEMA: u8 = 0b1111;
/// Maximum 61-bit unsigned payload value (`(1 << 61) - 1`).
pub const MAX_PAYLOAD_61: u64 = (1u64 << PAYLOAD_BITS) - 1;

/// Errors returned by BCH encoding and decoding operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BchError {
    /// Requested correction capacity `t` is outside `1..=8`.
    #[error("unsupported BCH correction capacity {0} (expected 1..=8)")]
    UnsupportedCapacity(usize),
    /// Input data plus parity bits exceed the `GF(2^7)` block length (`127` bits).
    #[error("data and parity exceed the 127-bit GF(2^7) block length")]
    DataTooLong,
    /// Supplied parity byte slice does not match the codec parity byte length.
    #[error("invalid ECC length: expected {expected} bytes, got {actual}")]
    InvalidEccLength {
        /// Required parity byte length.
        expected: usize,
        /// Supplied parity byte length.
        actual: usize,
    },
    /// Payload exceeds the 61-bit range (`0..=MAX_PAYLOAD_61`).
    #[error("payload exceeds 61 bits")]
    PayloadOutOfRange,
    /// Schema value exceeds the 4-bit range (`0..=15`).
    #[error("invalid 4-bit schema value {0}")]
    InvalidSchema(u8),
    /// Received schema bits did not match the required schema in strict mode.
    #[error("schema mismatch: expected 0b{expected:04b}, got 0b{actual:04b}")]
    SchemaMismatch {
        /// Expected 4-bit schema identifier.
        expected: u8,
        /// Received 4-bit schema identifier.
        actual: u8,
    },
    /// Codeword element was neither `0` nor `1`.
    #[error("invalid bit value {value} at index {index} (expected 0 or 1)")]
    InvalidBit {
        /// Zero-based bit index.
        index: usize,
        /// Invalid byte value.
        value: u8,
    },
    /// Bitstring length did not equal `100`.
    #[error("invalid codeword length {actual} (expected {expected})")]
    InvalidLength {
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Bitstring contained a character other than `0` or `1`.
    #[error("bitstring must contain only 0 and 1 characters")]
    InvalidChar,
    /// Codeword has too many bit flips or failed zero-syndrome / canonical padding verification.
    #[error("uncorrectable BCH codeword")]
    Uncorrectable,
}

/// Verified payload recovered from a 100-bit BCH-5 codeword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedPayload {
    /// Recovered 61-bit opaque payload (`0..=MAX_PAYLOAD_61`).
    pub payload: u64,
    /// Verified 4-bit schema header (`0..=MAX_SCHEMA`).
    pub schema: u8,
    /// Total bit flips corrected across the 100-bit codeword (`0..=5`).
    pub corrected_bits: usize,
}

/// 100-bit BCH-5 watermark envelope codec: 61-bit payload + 35-bit parity + 4-bit schema.
#[derive(Debug, Clone)]
pub struct Bch5Codec {
    inner: BchCodec,
}

impl Default for Bch5Codec {
    fn default() -> Self {
        Self::new()
    }
}

impl Bch5Codec {
    /// Constructs a new `Bch5Codec` (`GF(2^7)`, `POLYNOMIAL = 137`, `t = 5`, 35 parity bits).
    #[must_use]
    pub fn new() -> Self {
        let inner = match BchCodec::new(BCH5_T) {
            Ok(codec) => codec,
            Err(_) => unreachable!("BCH5_T (5) is within 1..=MAX_T"),
        };
        Self { inner }
    }

    /// Encodes a 61-bit payload into a 100-bit codeword using [`DEFAULT_SCHEMA`] (`0b0001`).
    ///
    /// # Errors
    ///
    /// Returns [`BchError::PayloadOutOfRange`] if `payload > MAX_PAYLOAD_61`.
    pub fn encode(&self, payload: u64) -> Result<[u8; CODEWORD_BITS], BchError> {
        self.encode_with_schema(payload, DEFAULT_SCHEMA)
    }

    /// Encodes a 61-bit payload with an explicit 4-bit `schema` (`0..=15`) into a 100-bit codeword.
    ///
    /// Bits `0..61` carry `payload` MSB-first, bits `61..96` carry the 35-bit BCH-5 parity
    /// computed over the 61 payload bits padded with 3 trailing zero bits, and bits `96..100`
    /// carry `schema` MSB-first.
    ///
    /// # Errors
    ///
    /// Returns [`BchError::PayloadOutOfRange`] if `payload > MAX_PAYLOAD_61` or
    /// [`BchError::InvalidSchema`] if `schema > MAX_SCHEMA`.
    pub fn encode_with_schema(
        &self,
        payload: u64,
        schema: u8,
    ) -> Result<[u8; CODEWORD_BITS], BchError> {
        if payload > MAX_PAYLOAD_61 {
            return Err(BchError::PayloadOutOfRange);
        }
        if schema > MAX_SCHEMA {
            return Err(BchError::InvalidSchema(schema));
        }

        // Pack 61 payload bits MSB-first into 8 bytes with 3 trailing zero padding bits.
        let data = (payload << 3).to_be_bytes();
        let parity_rem = self.inner.encode_rem(&data);

        let mut out = [0u8; CODEWORD_BITS];
        for (i, slot) in out.iter_mut().take(PAYLOAD_BITS).enumerate() {
            *slot = ((payload >> (PAYLOAD_BITS - 1 - i)) & 1) as u8;
        }
        for i in 0..PARITY_BITS {
            out[PAYLOAD_BITS + i] = ((parity_rem >> (PARITY_BITS - 1 - i)) & 1) as u8;
        }
        for i in 0..SCHEMA_BITS {
            out[PAYLOAD_BITS + PARITY_BITS + i] = (schema >> (SCHEMA_BITS - 1 - i)) & 1;
        }
        Ok(out)
    }

    /// Encodes a 61-bit payload as a 100-character `0`/`1` bitstring using [`DEFAULT_SCHEMA`].
    ///
    /// # Errors
    ///
    /// Returns [`BchError::PayloadOutOfRange`] if `payload > MAX_PAYLOAD_61`.
    pub fn encode_bitstring(&self, payload: u64) -> Result<String, BchError> {
        let bits = self.encode(payload)?;
        Ok(bits_to_string(&bits))
    }

    /// Decodes a 100-bit codeword against [`DEFAULT_SCHEMA`] (`0b0001`) using bounded-distance
    /// decoding (`t = 5`, `d_min = 11`), recovering every `0..=5` bit-flip pattern across
    /// payload, parity, and schema positions.
    ///
    /// Fails closed with [`BchError::Uncorrectable`] whenever the received word lies outside
    /// every radius-5 Hamming ball, would alter a canonical zero-padding bit, or leaves a
    /// non-zero residual syndrome on re-encoding.
    ///
    /// # Errors
    ///
    /// Returns [`BchError::InvalidBit`] if any element is outside `0..=1`, or
    /// [`BchError::Uncorrectable`] if recovery fails or total flips exceed `5`.
    pub fn decode(&self, codeword: &[u8; CODEWORD_BITS]) -> Result<DecodedPayload, BchError> {
        self.decode_with_schema(codeword, DEFAULT_SCHEMA)
    }

    /// Decodes a 100-bit codeword against an explicit 4-bit `expected_schema`, tolerating up to
    /// `5` total bit flips across payload, parity, and schema positions.
    ///
    /// # Errors
    ///
    /// Returns [`BchError::InvalidSchema`] if `expected_schema > MAX_SCHEMA`,
    /// [`BchError::InvalidBit`] if any bit is not `0` or `1`, or
    /// [`BchError::Uncorrectable`] if recovery fails or total flips exceed `5`.
    pub fn decode_with_schema(
        &self,
        codeword: &[u8; CODEWORD_BITS],
        expected_schema: u8,
    ) -> Result<DecodedPayload, BchError> {
        self.decode_internal(codeword, expected_schema, false)
    }

    /// Decodes a 100-bit codeword requiring an exact [`DEFAULT_SCHEMA`] match (`0` schema flips)
    /// and at most `5` bit flips in the 96-bit payload and parity region.
    ///
    /// # Errors
    ///
    /// Returns [`BchError::InvalidBit`], [`BchError::SchemaMismatch`], or
    /// [`BchError::Uncorrectable`].
    pub fn decode_strict(
        &self,
        codeword: &[u8; CODEWORD_BITS],
    ) -> Result<DecodedPayload, BchError> {
        self.decode_strict_with_schema(codeword, DEFAULT_SCHEMA)
    }

    /// Decodes a 100-bit codeword requiring an exact `expected_schema` match (`0` schema flips)
    /// and at most `5` bit flips in the 96-bit payload and parity region.
    ///
    /// # Errors
    ///
    /// Returns [`BchError::InvalidSchema`], [`BchError::InvalidBit`],
    /// [`BchError::SchemaMismatch`], or [`BchError::Uncorrectable`].
    pub fn decode_strict_with_schema(
        &self,
        codeword: &[u8; CODEWORD_BITS],
        expected_schema: u8,
    ) -> Result<DecodedPayload, BchError> {
        self.decode_internal(codeword, expected_schema, true)
    }

    /// Decodes a 100-character `0`/`1` bitstring against [`DEFAULT_SCHEMA`].
    ///
    /// # Errors
    ///
    /// Returns [`BchError::InvalidLength`], [`BchError::InvalidChar`], or
    /// [`BchError::Uncorrectable`].
    pub fn decode_bitstring(&self, bitstring: &str) -> Result<DecodedPayload, BchError> {
        let bits = parse_bitstring(bitstring)?;
        self.decode(&bits)
    }

    /// Decodes a 100-character `0`/`1` bitstring with strict schema verification against
    /// [`DEFAULT_SCHEMA`].
    ///
    /// # Errors
    ///
    /// Returns [`BchError::InvalidLength`], [`BchError::InvalidChar`],
    /// [`BchError::SchemaMismatch`], or [`BchError::Uncorrectable`].
    pub fn decode_bitstring_strict(&self, bitstring: &str) -> Result<DecodedPayload, BchError> {
        let bits = parse_bitstring(bitstring)?;
        self.decode_strict(&bits)
    }

    fn decode_internal(
        &self,
        codeword: &[u8; CODEWORD_BITS],
        expected_schema: u8,
        strict_schema: bool,
    ) -> Result<DecodedPayload, BchError> {
        if expected_schema > MAX_SCHEMA {
            return Err(BchError::InvalidSchema(expected_schema));
        }
        for (index, &value) in codeword.iter().enumerate() {
            if value > 1 {
                return Err(BchError::InvalidBit { index, value });
            }
        }

        let mut received_schema = 0u8;
        for &bit in &codeword[PAYLOAD_BITS + PARITY_BITS..] {
            received_schema = (received_schema << 1) | bit;
        }
        let schema_flips = (received_schema ^ expected_schema).count_ones() as usize;
        if strict_schema && schema_flips != 0 {
            return Err(BchError::SchemaMismatch {
                expected: expected_schema,
                actual: received_schema,
            });
        }

        let mut payload_raw = 0u64;
        for &bit in &codeword[..PAYLOAD_BITS] {
            payload_raw = (payload_raw << 1) | u64::from(bit);
        }
        let mut data = (payload_raw << 3).to_be_bytes();

        let mut parity_rem = 0u64;
        for &bit in &codeword[PAYLOAD_BITS..PAYLOAD_BITS + PARITY_BITS] {
            parity_rem = (parity_rem << 1) | u64::from(bit);
        }

        let bch_flips = self.inner.decode_in_place_rem(&mut data, parity_rem)?;

        // Reject non-canonical packets whose error correction flipped any of the 3 zero-padding bits.
        if data[7] & 0b0000_0111 != 0 {
            return Err(BchError::Uncorrectable);
        }

        let total_flips = bch_flips + schema_flips;
        if total_flips > BCH5_T {
            return Err(BchError::Uncorrectable);
        }

        let payload = u64::from_be_bytes(data) >> 3;
        debug_assert!(payload <= MAX_PAYLOAD_61);

        // Final end-to-end codeword verification: Hamming distance between input and re-encoded
        // codeword must equal total_flips <= 5.
        let reencoded = self.encode_with_schema(payload, expected_schema)?;
        let distance = codeword
            .iter()
            .zip(&reencoded)
            .filter(|(a, b)| a != b)
            .count();
        if distance != total_flips || distance > BCH5_T {
            return Err(BchError::Uncorrectable);
        }

        Ok(DecodedPayload {
            payload,
            schema: expected_schema,
            corrected_bits: total_flips,
        })
    }
}

/// Converts a 100-bit binary array (`0`/`1`) into a 100-character `0`/`1` string.
#[must_use]
pub fn bits_to_string(bits: &[u8; CODEWORD_BITS]) -> String {
    let mut out = String::with_capacity(CODEWORD_BITS);
    for &bit in bits {
        out.push(if bit == 0 { '0' } else { '1' });
    }
    out
}

/// Parses a 100-character `0`/`1` string into a 100-bit binary array.
///
/// # Errors
///
/// Returns [`BchError::InvalidLength`] if `bitstring.len() != 100` or
/// [`BchError::InvalidChar`] if any byte is not `b'0'` or `b'1'`.
pub fn parse_bitstring(bitstring: &str) -> Result<[u8; CODEWORD_BITS], BchError> {
    if bitstring.len() != CODEWORD_BITS {
        return Err(BchError::InvalidLength {
            expected: CODEWORD_BITS,
            actual: bitstring.len(),
        });
    }
    let mut bits = [0u8; CODEWORD_BITS];
    for (slot, byte) in bits.iter_mut().zip(bitstring.bytes()) {
        *slot = match byte {
            b'0' => 0,
            b'1' => 1,
            _ => return Err(BchError::InvalidChar),
        };
    }
    Ok(bits)
}

/// Thresholds 100 soft decoder logits into hard `0`/`1` bits (`< 0.0 => 0`, `>= 0.0 => 1`).
#[must_use]
pub fn threshold_soft_bits(logits: &[f32; CODEWORD_BITS]) -> [u8; CODEWORD_BITS] {
    let mut out = [0u8; CODEWORD_BITS];
    for (slot, &logit) in out.iter_mut().zip(logits) {
        *slot = u8::from(logit >= 0.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bch::Gf128;

    fn pack_bits(bits: &str) -> Vec<u8> {
        bits.as_bytes()
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u8, |byte, (idx, &ch)| byte | ((ch - b'0') << (7 - idx)))
            })
            .collect()
    }

    #[test]
    fn gf128_tables_match_reference() {
        let gf = Gf128::new();
        assert_eq!(&gf.exponents()[..10], &[1, 2, 4, 8, 16, 32, 64, 9, 18, 36]);
        assert_eq!(&gf.logarithms()[..10], &[0, 0, 1, 31, 2, 62, 32, 103, 3, 7]);
        let bch5 = BchCodec::new(5).unwrap();
        assert_eq!(bch5.ecc_bits(), 35);
        assert_eq!(bch5.ecc_bytes(), 5);
    }

    #[test]
    fn reference_byte_vectors_match_adobe_trustmark() {
        // Zero payload (t = 8)
        let bch8 = BchCodec::new(8).unwrap();
        assert_eq!(
            bch8.encode_bytes(&[0, 0, 0, 0, 0, 0, 0, 0]).unwrap(),
            vec![0, 0, 0, 0, 0, 0, 0]
        );

        // Reference t = 4 test vector
        let bch4 = BchCodec::new(4).unwrap();
        assert_eq!(
            bch4.encode_bytes(&[133, 20, 228, 249, 11, 172, 165, 151, 0])
                .unwrap(),
            vec![115, 32, 10, 0]
        );

        // Quadratic zero-root rejection (t = 3)
        let packet = "0000101101110101001111100000111101110001010010000000110001111101101000001101100101010010111111011111";
        let mut data = pack_bits(&packet[..75]);
        let original = data.clone();
        let ecc = pack_bits(&packet[75..96]);
        let bch3 = BchCodec::new(3).unwrap();
        assert_eq!(
            bch3.decode_bytes(&mut data, &ecc),
            Err(BchError::Uncorrectable)
        );
        // Failed decode leaves caller buffer untouched.
        assert_eq!(data, original);
    }

    #[test]
    fn byte_payloads_keep_full_correction_radius() {
        for radius in [8, 5, 4, 3] {
            let codec = BchCodec::new(radius).unwrap();
            for size in [1usize, 5, 8] {
                let original: Vec<u8> = (0..size)
                    .map(|idx| (idx as u8).wrapping_mul(37) | 31)
                    .collect();
                let parity = codec.encode_bytes(&original).unwrap();
                for flips in 0..=radius {
                    for layout in 0..3 {
                        let mut data = original.clone();
                        let mut ecc = parity.clone();
                        for idx in 0..flips {
                            let location = match layout {
                                0 => idx,
                                1 => size * 8 + idx,
                                _ if idx % 2 == 1 => size * 8 + idx / 2,
                                _ => idx / 2,
                            };
                            if location < size * 8 {
                                data[location / 8] ^= 1 << (7 - location % 8);
                            } else {
                                let bit = location - size * 8;
                                ecc[bit / 8] ^= 1 << (7 - bit % 8);
                            }
                        }
                        assert_eq!(
                            codec.decode_bytes(&mut data, &ecc).unwrap(),
                            flips,
                            "radius={radius} size={size} flips={flips} layout={layout}"
                        );
                        assert_eq!(data, original);
                    }
                }
            }
        }
    }

    #[test]
    fn ecc_padding_bits_remain_ignored() {
        for radius in [8, 5, 4, 3] {
            let codec = BchCodec::new(radius).unwrap();
            let original = [255u8, 7];
            let mut parity = codec.encode_bytes(&original).unwrap();
            let padding = parity.len() * 8 - codec.ecc_bits();
            if padding != 0 {
                *parity.last_mut().unwrap() |= ((1u16 << padding) - 1) as u8;
            }
            let mut data = original;
            data[0] ^= 128;
            parity[0] ^= 128;
            assert_eq!(codec.decode_bytes(&mut data, &parity).unwrap(), 2);
            assert_eq!(data, original);
        }
    }

    #[test]
    fn bch5_golden_vectors_match_trustmark() {
        let codec = Bch5Codec::new();

        // Vector 1: 11-bit prefix "10110100101" followed by 50 zeros.
        let payload1: u64 = 0b10110100101u64 << (PAYLOAD_BITS - 11);
        let expected1 = "1011010010100000000000000000000000000000000000000000000000000111110111111010101111110110000101010001";
        assert_eq!(codec.encode_bitstring(payload1).unwrap(), expected1);
        let decoded1 = codec.decode_bitstring(expected1).unwrap();
        assert_eq!(
            decoded1,
            DecodedPayload {
                payload: payload1,
                schema: DEFAULT_SCHEMA,
                corrected_bits: 0,
            }
        );

        // Vector 2: Adobe TrustMark Bits::new reference packet.
        let packet2 = "1011011110011000111111000000011111011111011100000110110110111000110010101101111010011011000010000001";
        let payload2 = u64::from_str_radix(&packet2[..PAYLOAD_BITS], 2).unwrap();
        assert_eq!(codec.encode_bitstring(payload2).unwrap(), packet2);
        assert_eq!(
            codec.decode_bitstring(packet2).unwrap(),
            DecodedPayload {
                payload: payload2,
                schema: DEFAULT_SCHEMA,
                corrected_bits: 0,
            }
        );

        // Non-canonical packet that would modify padding bits MUST be rejected.
        let noncanonical = "1001110101000101100000011100111101010010000001100101100010001001111100010010000001101111101011000001";
        assert_eq!(
            codec.decode_bitstring(noncanonical),
            Err(BchError::Uncorrectable)
        );
    }

    #[test]
    fn bch5_recovers_zero_through_five_flips_across_all_regions() {
        let codec = Bch5Codec::new();
        let payloads = [
            0u64,
            1u64,
            MAX_PAYLOAD_61,
            0x1555_5555_5555_5555,
            0x0aaa_aaaa_aaaa_aaaa,
            0x1234_5678_9abc_def0 & MAX_PAYLOAD_61,
        ];
        // Edge bit positions covering payload MSB/mid/LSB, parity MSB/mid/LSB, and schema bits.
        let patterns: &[&[usize]] = &[
            &[],
            &[0],
            &[60],
            &[61],
            &[95],
            &[96],
            &[99],
            &[0, 99],
            &[60, 61],
            &[95, 96],
            &[0, 30, 60],
            &[61, 78, 95],
            &[0, 61, 99],
            &[0, 20, 40, 60],
            &[61, 70, 80, 95],
            &[0, 60, 61, 95],
            &[96, 97, 98, 99],
            &[0, 15, 30, 45, 60],
            &[61, 69, 77, 85, 95],
            &[0, 60, 61, 95, 99],
            &[0, 96, 97, 98, 99],
            &[1, 2, 62, 94, 98],
        ];

        for &payload in &payloads {
            let encoded = codec.encode(payload).unwrap();
            for &positions in patterns {
                let mut corrupted = encoded;
                for &pos in positions {
                    corrupted[pos] ^= 1;
                }
                let decoded = codec.decode(&corrupted).unwrap();
                assert_eq!(decoded.payload, payload);
                assert_eq!(decoded.schema, DEFAULT_SCHEMA);
                assert_eq!(decoded.corrected_bits, positions.len());
            }
        }
    }

    #[test]
    fn bch5_rejects_six_seven_and_ten_bit_flips() {
        let codec = Bch5Codec::new();
        let payload = 0x1357_9bdf_0246_8ace & MAX_PAYLOAD_61;
        let encoded = codec.encode(payload).unwrap();

        let bad_patterns: &[&[usize]] = &[
            // 6 flips purely in payload
            &[0, 1, 2, 3, 4, 5],
            &[0, 12, 24, 36, 48, 60],
            // 6 flips purely in parity
            &[61, 67, 73, 79, 85, 95],
            // 5 BCH flips + 1 schema flip = 6 total flips (MUST reject!)
            &[0, 15, 30, 61, 95, 99],
            // 4 BCH flips + 2 schema flips = 6 total flips
            &[0, 60, 61, 95, 96, 99],
            // 2 BCH flips + 4 schema flips = 6 total flips
            &[0, 95, 96, 97, 98, 99],
            // 7 flips across all regions
            &[0, 10, 20, 30, 61, 80, 95],
            &[0, 10, 20, 61, 75, 95, 98],
            // 10 flips
            &[0, 5, 10, 15, 20, 61, 66, 71, 80, 95],
            &[1, 11, 21, 31, 41, 51, 61, 71, 81, 99],
        ];

        for &positions in bad_patterns {
            let mut corrupted = encoded;
            for &pos in positions {
                corrupted[pos] ^= 1;
            }
            assert_eq!(
                codec.decode(&corrupted),
                Err(BchError::Uncorrectable),
                "expected rejection for flips at {positions:?}"
            );
        }

        // All-ones and heavily corrupted reference packets reject.
        assert_eq!(
            codec.decode(&[1u8; CODEWORD_BITS]),
            Err(BchError::Uncorrectable)
        );
        assert_eq!(
            codec.decode_bitstring("0000000000000000000000000000000000000000000100000110110110111000110010101101111010011011000010000001"),
            Err(BchError::Uncorrectable)
        );
    }

    #[test]
    fn bch5_strict_mode_rejects_schema_mismatch_and_validates_inputs() {
        let codec = Bch5Codec::new();
        let payload = 42u64;
        let mut encoded = codec.encode(payload).unwrap();

        // Flip 5 payload/parity bits with intact schema -> strict succeeds.
        for pos in [0, 30, 60, 61, 95] {
            encoded[pos] ^= 1;
        }
        let decoded = codec.decode_strict(&encoded).unwrap();
        assert_eq!(decoded.payload, payload);
        assert_eq!(decoded.corrected_bits, 5);

        // Flip 1 schema bit -> strict rejects with SchemaMismatch.
        let mut bad_schema = codec.encode(payload).unwrap();
        bad_schema[99] ^= 1;
        assert_eq!(
            codec.decode_strict(&bad_schema),
            Err(BchError::SchemaMismatch {
                expected: DEFAULT_SCHEMA,
                actual: 0b0000,
            })
        );

        // 61-bit overflow rejected.
        assert_eq!(
            codec.encode(MAX_PAYLOAD_61 + 1),
            Err(BchError::PayloadOutOfRange)
        );
        assert_eq!(codec.encode(u64::MAX), Err(BchError::PayloadOutOfRange));

        // Invalid 4-bit schema rejected.
        assert_eq!(
            codec.encode_with_schema(0, 16),
            Err(BchError::InvalidSchema(16))
        );
        assert_eq!(
            codec.decode_with_schema(&[0u8; CODEWORD_BITS], 16),
            Err(BchError::InvalidSchema(16))
        );

        // Non-binary bit value rejected.
        let mut bad_bit = [0u8; CODEWORD_BITS];
        bad_bit[42] = 2;
        assert_eq!(
            codec.decode(&bad_bit),
            Err(BchError::InvalidBit {
                index: 42,
                value: 2
            })
        );

        // Invalid bitstring length and character rejected.
        assert_eq!(
            codec.decode_bitstring("0101"),
            Err(BchError::InvalidLength {
                expected: 100,
                actual: 4
            })
        );
        assert_eq!(
            codec.decode_bitstring(&format!("{}x", "0".repeat(99))),
            Err(BchError::InvalidChar)
        );
    }

    #[test]
    fn bch5_deterministic_property_sweep() {
        let codec = Bch5Codec::new();
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };

        for case in 0..300 {
            let payload = next_u64() & MAX_PAYLOAD_61;
            let schema = (case % 16) as u8;
            let encoded = codec.encode_with_schema(payload, schema).unwrap();
            let flips = case % 6; // 0..=5
            let mut chosen = [0usize; 5];
            let mut count = 0usize;
            while count < flips {
                let pos = (next_u64() as usize) % CODEWORD_BITS;
                if !chosen[..count].contains(&pos) {
                    chosen[count] = pos;
                    count += 1;
                }
            }
            let mut corrupted = encoded;
            for &pos in &chosen[..flips] {
                corrupted[pos] ^= 1;
            }
            let decoded = codec.decode_with_schema(&corrupted, schema).unwrap();
            assert_eq!(decoded.payload, payload);
            assert_eq!(decoded.schema, schema);
            assert_eq!(decoded.corrected_bits, flips);
        }
    }

    #[test]
    fn soft_bit_thresholding_matches_sign_convention() {
        let codec = Bch5Codec::new();
        let payload = 0x0fed_cba9_8765_4321 & MAX_PAYLOAD_61;
        let bits = codec.encode(payload).unwrap();
        let mut logits = [0.0f32; CODEWORD_BITS];
        for (slot, &bit) in logits.iter_mut().zip(&bits) {
            *slot = if bit == 0 { -0.75 } else { 0.75 };
        }
        let hard = threshold_soft_bits(&logits);
        assert_eq!(hard, bits);
        assert_eq!(codec.decode(&hard).unwrap().payload, payload);
    }

    #[test]
    fn bch5_distance_11_boundary_probe_is_documented() {
        // Binary BCH(t = 5) over GF(2^7) has minimum Hamming distance d_min = 11.
        // Flipping 6 bits on a weight-11 codeword difference lands at Hamming distance 5
        // from the neighboring valid codeword (5 + 6 = 11). Bounded-distance decoding
        // decodes into that radius-5 ball; forensic callers pair sparse random 61-bit IDs
        // with content fingerprinting to prevent false attribution.
        let codec = Bch5Codec::new();
        let original: u64 = 0x1555_5555_5555_5555;
        let neighbor: u64 = 0x1555_7555_5555_5555;
        let cw_orig = codec.encode(original).unwrap();
        let cw_neighbor = codec.encode(neighbor).unwrap();

        let diff_positions: Vec<usize> = cw_orig
            .iter()
            .zip(&cw_neighbor)
            .enumerate()
            .filter_map(|(idx, (a, b))| (a != b).then_some(idx))
            .collect();
        assert_eq!(
            diff_positions,
            vec![15, 64, 73, 77, 81, 84, 85, 87, 88, 89, 95]
        );
        assert_eq!(diff_positions.len(), 11);

        let mut received = cw_orig;
        for pos in [15, 64, 73, 77, 81, 84] {
            received[pos] ^= 1;
        }
        let expected = DecodedPayload {
            payload: neighbor,
            schema: DEFAULT_SCHEMA,
            corrected_bits: 5,
        };
        assert_eq!(codec.decode(&received).unwrap(), expected);
        assert_eq!(codec.decode_strict(&received).unwrap(), expected);
    }
}
