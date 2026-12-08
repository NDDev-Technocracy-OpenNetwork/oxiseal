//! Pure-Rust binary BCH codec over `GF(2^7)` with primitive polynomial `137` (`x^7 + x^3 + 1`).
//!
//! Parameters and wire bit ordering match Adobe TrustMark (MIT License,
//! `https://github.com/adobe/trustmark`).

use crate::BchError;

/// Primitive polynomial for `GF(2^7)`: `x^7 + x^3 + 1 = 137`.
pub const POLYNOMIAL: u32 = 137;
/// Extension field degree `m = 7`.
pub const FIELD_DEGREE: usize = 7;
/// Field order minus one: `n = 2^7 - 1 = 127`.
pub const FIELD_N: usize = (1 << FIELD_DEGREE) - 1;
/// Maximum supported error-correction capacity `t` for `GF(2^7)` in this codec.
pub const MAX_T: usize = 8;

/// Galois field `GF(2^7)` lookup tables for primitive polynomial `137`.
#[derive(Debug, Clone)]
pub(crate) struct Gf128 {
    exp: [u8; FIELD_N + 1],
    log: [u8; FIELD_N + 1],
}

impl Gf128 {
    pub(crate) fn new() -> Self {
        let mut exp = [0u8; FIELD_N + 1];
        let mut log = [0u8; FIELD_N + 1];
        let mut x: u32 = 1;
        let k: u32 = 1 << FIELD_DEGREE;
        for (i, slot) in exp.iter_mut().take(FIELD_N).enumerate() {
            *slot = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if x & k != 0 {
                x ^= POLYNOMIAL;
            }
        }
        exp[FIELD_N] = 1;
        log[0] = 0;
        Self { exp, log }
    }

    #[inline]
    pub(crate) fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            0
        } else {
            let idx = (usize::from(self.log[usize::from(a)])
                + usize::from(self.log[usize::from(b)]))
                % FIELD_N;
            self.exp[idx]
        }
    }

    #[inline]
    pub(crate) fn square(&self, a: u8) -> u8 {
        if a == 0 {
            0
        } else {
            let idx = (2 * usize::from(self.log[usize::from(a)])) % FIELD_N;
            self.exp[idx]
        }
    }

    #[inline]
    pub(crate) fn pow(&self, exponent: usize) -> u8 {
        self.exp[exponent % FIELD_N]
    }

    #[inline]
    pub(crate) fn log(&self, a: u8) -> usize {
        usize::from(self.log[usize::from(a)])
    }

    #[cfg(test)]
    pub(crate) fn exponents(&self) -> &[u8; FIELD_N + 1] {
        &self.exp
    }

    #[cfg(test)]
    pub(crate) fn logarithms(&self) -> &[u8; FIELD_N + 1] {
        &self.log
    }
}

/// Binary BCH codec over `GF(2^7)` (`POLYNOMIAL = 137`) supporting `t` in `1..=8`.
#[derive(Debug, Clone)]
pub struct BchCodec {
    t: usize,
    ecc_bits: usize,
    /// Lower `ecc_bits` coefficients of generator polynomial `g(x)` (bit `k` is coefficient of `x^k`).
    gen_mask: u64,
    gf: Gf128,
}

impl BchCodec {
    /// Creates a binary BCH codec over `GF(2^7)` correcting up to `t` bit errors (`1..=8`).
    ///
    /// # Errors
    ///
    /// Returns [`BchError::UnsupportedCapacity`] if `t` is `0` or greater than [`MAX_T`].
    pub fn new(t: usize) -> Result<Self, BchError> {
        if t == 0 || t > MAX_T {
            return Err(BchError::UnsupportedCapacity(t));
        }

        let gf = Gf128::new();
        let mut roots = [false; FIELD_N];
        for i in 0..t {
            let mut r = 2 * i + 1;
            for _ in 0..FIELD_DEGREE {
                roots[r] = true;
                r = (2 * r) % FIELD_N;
            }
        }

        // Build g(x) = prod_{roots[i]} (x + alpha^i) over GF(2^7); coefficients lie in GF(2).
        let mut coeffs = [0u8; FIELD_DEGREE * MAX_T + 1];
        coeffs[0] = 1;
        let mut deg = 0usize;
        for (i, &is_root) in roots.iter().enumerate() {
            if is_root {
                let r = gf.exp[i];
                coeffs[deg + 1] = 1;
                for j in (1..=deg).rev() {
                    coeffs[j] = gf.mul(coeffs[j], r) ^ coeffs[j - 1];
                }
                coeffs[0] = gf.mul(coeffs[0], r);
                deg += 1;
            }
        }

        let mut gen_mask = 0u64;
        for (bit, &coeff) in coeffs.iter().take(deg).enumerate() {
            if coeff != 0 {
                gen_mask |= 1u64 << bit;
            }
        }

        Ok(Self {
            t,
            ecc_bits: deg,
            gen_mask,
            gf,
        })
    }

    /// Error-correction capacity `t` in bits.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.t
    }

    /// Number of BCH parity bits (`deg(g)`).
    #[must_use]
    pub const fn ecc_bits(&self) -> usize {
        self.ecc_bits
    }

    /// Number of packed bytes required to store [`Self::ecc_bits`].
    #[must_use]
    pub const fn ecc_bytes(&self) -> usize {
        self.ecc_bits.div_ceil(8)
    }

    /// Computes the raw `ecc_bits`-wide parity remainder `M(x) * x^r mod g(x)` for `data` (MSB-first).
    #[must_use]
    pub(crate) fn encode_rem(&self, data: &[u8]) -> u64 {
        let r = self.ecc_bits;
        let mask = (1u64 << r) - 1;
        let mut rem = 0u64;
        for &byte in data {
            for shift in (0..8).rev() {
                let in_bit = u64::from((byte >> shift) & 1);
                let feedback = ((rem >> (r - 1)) & 1) ^ in_bit;
                rem = (rem << 1) & mask;
                if feedback != 0 {
                    rem ^= self.gen_mask;
                }
            }
        }
        rem
    }

    /// Encodes `data` into packed MSB-first BCH parity bytes (trailing unused bits are zero).
    ///
    /// # Errors
    ///
    /// Returns [`BchError::DataTooLong`] if `data.len() * 8 + ecc_bits > 127`.
    pub fn encode_bytes(&self, data: &[u8]) -> Result<Vec<u8>, BchError> {
        let total_bits = data
            .len()
            .checked_mul(8)
            .and_then(|bits| bits.checked_add(self.ecc_bits))
            .ok_or(BchError::DataTooLong)?;
        if total_bits > FIELD_N {
            return Err(BchError::DataTooLong);
        }

        let rem = self.encode_rem(data);
        let mut out = vec![0u8; self.ecc_bytes()];
        for bit_idx in 0..self.ecc_bits {
            let bit = ((rem >> (self.ecc_bits - 1 - bit_idx)) & 1) as u8;
            out[bit_idx / 8] |= bit << (7 - (bit_idx % 8));
        }
        Ok(out)
    }

    /// Decodes and corrects `data` in place against packed MSB-first parity bytes `ecc`.
    ///
    /// Trailing padding bits beyond [`Self::ecc_bits`] in the final byte of `ecc` are ignored.
    /// On failure, `data` is left unmodified.
    ///
    /// # Errors
    ///
    /// Returns [`BchError::DataTooLong`] if `data.len() * 8 + ecc_bits > 127`,
    /// [`BchError::InvalidEccLength`] if `ecc.len() != ecc_bytes()`, or
    /// [`BchError::Uncorrectable`] if more than `t` errors occurred or verification fails.
    pub fn decode_bytes(&self, data: &mut [u8], ecc: &[u8]) -> Result<usize, BchError> {
        let data_bits = data.len().checked_mul(8).ok_or(BchError::DataTooLong)?;
        let nbits = data_bits
            .checked_add(self.ecc_bits)
            .ok_or(BchError::DataTooLong)?;
        if nbits > FIELD_N {
            return Err(BchError::DataTooLong);
        }
        if ecc.len() != self.ecc_bytes() {
            return Err(BchError::InvalidEccLength {
                expected: self.ecc_bytes(),
                actual: ecc.len(),
            });
        }

        let mut recv_rem = 0u64;
        for bit_idx in 0..self.ecc_bits {
            let bit = u64::from((ecc[bit_idx / 8] >> (7 - (bit_idx % 8))) & 1);
            recv_rem = (recv_rem << 1) | bit;
        }

        let mut candidate_data = [0u8; FIELD_N / 8 + 1];
        candidate_data[..data.len()].copy_from_slice(data);

        let flips = self.decode_in_place_rem(&mut candidate_data[..data.len()], recv_rem)?;
        data.copy_from_slice(&candidate_data[..data.len()]);
        Ok(flips)
    }

    /// Core zero-allocation fail-closed Berlekamp-Massey + Chien search decoder.
    pub(crate) fn decode_in_place_rem(
        &self,
        data: &mut [u8],
        recv_rem: u64,
    ) -> Result<usize, BchError> {
        let data_bits = data.len() * 8;
        let nbits = data_bits + self.ecc_bits;
        debug_assert!(nbits <= FIELD_N);

        let calc_rem = self.encode_rem(data);
        let diff_rem = calc_rem ^ recv_rem;
        if diff_rem == 0 {
            return Ok(0);
        }

        // Compute 2*t syndromes S_1 .. S_{2*t} in syn[0..2*t].
        let mut syn = [0u8; 2 * MAX_T];
        for p in 0..self.ecc_bits {
            if (diff_rem >> p) & 1 != 0 {
                for j in (0..2 * self.t).step_by(2) {
                    syn[j] ^= self.gf.pow((j + 1) * p);
                }
            }
        }
        for i in 0..self.t {
            syn[2 * i + 1] = self.gf.square(syn[i]);
        }

        // Berlekamp-Massey for binary BCH codes.
        const POLY_CAP: usize = 2 * MAX_T + 2;
        let mut pelp = [0u8; POLY_CAP];
        let mut elp = [0u8; POLY_CAP];
        pelp[0] = 1;
        elp[0] = 1;
        let mut pelp_deg = 0usize;
        let mut elp_deg = 0usize;
        let mut pp: isize = -1;
        let mut pd: u8 = 1;
        let mut d: u8 = syn[0];

        for i in 0..self.t {
            if elp_deg > self.t {
                break;
            }
            if d != 0 {
                let k = (2 * (i as isize) - pp) as usize;
                let elp_copy = elp;
                let elp_deg_copy = elp_deg;
                let tmp = self.gf.log(d) + FIELD_N - self.gf.log(pd);
                for (j, &coeff) in pelp.iter().take(pelp_deg + 1).enumerate() {
                    if coeff != 0 {
                        let target = j + k;
                        if target >= POLY_CAP {
                            return Err(BchError::Uncorrectable);
                        }
                        elp[target] ^= self.gf.pow(tmp + self.gf.log(coeff));
                    }
                }
                let next_deg = pelp_deg + k;
                if next_deg > elp_deg {
                    elp_deg = next_deg;
                    pelp = elp_copy;
                    pelp_deg = elp_deg_copy;
                    pd = d;
                    pp = (2 * i) as isize;
                }
            }
            if i + 1 < self.t {
                let idx = 2 * i + 2;
                d = syn[idx];
                let limit = elp_deg.min(idx);
                for j in 1..=limit {
                    d ^= self.gf.mul(elp[j], syn[idx - j]);
                }
            }
        }

        if elp_deg == 0 || elp_deg > self.t || elp[elp_deg] == 0 {
            return Err(BchError::Uncorrectable);
        }

        // Chien search over every valid polynomial degree 0..nbits.
        // A root at x = alpha^(FIELD_N - deg) identifies an error in x^deg.
        let mut roots = [0usize; MAX_T];
        let mut nroots = 0usize;
        for deg in 0..nbits {
            let exp_step = FIELD_N - deg;
            let mut eval = elp[0];
            for (j, &coeff) in elp.iter().enumerate().take(elp_deg + 1).skip(1) {
                if coeff != 0 {
                    eval ^= self.gf.mul(coeff, self.gf.pow(exp_step * j));
                }
            }
            if eval == 0 {
                if nroots >= self.t {
                    return Err(BchError::Uncorrectable);
                }
                roots[nroots] = deg;
                nroots += 1;
            }
        }

        if nroots != elp_deg {
            return Err(BchError::Uncorrectable);
        }

        // Apply candidate corrections to copies first, then re-verify zero residual syndrome.
        let mut candidate_data = [0u8; FIELD_N / 8 + 1];
        candidate_data[..data.len()].copy_from_slice(data);
        let mut candidate_rem = recv_rem;

        for &deg in roots.iter().take(nroots) {
            let stream_bit = nbits - 1 - deg;
            if stream_bit < data_bits {
                candidate_data[stream_bit / 8] ^= 1u8 << (7 - (stream_bit % 8));
            } else {
                let ecc_bit = stream_bit - data_bits;
                candidate_rem ^= 1u64 << (self.ecc_bits - 1 - ecc_bit);
            }
        }

        if self.encode_rem(&candidate_data[..data.len()]) != candidate_rem {
            return Err(BchError::Uncorrectable);
        }

        data.copy_from_slice(&candidate_data[..data.len()]);
        Ok(nroots)
    }
}
