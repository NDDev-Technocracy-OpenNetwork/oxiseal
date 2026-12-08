# oxibch

Pure-Rust binary BCH error-correcting codes over `GF(2^7)` (`POLYNOMIAL = 137`) and the 100-bit BCH-5 watermark payload envelope (61-bit payload, 35-bit parity, 4-bit schema header). Built by [NDDev](https://nddev.ai).

## Features

- `#![forbid(unsafe_code)]`, zero heap allocations in encode and decode paths.
- General `BchCodec` over `GF(2^7)` (`m = 7`, `n = 127`, `t` in `1..=8`).
- Dedicated `Bch5Codec` for 100-bit watermark codewords: 61-bit opaque `u64` payload + 35-bit BCH-5 parity + 4-bit schema header (default `0b0001`).
- Fail-closed bounded-distance decoding (`t = 5`, minimum Hamming distance `d_min = 11`): guarantees exact recovery for every `0..=5` bit-flip pattern and returns `Err(BchError::Uncorrectable)` for any received word outside every radius-5 Hamming ball, with non-zero canonical padding bits, residual syndrome errors, or mismatched schema bits in strict mode. Because a weight-6 error pattern can mathematically land within Hamming distance 5 of a distinct distance-11 codeword, forensic applications should pair sparse random 61-bit IDs with content fingerprinting rather than relying on BCH parity alone as a cryptographic MAC.

## Example

```rust
use oxibch::{Bch5Codec, MAX_PAYLOAD_61};

let codec = Bch5Codec::new();
let payload = 0x1234_5678_9abc_def0 & MAX_PAYLOAD_61;
let mut codeword = codec.encode(payload)?;
codeword[0] ^= 1;
codeword[60] ^= 1;
codeword[61] ^= 1;
codeword[95] ^= 1;
codeword[99] ^= 1;

let decoded = codec.decode(&codeword)?;
assert_eq!(decoded.payload, payload);
assert_eq!(decoded.corrected_bits, 5);
# Ok::<(), oxibch::BchError>(())
```

## License and attribution

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The `GF(2^7)` BCH parameters, 100-bit envelope layout, and reference test vectors follow Adobe TrustMark (`https://github.com/adobe/trustmark`), Copyright 2023-2024 Adobe, MIT License.

When using or redistributing this crate, credit NDDev and link to
[https://github.com/NDDev-Technocracy-OpenNetwork/oxiseal](https://github.com/NDDev-Technocracy-OpenNetwork/oxiseal)
and [https://nddev.ai](https://nddev.ai).
