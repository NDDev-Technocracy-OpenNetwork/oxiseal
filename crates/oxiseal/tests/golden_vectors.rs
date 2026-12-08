#![forbid(unsafe_code)]

#[cfg(feature = "container")]
mod container_vectors {
    use oxiseal::container::{
        ContainerError, ContainerHeader, ContainerProfile, ContainerWriter, ExpectedContainer,
        INDEX_ENTRY_LEN, Key256, MAX_PREFIX_LEN, NONCE_LEN, RECORD_OVERHEAD, Sha256Digest,
        open_record, seal_record_with_nonce, unwrap_key, wrap_key_with_nonce,
    };
    use serde_json::{Value, json};

    const TEST_DEK: [u8; 32] = [0x5a; 32];
    const TEST_KEK: [u8; 32] = [0x7c; 32];
    const OBJECT_NAME: &str = "pages.oxis";
    const RENDITION: &str = "avif-1600";
    const SEALED_OBJECT: &str = "metadata.json.zst";
    const WRAP_CONTEXT: &str = "key-2026-01/doc-0001";
    const WRAP_NONCE: [u8; NONCE_LEN] = [0x35; NONCE_LEN];
    const PAGES: [([u8; NONCE_LEN], &[u8]); 3] = [
        ([0x31; NONCE_LEN], b"oxiseal container synthetic page 0"),
        (
            [0x32; NONCE_LEN],
            b"oxiseal container synthetic page 1, longer than page 0",
        ),
        ([0x33; NONCE_LEN], b"p2"),
    ];
    const OBJECT_NONCE: [u8; NONCE_LEN] = [0x34; NONCE_LEN];
    const OBJECT_PLAINTEXT: &[u8] = b"{\"chunk_id\":0}\n";

    fn decode_hex(value: &Value) -> Vec<u8> {
        hex::decode(value.as_str().unwrap()).unwrap()
    }

    fn build_expected_fixture() -> Value {
        let profile = ContainerProfile::default();
        let dek = Key256::from_bytes(TEST_DEK);
        let kek = Key256::from_bytes(TEST_KEK);
        let doc = Sha256Digest::digest(b"oxiseal container synthetic source document");
        let expected = ExpectedContainer {
            document_sha256: &doc,
            object_name: OBJECT_NAME,
            rendition: RENDITION,
        };
        let lengths: Vec<u32> = PAGES.iter().map(|(_, p)| p.len() as u32).collect();
        let mut writer =
            ContainerWriter::new(Vec::new(), profile.clone(), &dek, &expected, &lengths).unwrap();
        let mut record_digests = Vec::with_capacity(PAGES.len());
        for (nonce, plain) in PAGES {
            record_digests.push(writer.write_page_with_nonce(nonce, plain).unwrap());
        }
        let (container, header) = writer.finish().unwrap();
        let header_bytes = header.encode(&profile);

        let pages: Vec<Value> = PAGES
            .iter()
            .zip(&header.pages)
            .zip(&record_digests)
            .enumerate()
            .map(|(index, (((nonce, plain), entry), digest))| {
                let record = &container[entry.range().start as usize..entry.range().end as usize];
                let aad = profile
                    .page_aad(&doc, OBJECT_NAME, index as u32, RENDITION)
                    .unwrap();
                let (ciphertext, tag) = record[NONCE_LEN..].split_at(plain.len());
                json!({
                    "page_index": index,
                    "offset": entry.offset(),
                    "length": entry.length(),
                    "http_range": entry.http_range_header(),
                    "plaintext_hex": hex::encode(plain),
                    "nonce_hex": hex::encode(nonce),
                    "aad": String::from_utf8(aad.clone()).unwrap(),
                    "aad_hex": hex::encode(&aad),
                    "ciphertext_hex": hex::encode(ciphertext),
                    "tag_hex": hex::encode(tag),
                    "record_sha256": digest.to_hex(),
                })
            })
            .collect();

        let first = header.pages[0];
        let record0 = &container[first.range().start as usize..first.range().end as usize];
        let aad0 = profile.page_aad(&doc, OBJECT_NAME, 0, RENDITION).unwrap();

        let mut flipped_tag = record0.to_vec();
        *flipped_tag.last_mut().unwrap() ^= 1;
        let mut flipped_ct = record0.to_vec();
        flipped_ct[NONCE_LEN] ^= 1;
        let other_doc = Sha256Digest::from_bytes([0xee; 32]);

        let obj_aad = profile.object_aad(&doc, SEALED_OBJECT).unwrap();
        let obj_record =
            seal_record_with_nonce(&dek, OBJECT_NONCE, &obj_aad, OBJECT_PLAINTEXT).unwrap();

        let wrap_aad = profile.wrap_aad(WRAP_CONTEXT).unwrap();
        let wrapped = wrap_key_with_nonce(&profile, &kek, &dek, WRAP_NONCE, WRAP_CONTEXT).unwrap();

        let rej = |name: &str, aad: &[u8], rec: &[u8], result: &str| {
            json!({
                "case": name,
                "aad_hex": hex::encode(aad),
                "record_hex": hex::encode(rec),
                "result": result,
            })
        };

        json!({
            "schema_version": 1,
            "synthetic_test_data": true,
            "magic": std::str::from_utf8(&profile.magic).unwrap(),
            "container_version": profile.version,
            "encryption": "AES-256-GCM",
            "aad_domain": profile.aad_domain,
            "wrap_domain": profile.wrap_domain,
            "test_dek_hex": hex::encode(TEST_DEK),
            "test_kek_hex": hex::encode(TEST_KEK),
            "document_sha256": doc.to_hex(),
            "object_name": OBJECT_NAME,
            "rendition": RENDITION,
            "header_hex": hex::encode(&header_bytes),
            "container_hex": hex::encode(&container),
            "container_sha256": Sha256Digest::digest(&container).to_hex(),
            "pages": pages,
            "sealed_object": {
                "object_name": SEALED_OBJECT,
                "plaintext_hex": hex::encode(OBJECT_PLAINTEXT),
                "nonce_hex": hex::encode(OBJECT_NONCE),
                "aad": String::from_utf8(obj_aad.clone()).unwrap(),
                "aad_hex": hex::encode(&obj_aad),
                "record_hex": hex::encode(&obj_record),
            },
            "wrapped_key": {
                "context": WRAP_CONTEXT,
                "nonce_hex": hex::encode(WRAP_NONCE),
                "aad": String::from_utf8(wrap_aad.clone()).unwrap(),
                "aad_hex": hex::encode(&wrap_aad),
                "wrapped_hex": hex::encode(&wrapped),
            },
            "rejections": [
                rej("flipped_tag", &aad0, &flipped_tag, "authentication_failed"),
                rej("flipped_ciphertext", &aad0, &flipped_ct, "authentication_failed"),
                rej("wrong_page_index", &profile.page_aad(&doc, OBJECT_NAME, 1, RENDITION).unwrap(), record0, "authentication_failed"),
                rej("wrong_rendition", &profile.page_aad(&doc, OBJECT_NAME, 0, "avif-1200").unwrap(), record0, "authentication_failed"),
                rej("wrong_object_name", &profile.page_aad(&doc, "pages-1200.oxis", 0, RENDITION).unwrap(), record0, "authentication_failed"),
                rej("wrong_document", &profile.page_aad(&other_doc, OBJECT_NAME, 0, RENDITION).unwrap(), record0, "authentication_failed"),
                rej("object_aad_on_page", &profile.object_aad(&doc, OBJECT_NAME).unwrap(), record0, "authentication_failed"),
                rej("truncated_record", &aad0, &record0[..record0.len() - 1], "authentication_failed"),
                rej("shorter_than_overhead", &aad0, &record0[..RECORD_OVERHEAD - 1], "truncated"),
            ],
            "header_rejections": [
                { "case": "wrong_magic", "xor_offset": 0, "result": "wrong_magic" },
                { "case": "unsupported_version", "xor_offset": 5, "result": "unsupported_version" },
                { "case": "shifted_page_offset", "xor_offset": header_bytes.len() - INDEX_ENTRY_LEN + 7, "result": "invalid_index" },
            ],
        })
    }

    fn fixture() -> Value {
        serde_json::from_str(include_str!("fixtures/container-golden-vectors.json")).unwrap()
    }

    #[test]
    fn container_golden_vectors_match_and_verify() {
        let generated = build_expected_fixture();
        if std::env::var_os("OXISEAL_PRINT_GOLDEN").is_some() {
            println!(
                "===CONTAINER_GOLDEN_START===\n{}\n===CONTAINER_GOLDEN_END===",
                serde_json::to_string_pretty(&generated).unwrap()
            );
            return;
        }
        let vector = fixture();
        assert_eq!(vector, generated);

        let profile = ContainerProfile::default();
        let dek = Key256::from_bytes(decode_hex(&vector["test_dek_hex"]).try_into().unwrap());
        let kek = Key256::from_bytes(decode_hex(&vector["test_kek_hex"]).try_into().unwrap());
        let doc = Sha256Digest::parse(vector["document_sha256"].as_str().unwrap()).unwrap();
        let container = decode_hex(&vector["container_hex"]);
        let header_bytes = decode_hex(&vector["header_hex"]);
        let prefix_len = container.len().min(MAX_PREFIX_LEN);
        assert_eq!(
            ContainerHeader::len_from_prefix(&profile, &container[..prefix_len]).unwrap(),
            header_bytes.len() as u64
        );

        let header = ContainerHeader::parse(&profile, &container).unwrap();
        let expected = ExpectedContainer {
            document_sha256: &doc,
            object_name: vector["object_name"].as_str().unwrap(),
            rendition: vector["rendition"].as_str().unwrap(),
        };

        for page in vector["pages"].as_array().unwrap().iter().rev() {
            let idx = page["page_index"].as_u64().unwrap() as u32;
            let entry = header.page(idx).unwrap();
            assert_eq!(entry.offset(), page["offset"].as_u64().unwrap());
            assert_eq!(entry.length(), page["length"].as_u64().unwrap() as u32);
            assert_eq!(
                entry.http_range_header(),
                page["http_range"].as_str().unwrap()
            );
            let rec = &container[entry.range().start as usize..entry.range().end as usize];
            assert_eq!(
                Sha256Digest::digest(rec).to_hex(),
                page["record_sha256"].as_str().unwrap()
            );
            assert_eq!(
                header
                    .open_page(&profile, &dek, &expected, idx, rec)
                    .unwrap(),
                decode_hex(&page["plaintext_hex"])
            );
        }

        // Whole sealed object
        let obj = &vector["sealed_object"];
        assert_eq!(
            open_record(
                &dek,
                &decode_hex(&obj["aad_hex"]),
                &decode_hex(&obj["record_hex"])
            )
            .unwrap(),
            decode_hex(&obj["plaintext_hex"])
        );

        // Wrapped key
        let wk = &vector["wrapped_key"];
        assert_eq!(
            unwrap_key(
                &profile,
                &kek,
                wk["context"].as_str().unwrap(),
                &decode_hex(&wk["wrapped_hex"])
            )
            .unwrap(),
            dek
        );

        // Record rejections
        for case in vector["rejections"].as_array().unwrap() {
            let err = open_record(
                &dek,
                &decode_hex(&case["aad_hex"]),
                &decode_hex(&case["record_hex"]),
            )
            .unwrap_err();
            match case["result"].as_str().unwrap() {
                "authentication_failed" => assert_eq!(err, ContainerError::AuthenticationFailed),
                "truncated" => assert_eq!(err, ContainerError::Truncated),
                other => panic!("unexpected rejection result {other}"),
            }
        }

        // Header XOR rejections
        for case in vector["header_rejections"].as_array().unwrap() {
            let mut mutated = header_bytes.clone();
            mutated[case["xor_offset"].as_u64().unwrap() as usize] ^= 1;
            let err = ContainerHeader::parse(&profile, &mutated).unwrap_err();
            match case["result"].as_str().unwrap() {
                "wrong_magic" => assert_eq!(err, ContainerError::WrongMagic),
                "unsupported_version" => {
                    assert!(matches!(err, ContainerError::UnsupportedVersion(_)))
                }
                "invalid_index" => assert!(matches!(err, ContainerError::InvalidIndex(_))),
                other => panic!("unexpected header rejection result {other}"),
            }
        }
    }
}

#[cfg(feature = "lease")]
mod lease_vectors {
    use ed25519_dalek::{SigningKey, VerifyingKey};
    use oxiseal::container::{Key256, NONCE_LEN};
    use oxiseal::lease::{
        ExpectedLeaseContext, LeaseBuilder, LeaseContainer, LeaseError, LeaseProfile,
        MonotonicLeaseCheck, lease_page_aad,
    };
    use serde_json::{Value, json};

    const ISSUED_AT: u64 = 1_800_000_000;
    const LEASE_SECONDS: u64 = 7 * 24 * 60 * 60;
    const EXPIRES_AT: u64 = ISSUED_AT + LEASE_SECONDS;
    const USER_ID_HASH: &str = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const DEVICE_ID: &str = "00000000-0000-4000-8000-000000000001";
    const ASSET_ID: &str = "00000000-0000-4000-8000-000000000002";
    const ISSUANCE_ID: &str = "00000000-0000-4000-8000-000000000003";
    const TEST_DEK: [u8; 32] = [0x42; 32];
    const TEST_SIGNING_SEED: [u8; 32] = [0x24; 32];
    const PAGES: [([u8; NONCE_LEN], &[u8]); 2] = [
        ([0x11; NONCE_LEN], b"oxiseal lease synthetic page 1"),
        (
            [0x22; NONCE_LEN],
            b"oxiseal lease synthetic page 2, with different length",
        ),
    ];

    fn decode_hex(value: &Value) -> Vec<u8> {
        hex::decode(value.as_str().unwrap()).unwrap()
    }

    fn build_expected_fixture() -> Value {
        let profile = LeaseProfile::default();
        let signing_key = SigningKey::from_bytes(&TEST_SIGNING_SEED);
        let dek = Key256::from_bytes(TEST_DEK);
        let page_meta = json!({
            "width": 1200,
            "height": 1600,
            "crop_box": [0, 0, 1200, 1600],
            "page_class": "TEXT",
            "expected_seconds": 30,
        });

        let mut builder = LeaseBuilder::<Value>::new(
            profile,
            &signing_key,
            &dek,
            USER_ID_HASH,
            DEVICE_ID,
            ASSET_ID,
            ISSUANCE_ID,
            ISSUED_AT,
            EXPIRES_AT,
        )
        .unwrap();
        for (idx, (nonce, plain)) in PAGES.into_iter().enumerate() {
            builder
                .add_page_with_nonce((idx + 1) as u32, nonce, plain, page_meta.clone())
                .unwrap();
        }
        let container = builder.build().unwrap();
        let verifying_key = signing_key.verifying_key();
        let parsed =
            LeaseContainer::<Value>::parse_and_verify(profile, &verifying_key, &container).unwrap();

        let pages: Vec<Value> = PAGES
            .into_iter()
            .enumerate()
            .map(|(idx, (nonce, plain))| {
                let page_number = (idx + 1) as u32;
                let entry = parsed.page_entry(page_number).unwrap();
                let start = entry.offset as usize;
                let end = start + entry.length as usize;
                let rec = &parsed.body_bytes()[start..end];
                let (ciphertext, tag) = rec[NONCE_LEN..].split_at(plain.len());
                let aad = lease_page_aad(
                    USER_ID_HASH,
                    DEVICE_ID,
                    ASSET_ID,
                    ISSUANCE_ID,
                    page_number,
                    EXPIRES_AT,
                )
                .unwrap();
                json!({
                    "page_number": page_number,
                    "plaintext_hex": hex::encode(plain),
                    "nonce_hex": hex::encode(nonce),
                    "aad": String::from_utf8(aad.clone()).unwrap(),
                    "aad_hex": hex::encode(&aad),
                    "ciphertext_hex": hex::encode(ciphertext),
                    "tag_hex": hex::encode(tag),
                })
            })
            .collect();

        let tamper_offset = parsed.header_bytes().len() + NONCE_LEN;

        json!({
            "schema_version": 2,
            "synthetic_test_data": true,
            "cross_platform_targets": ["rust", "swift", "kotlin", "dart"],
            "magic": std::str::from_utf8(&profile.magic).unwrap(),
            "container_version": profile.version,
            "encryption": "AES-256-GCM",
            "signature": "Ed25519",
            "test_dek_hex": hex::encode(TEST_DEK),
            "test_signing_seed_hex": hex::encode(TEST_SIGNING_SEED),
            "ed25519_public_hex": hex::encode(verifying_key.to_bytes()),
            "manifest": serde_json::to_value(parsed.manifest()).unwrap(),
            "header_hex": hex::encode(parsed.header_bytes()),
            "signature_hex": hex::encode(parsed.signature_bytes()),
            "container_hex": hex::encode(&container),
            "pages": pages,
            "lease_cases": [
                { "elapsed_milliseconds": LEASE_SECONDS * 1000 - 1, "expired": false },
                { "elapsed_milliseconds": LEASE_SECONDS * 1000, "expired": true },
                { "elapsed_milliseconds": LEASE_SECONDS * 1000 + 1, "expired": true },
            ],
            "tamper_case": {
                "offset": tamper_offset,
                "xor": 1,
                "page_number": 1,
                "result": "authentication_failed",
            },
        })
    }

    fn fixture() -> Value {
        serde_json::from_str(include_str!("fixtures/lease-golden-vectors.json")).unwrap()
    }

    #[test]
    fn lease_golden_vectors_match_and_verify() {
        let generated = build_expected_fixture();
        if std::env::var_os("OXISEAL_PRINT_GOLDEN").is_some() {
            println!(
                "===LEASE_GOLDEN_START===\n{}\n===LEASE_GOLDEN_END===",
                serde_json::to_string_pretty(&generated).unwrap()
            );
            return;
        }
        let vector = fixture();
        assert_eq!(vector, generated);

        let profile = LeaseProfile::default();
        let pub_bytes: [u8; 32] = decode_hex(&vector["ed25519_public_hex"])
            .try_into()
            .unwrap();
        let verifying_key = VerifyingKey::from_bytes(&pub_bytes).unwrap();
        let dek = Key256::from_bytes(decode_hex(&vector["test_dek_hex"]).try_into().unwrap());
        let mut container = decode_hex(&vector["container_hex"]);

        let parsed =
            LeaseContainer::<Value>::parse_and_verify(profile, &verifying_key, &container).unwrap();
        assert_eq!(parsed.header_bytes(), decode_hex(&vector["header_hex"]));
        assert_eq!(
            parsed.signature_bytes().as_slice(),
            decode_hex(&vector["signature_hex"])
        );

        let ctx = ExpectedLeaseContext {
            user_id_hash: USER_ID_HASH,
            device_id: DEVICE_ID,
        };
        for page in vector["pages"].as_array().unwrap().iter().rev() {
            let num = page["page_number"].as_u64().unwrap() as u32;
            assert_eq!(
                parsed.open_page(num, &dek, &ctx).unwrap(),
                decode_hex(&page["plaintext_hex"])
            );
        }

        // Wrong device context rejected.
        let wrong_ctx = ExpectedLeaseContext {
            user_id_hash: USER_ID_HASH,
            device_id: "00000000-0000-4000-8000-000000000004",
        };
        assert_eq!(
            parsed.open_page(1, &dek, &wrong_ctx),
            Err(LeaseError::ContextMismatch("device_id"))
        );

        // Monotonic expiry boundaries.
        for case in vector["lease_cases"].as_array().unwrap() {
            let elapsed = case["elapsed_milliseconds"].as_u64().unwrap();
            assert_eq!(
                MonotonicLeaseCheck::is_expired_for_manifest(elapsed, parsed.manifest()),
                case["expired"].as_bool().unwrap()
            );
        }

        // Body tamper case rejects only the tampered page.
        let tamper = &vector["tamper_case"];
        container[tamper["offset"].as_u64().unwrap() as usize] ^=
            tamper["xor"].as_u64().unwrap() as u8;
        let parsed_tampered =
            LeaseContainer::<Value>::parse_and_verify(profile, &verifying_key, &container).unwrap();
        assert_eq!(
            parsed_tampered.open_page(tamper["page_number"].as_u64().unwrap() as u32, &dek, &ctx),
            Err(LeaseError::AuthenticationFailed)
        );
        assert!(parsed_tampered.open_page(2, &dek, &ctx).is_ok());

        // Header tamper fails signature verification.
        container[10] ^= 1;
        assert_eq!(
            LeaseContainer::<Value>::parse_and_verify(profile, &verifying_key, &container)
                .unwrap_err(),
            LeaseError::InvalidSignature
        );
    }
}
