# Privacy, Security & Offline Authorization Policy

## 1. Core Privacy Guarantees

- **Zero Raw Photograph Storage:** During face registration and recognition, camera frames exist strictly in volatile memory. Only 128-dimensional mathematical SFace embeddings (encrypted with AES-256-GCM) are persisted to SQLite or synchronized to Supabase.
- **No Cloud Camera Streaming:** Video frames never leave the local machine.
- **No Automatic Enrollment:** Unknown faces are labeled `Unknown` and are never automatically enrolled into any database.
- **No Default Recognition History:** FaceID Vision does not log who appeared in front of the camera by default.
- **Zero Telemetry:** No analytics, crash reporting, or third-party tracking SDKs are included.
- **No Service-Role Key:** The desktop application uses only the Supabase URL and publishable/anon key alongside per-user email/password authentication and Postgres Row Level Security (`auth.uid() = user_id`).

## 2. Biometric Encryption & Key Management

1. **Data Encryption Key (DEK):** A 256-bit random AES key (`os.urandom(32)`) generated locally on first launch.
2. **Local Secret Sealing (Windows DPAPI & Apple Keychain):** On Windows, the DEK, Supabase session tokens, and device identity are sealed under the active Windows user account via `CryptProtectData` (`DPAPISecretBackend`). On macOS, secrets are stored directly inside the user's login Keychain via `/usr/bin/security` (`AppleKeychainSecretBackend`), with zero plaintext keys written to disk.
3. **AES-256-GCM Embeddings:** Every facial embedding is encrypted with a fresh 96-bit random nonce (`os.urandom(12)`) and authenticated against canonical Additional Authenticated Data (AAD) containing `user_id`, `profile_id`, `embedding_id`, and `model_version`.
4. **Cross-Device Key Recovery (`user_key_vault`):** To restore encrypted profiles on another computer without exposing plaintext keys to the cloud, the DEK can be wrapped using a user-supplied recovery passphrase (minimum 12 characters with >= 3 character classes) via `PBKDF2-HMAC-SHA256` (600,000 iterations) + AES-256-GCM.

## 3. Consent Withdrawal & Profile Deletion

- **Explicit Informed Consent:** Enrollment cannot proceed without checking explicit consent (`consent_records` stores timestamp, consent version, policy hash, and device ID).
- **Consent Withdrawal:** Immediately sets `consent_status = 'withdrawn'` and `is_active = 0`, removing the profile from the active recognition gallery and queueing a sync update.
- **Profile Deletion:** Immediately purges local encrypted embeddings (`face_embeddings`), marks the profile deleted locally, and deletes cloud embeddings upon synchronization.

## 4. Offline Authorization Policy & Revocation Limitations

- Previously synchronized profiles remain recognizable offline for a configurable window (`FACEID_OFFLINE_POLICY_HOURS`, default **24 hours**) from the last verified cloud synchronization.
- When offline authorization expires or a device is marked revoked, FaceID Vision clears active in-memory embeddings and displays `Sync Required` until connectivity and authorization are re-verified.
- **Server-Side Device Enforcement:** Cloud RLS policies require a verified, non-revoked `x-device-id` / `x-device-fingerprint` registered under `auth.uid()`, and database triggers block revoked devices from re-registering or self-reactivating, and block stale offline clients from resurrecting deleted or consent-withdrawn profiles.
- **Known Offline Revocation Limitation:** While a device remains completely offline within its 24-hour window, it cannot detect consent withdrawals or device revocations performed from another computer until it reconnects or reaches the 24-hour expiration.
- **Storage CDN Caching Note:** Authenticated client downloads bypass edge caching via a cache-busting query parameter so server-side RLS revocation applies immediately. Even if an edge cache momentarily retains a prior response for an identical URL + JWT, stored objects are strictly AES-256-GCM ciphertext.

## 5. Non-Authentication Advisory

Facial recognition in FaceID Vision (YuNet + SFace via standard webcam) is designed for identification assistance and personalization—**not** as security-grade authentication, access control, or anti-spoofing (no liveness/depth sensor is enforced).
