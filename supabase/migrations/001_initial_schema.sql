-- ============================================================================
-- FaceID Vision v0.1.2 - Supabase Schema, Row Level Security & Device Guards
-- Execute this file in the Supabase SQL Editor (safe & idempotent to re-run).
-- No service_role key is required by the desktop client.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Shared updated_at trigger helper
CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

-- ----------------------------------------------------------------------------
-- 1. Registered Devices
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.registered_devices (
    id uuid PRIMARY KEY,
    user_id uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    device_name text NOT NULL,
    device_fingerprint_hash text NOT NULL,
    platform text NOT NULL DEFAULT 'Windows',
    app_version text NOT NULL DEFAULT '0.1.2',
    is_authorized boolean NOT NULL DEFAULT true,
    revoked_at timestamptz NULL,
    last_seen_at timestamptz NOT NULL DEFAULT now(),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT registered_devices_user_fingerprint_unique UNIQUE (user_id, device_fingerprint_hash)
);

CREATE INDEX IF NOT EXISTS idx_registered_devices_user_id
    ON public.registered_devices(user_id);

-- Server-side verification that the requesting client device is authorized
CREATE OR REPLACE FUNCTION public.is_request_device_authorized()
RETURNS boolean
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    v_headers jsonb;
    v_device_id uuid;
    v_fp text;
BEGIN
    IF auth.uid() IS NULL THEN
        RETURN false;
    END IF;
    v_headers := coalesce(nullif(current_setting('request.headers', true), ''), '{}')::jsonb;
    v_device_id := nullif(v_headers ->> 'x-device-id', '')::uuid;
    v_fp := nullif(v_headers ->> 'x-device-fingerprint', '');
    IF v_device_id IS NULL THEN
        RETURN false;
    END IF;
    RETURN EXISTS (
        SELECT 1
        FROM public.registered_devices d
        WHERE d.id = v_device_id
          AND d.user_id = auth.uid()
          AND d.is_authorized = true
          AND d.revoked_at IS NULL
          AND (v_fp IS NULL OR d.device_fingerprint_hash = v_fp)
    );
EXCEPTION WHEN invalid_text_representation THEN
    RETURN false;
END;
$$;

-- Prevent revoked devices from re-registering or re-activating themselves
CREATE OR REPLACE FUNCTION public.guard_registered_devices()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.is_authorized = false OR NEW.revoked_at IS NOT NULL THEN
            RAISE EXCEPTION 'Cannot register a pre-revoked device.';
        END IF;
        IF EXISTS (
            SELECT 1 FROM public.registered_devices d
            WHERE d.user_id = NEW.user_id
              AND d.device_fingerprint_hash = NEW.device_fingerprint_hash
              AND (d.is_authorized = false OR d.revoked_at IS NOT NULL)
        ) THEN
            RAISE EXCEPTION 'Device fingerprint has been revoked and cannot re-register.';
        END IF;
        RETURN NEW;
    ELSIF TG_OP = 'UPDATE' THEN
        IF OLD.is_authorized = false OR OLD.revoked_at IS NOT NULL THEN
            RAISE EXCEPTION 'Revoked devices cannot be re-authorized or modified.';
        END IF;
        IF NEW.device_fingerprint_hash <> OLD.device_fingerprint_hash THEN
            RAISE EXCEPTION 'Device fingerprint hash cannot be modified.';
        END IF;
        RETURN NEW;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_registered_devices_updated_at ON public.registered_devices;
CREATE TRIGGER trg_registered_devices_updated_at
    BEFORE UPDATE ON public.registered_devices
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

DROP TRIGGER IF EXISTS trg_registered_devices_guard ON public.registered_devices;
CREATE TRIGGER trg_registered_devices_guard
    BEFORE INSERT OR UPDATE ON public.registered_devices
    FOR EACH ROW EXECUTE FUNCTION public.guard_registered_devices();

ALTER TABLE public.registered_devices ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.registered_devices FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS registered_devices_select_own ON public.registered_devices;
CREATE POLICY registered_devices_select_own ON public.registered_devices
    FOR SELECT TO authenticated
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS registered_devices_insert_own ON public.registered_devices;
CREATE POLICY registered_devices_insert_own ON public.registered_devices
    FOR INSERT TO authenticated
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS registered_devices_update_own ON public.registered_devices;
CREATE POLICY registered_devices_update_own ON public.registered_devices
    FOR UPDATE TO authenticated
    USING (auth.uid() = user_id AND is_authorized = true AND public.is_request_device_authorized())
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS registered_devices_delete_own ON public.registered_devices;
CREATE POLICY registered_devices_delete_own ON public.registered_devices
    FOR DELETE TO authenticated
    USING (
        auth.uid() = user_id
        AND (
            is_authorized = true
            OR (
                public.is_request_device_authorized()
                AND id::text <> coalesce(
                    nullif(current_setting('request.headers', true), ''), '{}'
                )::jsonb ->> 'x-device-id'
            )
        )
    );

-- ----------------------------------------------------------------------------
-- 2. Profiles (UUID-based Face IDs, NO raw facial photographs)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.profiles (
    id uuid PRIMARY KEY,
    user_id uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    display_name text NOT NULL,
    notes text NOT NULL DEFAULT '',
    model_version text NOT NULL,
    consent_status text NOT NULL DEFAULT 'granted'
        CHECK (consent_status IN ('granted', 'withdrawn')),
    is_active boolean NOT NULL DEFAULT true,
    version integer NOT NULL DEFAULT 1,
    deleted_at timestamptz NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_profiles_user_updated
    ON public.profiles(user_id, updated_at);

-- Prevent stale offline changes from resurrecting deleted or consent-withdrawn profiles
CREATE OR REPLACE FUNCTION public.guard_profile_lifecycle()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.deleted_at IS NOT NULL THEN
        NEW.deleted_at := OLD.deleted_at;
        NEW.is_active := false;
        NEW.consent_status := 'withdrawn';
    END IF;
    IF OLD.consent_status = 'withdrawn' AND NEW.consent_status = 'granted' AND NEW.version <= OLD.version THEN
        NEW.consent_status := 'withdrawn';
        NEW.is_active := false;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_profiles_updated_at ON public.profiles;
CREATE TRIGGER trg_profiles_updated_at
    BEFORE UPDATE ON public.profiles
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

DROP TRIGGER IF EXISTS trg_profiles_lifecycle_guard ON public.profiles;
CREATE TRIGGER trg_profiles_lifecycle_guard
    BEFORE UPDATE ON public.profiles
    FOR EACH ROW EXECUTE FUNCTION public.guard_profile_lifecycle();

ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.profiles FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS profiles_select_own ON public.profiles;
CREATE POLICY profiles_select_own ON public.profiles
    FOR SELECT TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

DROP POLICY IF EXISTS profiles_insert_own ON public.profiles;
CREATE POLICY profiles_insert_own ON public.profiles
    FOR INSERT TO authenticated
    WITH CHECK (auth.uid() = user_id AND public.is_request_device_authorized());

DROP POLICY IF EXISTS profiles_update_own ON public.profiles;
CREATE POLICY profiles_update_own ON public.profiles
    FOR UPDATE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized())
    WITH CHECK (auth.uid() = user_id AND public.is_request_device_authorized());

DROP POLICY IF EXISTS profiles_delete_own ON public.profiles;
CREATE POLICY profiles_delete_own ON public.profiles
    FOR DELETE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

-- ----------------------------------------------------------------------------
-- 3. Encrypted Face Embeddings (AES-256-GCM ciphertext only)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.face_embeddings (
    id uuid PRIMARY KEY,
    user_id uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    profile_id uuid NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
    sample_index integer NOT NULL DEFAULT 0,
    model_version text NOT NULL,
    embedding_dim integer NOT NULL DEFAULT 128,
    ciphertext_b64 text NOT NULL,
    nonce_b64 text NOT NULL,
    aad_b64 text NOT NULL,
    key_id text NOT NULL,
    embedding_hash text NOT NULL,
    quality_score real NOT NULL DEFAULT 1.0,
    deleted_at timestamptz NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT face_embeddings_profile_hash_unique UNIQUE (profile_id, embedding_hash)
);

CREATE INDEX IF NOT EXISTS idx_face_embeddings_user_profile
    ON public.face_embeddings(user_id, profile_id);
CREATE INDEX IF NOT EXISTS idx_face_embeddings_user_updated
    ON public.face_embeddings(user_id, updated_at);

DROP TRIGGER IF EXISTS trg_face_embeddings_updated_at ON public.face_embeddings;
CREATE TRIGGER trg_face_embeddings_updated_at
    BEFORE UPDATE ON public.face_embeddings
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

ALTER TABLE public.face_embeddings ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.face_embeddings FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS face_embeddings_select_own ON public.face_embeddings;
CREATE POLICY face_embeddings_select_own ON public.face_embeddings
    FOR SELECT TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

DROP POLICY IF EXISTS face_embeddings_insert_own ON public.face_embeddings;
CREATE POLICY face_embeddings_insert_own ON public.face_embeddings
    FOR INSERT TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND public.is_request_device_authorized()
        AND EXISTS (
            SELECT 1 FROM public.profiles p
            WHERE p.id = profile_id
              AND p.user_id = auth.uid()
              AND p.deleted_at IS NULL
              AND p.consent_status = 'granted'
        )
    );

DROP POLICY IF EXISTS face_embeddings_update_own ON public.face_embeddings;
CREATE POLICY face_embeddings_update_own ON public.face_embeddings
    FOR UPDATE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized())
    WITH CHECK (
        auth.uid() = user_id
        AND public.is_request_device_authorized()
        AND EXISTS (
            SELECT 1 FROM public.profiles p
            WHERE p.id = profile_id
              AND p.user_id = auth.uid()
              AND p.deleted_at IS NULL
              AND p.consent_status = 'granted'
        )
    );

DROP POLICY IF EXISTS face_embeddings_delete_own ON public.face_embeddings;
CREATE POLICY face_embeddings_delete_own ON public.face_embeddings
    FOR DELETE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

-- ----------------------------------------------------------------------------
-- 4. Consent Records
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.consent_records (
    id uuid PRIMARY KEY,
    user_id uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    profile_id uuid NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
    consent_given boolean NOT NULL,
    consent_version text NOT NULL,
    consent_text_hash text NOT NULL,
    device_id uuid NOT NULL,
    granted_at timestamptz NOT NULL,
    withdrawn_at timestamptz NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_consent_records_user_profile
    ON public.consent_records(user_id, profile_id);

DROP TRIGGER IF EXISTS trg_consent_records_updated_at ON public.consent_records;
CREATE TRIGGER trg_consent_records_updated_at
    BEFORE UPDATE ON public.consent_records
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

ALTER TABLE public.consent_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.consent_records FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS consent_records_select_own ON public.consent_records;
CREATE POLICY consent_records_select_own ON public.consent_records
    FOR SELECT TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

DROP POLICY IF EXISTS consent_records_insert_own ON public.consent_records;
CREATE POLICY consent_records_insert_own ON public.consent_records
    FOR INSERT TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND public.is_request_device_authorized()
        AND EXISTS (
            SELECT 1 FROM public.profiles p
            WHERE p.id = profile_id AND p.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS consent_records_update_own ON public.consent_records;
CREATE POLICY consent_records_update_own ON public.consent_records
    FOR UPDATE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized())
    WITH CHECK (
        auth.uid() = user_id
        AND public.is_request_device_authorized()
        AND EXISTS (
            SELECT 1 FROM public.profiles p
            WHERE p.id = profile_id AND p.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS consent_records_delete_own ON public.consent_records;
CREATE POLICY consent_records_delete_own ON public.consent_records
    FOR DELETE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

-- ----------------------------------------------------------------------------
-- 5. Sync Metadata
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.sync_metadata (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    device_id uuid NOT NULL REFERENCES public.registered_devices(id) ON DELETE CASCADE,
    last_sync_at timestamptz NOT NULL DEFAULT now(),
    last_pulled_cursor timestamptz NULL,
    last_pushed_cursor timestamptz NULL,
    model_version text NOT NULL,
    sync_status text NOT NULL DEFAULT 'idle',
    last_error text NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT sync_metadata_user_device_unique UNIQUE (user_id, device_id)
);

CREATE INDEX IF NOT EXISTS idx_sync_metadata_user_id
    ON public.sync_metadata(user_id);

DROP TRIGGER IF EXISTS trg_sync_metadata_updated_at ON public.sync_metadata;
CREATE TRIGGER trg_sync_metadata_updated_at
    BEFORE UPDATE ON public.sync_metadata
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

ALTER TABLE public.sync_metadata ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.sync_metadata FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS sync_metadata_select_own ON public.sync_metadata;
CREATE POLICY sync_metadata_select_own ON public.sync_metadata
    FOR SELECT TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

DROP POLICY IF EXISTS sync_metadata_insert_own ON public.sync_metadata;
CREATE POLICY sync_metadata_insert_own ON public.sync_metadata
    FOR INSERT TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND public.is_request_device_authorized()
        AND EXISTS (
            SELECT 1 FROM public.registered_devices d
            WHERE d.id = device_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS sync_metadata_update_own ON public.sync_metadata;
CREATE POLICY sync_metadata_update_own ON public.sync_metadata
    FOR UPDATE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized())
    WITH CHECK (
        auth.uid() = user_id
        AND public.is_request_device_authorized()
        AND EXISTS (
            SELECT 1 FROM public.registered_devices d
            WHERE d.id = device_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS sync_metadata_delete_own ON public.sync_metadata;
CREATE POLICY sync_metadata_delete_own ON public.sync_metadata
    FOR DELETE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

-- ----------------------------------------------------------------------------
-- 6. Cross-Device Encrypted Key Vault (Wrapped DEK only - Zero-Knowledge to Cloud)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.user_key_vault (
    user_id uuid PRIMARY KEY DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    key_id text NOT NULL,
    kdf_algorithm text NOT NULL DEFAULT 'PBKDF2-HMAC-SHA256',
    kdf_iterations integer NOT NULL DEFAULT 600000,
    kdf_salt_b64 text NOT NULL,
    wrapped_dek_b64 text NOT NULL,
    wrap_nonce_b64 text NOT NULL,
    key_check_b64 text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

DROP TRIGGER IF EXISTS trg_user_key_vault_updated_at ON public.user_key_vault;
CREATE TRIGGER trg_user_key_vault_updated_at
    BEFORE UPDATE ON public.user_key_vault
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

ALTER TABLE public.user_key_vault ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.user_key_vault FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS user_key_vault_select_own ON public.user_key_vault;
CREATE POLICY user_key_vault_select_own ON public.user_key_vault
    FOR SELECT TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

DROP POLICY IF EXISTS user_key_vault_insert_own ON public.user_key_vault;
CREATE POLICY user_key_vault_insert_own ON public.user_key_vault
    FOR INSERT TO authenticated
    WITH CHECK (auth.uid() = user_id AND public.is_request_device_authorized());

DROP POLICY IF EXISTS user_key_vault_update_own ON public.user_key_vault;
CREATE POLICY user_key_vault_update_own ON public.user_key_vault
    FOR UPDATE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized())
    WITH CHECK (auth.uid() = user_id AND public.is_request_device_authorized());

DROP POLICY IF EXISTS user_key_vault_delete_own ON public.user_key_vault;
CREATE POLICY user_key_vault_delete_own ON public.user_key_vault
    FOR DELETE TO authenticated
    USING (auth.uid() = user_id AND public.is_request_device_authorized());

-- Explicit least-privilege table grants
REVOKE ALL ON public.registered_devices FROM anon;
REVOKE ALL ON public.profiles FROM anon;
REVOKE ALL ON public.face_embeddings FROM anon;
REVOKE ALL ON public.consent_records FROM anon;
REVOKE ALL ON public.sync_metadata FROM anon;
REVOKE ALL ON public.user_key_vault FROM anon;

GRANT SELECT, INSERT, UPDATE, DELETE ON public.registered_devices TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.profiles TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.face_embeddings TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.consent_records TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.sync_metadata TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.user_key_vault TO authenticated;
