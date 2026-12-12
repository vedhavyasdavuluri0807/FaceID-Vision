-- ============================================================================
-- FaceID Vision - Migration 002: Encrypted Profile Photo Metadata & Storage RLS
-- Execute this file in the Supabase SQL Editor AFTER 001_initial_schema.sql.
-- Bucket name: FaceID-Visionimages (private; never made public).
-- ============================================================================

-- ----------------------------------------------------------------------------
-- 1. Profile Photo Metadata & Separate Photo Consent Columns
-- ----------------------------------------------------------------------------
ALTER TABLE public.profiles
    ADD COLUMN IF NOT EXISTS photo_id uuid NULL,
    ADD COLUMN IF NOT EXISTS photo_storage_path text NULL,
    ADD COLUMN IF NOT EXISTS photo_nonce_b64 text NULL,
    ADD COLUMN IF NOT EXISTS photo_aad_b64 text NULL,
    ADD COLUMN IF NOT EXISTS photo_key_id text NULL,
    ADD COLUMN IF NOT EXISTS photo_mime_type text NULL,
    ADD COLUMN IF NOT EXISTS photo_size_bytes integer NULL,
    ADD COLUMN IF NOT EXISTS photo_sha256 text NULL,
    ADD COLUMN IF NOT EXISTS photo_consent_given boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS photo_consent_at timestamptz NULL,
    ADD COLUMN IF NOT EXISTS photo_deleted_at timestamptz NULL,
    ADD COLUMN IF NOT EXISTS photo_updated_at timestamptz NULL;

ALTER TABLE public.consent_records
    ADD COLUMN IF NOT EXISTS photo_consent_given boolean NOT NULL DEFAULT false;

-- Enforce lifecycle guard on profiles & photo metadata
CREATE OR REPLACE FUNCTION public.guard_profile_lifecycle()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.deleted_at IS NOT NULL THEN
        NEW.deleted_at := OLD.deleted_at;
        NEW.is_active := false;
        NEW.consent_status := 'withdrawn';
        NEW.photo_consent_given := false;
        NEW.photo_deleted_at := coalesce(OLD.photo_deleted_at, OLD.deleted_at);
    END IF;
    IF OLD.consent_status = 'withdrawn' AND NEW.consent_status = 'granted' AND NEW.version <= OLD.version THEN
        NEW.consent_status := 'withdrawn';
        NEW.is_active := false;
        NEW.photo_consent_given := false;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_profiles_lifecycle_guard ON public.profiles;
CREATE TRIGGER trg_profiles_lifecycle_guard
    BEFORE UPDATE ON public.profiles
    FOR EACH ROW EXECUTE FUNCTION public.guard_profile_lifecycle();

-- ----------------------------------------------------------------------------
-- 2. Cryptographic JWT Session Binding for Device Authorization
--    Does NOT rely solely on client-supplied x-device-id headers.
-- ----------------------------------------------------------------------------
ALTER TABLE public.registered_devices
    ADD COLUMN IF NOT EXISTS last_auth_session_id text NULL;

CREATE OR REPLACE FUNCTION public.bind_device_auth_session()
RETURNS trigger
LANGUAGE plpgsql
AS $$
DECLARE
    v_session_id text;
BEGIN
    v_session_id := nullif(coalesce(auth.jwt() ->> 'session_id', ''), '');
    IF TG_OP = 'INSERT' THEN
        NEW.last_auth_session_id := v_session_id;
    ELSIF TG_OP = 'UPDATE' THEN
        IF NEW.is_authorized = true AND NEW.revoked_at IS NULL AND v_session_id IS NOT NULL THEN
            NEW.last_auth_session_id := v_session_id;
        ELSE
            NEW.last_auth_session_id := OLD.last_auth_session_id;
        END IF;
    END IF;
    RETURN NEW;
END;
$$;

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

DROP TRIGGER IF EXISTS trg_registered_devices_guard ON public.registered_devices;
CREATE TRIGGER trg_registered_devices_guard
    BEFORE INSERT OR UPDATE ON public.registered_devices
    FOR EACH ROW EXECUTE FUNCTION public.guard_registered_devices();

DROP TRIGGER IF EXISTS trg_registered_devices_bind_session ON public.registered_devices;
CREATE TRIGGER trg_registered_devices_bind_session
    BEFORE INSERT OR UPDATE ON public.registered_devices
    FOR EACH ROW EXECUTE FUNCTION public.bind_device_auth_session();

-- Harden PostgREST device authorization: requires BOTH signed JWT session_id AND device headers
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
    v_session_id text;
BEGIN
    IF auth.uid() IS NULL THEN
        RETURN false;
    END IF;

    v_session_id := nullif(coalesce(auth.jwt() ->> 'session_id', ''), '');
    IF v_session_id IS NULL THEN
        RETURN false;
    END IF;

    -- Reject immediately if this signed JWT session belongs to any revoked device
    IF EXISTS (
        SELECT 1
        FROM public.registered_devices r
        WHERE r.user_id = auth.uid()
          AND r.last_auth_session_id = v_session_id
          AND (r.is_authorized = false OR r.revoked_at IS NOT NULL)
    ) THEN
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
          AND d.last_auth_session_id = v_session_id
          AND (v_fp IS NULL OR d.device_fingerprint_hash = v_fp)
    );
EXCEPTION WHEN invalid_text_representation THEN
    RETURN false;
END;
$$;

-- Storage authorization helper relying on signed Supabase JWT session_id + registered_devices
CREATE OR REPLACE FUNCTION public.is_storage_session_authorized()
RETURNS boolean
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    v_session_id text;
BEGIN
    IF auth.uid() IS NULL THEN
        RETURN false;
    END IF;

    v_session_id := nullif(coalesce(auth.jwt() ->> 'session_id', ''), '');
    IF v_session_id IS NULL THEN
        RETURN false;
    END IF;

    IF EXISTS (
        SELECT 1
        FROM public.registered_devices r
        WHERE r.user_id = auth.uid()
          AND r.last_auth_session_id = v_session_id
          AND (r.is_authorized = false OR r.revoked_at IS NOT NULL)
    ) THEN
        RETURN false;
    END IF;

    RETURN EXISTS (
        SELECT 1
        FROM public.registered_devices d
        WHERE d.user_id = auth.uid()
          AND d.is_authorized = true
          AND d.revoked_at IS NULL
          AND d.last_auth_session_id = v_session_id
    );
END;
$$;

-- ----------------------------------------------------------------------------
-- 3. Enforce Device + Session-Bound RLS on All Biometric & Metadata Tables
-- ----------------------------------------------------------------------------
DO $$
DECLARE
    pol RECORD;
BEGIN
    FOR pol IN
        SELECT schemaname, tablename, policyname
        FROM pg_policies
        WHERE schemaname = 'public'
          AND tablename IN (
              'registered_devices',
              'profiles',
              'face_embeddings',
              'consent_records',
              'sync_metadata',
              'user_key_vault'
          )
    LOOP
        EXECUTE format(
            'DROP POLICY IF EXISTS %I ON %I.%I',
            pol.policyname,
            pol.schemaname,
            pol.tablename
        );
    END LOOP;
END $$;

CREATE POLICY registered_devices_select_own ON public.registered_devices
    FOR SELECT TO authenticated
    USING (auth.uid() = user_id);

CREATE POLICY registered_devices_insert_own ON public.registered_devices
    FOR INSERT TO authenticated
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY registered_devices_update_own ON public.registered_devices
    FOR UPDATE TO authenticated
    USING (auth.uid() = user_id AND is_authorized = true AND public.is_request_device_authorized())
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY registered_devices_delete_own ON public.registered_devices
    FOR DELETE TO authenticated
    USING (
        auth.uid() = user_id
        AND public.is_request_device_authorized()
        AND (
            is_authorized = true
            OR id::text <> coalesce(
                nullif(current_setting('request.headers', true), ''), '{}'
            )::jsonb ->> 'x-device-id'
        )
    );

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

-- ----------------------------------------------------------------------------
-- 4. Private Storage Bucket & Strict RLS Policies on storage.objects
--    Existing bucket name: FaceID-Visionimages (do not create or rename).
--    Object path format: <user_id>/<profile_id>/<photo_id>.enc
-- ----------------------------------------------------------------------------
UPDATE storage.buckets
SET public = false
WHERE id = 'FaceID-Visionimages';

DROP POLICY IF EXISTS faceid_photos_select_own ON storage.objects;
CREATE POLICY faceid_photos_select_own ON storage.objects
    FOR SELECT TO authenticated
    USING (
        bucket_id = 'FaceID-Visionimages'
        AND auth.role() = 'authenticated'
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND public.is_storage_session_authorized()
    );

DROP POLICY IF EXISTS faceid_photos_insert_own ON storage.objects;
CREATE POLICY faceid_photos_insert_own ON storage.objects
    FOR INSERT TO authenticated
    WITH CHECK (
        bucket_id = 'FaceID-Visionimages'
        AND auth.role() = 'authenticated'
        AND owner = auth.uid()
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND public.is_storage_session_authorized()
        AND EXISTS (
            SELECT 1
            FROM public.profiles p
            WHERE p.id::text = (storage.foldername(name))[2]
              AND p.user_id = auth.uid()
              AND p.deleted_at IS NULL
              AND p.consent_status = 'granted'
              AND p.photo_consent_given = true
        )
    );

DROP POLICY IF EXISTS faceid_photos_update_own ON storage.objects;
CREATE POLICY faceid_photos_update_own ON storage.objects
    FOR UPDATE TO authenticated
    USING (
        bucket_id = 'FaceID-Visionimages'
        AND auth.role() = 'authenticated'
        AND owner = auth.uid()
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND public.is_storage_session_authorized()
    )
    WITH CHECK (
        bucket_id = 'FaceID-Visionimages'
        AND auth.role() = 'authenticated'
        AND owner = auth.uid()
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND public.is_storage_session_authorized()
        AND EXISTS (
            SELECT 1
            FROM public.profiles p
            WHERE p.id::text = (storage.foldername(name))[2]
              AND p.user_id = auth.uid()
              AND p.deleted_at IS NULL
              AND p.consent_status = 'granted'
              AND p.photo_consent_given = true
        )
    );

DROP POLICY IF EXISTS faceid_photos_delete_own ON storage.objects;
CREATE POLICY faceid_photos_delete_own ON storage.objects
    FOR DELETE TO authenticated
    USING (
        bucket_id = 'FaceID-Visionimages'
        AND auth.role() = 'authenticated'
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND public.is_storage_session_authorized()
    );
