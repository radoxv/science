module experiments

import base.errors
import inspect
import inspect.artifacts

// ArtifactView is a non-owning read-only view of an `Artifact` (no `destroy()` method).
// Valid only while the owning `Artifact` or `RunReport` lives.
pub struct ArtifactView {
pub:
	name       string
	origin     string
	media_type string
	digest     inspect.Digest
	byte_len   u64
}

// to_inspect_ref_into populates `dst` with a borrowed `inspect.artifacts.ArtifactRef`
// referencing v's name and digest alongside caller-supplied `version` and `uri`
// (void Result `!` avoids V 0.5.3 -gc none escape-analysis memdup).
pub fn (v ArtifactView) to_inspect_ref_into(mut dst artifacts.ArtifactRef, version string, uri string) ! {
	if v.name == '' || !v.digest.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized artifact view')
	}
	ref := artifacts.ArtifactRef{
		name:     v.name
		version:  version
		uri:      uri
		digest:   v.digest
		byte_len: v.byte_len
	}
	ref.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_artifact, .invalid_input, 'invalid artifact ref metadata')
	}
	dst = ref
}

// Artifact is an owned content-addressed experiment artifact pairing a FIPS 180-4
// `inspect.Digest` with its name, declared origin, media type, and byte length.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Artifact {
mut:
	art_name    string
	art_origin  string
	art_media   string
	art_digest  inspect.Digest
	art_bytes   u64
	initialized bool
}

// new_artifact_from_bytes computes the SHA-256 digest of `payload` via `inspect.sha256_bytes`
// and constructs an owned Artifact.
pub fn new_artifact_from_bytes(name string, origin string, media_type string, payload []u8) !Artifact {
	if name == '' || origin == '' || media_type == '' {
		return errors.new_literal(err_invalid_artifact, .invalid_input, 'artifact name, origin, and media_type are required')
	}
	dig := inspect.sha256_bytes(payload)
	return new_artifact_with_digest(name, origin, media_type, dig, u64(payload.len))
}

// new_artifact_with_digest constructs an owned Artifact from a pre-validated `inspect.Digest`.
pub fn new_artifact_with_digest(name string, origin string, media_type string, digest inspect.Digest, byte_len u64) !Artifact {
	if name == '' || origin == '' || media_type == '' || !digest.is_valid() {
		return errors.new_literal(err_invalid_artifact, .invalid_input, 'invalid artifact metadata or digest')
	}
	if u64(name.len) > max_u32_bound || u64(origin.len) > max_u32_bound
		|| u64(media_type.len) > max_u32_bound {
		return errors.new_literal(err_overflow, .invalid_input, 'artifact metadata length exceeds u32 canonical limit')
	}
	mut out := Artifact{}
	out.art_name = name.clone()
	out.art_origin = origin.clone()
	out.art_media = media_type.clone()
	out.art_digest = digest
	out.art_bytes = byte_len
	out.initialized = true
	return out
}

// is_valid reports whether a holds a live initialized Artifact.
pub fn (a &Artifact) is_valid() bool {
	return a.initialized && a.art_digest.is_valid()
}

// view returns a non-owning borrowed ArtifactView of a.
pub fn (a &Artifact) view() ArtifactView {
	if !a.is_valid() {
		return ArtifactView{}
	}
	return ArtifactView{
		name:       a.art_name
		origin:     a.art_origin
		media_type: a.art_media
		digest:     a.art_digest
		byte_len:   a.art_bytes
	}
}

// name returns the artifact name (empty if uninitialized).
pub fn (a &Artifact) name() string {
	return if a.is_valid() { a.art_name } else { '' }
}

// origin returns the declared artifact origin (empty if uninitialized).
pub fn (a &Artifact) origin() string {
	return if a.is_valid() { a.art_origin } else { '' }
}

// media_type returns the artifact media type (empty if uninitialized).
pub fn (a &Artifact) media_type() string {
	return if a.is_valid() { a.art_media } else { '' }
}

// digest returns the SHA-256 `inspect.Digest` of a.
pub fn (a &Artifact) digest() inspect.Digest {
	return if a.is_valid() { a.art_digest } else { inspect.Digest{} }
}

// byte_len returns the byte size of the artifact payload (0 if uninitialized).
pub fn (a &Artifact) byte_len() u64 {
	return if a.is_valid() { a.art_bytes } else { 0 }
}

// to_inspect_ref_into populates `dst` with a borrowed `inspect.artifacts.ArtifactRef`
// referencing a's name and digest alongside caller-supplied `version` and `uri`.
pub fn (a &Artifact) to_inspect_ref_into(mut dst artifacts.ArtifactRef, version string, uri string) ! {
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized artifact')
	}
	a.view().to_inspect_ref_into(mut dst, version, uri)!
}

// destroy releases all strings owned by a idempotently (safe on partial init).
pub fn (mut a Artifact) destroy() {
	unsafe {
		if a.art_name.len > 0 {
			a.art_name.free()
		}
		if a.art_origin.len > 0 {
			a.art_origin.free()
		}
		if a.art_media.len > 0 {
			a.art_media.free()
		}
	}
	a = Artifact{}
}
