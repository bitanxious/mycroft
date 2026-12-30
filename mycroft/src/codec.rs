use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;

const MAX_BLOCK_BYTES: usize = 1 << 28;

/// Errors returned when registering or running media codecs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CodecError {
    #[error("codec id {id} is already used by {name}")]
    DuplicateId { id: CodecId, name: &'static str },
    #[error("codec name {0} is already registered")]
    DuplicateName(&'static str),
    #[error("no codec has id {0}")]
    UnknownId(CodecId),
    #[error("block of {0} bytes is too large")]
    TooLarge(usize),
    #[error("block is damaged: {0}")]
    Damaged(&'static str),
    #[error("file does not suit this codec: {0}")]
    Unsuitable(&'static str),
    #[error("missing external dictionary {0:02x?}")]
    MissingDictionary([u8; 8]),
}

/// Stable wire identifier for a registered codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CodecId(pub u16);

/// Identity pass-through codec (`id = 0`, `name = "raw"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Raw;

/// Registry of exact (`Codec`) and lossy (`CloseCodec`) media codecs.
#[derive(Clone)]
pub struct Codecs {
    exact_by_id: BTreeMap<CodecId, Arc<dyn Codec>>,
    close_by_id: BTreeMap<CodecId, Arc<dyn CloseCodec>>,
    by_name: HashMap<&'static str, CodecId>,
}

/// Bit-exact codec whose decoded output matches the original input bytes.
pub trait Codec: Send + Sync + 'static {
    /// Stable wire identifier for this codec.
    fn id(&self) -> CodecId;

    /// Canonical registry name for this codec.
    fn name(&self) -> &'static str;

    /// Encode `block` into its packed wire representation.
    fn encode(&self, block: &[u8]) -> Result<Vec<u8>, CodecError>;

    /// Faster encoding path when available; defaults to [`Self::encode`].
    fn encode_fast(&self, block: &[u8]) -> Result<Vec<u8>, CodecError> {
        self.encode(block)
    }

    /// Decode `packed` back into exactly `raw_size` original bytes.
    fn decode(&self, packed: &[u8], raw_size: usize) -> Result<Vec<u8>, CodecError>;
}

/// Perceptually close (lossy) file codec.
pub trait CloseCodec: Send + Sync + 'static {
    /// Stable wire identifier for this codec.
    fn id(&self) -> CodecId;

    /// Canonical registry name for this codec.
    fn name(&self) -> &'static str;

    /// Re-encode `file` into a smaller representation.
    fn shrink(&self, file: &[u8]) -> Result<Vec<u8>, CodecError>;

    /// Restore a shrunk payload into a standard viewable format.
    fn restore(&self, packed: &[u8]) -> Result<Vec<u8>, CodecError>;
}

impl fmt::Display for CodecId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl Codec for Raw {
    fn id(&self) -> CodecId {
        CodecId(0)
    }

    fn name(&self) -> &'static str {
        "raw"
    }

    fn encode(&self, block: &[u8]) -> Result<Vec<u8>, CodecError> {
        Ok(block.to_vec())
    }

    fn decode(&self, packed: &[u8], _raw_size: usize) -> Result<Vec<u8>, CodecError> {
        Ok(packed.to_vec())
    }
}

impl Default for Codecs {
    fn default() -> Self {
        let raw = Raw;
        Self {
            by_name: HashMap::from([(raw.name(), raw.id())]),
            exact_by_id: BTreeMap::from([(raw.id(), Arc::new(raw) as Arc<dyn Codec>)]),
            close_by_id: BTreeMap::new(),
        }
    }
}

impl Codecs {
    /// Register an exact codec if its identifier and name are unused.
    pub fn add(&mut self, codec: impl Codec) -> Result<(), CodecError> {
        let (id, name) = (codec.id(), codec.name());
        self.check_free(id, name)?;
        self.by_name.insert(name, id);
        self.exact_by_id.insert(id, Arc::new(codec));
        Ok(())
    }

    /// Register a lossy close codec if its identifier and name are unused.
    pub fn add_close(&mut self, codec: impl CloseCodec) -> Result<(), CodecError> {
        let (id, name) = (codec.id(), codec.name());
        self.check_free(id, name)?;
        self.by_name.insert(name, id);
        self.close_by_id.insert(id, Arc::new(codec));
        Ok(())
    }

    /// Look up a registered exact codec by name.
    pub fn named(&self, name: &str) -> Option<&Arc<dyn Codec>> {
        self.by_name
            .get(name)
            .and_then(|id| self.exact_by_id.get(id))
    }

    /// Look up a registered close codec by name.
    pub fn close_named(&self, name: &str) -> Option<&Arc<dyn CloseCodec>> {
        self.by_name
            .get(name)
            .and_then(|id| self.close_by_id.get(id))
    }

    /// Look up a registered close codec by identifier.
    pub fn close_by_id(&self, id: CodecId) -> Option<&Arc<dyn CloseCodec>> {
        self.close_by_id.get(&id)
    }

    /// Decode `packed` using the exact codec registered under `id` and verify `raw_size`.
    pub fn decode(
        &self,
        id: CodecId,
        packed: &[u8],
        raw_size: usize,
    ) -> Result<Vec<u8>, CodecError> {
        if raw_size > MAX_BLOCK_BYTES {
            return Err(CodecError::TooLarge(raw_size));
        }
        let codec = self.exact_by_id.get(&id).ok_or(CodecError::UnknownId(id))?;
        let block = codec.decode(packed, raw_size)?;
        if block.len() == raw_size {
            Ok(block)
        } else {
            Err(CodecError::Damaged("size does not match"))
        }
    }

    fn check_free(&self, id: CodecId, name: &'static str) -> Result<(), CodecError> {
        if let Some(existing) = self.exact_by_id.get(&id) {
            return Err(CodecError::DuplicateId {
                id,
                name: existing.name(),
            });
        }
        if let Some(existing) = self.close_by_id.get(&id) {
            return Err(CodecError::DuplicateId {
                id,
                name: existing.name(),
            });
        }
        if self.by_name.contains_key(name) {
            return Err(CodecError::DuplicateName(name));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Reversed(u16, &'static str);

    impl Codec for Reversed {
        fn id(&self) -> CodecId {
            CodecId(self.0)
        }

        fn name(&self) -> &'static str {
            self.1
        }

        fn encode(&self, block: &[u8]) -> Result<Vec<u8>, CodecError> {
            Ok(block.iter().rev().copied().collect())
        }

        fn decode(&self, packed: &[u8], _raw_size: usize) -> Result<Vec<u8>, CodecError> {
            self.encode(packed)
        }
    }

    #[test]
    fn codecs_decode_by_id_and_reject_duplicates() {
        let mut codecs = Codecs::default();
        codecs.add(Reversed(7, "reversed")).unwrap();
        let packed = codecs.named("reversed").unwrap().encode(b"abc").unwrap();
        assert_eq!(codecs.decode(CodecId(7), &packed, 3).unwrap(), b"abc");
        assert_eq!(codecs.decode(CodecId(0), b"abc", 3).unwrap(), b"abc");
        assert!(matches!(
            codecs.add(Reversed(0, "x")),
            Err(CodecError::DuplicateId { .. })
        ));
        assert_eq!(
            codecs.add(Reversed(1, "raw")),
            Err(CodecError::DuplicateName("raw"))
        );
        assert_eq!(
            codecs.decode(CodecId(9), b"", 0),
            Err(CodecError::UnknownId(CodecId(9)))
        );
    }
}
