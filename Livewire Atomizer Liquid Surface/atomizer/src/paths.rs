//! Configurable roots — mirrors livewire_atomizer.paths intent without absolute Wet defaults.
use std::path::{Path, PathBuf};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PathsError {
    #[error("symbol-tables path is required (pass --symbol-tables or set ATOMIZER_SYMBOL_TABLES)")]
    SymbolTablesRequired,
    #[error("symbol-tables not a directory: {0}")]
    SymbolTablesNotDir(PathBuf),
    #[error("surface not a directory: {0}")]
    SurfaceNotDir(PathBuf),
}

/// Runtime roots. No machine-absolute default to Wet\\Tensor or Wet\\Experiments.
#[derive(Debug, Clone)]
pub struct AtomizerPaths {
    pub surface: Option<PathBuf>,
    pub symbol_tables: PathBuf,
}

impl AtomizerPaths {
    /// Build from explicit CLI/env values. `symbol_tables` must be provided.
    pub fn from_explicit(
        surface: Option<PathBuf>,
        symbol_tables: Option<PathBuf>,
    ) -> Result<Self, PathsError> {
        let symbol_tables = symbol_tables.ok_or(PathsError::SymbolTablesRequired)?;
        if !symbol_tables.is_dir() {
            return Err(PathsError::SymbolTablesNotDir(symbol_tables));
        }
        if let Some(ref s) = surface {
            if !s.is_dir() {
                return Err(PathsError::SurfaceNotDir(s.clone()));
            }
        }
        Ok(Self {
            surface,
            symbol_tables,
        })
    }

    pub fn manifest_path(&self) -> PathBuf {
        self.symbol_tables.join("manifest.json")
    }

    pub fn symbol_tables(&self) -> &Path {
        &self.symbol_tables
    }
}
