pub mod scorer;

#[cfg(feature = "ft-tantivy")]
pub mod tantivy_backend;

#[cfg(feature = "ft-tantivy")]
pub mod tantivy_hotcache;

#[cfg(feature = "ft-tantivy")]
mod query_ranges;

#[cfg(feature = "ft-sqlite")]
pub mod sqlite_backend;
