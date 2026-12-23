pub mod scorer;

#[cfg(feature = "ft-tantivy")]
pub mod tantivy_backend;

#[cfg(feature = "ft-tantivy")]
pub mod tantivy_hotcache;

#[cfg(feature = "ft-tantivy")]
mod query_ranges;

#[cfg(feature = "ft-tantivy")]
mod sparse_terms;

#[cfg(feature = "ft-tantivy")]
mod term_hotcache;

#[cfg(feature = "ft-tantivy")]
mod term_info;

#[cfg(feature = "ft-sqlite")]
pub mod sqlite_backend;
