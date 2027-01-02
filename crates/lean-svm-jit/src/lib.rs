//! # lean-svm-jit
//!
//! Provably safe, zero-dependency Solana sBPF v0..v3 → native x86-64 JIT compiler
//! and drop-in `LiteSVM` replacement, formally verified in Lean 4 (`0 sorry`, `0` custom axioms).
//!
//! ## Features
//! - **Zero-dependency core (`--no-default-features`)**: `sbpf`, `x64`, `jit`, `memory`, `syscalls`,
//!   `builtins`, `crypto`, `runtime::SvmEngine` compile with **0** external Cargo dependencies —
//!   ready to drop directly into a Solana validator.
//! - **Drop-in `LiteSVM` replacement (`default = ["litesvm-compat"]`)**: exposes `LiteSVM`,
//!   `TransactionMetadata`, `FailedTransactionMetadata`, `SimulatedTransactionInfo`, etc.
//! - **Dual JIT Modes**:
//!   - [`jit::JitMode::Eager`]: single-pass `O(N)` whole-program x86-64 compilation.
//!   - [`jit::JitMode::OnTheFly`]: lazy basic-block JIT compilation on first execution so cold code
//!     in large programs is never compiled.
//! - **Formally Verified Safety (Lean 4)**:
//!   - Zero `#UD` (canonical x86-64 codec roundtrip proven across all emitted instructions)
//!   - Zero `#DE` / SIGFPE (inline `0` & signed `INT_MIN / -1` guards proven)
//!   - Zero `#GP` / `#PF` / SIGSEGV (overflow-free inline 4-region bounds checks; RO writes blocked)
//!   - Zero `#SS` / ROP (bounded shadow call frames `< 64`; validated `callx` dispatch)
//!   - Exact CU metering & termination + bit-exact ALU & branch refinement.

#[cfg(all(target_arch = "aarch64", unix))]
pub mod aarch64_jit;
#[cfg(all(target_arch = "aarch64", unix))]
pub mod aarch64_validator;
pub mod builtins;
pub mod crypto;
pub mod crypto_ext;
pub mod elf_so;
pub mod jit;
pub mod memory;
pub mod opt_jit;
mod program_file;
pub mod runtime;
pub mod runtime_validator;
pub mod sbpf;
pub mod sbpf_jit;
pub mod sealevel;
pub mod syscalls;
#[cfg(feature = "litesvm-compat")]
mod transaction;
pub mod x64;

pub use jit::{ExitCode, JitMode, JitProgram, TxWorkspace, TxWorkspaceConfig};
pub use opt_jit::{
    BatchJitStats, FixedBatchConfig, FixedBatchError, FixedBatchJitCache, FixedBatchStats,
    FixedCacheSlot, ReplayBatchCache, ReplayBatchConfig, MAX_TRACE_INSNS,
};
pub use runtime::{BuiltinError, ExecError, RentState, RentStateInfo, SvmEngine};

#[cfg(feature = "litesvm-compat")]
pub use runtime::compat::{
    FailedTransactionMetadata, LiteSVM, ReturnData, SimulatedTransactionInfo, SvmSysvar,
    TransactionMetadata, TransactionResult,
};
