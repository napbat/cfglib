# Agent rules

These rules apply to all agents that change this repository. Obey all rules in all changes.

- Make the smallest cohesive change that solves the whole problem.
- Preserve public behavior and compatibility unless the task calls for a breaking change.
- Do not add speculative abstractions, dependencies, configuration or features.

## Writing

- Use American English spelling (`analyze`, `color`, `normalize`).
- Document every public item. Update examples and crate documentation when behavior changes.
- Write comments that explain intent, invariants, tradeoffs or safety. Do not restate the code.
- Do not write section-divider or section-label comments. Extract a module instead.

## Lints: Clippy pedantic

- Treat the workspace `clippy::pedantic` policy and every warning as an error.
- Keep `[lints] workspace = true` in the `Cargo.toml` file of each crate.
- Fix the cause of a lint. Do not weaken the workspace lint configuration, and do not add
  crate-, module- or file-wide lint exceptions.
- A narrow `#[expect(lint, reason = "...")]` is acceptable only when the lint makes the code
  less correct or less clear. Put it on the smallest item. The workspace denies `#[allow]`.
- Do not use meaningless rewrites, dummy reads or conversions only to silence a warning.

## File size: 1000 lines

- Keep each source file at a maximum of 1000 lines, inline tests included. `mise run ci`
  checks it.
- Split a file before it grows beyond that size. Split by responsibility, not at a random line.

## Layout: Cargo package layout

Follow the Cargo package layout:
<https://doc.rust-lang.org/cargo/guide/project-layout.html>.

- Put source in `src/`, integration tests in `tests/`, examples in `examples/` and benchmarks in
  `benches/`.
- Give a target with many files its own directory with a `main.rs` file.
- Use kebab-case names for targets. Use snake_case names for modules.
- Put a module in `foo.rs` and its child modules in `foo/`. Do not use `mod.rs` files.

## IR boundary

- Keep `ir::llil`, `ir::rtl`, `ir::mlil` and `ir::hlil` language-neutral: traits and shared
  vocabulary types only, no storage.
- The library owns the IR traits and the vocabulary that more than one storage or consumer
  shares: the dialect, view and builder traits, the instruction and memory-event traits, and the
  block, edge, region and handler identities.
- The library owns the graph algorithms, the generic fixpoint solvers, the transforms of the
  CFG shape and the generic `Cfg` container. A graph algorithm reads the shape of a graph
  (blocks, edges and instruction counts). It can also read the control-flow classification of
  an instruction through the shared traits (`FlowControl`, `AddressInstruction`, both read as
  a `Flow`), because that classification makes the graph. A renderer (DOT, text,
  control-tree pseudocode) takes the text of an instruction from the caller (`DisplayInstr`).
- Do not add an IR algorithm. An IR algorithm reads the operands, values, effects or
  operations of instructions: dataflow over instructions, SSA construction, memory SSA,
  lifting, lowering, and the verification or printing of IR. The consumer that owns the IR
  owns these algorithms and the hook traits that only they use.
- The consumer owns all IR storage, builders and editing. Its dialect owns operations, roots,
  constants, value types, variable metadata, effects, edge payloads, outcomes and constant
  folding.
- `effects` is the one exception to the rule on IR algorithms. It holds the shared effect
  vocabulary, the summarizer of RTL statements, the capture of one instruction and the statement
  tree, because every level and every consumer must compute effects with one set of rules. Keep
  it free of instruction-set names, and store no more than one instruction there.
- Do not add IR storage, or a language-, VM-, ABI- or ISA-specific variant, to a generic layer.
- Keep the crate `no_std` with `alloc`. Add a dependency only if it supports `no_std`.

## API conventions

- The namespace modules (`analysis`, `dataflow`, `graph`, `ir`, `transform`) declare `pub mod`
  children and re-export nothing. The crate root re-exports every public item, one `pub use`
  for each module, in alphabetical order. The root re-exports nothing from `ir`, because its
  levels share names (`ir::hlil::FunctionView`).
- A domain module with a narrow API (`builder`, `cfg`, `exception`, `flow`, `ir::llil`,
  `ir::rtl`, `ir::mlil`, `ir::hlil`) keeps its children private and re-exports its public items.
- Spell compound names in full with underscores (`control_dependence`). Keep the standard
  acronyms (`scc`, `cdg`, `eh`, `seh`, `veh`, `clr`).
- Make a derived analysis with `Type::compute`. Use `build` only for a fallible builder
  (`CfgBuilder::build`). Give a function that returns a graph a noun name (`call_graph`). A free
  function returns a standard type (`Vec`, `bool`, `Option`) or a graph; anything with its own
  result type is `Type::compute`.
- Mark a variant of a function only with these affixes: `try_` (it runs a fallible problem),
  `_in` (it takes a caller-owned scratch as its first argument) and `_mapped` (see below). Do
  not use `_with`, `_from`, `_of` or `_with_config` as variant
  markers: pass a config, a seed descriptor or a view instead. Give a genuinely different
  operation its own name, which may say what it does differently
  (`LoopForest::compute_cycles` finds every cycle, `DominatorTree::compute_certified_in` also
  builds a certificate, `ControlTree::compute_treating_empty` structures the program with some
  blocks emptied, `nearest_common_dominator_among` takes a set and skips its unreachable nodes).
  An accessor may name its argument with a preposition when no other function does its job
  (`WeakTopologicalOrder::head_of`).
- An analysis that starts from a root takes a `RootedView`. Choose the root with `Rooted` and the
  direction with `Reversed`; do not add a separate root or direction parameter. A walk or a
  query that takes its own start nodes (the traversals, `search`, `min_label_relaxation`) takes
  the direction as a value: the one `Direction { Forward, Backward }`.
- A config is a plain struct with public fields that implements `Default`. Do not add `with_*`
  setters to it. Share a bound instead of redeclaring it (one depth bound, one step limit). A
  value type with private fields may offer `with_*` builder methods (`Edge::with_weight`).
- A scratch type implements `Default`, starts empty and grows on entry to fit the graph. Only
  the `_in` form of a function takes it.
- A node-generic public type defaults its id parameters to `BlockId` and `EdgeId`: a result,
  an event, an update and a solve descriptor alike. The open-graph types have no default,
  because their node is a consumer value rather than a dense id.
- Use a `*Result` name only for a type in a `Result` position. Give each error type a name that
  ends in `Error`, and implement `core::error::Error`. An error that another error causes keeps
  it and returns it from `source()`; do not replace a cause with its text.
- Keep no process-wide state: no cache and no buffer pool in a `static` or a thread-local. The
  caller owns a scratch and lends it to the `_in` form of a function.
- Name a counting accessor `*_count` (`block_count`, `component_count`). Do not use `num_*`,
  and do not use `len` on a type that is not a collection. A collection or a range handle that
  the caller indexes keeps `len` and `is_empty` (`DenseBits`, `Fanout`, `DisjointSet`,
  `ControlRun`, `BlockSpan`).
- `_mapped` marks the variant of a transform that also returns a `Rewrite`. A pass that only
  adds blocks or edges returns the new identities.
- Pass composition owns identity, declared order, change reports and fallible execution. The
  consumer owns pass selection, dependency order, dialect semantics and cache invalidation.
- The node and edge fixpoint solvers each have one entry point (`solve_node_problem`,
  `solve_edge_problem`) that takes the graph, the problem and one `Solve` descriptor: the
  `Seeds` (`Live`, `Reachable(root)` for a rooted solve, `Of(nodes)` for a dirty region) and the
  `SolveConfig`. Their `stream_` forms take the same descriptor and ignore only
  `SolveConfig::order`, since a stream always runs in the weak topological order; their
  `resume_` forms take the previous facts, a `Resume` and the descriptor of the solve they
  continue. A problem trait comes in an infallible and a fallible form; the fallible form has a
  blanket implementation for every infallible problem, and the solvers take the fallible form.
  Both solvers run the shared worklist loops of `dataflow/schedule.rs`. A derived analysis
  wraps a solver or runs its own loop (`propagate_summaries` keeps its callee-first schedule
  and borrows only the worklist and the `widen`/`narrow` hook shape). It does not add entry
  points.
- Every bounded fixpoint (the solvers, IFDS, the slot drivers) takes its budget as one
  `max_steps: Option<usize>`, counts it with the one step counter of `dataflow/solve.rs`, fails
  with `SolveError::StepLimitExceeded`, and reports a `SolveStats`. The open fold's
  `Revisit::Iterate` bounds rounds per cycle instead (`max_rounds`,
  `OpenFoldError::RoundLimitExceeded`).
- The slot fixpoint drivers (`ordered_fixpoint`, `wave_fixpoint`) are schedulers over keyed
  slots that the caller owns. They have no graph and no problem trait, so they are not in the
  solver set above.
- Give sibling implementations parallel module paths and names (`breadth_first.rs`,
  `depth_first.rs`) behind one small coordinator module.
- Code that mutates a `Cfg` lives under `transform/` or `cfg/`; `graph/` holds analyses over
  views. The methods of `Cfg` live under `cfg/`.
- Build on the crate's shared pieces instead of hand-rolling them: the walk cores of
  `graph::traverse` and `graph::search` for breadth-first and depth-first walks; the views of
  `graph::view` (`Rooted`, `Reversed`, `Induced`, `VirtualRoot`) and the crate-private
  renumbered component view; the one `Direction`; `EpochMarks` for visited stamps;
  `DenseFanout::from_pairs` for counting-sort adjacency; `define_dense_id!` for index newtypes;
  and, for a dense `u32` table, the sentinel `NO_INDEX` with `check_bound`, `word` and `slot` of
  `crate::identity`. When a module needs something the shared piece lacks, extend the shared
  piece. A loop that stays off a shared core because the core measured slower says so in a
  comment, with the numbers.
- Return structured errors. Do not panic in a public API unless the panic is documented. Panic
  (under `# Panics`) only for a caller bug the caller can check cheaply, such as an id that is
  out of range or removed. Return a `Result` for input the caller cannot check cheaply: derived
  inputs that do not match, invalid structure, an exhausted budget, arithmetic overflow. Prefer
  a type that excludes invalid input (an unsigned cost) to a panic.
- Use `unwrap` or `expect` only for a proven invariant. Make an `expect` message state the
  invariant.
- Do not write a tuning value inline. A limit, threshold, size, fraction or count is a named
  `const` with a doc comment that states its unit and why it has that value; tests use the
  constant, not a copy of its value. A value that a user or a machine may need to change,
  such as a memory budget, a worker count or a limit that trades precision for time, is a
  setting of the configuration, with a named, documented default.

## Re-exports of other crates

The public API of a crate is each public signature, public field, variant, associated type and
trait bound, and each implementation of another crate's trait that a consumer names to use it.
An external crate is a dependency from outside this workspace: a crate of another napbat
repository or of crates.io.

- If the public API of a crate names an item of an external crate that the crate depends on,
  re-export that crate whole, once, at the crate root: `pub use cfglib;`. Put a doc comment on
  the re-export that names the public items that expose the crate. A consumer then names the
  copy that the API was built against, and cannot drift to another Git revision or `[patch]` of
  it.
- A consumer in another workspace that uses the external crate only through that API names it
  through the re-export (`il::cfglib::BlockId`) and does not declare the crate in its own
  manifest. A consumer that also uses the crate for work of its own keeps its own dependency.
  The members of one workspace share the entry of the root manifest, so they can depend on the
  crate directly. A crate that reaches an external crate through a re-export does not re-export
  it again.
- Do not re-export a dependency that no public signature names.
- Do not re-export one item of an external crate at the crate root
  (`pub use cfglib::BlockId;`), also not through a module that re-exports it. Each item keeps
  one path from the crate root. A module can re-export the external items that its own API
  names.
- A derived `Serialize`, `Deserialize` or `JsonSchema` implementation does not expose serde or
  schemars: a consumer names those traits through its own data format.
- List the external items of a public API with `cargo public-api -p <package> -s`
  (cargo-public-api, on a nightly toolchain).

cfglib re-exports no crate. Its public API names only `core` and `alloc` items; the `serde`
feature only derives serde's traits.

## Tests

- Add a regression test for each defect and each change of observable behavior.
- Test behavior and invariants, not implementation details.
- Test the generic RTL, MLIL and HLIL with toy dialects that are not a real consumer.
- Put unit tests in a `#[cfg(test)] mod tests` in the file that they test. Move them to
  `<parent>/tests.rs` when the file gets near the size limit.
- Cover edge cases, failure paths and exceptional control flow where they apply.
- Keep tests deterministic. Draw random input from the one seeded generator:
  `test_util::rng::Rng` in unit tests, and `tests/common/rng.rs` in integration tests and
  benches, included as `#[path = "..."] pub mod rng;` at the crate root of the target. Do not
  write another generator; add a constructor there when a suite needs a new sequence.
- Do not remove or weaken a test to make a change pass.
- Each test must check a behavior that no other test checks: nextest runs each test in a
  process of its own, and each test binary links the crate graph again. Do not test a derive,
  a getter or a constant. Write one table test for cases of one function that differ only in
  their input, and put the name of the row in the failure message.
- Put an integration test in a module of an existing test binary. Add a new test binary only
  for a test that needs setup for the whole process.

## Checks

Run the checks in two tiers. Run one cargo command at a time.

Before you report a change as complete, run `mise run lint` (the format check, Clippy of the
library with default features, and Clippy of every target with all features) and the tests
that read the change. `mise run lint` and the pre-push hooks run cargo through
`scripts/lint_cargo.py`, which uses half of the processors and leaves the rest to the user:

```text
cargo nextest run --workspace --all-features -E '<filter of the changed modules>'
```

Before a merge, run every check with `mise run ci`:

```text
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings -D clippy::pedantic
cargo clippy --workspace --all-targets --all-features -- -D warnings -D clippy::pedantic
cargo nextest run --workspace --all-features --profile slow --run-ignored all
cargo test --workspace --all-features --doc
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
cargo check -p cfglib --all-features --target x86_64-unknown-none
cargo check -p cfglib --target x86_64-unknown-none
RUSTFLAGS="--cfg cfglib_bench_alloc" cargo clippy -p cfglib --benches --all-features -- -D warnings -D clippy::pedantic
cargo run -p cfglib --example control-tree
```

`mise run ci` also checks that each `Cargo.toml` has `[lints]` and that no `*.rs` file is longer
than 1000 lines, and runs the [allocation gates](#allocation-gates). If you change a dependency
or a `cfg` gate, also run the two `x86_64-unknown-none` checks before you report the change:
they prove that the crate stays `no_std`. The `Quality` workflow (`.github/workflows/lint.yml`)
runs the cargo checks of the list above on GitHub Actions after a push to `main` and on each
pull request. It does not run the allocation gates, the `[lints]` check or the size check.

## Performance

[docs/profiling.md of reify](https://github.com/napbat/reify/blob/main/docs/profiling.md) gives
the method. `scripts/perf.py` (a copy of the tool of reify; keep the copies identical) measures
the tests, a build, one workload and its allocations.

- Measure with `scripts/perf.py` before and after a change that you make for speed, with the same
  settings, and put the `--compare` output in the description of the change.
- Count the allocations of the changed workload with `perf.py alloc`, before and after. Cut
  allocations in the code. Do not change the allocator of a test binary to make it faster: that
  hides the allocations.
- Fix the cause of a cost. Do not hide repeated work behind a process-wide cache, a special case
  for tests, or a smaller input. If the proper fix is large, state it instead of a workaround.

## Allocation gates

`mise run ci` runs `mise run heapguard`, which needs `cargo-heapguard`
([kyle-elliott/heapguard](https://github.com/kyle-elliott/heapguard)). It is a required tool, and mise does
not install it. Clone kyle-elliott/heapguard beside this checkout and run its `install.ps1`
(`install.sh` on Linux and macOS). The script installs the nightly that heapguard pins, with
`rustc-dev` and `llvm-tools-preview`, installs `dylint-link` when it is missing, and builds and
installs `cargo-heapguard`, the lint library and the Dylint driver of that nightly. After a pull
of kyle-elliott/heapguard, run the script again. `cargo-heapguard` runs the toolchain of its lint
library, whatever toolchain mise sets in `RUSTUP_TOOLCHAIN`.

The task gates the worklists, bit sets, epoch marks, edge chains, flow augmentation and
fingerprint mixing of the solvers and the graph store.
`cargo-heapguard check --assert-alloc-free <function>` fails with the allocation
witness of each listed function that can allocate. The gates run in the `deep` mode, which reads
the MIR of the dependencies, in `target/heapguard`.

- When a change makes a gated function allocate, remove the allocation. Do not remove the gate.
- Gate a function only after `cargo-heapguard inspect <function> --mode deep` proves it
  allocation-free. An assertion fails on an unknown effect: a call that heapguard cannot
  resolve, such as a call through `dyn`, through a function pointer that no immutable static
  table holds, or into foreign code. heapguard resolves the calls of a generic function in each
  instance that a gated function calls. A generic body alone that calls a trait method of a type
  parameter is not allocation-free, so gate an instance, not the generic body.
- `--assert-alloc-free` names exactly one function by its whole path as the report shows it,
  optionally after its crate name, with or without generic arguments. A path that names no
  function fails the check. `--assert-alloc-free-prefix` names every function at and below a
  path.
- A cold effect runs only on the way to a panic or an `Err` return. `--ignore-cold` leaves the
  cold effects out, so an assertion checks the hot paths only. The gates of this repository do
  not pass it: a gated function allocates on no path.
