# Library parity

`parity.py` compares the names that QuantLib's headers declare
(`reference/QuantLib/ql`) with those in `crates/*/src`, and writes
`LIBRARY_PARITY.md`. It needs Python 3.11, and nothing else.

```sh
tools/library-parity/parity.py            # rewrite LIBRARY_PARITY.md
tools/library-parity/parity.py --check    # what the gate runs
tools/library-parity/parity.py --methods  # methods with no function of that name
```

- `cpp.py` reads the headers, `rust.py` the port.
- `notes.toml` holds what can't be found by name. After porting something, remove
  its entry: the script fails if a note says that a type is still to be ported
  and the port has it.

`--methods` is for reading, not for the gate: most of what it lists has another
name in Rust, such as `with_...` methods, public fields and free functions. It
was gone through by hand on 2026-12-12, and what was really missing is under
`[lacking]` in `notes.toml`. Arguments of methods and constructors were not
compared.
