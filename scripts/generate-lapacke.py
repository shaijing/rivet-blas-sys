"""Regenerate the checked-in bindings from an unpacked Reference LAPACK v3.12.1."""

import argparse
import re
import textwrap
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "src/lapacke/generated.rs"
TYPES = {
    "int": "LapackCInt", "char": "LapackChar", "void": "()",
    "lapack_int": "LapackInt", "lapack_logical": "LapackLogical",
    "float": "LapackFloat", "double": "LapackDouble",
    "lapack_complex_float": "LapackComplexFloat",
    "lapack_complex_double": "LapackComplexDouble",
}
for precision, arities in {"S": "23", "D": "23", "C": "12", "Z": "12"}.items():
    for arity in arities:
        TYPES[f"LAPACK_{precision}_SELECT{arity}"] = f"Lapack{precision}Select{arity}"


def declarations(root):
    header = (root / "LAPACKE/include/lapacke.h").read_text()
    prototypes = {}
    for ret, name, args in re.findall(r"(\w+)\s+LAPACKE_(\w+)\s*\(([^;()]*)\)\s*;", header):
        assert name not in prototypes
        prototypes[name] = (ret, args)
    assert len(prototypes) == 2514, "expected LAPACK 3.12.1"
    # These high-level definitions were omitted from the 3.12.1 public header.
    for name in list(prototypes):
        if name.endswith("_work") and name[:-5] not in prototypes:
            base = name[:-5]
            source = (root / f"LAPACKE/src/lapacke_{base}.c").read_text()
            match = re.search(rf"(\w+) API_SUFFIX\(LAPACKE_{base}\)\s*\(([^()]*)\)\s*{{", source)
            prototypes[base] = match.groups()
    assert len(prototypes) == 2523
    return prototypes


def signature(name, prototype):
    ret, args = prototype
    params = []
    for arg in args.split(","):
        if arg.strip() == "void":
            continue
        const, ty, ptr, var = re.fullmatch(r"(const )?(\w+)\s*(\*?)\s*(\w+)", arg.strip()).groups()
        prefix = ("*const " if const else "*mut ") if ptr else ""
        assert not const or ptr
        var = {"type": "r#type", "matrix_layout": "layout"}.get(var, var)
        params.append(f"{var}: {prefix}{TYPES[ty]}")
    lines = [f"    fn LAPACKE_{name}("]
    for param in params:
        if len(lines[-1]) + len(param) > 96:
            lines.append("        ")
        lines[-1] += param + ", "
    lines[-1] = lines[-1].removesuffix(", ") + f") -> {TYPES[ret]};"
    return "\n".join(line.rstrip() for line in lines)


def documentation(root, name):
    candidates = (
        root / folder / (name + ext)
        for folder in ("SRC", "SRC/DEPRECATED", "TESTING/MATGEN", "INSTALL")
        for ext in (".f", ".f90", ".F")
    )
    path = next(path for path in candidates if path.is_file())
    source = path.read_text(encoding="utf-8")
    purpose = re.search(r"Purpose:.*?\\verbatim(.*?)\\endverbatim", source, re.S | re.I)[1]
    purpose = re.sub(r"^[*!]>? ?", "", purpose, flags=re.M).strip()
    # Correct mislabeled purpose paragraphs in the reference sources.
    if name.endswith("geqrfp"):
        purpose = purpose.replace(name[0].upper() + "GEQR2P", name.upper(), 1)
    if name == "zgesvdq":
        purpose = purpose.replace("ZCGESVDQ", "ZGESVDQ", 1)
    paragraphs = re.split(r"\n *\n", "\n".join(line.rstrip() for line in purpose.splitlines()))
    summary = " ".join(paragraphs[0].split())
    # Escape mathematical notation in the summary. Preserve equations below.
    summary = re.sub(r"([*_\[\]<>\\`])", r"\\\1", summary)
    doc = textwrap.fill(summary, 92, break_long_words=False, break_on_hyphens=False)
    if len(paragraphs) > 1:
        doc += "\n\n```text\n" + "\n\n".join(paragraphs[1:]).strip("\n") + "\n```"
    dims = []
    for line in source.splitlines():
        m = re.match(r"[*!]>\s*(\w+) is .*?array,\s*dimension\s*(\(.*\))\s*$", line, re.I)
        if m and m[2].count("(") == m[2].count(")"):
            dims.append(f"`{m[1]}{m[2]}`")
    if dims:
        doc += "\n\n" + textwrap.fill("Reference column-major arrays (including any LAPACK scratch) — "
                                    + ", ".join(dims) + ".", 92)
    url = "https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/"
    doc += f"\n\n[Options, storage and workspace requirements]({url}{path.relative_to(root).as_posix()})."
    family = name[1:]
    if family in ("gels", "gelsy", "gelss", "gelsd", "getsls"):
        doc += "\n\nAllocate B for `max(m,n) × nrhs` elements before padding."
    if family in ("gesv", "getrs", "posv", "potrs", "trtrs"):
        doc += "\n\nB holds the `n × nrhs` right-hand sides on entry and the solution on success."
    if family in ("gesv", "getrf", "getrs", "getri"):
        doc += "\nPivot indices in `ipiv` are one-based."
    if family.endswith(("svxx", "rfsx")):
        doc += "\n\nRequires a backend built with extended precision refinement (XBLAS)."
    if family in ("latms", "lagge", "laghe", "lagsy"):
        doc += "\n\nRequires LAPACK test matrix generators in the linked library."
    if family in ("gedmd", "gedmdq", "lassq"):
        doc += "\n\nCheck symbol availability. Some oneMKL builds omit this routine."
    if family in ("gedmd", "gedmdq"):
        doc += "\nThe C interface passes `k` by value and cannot return the computed rank through it."
    if family in ("orgtsqr_row", "ungtsqr_row"):
        doc += "\n\nSupply writable T storage on backends with a non-const T parameter."
    return doc


def generate(root):
    prototypes = declarations(root)
    yield "// Generated by scripts/generate-lapacke.py from LAPACK 3.12.1. See LICENSE."
    for name in sorted(prototypes):
        if name.endswith("_work") or name in ("get_nancheck", "set_nancheck"):
            continue
        yield '\nroutine! {r#"' + documentation(root, name) + '"#'
        if name[1:] in ("gedmd", "gedmdq") or name == "ctrsyl3":
            yield "    /// The reference C source defines this entry point but the 3.12.1 header omits it."
        if name[1:] in ("gesvd", "gesvdx", "bdsvdx"):
            length = {"gesvd": "min(m,n)-1", "gesvdx": "12*min(m,n)-1", "bdsvdx": "12*n-1"}
            yield f'    /// Provide at least `max(1,{length[name[1:]]})` writable elements for `superb`.'
        yield signature(name, prototypes[name])
        work = name + "_work"
        if work in prototypes:
            yield signature(work, prototypes[work])
        yield "}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = "\n".join(generate(args.source)) + "\n"
    if args.check:
        if content != OUTPUT.read_text(encoding="utf-8"):
            raise SystemExit("generated.rs is stale")
    else:
        OUTPUT.write_text(content, encoding="utf-8")
