# scVI ordered metadata transport v2

`scwblatent.scvi_private.v2` identifies a private scVI consumer paired with the
R pack's exact ordered-metadata emitter. The core-issued
`scworkbench.ordered_cell_metadata.snapshot.v1` schema and all its identities
remain unchanged. The private request/response protocol rejects mismatched v1
peers; no historical bundle or result is rewritten.

Only a pack-owned emission view replaces continuous scalar lists with protected
atomic numeric arrays. Positional NULL slots become numeric NA in that view and
emit JSON null; the authenticated snapshot itself is never mutated. Cell order,
categorical strings, empty fields and all identity observations remain intact.
The metadata writer uses jsonlite `digits=17, always_decimal=TRUE` to retain all
finite binary64 bits, including signed zero, subnormals and finite DBL_MAX.
Integer fields such as cell_count remain JSON integers. The private pandas
float64 decoder receives those exact source snapshot values.

The v1 writer rounded ordinary doubles, could emit an overflowing DBL_MAX token,
and lost signed zero through Python's parsing of `-0` as integer zero. V2 fixes
that transport loss deliberately. It does not change core canonical identities
or metadata storage. Exactness begins at the numeric values supplied by the
core snapshot; upstream storage behavior is outside this bridge.

The emission view refuses nonnumeric/nonfinite non-NULL continuous elements.
The core constructor already refuses infinity and converts its missing values
(including NaN) into positional NULL. The Python decoder still rejects bool/text
and still refuses missing covariates before training; it never silently fills
or drops them. Other latent private small-control JSON formatting is unchanged.
No training algorithm or GPU qualification is part of this transport repair.
