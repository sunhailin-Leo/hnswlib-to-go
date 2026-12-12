# Vendored hnswlib headers

The C++ headers in `hnswlib/` and the accompanying `LICENSE` are unmodified
files from [nmslib/hnswlib v0.9.0](https://github.com/nmslib/hnswlib/releases/tag/v0.9.0),
commit `d9b3608c83d83b46c96e25088cb1d729b29dcfe9`.
They are tracked so Go module archives contain the headers used by CGO.

When updating, replace the headers and license together with the unmodified
files from the new pinned release and update the tag and commit above.
