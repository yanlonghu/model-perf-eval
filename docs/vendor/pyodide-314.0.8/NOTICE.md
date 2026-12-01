# Pyodide browser runtime 314.0.8

The site serves five files from the official [Pyodide npm distribution](https://www.npmjs.com/package/pyodide/v/314.0.8). Their bytes are identical to the files in the [published tarball](https://registry.npmjs.org/pyodide/-/pyodide-314.0.8.tgz). The upstream source, including the patches for CPython, is available at [Pyodide commit f37a185](https://github.com/pyodide/pyodide/tree/f37a18559ae11c5f371beb1c9462a13a663fc461). The npm tarball's SHA-512 integrity value is `sha512-74Wq1kXOC+CCEzAfxuRAO701nAcCMLjf8NrwvWpu8S41dVMXwXmLQ05dYB+F4e46AdnGo0oq7YHSVUpHsoarLQ==`. [SHA256SUMS](SHA256SUMS) lists the individual file digests.

The [build configuration](https://github.com/pyodide/pyodide/blob/314.0.8/Makefile.envs) pins CPython 3.14.2 and Emscripten 5.0.3. Other native libraries and their revisions are listed in the [CPython build recipe](https://github.com/pyodide/pyodide/blob/314.0.8/cpython/Makefile). The package catalog in the Pyodide lockfile describes optional packages. This directory contains the runtime and standard library only.

| Component | Upstream source and license documents |
| --- | --- |
| Pyodide | [Source](https://github.com/pyodide/pyodide/tree/314.0.8) · [Mozilla Public License 2.0](licenses/Pyodide-MPL-2.0.txt) |
| CPython and standard library | [Source](https://github.com/python/cpython/tree/v3.14.2) · [Python licenses](licenses/Python-LICENSE.txt) · [CPython notices for incorporated code](licenses/Python-third-party-notices.rst) |
| Pyodide stackframe and error-stack-parser code | [Source](https://github.com/pyodide/pyodide/tree/314.0.8/src/js/vendor/stackframe) · [MIT license](licenses/Stackframe-MIT.txt) |
| Emscripten, musl and LLVM runtime | [Toolchain source](https://github.com/emscripten-core/emscripten/tree/5.0.3) · [Emscripten licenses](licenses/Emscripten-LICENSE.txt) · [musl copyright](licenses/musl-COPYRIGHT.txt) · [LLVM license and exceptions](licenses/LLVM-runtime-LICENSE.txt) |
| Hiwire and libffi | [Hiwire source](https://github.com/pyodide/hiwire/tree/6a1e67280a15d929ebeceee54a6358c9c8d5f697) · [MPL 2.0](licenses/libhiwire-LICENSE.txt) · [libffi source](https://github.com/libffi/libffi/tree/f08493d249d2067c8b3207ba46693dd858f95db3) · [libffi license](licenses/libffi-LICENSE.txt) |
| Hash primitives in CPython | [HACL* source in CPython](https://github.com/python/cpython/tree/v3.14.2/Modules/_hacl) · [MIT notice](licenses/HACL-MIT.txt) |
| Compression libraries | [zlib 1.3.1](https://github.com/madler/zlib/tree/v1.3.1) · [zlib license](licenses/zlib-LICENSE.txt) · [XZ Utils 5.2.2](https://github.com/tukaani-project/xz/tree/v5.2.2) · [liblzma terms](licenses/liblzma-COPYING.txt) · [Zstandard 1.5.7](https://github.com/python/cpython-source-deps/tree/zstd-1.5.7) · [BSD license](licenses/zstd-BSD.txt) |
| SQLite | [Version 3.39.0](https://www.sqlite.org/releaselog/3_39_0.html) · [Public domain dedication](https://www.sqlite.org/copyright.html) |
