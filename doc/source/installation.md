# Installation

## Installing modelx-cython

To install modelx-cython, run the following command:

```console
$ pip install modelx-cython
```

If you are on Anaconda, install it from conda-forge instead:

```console
$ conda install -c conda-forge modelx-cython
```

Installing the package makes the {doc}`mx2cy <cli>` command available as an
executable script.

## Requirements

modelx-cython requires Python 3.10 or newer, and depends on the following
packages, which are installed automatically when you install modelx-cython
with `pip` or `conda`:

* [modelx](https://github.com/fumitoh/modelx) v0.34.0+ — for exporting
  models to pure-Python packages.  `mx2cy` translates only packages that
  modelx v0.34.0 or later exported, so a package exported by an earlier
  modelx has to be exported again.  From v0.33.0 modelx declares
  `__slots__` on the exported Space classes by default; modelx-cython
  translates either style, but with modelx-cython v0.0.9 or older the
  model must be exported with `export(path, use_slots=False)`.  A model
  exported with `locked_spaces` (modelx v0.33.0+, see
  {doc}`freethreading`) needs modelx-cython v0.1.0 or later, and one
  exported with `use_item_cap` (modelx v0.34.0+, see {doc}`itemcap`) needs
  a modelx-cython later than v0.1.0.
* [Cython](https://cython.org/) v3.2.0+ — for compiling the translated
  models; the generated build script sets the `freethreading_compatible`
  directive, which older Cython versions do not know
* [setuptools](https://setuptools.pypa.io/) — for building the extension
  modules
* [libcst](https://libcst.readthedocs.io/) — for parsing and transforming
  the model source code
* [MonkeyType](https://monkeytype.readthedocs.io/) — for tracing runtime
  types
* [NumPy](https://numpy.org/) — for handling array-valued cells

## C compiler

Compiling the translated model requires a C compiler that Python's build
tool chain can find:

* **Windows**: Microsoft Visual C++ (install
  [Build Tools for Visual Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/)).
  Run `mx2cy` from a command prompt where the MSVC environment is set up
  (for example, a *Developer Command Prompt*), or let setuptools locate the
  compiler automatically.
* **Linux**: gcc (for example, `sudo apt install build-essential` on
  Debian/Ubuntu)
* **macOS**: clang (install the Xcode command-line tools with
  `xcode-select --install`)

If you only want to translate a model without compiling it, pass
`--translate-only` to `mx2cy`; no C compiler is needed in that case.
