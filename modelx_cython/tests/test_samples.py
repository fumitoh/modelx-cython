import logging
import re
import sys
import os
import inspect
import subprocess
import pathlib
import shutil
import pytest


@pytest.fixture
def sample_dir(tmp_path_factory, request):
    sample = request.param
    dst = tmp_path_factory.mktemp("temp") / "samples" / sample
    shutil.copytree(pathlib.Path(__file__).parent / "samples" / sample, dst)
    return dst


@pytest.mark.parametrize("sample_dir, model", [["basicterm_s", "BasicTerm_S"],
                                               ["basicterm_sc", "BasicTerm_SC"]], indirect=["sample_dir"])
@pytest.mark.parametrize("target", ["mx2cy", pytest.param("main", marks=pytest.mark.skip(reason="Skipping 'main' target"))])
def test_mx2cy_with_lifelib(sample_dir, target, model):
    import lifelib
    import modelx as mx

    work_dir = sample_dir # / "basicterm_s"
    lifelib.create('basiclife', work_dir / 'basiclife')
    mx.read_model(work_dir / 'basiclife' / model).export(work_dir / (model + '_nomx'))

    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_dir) + os.pathsep + env.get("PYTHONPATH", "")

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
         "--spec", str(work_dir / "spec.py"),
         "--sample", str(work_dir / "sample.py")]

    if target == "mx2cy":
        assert subprocess.run(argv, env=env).returncode == 0
    elif target == "main":
        from modelx_cython.cli import main
        assert main(argv[1:], sys.stdout, sys.stderr) == 0

    if model == "BasicTerm_S":
        # the usage classifier detects disc_factors' whole-array consumers
        # without a spec override
        pxd = (work_dir / (model + "_nomx_cy") / "_mx_classes.pxd").read_text()
        assert "cdef object _v_disc_factors\n" in pxd

    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")],
        env=env
    ).returncode == 0

    result = subprocess.run(
        [sys.executable, str(work_dir / "benchmark.py")],
        env=env,
        capture_output=True,
        text=True
    )
    print(result.stdout.strip())
    assert result.returncode == 0


def generate_nomx(work_dir: pathlib.Path, model: str):
    import modelx as mx
    mx.read_model(work_dir / model).export(work_dir / (model + '_nomx'))
    del mx.get_models()[model]


def export_has_use_slots():
    """Whether modelx is new enough to export ``__slots__`` (v0.33.0)"""
    import modelx as mx
    return "use_slots" in inspect.signature(mx.core.model.Model.export).parameters


def export_has_locked_spaces():
    """Whether modelx is new enough to export locked Spaces (v0.33.0)"""
    import modelx as mx
    return "locked_spaces" in inspect.signature(
        mx.core.model.Model.export).parameters


def export_has_item_cap():
    """Whether modelx is new enough to export the cap code

    ``Model.export`` has the option ``use_item_cap`` from modelx v0.34.0.
    """
    from modelx.core.model import Model
    return "use_item_cap" in inspect.signature(Model.export).parameters


def get_env(work_dir: pathlib.Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_dir) + os.pathsep + env.get("PYTHONPATH", "")
    return env


@pytest.mark.parametrize("sample_dir, model", [["ref_space", "RefSpace"],
                                               ["nested_params", "NestedParams"],
                                               ["duplicated_params", "DuplicatedParams"]],
                         indirect=["sample_dir"])
@pytest.mark.parametrize("target", ["mx2cy", pytest.param("main", marks=pytest.mark.skip(reason="Skipping 'main' target"))])
def test_mx2cy_with_ref_space(sample_dir, target, model):

    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--spec", str(work_dir / "spec.py"),
            "--sample", str(work_dir / "sample.py")]

    if target == "mx2cy":
        assert subprocess.run(argv, env=env).returncode == 0
    elif target == "main":
        from modelx_cython.cli import main
        assert main(argv[1:], sys.stdout, sys.stderr) == 0

    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")],
        env=env
    ).returncode == 0


@pytest.mark.parametrize("sample_dir, model", [["ref_space", "RefSpace"]],
                         indirect=["sample_dir"])
def test_translate_is_same_for_both_export_styles(sample_dir, model):
    """Refs are traced off __slots__ as well as off __dict__

    modelx v0.33.0 declares __slots__ on the exported Space classes by
    default, and a slotted instance has no __dict__ to read the refs
    from.  Either export must translate to the same Cython source, and
    the __slots__ tuple must not survive into the cdef class, where it
    would name members that are no longer reachable by getattr.
    """
    import modelx as mx

    if not export_has_use_slots():
        pytest.skip("modelx export() has no use_slots parameter")

    work_dir = sample_dir
    env = get_env(work_dir)
    exported = work_dir / (model + "_nomx")
    translated = work_dir / (model + "_nomx_cy")
    sources = {}

    # Export twice from one model object rather than calling
    # generate_nomx twice: modelx writes the id() of its IOSpec objects
    # into the export, and a second read_model gives different ids.
    model_obj = mx.read_model(work_dir / model)
    try:
        for use_slots in (True, False):
            model_obj.export(exported, use_slots=use_slots)

            assert ("__slots__" in (exported / "_mx_classes.py").read_text(
                encoding="utf-8")) is use_slots

            assert subprocess.run(
                [sys.executable, "-m", "modelx_cython", str(exported),
                 "--spec", str(work_dir / "spec.py"),
                 "--sample", str(work_dir / "sample.py"),
                 "--translate-only"], env=env).returncode == 0

            sources[use_slots] = {
                path.relative_to(translated).as_posix():
                    path.read_text(encoding="utf-8")
                for path in sorted(translated.rglob("_mx_classes.py"))
            }
            shutil.rmtree(exported)
            shutil.rmtree(translated)
    finally:
        del mx.get_models()[model]

    assert not any("__slots__" in src for src in sources[True].values())
    assert sources[True] == sources[False]

    # the refs the exported __slots__ used to hide are declared instead
    top = sources[True]["_mx_classes.py"]
    assert "    bar: _c_Bar\n" in top
    assert "    i: _mx_cy.longlong\n" in top


@pytest.mark.parametrize("sample_dir", ["locked_spaces"], indirect=True)
def test_locked_spaces(sample_dir):
    """A model exported with ``locked_spaces`` compiles and runs from threads.

    The locked classes keep the double-checked locking of the export: the
    ``_has_`` flags go through the atomic accessors of ``_mx_sys.pxd``,
    dict caches are created in ``__init__``, and the unlocked export of
    the same model translates without any of it.
    """
    if not export_has_locked_spaces():
        pytest.skip("modelx export() has no locked_spaces parameter")

    work_dir = sample_dir
    env = get_env(work_dir)
    assert subprocess.run(
        [sys.executable, str(work_dir / "build_model.py")], env=env
    ).returncode == 0

    for pkg, sample in (("LockedSpaces_nomx", "sample.py"),
                        ("LockedSpacesU_nomx", "sample_unlocked.py")):
        assert subprocess.run(
            [sys.executable, "-m", "modelx_cython", str(work_dir / pkg),
             "--spec", str(work_dir / "spec.py"),
             "--sample", str(work_dir / sample),
             "--translate-only"], env=env).returncode == 0

    locked = work_dir / "LockedSpaces_nomx_cy"
    unlocked = work_dir / "LockedSpacesU_nomx_cy"

    top = (locked / "_mx_classes.py").read_text(encoding="utf-8")
    data = top.split("class _c_Data")[1].split("\nclass ")[0]
    proj = top.split("class _c_Projection")[1].split("\nclass ")[0]
    table = top.split("class _c_Table")[1].split("\nclass ")[0]
    child = (locked / "_m_Table" / "_mx_classes.py").read_text(encoding="utf-8")

    # locked classes: atomic flag accessors on the fast path, the model
    # lock on the miss path, and the value stored before the flag
    for src, name in [(data, "scale"), (data, "table_arr"),
                      (table, "key_weight"), (child, "child_val")]:
        body = src.split(f"def {name}(_self)")[1].split("\n    def ")[0]
        assert f"_mx_sys._mx_load_flag(_mx_cy.address(_self._has_{name}))" in body
        assert "with _self._mx_lock:" in body
        assert body.index(f"_self._v_{name} = _mx_val") < body.index(
            f"_mx_sys._mx_store_flag(_mx_cy.address(_self._has_{name}), True)")
    for src, name in [(data, "rate"), (table, "rec")]:
        body = src.split(f"def {name}(_self")[1].split("\n    def ")[0]
        assert f"_mx_load_flag(_mx_cy.address(_self._has_{name}[" in body
        assert "with _self._mx_lock:" in body
    # a dict-cached cells keeps the exported body and its dict in __init__
    assert "_self._v_lookup = {}" in data.split("def _mx_assign_refs")[0]
    assert "if _self._v_lookup is None" not in data
    assert "if name in _self._v_lookup:" in data
    assert "_self._mx_lock = _self._model._mx_lock" in data
    # __call__ keeps the exported body
    assert "_mx_root = _self._mx_itemspaces.get(_mx_key)" in table

    # the per-thread Space is untouched
    assert "_mx_lock" not in proj
    assert "if _self._v_pv is None:" not in proj      # arrayable, no dict
    # the unlocked export carries no lock at all
    for path in unlocked.rglob("*.py*"):
        if path.name != "_mx_sys.pxd":
            assert "_mx_lock" not in path.read_text(encoding="utf-8"), path
    assert 'compiler_directives={"freethreading_compatible": True}' in (
        work_dir / "setup.py").read_text(encoding="utf-8")

    # compile the locked model and run it from eight threads
    assert subprocess.run(
        [sys.executable, "-m", "modelx_cython", str(work_dir / "LockedSpaces_nomx"),
         "--spec", str(work_dir / "spec.py"),
         "--sample", str(work_dir / "sample.py")], env=env).returncode == 0
    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")], env=env
    ).returncode == 0


@pytest.mark.parametrize("sample_dir", ["item_cap"], indirect=True)
def test_item_cap(sample_dir):
    """A model exported with the cap code compiles, and runs as exported.

    ``assert_cy.py`` runs the compiled model and the exported one through
    the same steps: without a cap and under caps, the ordering check, the
    handles, an ItemSpace in use, a key that is a string, and eight
    threads.  ``T[i]`` of the model has child Spaces, two levels deep and
    one of them locked: the steps on it read every Space of the tree
    through handles.  ``test_item_cap.py`` has what the translation of
    such a model looks like.
    """
    if not export_has_item_cap():
        pytest.skip("Model.export of modelx has no use_item_cap parameter")

    work_dir = sample_dir
    env = get_env(work_dir)
    assert subprocess.run(
        [sys.executable, str(work_dir / "build_model.py")], env=env
    ).returncode == 0

    def mx2cy(sample, *options):
        return subprocess.run(
            [sys.executable, "-m", "modelx_cython",
             str(work_dir / "ItemCap_nomx"),
             "--spec", str(work_dir / "spec.py"),
             "--sample", str(work_dir / sample), *options], env=env).returncode

    # a sample that sets caps gives the same translation: mx2cy keeps the
    # one before as ItemCap_nomx_cy_BAK1
    assert mx2cy("sample_capped.py", "--translate-only") == 0
    assert mx2cy("sample.py", "--translate-only") == 0
    new, old = work_dir / "ItemCap_nomx_cy", work_dir / "ItemCap_nomx_cy_BAK1"
    modules = ("", "_m_Box/", "_m_Box/_m_Item/", "_m_L/", "_m_T/",
               "_m_T/_m_A/")
    assert sorted(
        path.parent.relative_to(new).as_posix().rstrip(".") + "/"
        for path in new.rglob("_mx_classes.py")) == sorted(
        module or "/" for module in modules)
    for module in modules:
        for name in ("_mx_classes.py", "_mx_classes.pxd"):
            assert (new / (module + name)).read_text(encoding="utf-8") == (
                old / (module + name)).read_text(encoding="utf-8"), name

    def pxd_of(module):
        return (new / module / "_mx_classes.pxd").read_text(encoding="utf-8")

    top, box = pxd_of(""), pxd_of("_m_Box")
    capped = {"_c_P": top, "_c_Q": top, "_c_Empty": top, "_c_S": top,
              "_c_T": top, "_c_Item": box}
    for cls, pxd in capped.items():
        decl = pxd.split("cdef class %s(" % cls)[1].split("\ncdef class ")[0]
        assert "    cdef readonly long long _mx_cap\n" in decl, cls
        # the class of its handles, with the object typed
        assert ("cdef class %s:\n\n    cdef readonly %s _mx_root\n" % (
            cls.replace("_c_", "_h_"), cls)) in pxd, cls
    # a locked space, and one without parameters, have no cap code
    for cls in ("_c_L", "_c_Data", "_c_Box"):
        decl = top.split("cdef class %s(" % cls)[1].split("\ncdef class ")[0]
        assert "_mx_cap" not in decl, cls
        assert "cdef class %s:" % cls.replace("_c_", "_h_") not in top, cls

    # a space below a capped space has no cap of its own.  It is cleared
    # with its ItemSpace by a C method, and has a class of handles, whose
    # fields have the classes above for their types
    below = {"_c_A": ("_m_T", "._mx_classes._h_T", "._mx_classes._c_T"),
             "_c_C": ("_m_T", "._mx_classes._h_T", "._mx_classes._c_T"),
             "_c_E": ("_m_T", "._mx_classes._h_T", "._mx_classes._c_T"),
             "_c_B": ("_m_T/_m_A", "._m_T._mx_classes._h_A",
                      "._mx_classes._c_T"),
             "_c_Part": ("_m_Box/_m_Item", "._m_Box._mx_classes._h_Item",
                         "._m_Box._mx_classes._c_Item")}
    for cls, (module, up, root) in below.items():
        pxd = pxd_of(module)
        decl = pxd.split("cdef class %s(" % cls)[1].split("\ncdef class ")[0]
        assert "_mx_cap" not in decl and "_mx_gen" not in decl, cls
        assert "    cpdef _mx_clear(%s _self)\n" % cls in decl, cls
        assert ("cdef class %s:\n\n"
                "    cdef ItemCap_nomx_cy%s _mx_up\n"
                "    cdef readonly %s _mx_space\n"
                "    cdef readonly ItemCap_nomx_cy%s _mx_root\n"
                "    cdef long long _mx_gen\n" % (
                    cls.replace("_c_", "_h_"), up, cls, root)) in pxd, cls
    # the child space of a locked space is as it is without the cap code
    assert "_mx_clear" not in pxd_of("_m_L") and "_h_" not in pxd_of("_m_L")

    # compile, and run it against the exported model
    assert mx2cy("sample.py") == 0
    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")], env=env
    ).returncode == 0


@pytest.mark.parametrize("sample_dir", ["basicterm_sc"], indirect=True)
def test_basicterm_sc_item_cap(sample_dir):
    """lifelib's BasicTerm_SC under caps of 1 and 10, compiled.

    ``Projection`` is its one parameterized space, with a model point for
    each ItemSpace.  Without a cap the compiled model keeps an object for
    every model point; under a cap it reuses 1 or 10, and gives the values
    that the exported model gives without one.
    """
    lifelib = pytest.importorskip("lifelib")
    import modelx as mx

    if not export_has_item_cap():
        pytest.skip("Model.export of modelx has no use_item_cap parameter")

    work_dir = sample_dir
    lifelib.create('basiclife', work_dir / 'basiclife')
    model = mx.read_model(work_dir / 'basiclife' / 'BasicTerm_SC')
    model.export(work_dir / 'BasicTerm_SC_nomx', use_item_cap=True)
    model.close()

    env = get_env(work_dir)
    assert subprocess.run(
        [sys.executable, "-m", "modelx_cython",
         str(work_dir / "BasicTerm_SC_nomx"),
         "--spec", str(work_dir / "spec.py"),
         "--sample", str(work_dir / "sample.py")], env=env).returncode == 0
    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cap.py")], env=env
    ).returncode == 0


@pytest.mark.parametrize("sample_dir, model", [["no_spec", "NoSpec"]],
                         indirect=["sample_dir"])
@pytest.mark.parametrize("target", ["mx2cy", pytest.param("main", marks=pytest.mark.skip(reason="Skipping 'main' target"))])
@pytest.mark.parametrize("no_spec", [True, False])
def test_no_spec(sample_dir, target, model, no_spec):

    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py")]

    if no_spec:
        argv.append("--no-spec")

    if target == "mx2cy":
        assert subprocess.run(argv, env=env).returncode == int(not no_spec)
    elif target == "main":
        from modelx_cython.cli import main
        if no_spec:
            assert main(argv[1:], sys.stdout, sys.stderr) == int(not no_spec)
        else:
            with pytest.raises(FileNotFoundError):
                main(argv[1:], sys.stdout, sys.stderr)

    if no_spec:
        assert subprocess.run(
            [sys.executable, str(work_dir / "assert_cy.py")],
            env=env
        ).returncode == 0


@pytest.mark.parametrize("sample_dir, model", [["varying_types_of_args", "VaryingArgTypes"]],
                         indirect=["sample_dir"])
def test_varying_arg_types(sample_dir, model, caplog):
    """int and float numbers are given to the same arg"""
    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py"),
            "--no-spec"]

    assert (result := subprocess.run(argv + ['--log-level', 'INFO'], env=env, capture_output=True, text=True)).returncode == 0
    assert "varying types given to argument 'i' in VaryingArgTypes_nomx._mx_classes._c_Space1._f_foo: int 1, float 2.0" in result.stderr
    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")],
        env=env
    ).returncode == 0


@pytest.mark.parametrize("sample_dir, model", [["varying_integral_types_of_args", "VaryingIntegralArgTypes"]],
                         indirect=["sample_dir"])
def test_varying_integral_arg_types(sample_dir, model):
    """int and np.int64 numbers are passed to the same arg"""
    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py"),
            "--no-spec"]

    assert subprocess.run(argv, env=env).returncode == 0
    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")],
        env=env
    ).returncode == 0

    assert "cdef long long[3] _v_foo" in (work_dir / (model + "_nomx_cy") / "_mx_classes.pxd").read_text()


@pytest.mark.parametrize("sample_dir, model, spec", [["deep_recursion", "DeepRecursion", ""],
                                               ["index_range", "IndexRange", "--no-spec"]],
                         indirect=["sample_dir"])
def test_deep_recursion_and_index_range(sample_dir, model, spec):
    """int and np.int64 numbers are passed to the same arg"""
    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py")]

    if spec:
        argv.append(spec)

    assert subprocess.run(argv, env=env, cwd=work_dir).returncode == 0
    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")],
        env=env,
        capture_output=True,
        text=True
    ).returncode == 0


@pytest.mark.parametrize("sample_dir, model", [["various_types", "VariousTypes"]],
                         indirect=["sample_dir"])
@pytest.mark.parametrize("sample, assertion", [['sample.py', 'assert_cy.py'],
                                               ['no_sample.py', 'assert_cy_no_sample.py']])
def test_various_types(sample_dir, model, sample, assertion):
    """int and np.int64 numbers are passed to the same arg"""
    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / sample),
            "--no-spec"]

    assert subprocess.run(argv, env=env, cwd=work_dir).returncode == 0
    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")],
        env=env,
        capture_output=True,
        text=True
    ).returncode == 0


@pytest.mark.parametrize("sample_dir, model", [["fractional_power", "FractionalPower"]],
                         indirect=["sample_dir"])
def test_fractional_power(sample_dir, model):
    """``x ** (1/12)`` on a typed double compiles to a real ``pow``

    Cython lets ``**`` return a complex number, because a negative base
    raised to a fractional exponent has one, so unless the power is
    assigned straight to a C floating type it is evaluated on
    ``double complex`` and narrowed back with ``__Pyx_SoftComplexToDouble``.
    That is slower than a ``pow`` call, and where the result is compared,
    as in ``max((1 + ann_rate(t)) ** (1 / 12) - 1, guar_rate())``, it does
    not compile at all: "complex types are unordered".  Those two powers
    have a provably floating exponent, so
    :mod:`~modelx_cython.powers` rewrites them to ``_mx_sys._mx_pow``;
    ``int_pow`` is ``2 ** -t``, whose operands are both C integers, so it
    must be left alone and keep Python's value (``assert_cy.py`` checks
    that).
    """
    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py"),
            "--no-spec"]

    # without the rewrite this fails: "complex types are unordered"
    assert subprocess.run(argv, env=env, cwd=work_dir).returncode == 0

    # mth_rate and mth_q are typed double, which is what sends Cython down
    # the complex path in the first place, and int_pow's operands are both
    # C integers, which is what makes it integral arithmetic
    pxd = (work_dir / (model + "_nomx_cy") / "_mx_classes.pxd").read_text()
    assert "cdef double[11] _v_mth_rate\n" in pxd
    assert "cdef double[11] _v_mth_q\n" in pxd
    assert "cdef double _f_int_pow(_c_Space1 _self, long long t)\n" in pxd

    # only the two floating-exponent powers are rewritten
    src = (work_dir / (model + "_nomx_cy") / "_mx_classes.py").read_text(
        encoding="utf-8")
    assert "_mx_sys._mx_pow((1 + _self.ann_rate(t)), (1 / 12))" in src
    assert "_mx_sys._mx_pow((1 - _self.ann_q(t)), (1 / 12))" in src
    assert "return 2 ** -t" in src
    # uncached_rate has no _f_ method, so its public method carries the
    # formula and goes through the transformer's other rewrite site
    assert "def uncached_rate(" in src
    assert src.count("_mx_sys._mx_pow(") == 3

    # mth_q is not compared, so it would cythonize either way, but only
    # after the rewrite does it come out as a plain pow() on doubles
    c_src = (work_dir / (model + "_nomx_cy") / "_mx_classes.c").read_text(
        encoding="utf-8")
    assert "__Pyx_c_pow_double" not in c_src
    assert "__Pyx_SoftComplexToDouble" not in c_src

    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")], env=env
    ).returncode == 0


@pytest.mark.parametrize("sample_dir, model", [["array_usage", "ArrayUsage"]],
                         indirect=["sample_dir"])
def test_array_usage(sample_dir, model):
    """Memoryview return types are kept only for element-access-only cells"""
    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py"),
            "--no-spec"]

    assert subprocess.run(argv, env=env, cwd=work_dir).returncode == 0

    pxd = (work_dir / (model + "_nomx_cy") / "_mx_classes.pxd").read_text()

    # element-access-only consumers keep the memoryview
    assert "cdef const double[:] _v_arr_elem\n" in pxd
    assert "cdef const double[:, :] _v_arr2d\n" in pxd
    assert "cdef const double[:] _v_arr_cross_elem\n" in pxd
    assert "cpdef const double[:] arr_elem(_c_Data _self)\n" in pxd

    # whole-array consumers fall back to object
    assert "cdef object _v_arr_whole\n" in pxd
    assert "cdef object _v_arr_sliced\n" in pxd
    assert "cdef object _v_arr_cross_whole\n" in pxd
    assert "cpdef object arr_whole(_c_Data _self)\n" in pxd

    # no model-internal uses: the memoryview is kept (policy)
    assert "cdef const double[:] _v_arr_external\n" in pxd

    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")],
        env=env
    ).returncode == 0

    # spec return_type "memoryview" overrides the classifier
    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py"),
            "--spec", str(work_dir / "spec_force_mv.py"),
            "--translate-only"]

    assert subprocess.run(argv, env=env, cwd=work_dir).returncode == 0
    pxd = (work_dir / (model + "_nomx_cy") / "_mx_classes.pxd").read_text()
    assert "cdef const double[:] _v_arr_whole\n" in pxd

    # "memoryview" on a cells not returning a real-valued array is an error
    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py"),
            "--spec", str(work_dir / "spec_bad_mv.py"),
            "--translate-only"]

    result = subprocess.run(argv, env=env, cwd=work_dir,
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "requires a real-valued numpy array return" in result.stderr


@pytest.mark.parametrize("sample_dir, model", [["array_size", "ArraySize"]],
                         indirect=["sample_dir"])
@pytest.mark.parametrize("spec", [["--no-spec"], ["--spec", "spec_large.py"], ["--spec", "spec_small.py"]])
def test_array_size(sample_dir, model, spec):
    """int and np.int64 numbers are passed to the same arg"""
    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            # "--sample", str(work_dir / "sample.py"),
            "--log-level", "INFO"]
    argv += spec

    assert (result:= subprocess.run(argv, env=env, cwd=work_dir,  capture_output=True, text=True)).returncode == 0

    if spec[-1] == "spec_small.py":
        assert "INFO:modelx_cython.builder:Specified max size of 6 for cells parameter i in _c_Space1 is replaced by 11 from ArraySize_nomx_cy._mx_classes._c_Space1._f_foo" in result.stderr
        assert "INFO:modelx_cython.builder:Specified max size of 3 for cells parameter i in _c_Space1 is replaced by 6 from ArraySize_nomx_cy._mx_classes._c_Space1._f_bar" in result.stderr
        assert "INFO:modelx_cython.builder:Specified max size of 6 for cells parameter j in _c_Space1 is replaced by 11 from ArraySize_nomx_cy._mx_classes._c_Space1._f_bar" in result.stderr

    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")],
        env=env,
        capture_output=True,
        text=True
    ).returncode == 0


@pytest.mark.parametrize("sample_dir, model", [["size_spec_change", "SizeSpecChange"]],
                         indirect=["sample_dir"])
@pytest.mark.parametrize("spec", ["spec_old.py", "spec_new.py"])
def test_size_spec_change(sample_dir, model, spec):
    """Array sizes follow the parameter sizes given in the spec file

    ``spec_old.py`` uses the deprecated ``cells_params``/``size`` keys and
    ``spec_new.py`` the current ``cells_param_size`` key, and the two specify
    different sizes. Both forms are honoured, so only the larger sizes in
    ``spec_new.py`` admit the parameter values in ``assert_cy_new.py``.
    """
    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py"),
            "--spec", str(work_dir / spec)]

    assert (result := subprocess.run(argv, env=env, capture_output=True, text=True)).returncode == 0
    assert subprocess.run([sys.executable, str(work_dir / "assert_cy_old.py")], env=env).returncode == 0
    assert subprocess.run([sys.executable, str(work_dir / "assert_cy_new.py")], env=env
                          ).returncode == (1 if spec == 'spec_old.py' else 0)

def run_text(argv, env, **kwargs):
    """subprocess.run capturing text output, decoded as UTF-8 whatever
    the locale's encoding: a decoding error in the reader thread would
    leave the captured output empty."""
    return subprocess.run(argv, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", **kwargs)


@pytest.mark.parametrize("sample_dir, model", [["uncached_cells", "UncachedCells"]],
                         indirect=["sample_dir"])
def test_uncached_cells(sample_dir, model):
    """Uncached cells are traced and typed like cached ones

    An uncached cells has no ``_f_`` formula method: its public method is
    the formula itself.  It is traced through that method, so it gets a
    typed ``cpdef`` (without any cache) that compiled callers call at the
    C level with C arguments.  The existing rules apply to it unchanged:
    a cells called with keyword arguments or whose body has a closure
    stays a Python method, an untraced one is ``object``, and arguments
    of mixed integral and float types are ``object``.

    Typing must not break what compiled before: a parameter whose
    default is not of its traced type, or that the formula binds to a
    value not provably of it, is ``object`` (for a cached cells, in its
    ``_f_`` formula only), and a real array that only callers outside
    the model use is returned as the array.
    """
    generate_nomx(work_dir := sample_dir, model)
    env = get_env(work_dir)

    argv = [sys.executable, "-m", "modelx_cython", str(work_dir / (model + "_nomx")),
            "--sample", str(work_dir / "sample.py"),
            "--no-spec", "--log-level", "INFO"]

    result = run_text(argv, env, cwd=work_dir)
    assert result.returncode == 0, result.stderr
    assert (
        "varying types given to argument 'x' in "
        "UncachedCells_nomx._mx_classes._c_Space1.mixed: int 1, float 2.5"
        ) in result.stderr
    assert ("UncachedCells_nomx_cy._mx_classes._c_Space1.kw_called stays a "
            "Python method") in result.stderr

    pxd = (work_dir / (model + "_nomx_cy") / "_mx_classes.pxd").read_text()
    for decl in [
        "cpdef double scale(_c_Space1 _self, double x)",
        "cpdef long long step(_c_Space1 _self, long long t)",
        "cpdef bint positive(_c_Space1 _self, long long x)",
        "cpdef str label(_c_Space1 _self, long long i)",
        "cpdef double total(_c_Space1 _self, long long t)",
        "cpdef double no_arg(_c_Space1 _self)",
        "cpdef long long with_default(_c_Space1 _self, long long t, long long k=*)",
        # untraced, and an int/float argument mix
        "cpdef object never_called(_c_Space1 _self, object x)",
        "cpdef double mixed(_c_Space1 _self, object x)",
        # a real array used only through element access
        "cpdef const double[:] arr(_c_Space1 _self, long long n)",
        # a real array used only outside the model: the array itself
        "cpdef object arr_ext(_c_Space1 _self, long long n)",
        # a default that does not fit the traced type: object
        "cpdef double dflt_none(_c_Space1 _self, double x, object y=*)",
        "cpdef long long dflt_float(_c_Space1 _self, long long x, object k=*)",
        "cdef long long _f_c_dflt(_c_Space1 _self, long long t, object k=*)",
        "cpdef long long c_dflt(_c_Space1 _self, long long t, object k=*)",
        "cdef dict _v_c_dflt",
        # a parameter bound to a value not provably of its type: object
        "cpdef double rebind_div(_c_Space1 _self, object rate)",
        "cpdef long long rebind_max(_c_Space1 _self, object t)",
        # ... in the formula only, for a cached cells, whose cache keeps
        # its C array
        "cdef double _f_c_rebind(_c_Space1 _self, object t)",
        "cpdef double c_rebind(_c_Space1 _self, long long t)",
        # bound to values of its type: typed
        "cpdef long long rebind_int(_c_Space1 _self, long long t)",
        "cdef double _f_c_rebind_ok(_c_Space1 _self, long long t)",
    ]:
        assert decl + "\n" in pxd, decl
    assert re.search(r"cdef double\[\d+\] _v_c_rebind\n", pxd)
    cls = "UncachedCells_nomx_cy._mx_classes._c_Space1"
    for msg in [
        f"parameter 'k' of {cls}.dflt_float is typed object rather than "
        "long long: its default value 0.5 is not a long long literal",
        f"parameter 'rate' of {cls}.rebind_div is typed object rather than "
        "long long: the formula binds it to rate / 100, which is not "
        "provably a long long",
        f"parameter 't' of {cls}._f_c_rebind is typed object in the formula "
        "rather than long long",
    ]:
        assert msg in result.stderr, msg
    # no cache, no formula method for an uncached cells
    for name in ["scale", "step", "total", "kw_called", "gen_sum"]:
        assert f"_v_{name}" not in pxd and f"_f_{name}" not in pxd
    # kw_called is called with a keyword, and gen_sum has a closure
    assert " kw_called(" not in pxd and " gen_sum(" not in pxd

    src = (work_dir / (model + "_nomx_cy") / "_mx_classes.py").read_text(
        encoding="utf-8")
    assert ("    @_mx_cy.ccall\n"
            "    def scale(_self, x: _mx_cy.double) -> _mx_cy.double:\n"
            "        return x * 2.0\n") in src
    assert "    def kw_called(_self, x: _mx_cy.longlong) -> _mx_cy.longlong:\n" in src

    # compiled callers call the uncached cells through the vtable, with C
    # arguments, rather than through a Python attribute lookup
    c_src = (work_dir / (model + "_nomx_cy") / "_mx_classes.c").read_text(
        encoding="utf-8")
    for name in ["scale", "step", "total", "positive"]:
        assert re.search(rf"->{name}\(__pyx_v__self, ", c_src), name

    assert subprocess.run(
        [sys.executable, str(work_dir / "assert_cy.py")], env=env
    ).returncode == 0


VAL_PARAM_SAMPLE = '''\
from ValParam_nomx import mx_model as m

for s in (m.S, m.L):
    for i in range(1, 10):
        s.twice(i)
        s.prod(3, i)
        s.fib(i)
    s.tag("a")
    s.tag("<a>")
'''

VAL_PARAM_ASSERT = '''\
from ValParam_nomx_cy import mx_model
import ValParam_nomx_cy._mx_classes as classes

assert classes.__file__.endswith((".so", ".pyd")), classes.__file__

for s in (mx_model.S, mx_model.L):
    # each argument below equals an earlier result
    assert [s.twice(1), s.twice(2), s.twice(4)] == [2, 4, 8]
    assert [s.prod(3, 3), s.prod(3, 9)] == [9, 27]
    assert [s.fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]
    assert [s.tag("a"), s.tag("<a>")] == ["<a>", "<<a>>"]
'''


def test_param_named_val(tmp_path):
    """A cells with a parameter named ``val`` is cached at its arguments

    The cache methods kept the result of the formula in a local variable
    named ``val`` before storing it, so with a parameter of that name the
    value was stored at the result, and a later call whose argument
    equalled an earlier result returned that result
    (fumitoh/modelx#298).  The variable is ``_mx_val`` now, in the methods
    that modelx-cython writes for the cells cached in arrays, in a plain
    space (``S``) and in a locked one (``L``), and in the body that it
    keeps from modelx for a cells cached in a dict (``tag``).
    """
    import modelx as mx

    model = "ValParam"
    m = mx.new_model(model)
    for space in ("S", "L"):
        s = m.new_space(space)
        s.new_cells("twice", formula="lambda val: 2 * val")
        s.new_cells("prod", formula="lambda t, val: t * val")
        s.new_cells("fib", formula=(
            "lambda val: val if val < 2 else fib(val - 1) + fib(val - 2)"))
        s.new_cells("tag", formula='lambda val: "<" + val + ">"')
    m.export(tmp_path / (model + "_nomx"), locked_spaces=["L"])
    m.close()
    (tmp_path / "sample.py").write_text(VAL_PARAM_SAMPLE)
    (tmp_path / "assert_cy.py").write_text(VAL_PARAM_ASSERT)
    env = get_env(tmp_path)

    result = run_text(
        [sys.executable, "-m", "modelx_cython", str(tmp_path / (model + "_nomx")),
         "--sample", str(tmp_path / "sample.py"), "--no-spec"],
        env, cwd=tmp_path)
    assert result.returncode == 0, result.stderr

    result = run_text([sys.executable, str(tmp_path / "assert_cy.py")], env)
    assert result.returncode == 0, result.stderr


FLAG_SIZE_SAMPLE = '''\
from FlagSize_nomx import mx_model as m

for s in (m.A, m.B, m.C, m.D):
    s.one()
    for t in range(3):
        s.vec(t)
'''

FLAG_SIZE_SPEC = '''\
{
    "spaces": {
        "A": {"cells_param_size": {"t": 1000}},
        "B": {"cells_param_size": {"t": 2000}},
        "C": {"cells_param_size": {"t": 1000}},
        "D": {"cells_param_size": {"t": 2000}}
    }
}
'''

FLAG_SIZE_ASSERT = '''\
from FlagSize_nomx_cy import mx_model
import FlagSize_nomx_cy._mx_classes as classes

assert classes.__file__.endswith((".so", ".pyd")), classes.__file__

A, B, C, D = (getattr(mx_model, name) for name in "ABCD")

# A and B differ only in the length of the array of vec, 1000 entries
# against 2000, and so do C and D, which are locked.  An entry is a value
# of 8 bytes and a flag of one byte.
assert type(B).__basicsize__ - type(A).__basicsize__ == 1000 * (8 + 1)
assert type(D).__basicsize__ - type(C).__basicsize__ == 1000 * (8 + 1)

for s, n in ((A, 1000), (B, 2000), (C, 1000), (D, 2000)):
    # a flag stands for its own entry only: asked for from the top, an
    # entry next to one that is filled is still calculated
    assert [s.vec(t) for t in (7, 6, 5, 4)] == [3.5, 3.0, 2.5, 2.0]
    assert [s.vec(t) for t in (8, 9, 10, 11)] == [4.0, 4.5, 5.0, 5.5]
    for _ in range(2):          # the second time from the cache
        assert sum(s.vec(t) for t in range(n)) == 0.25 * n * (n - 1)
        assert s.one() == 1.5
    try:
        s.vec(n)
    except IndexError:
        pass
    else:
        raise AssertionError("no IndexError past the end of the array")
'''


def test_flag_size(tmp_path):
    """A ``_has_`` flag takes one byte

    A cells cached in a C array has an array of flags of the same shape
    that says which values are filled.  The flags were C ``int``, so those
    of an array of ``double`` took half as much memory as the values.  They
    are ``unsigned char`` now.  The classes of two spaces that differ only
    in the length of one such array differ in size by nine bytes an entry,
    in a plain space (``A`` and ``B``) and in a locked one (``C`` and
    ``D``), whose flags go through the atomic accessors of ``_mx_sys.pxd``.
    """
    import modelx as mx

    model = "FlagSize"
    m = mx.new_model(model)
    for space in "ABCD":
        s = m.new_space(space)
        s.new_cells("one", formula="lambda: 1.5")
        s.new_cells("vec", formula="lambda t: 0.5 * t")
    m.export(tmp_path / (model + "_nomx"), locked_spaces=["C", "D"])
    m.close()
    (tmp_path / "sample.py").write_text(FLAG_SIZE_SAMPLE)
    (tmp_path / "spec.py").write_text(FLAG_SIZE_SPEC)
    (tmp_path / "assert_cy.py").write_text(FLAG_SIZE_ASSERT)
    env = get_env(tmp_path)

    result = run_text(
        [sys.executable, "-m", "modelx_cython", str(tmp_path / (model + "_nomx")),
         "--sample", str(tmp_path / "sample.py"),
         "--spec", str(tmp_path / "spec.py")],
        env, cwd=tmp_path)
    assert result.returncode == 0, result.stderr

    pxd = (tmp_path / (model + "_nomx_cy") / "_mx_classes.pxd").read_text()
    assert pxd.count("    cdef unsigned char[1000] _has_vec\n") == 2
    assert pxd.count("    cdef unsigned char[2000] _has_vec\n") == 2

    result = run_text([sys.executable, str(tmp_path / "assert_cy.py")], env)
    assert result.returncode == 0, result.stderr
