"""Source matching and model-wide classification for the table-read audit."""
from types import SimpleNamespace

import libcst as cst
import pandas as pd
import pytest

from modelx_cython.frame_reads import PROVIDER, FrameReads, audit_subtables, without_fallbacks
from modelx_cython.helpers import module_name, omit_unused_prepared_tables
from modelx_cython.usage import CellsResolver


def test_table_declaration_dependency_retains_earlier_package_cimport(tmp_path):
    table = module_name(PROVIDER)
    producer = tmp_path / '_mx_classes.py'
    nested = tmp_path / '_m_Projection'
    nested.mkdir()
    declaration = nested / '_mx_classes.pxd'
    import_source = f'from cython.cimports.{tmp_path.name} import {table}\n'
    producer.write_bytes(import_source.encode())
    declaration.write_bytes(f'from {tmp_path.name} cimport {table}\ncdef {table}.PreparedRef hold\n'.encode())
    providers = {PROVIDER}

    omit_unused_prepared_tables(providers, tmp_path, {producer})

    assert providers == {PROVIDER}
    assert producer.read_bytes() == import_source.encode()


def test_table_provider_survives_an_external_model_cimport(tmp_path):
    table = module_name(PROVIDER)
    producer = tmp_path / '_mx_classes.py'
    import_source = f'from cython.cimports.{tmp_path.name} import {table}\n'.encode()
    producer.write_bytes(import_source)
    (tmp_path / '_mx_classes.pxd').write_bytes(b'from foreign cimport use_table\n')
    providers = {PROVIDER}

    omit_unused_prepared_tables(providers, tmp_path, {producer})

    assert providers == {PROVIDER}
    assert producer.read_bytes() == import_source


def test_table_provider_is_not_omitted_with_an_unproven_custom_provider(tmp_path):
    table = module_name(PROVIDER)
    producer = tmp_path / '_mx_classes.py'
    import_source = f'from cython.cimports.{tmp_path.name} import {table}\n'.encode()
    producer.write_bytes(import_source)
    providers = {PROVIDER, 'third_party.native_helper'}

    omit_unused_prepared_tables(providers, tmp_path, {producer})

    assert providers == {PROVIDER, 'third_party.native_helper'}
    assert producer.read_bytes() == import_source


def test_subtable_audit_checks_readers_across_spaces():
    def cell(cls, name, **kwargs):
        return SimpleNamespace(fqname=f'm.{cls}._f_{name}', **kwargs)

    native = cell('_c_Projection', 'native', read_audit=[{'per_step': True}, {'per_step': True}])
    mixed = cell('_c_Projection', 'mixed', read_audit=[{'per_step': True}])
    aliased = cell('_c_Projection', 'aliased', read_audit=[{'per_step': True}])
    receiver = cell('_c_Projection', 'receiver', read_audit=[{'per_step': False}, {'per_step': False}])
    calc = cell('_c_Projection', 'calc', read_param_readers={'native', 'mixed', 'aliased'},
                frame_reads=[{'receiver': 'self.receiver()', 'form': 'L5'}])
    projection = {'native': native, 'mixed': mixed, 'aliased': aliased, 'receiver': receiver, 'calc': calc}
    cls = SimpleNamespace(fqname='m._c_Projection', cells=projection)
    cross = SimpleNamespace(fqname='m._c_Cross', cells={})
    modules = {'m': SimpleNamespace(classes={'_c_Projection': cls, '_c_Cross': cross})}
    resolver = CellsResolver({cls.fqname: {name: value.fqname for name, value in projection.items()},
                              cross.fqname: {}},
                             {cross.fqname: {'proj': cls.fqname}}, {})
    provider = module_name(PROVIDER)
    syntax = cst.parse_module(f"""\
class _c_Projection:
    def _f_calc(self, t):
        return 0.0 if {provider}.slot(table, 0) > 0 else self.native(t).loc[t]

class _c_Cross:
    def _f_unlowered(self, t):
        proj = self.proj
        return self.proj.mixed(t) + proj.aliased(t)
""")
    audit_subtables(modules, {'m': SimpleNamespace(syntax=syntax)}, resolver)
    assert all(not entry['per_step'] and 'parameterised sub-table' in entry['reason'] for entry in native.read_audit)
    assert mixed.read_audit == [{'per_step': True}]
    assert aliased.read_audit == [{'per_step': True}]
    assert all(not entry['per_step'] and 'sub-table' in entry['reason'] for entry in receiver.read_audit)


def _audit_harness(**refs):
    """A FrameReads of a per-step Cell ``rates`` of ``_c_Projection`` whose References hold pandas objects."""
    cls = SimpleNamespace(name='_c_Projection', fqname='m._c_Projection',
                          refs={name: SimpleNamespace(type_=kind) for name, kind in refs.items()})
    cell = SimpleNamespace(name='rates', has_args=lambda: True)
    resolver = SimpleNamespace(pandas_results={}, resolve_chain=lambda owner, chain: (None, None))
    return FrameReads(resolver, cls, cell, set(), None, builtin_int=True)


def _formula(body):
    return cst.parse_module('def _f_rates(self, t):\n' + ''.join(f'    {line}\n' for line in body)).body[0]


def test_audit_lists_what_the_text_leaves_on_pandas():
    """Contract (i): every read of a traced frame the compiled formula runs on pandas, with its reason; a read of rows
    or cells is a read, anything else on the frame a pandas operation. No sample is involved."""
    reads = _audit_harness(table=pd.DataFrame)
    reads.declined = [{'expression': "T.loc[T['sa'] > t, 'rate']", 'form': 'pandas',
                       'reason': 'a key part selects several rows'}]
    native = _formula(["T = self.table", "a = T.loc[T['sa'] > t, 'rate'].sum()", "return a + T.index.get_loc(t)"])
    assert [(entry['expression'], entry['per_step'], entry['reason'], entry.get('pandas_operation', False))
            for entry in reads.audit(native)] == [
        ("T.loc[T['sa'] > t, 'rate'].sum", True, 'a key part selects several rows', False),
        ("T['sa']", True, 'a pandas operation', True),
        ('T.index.get_loc(t)', True, 'a pandas operation', True),
    ]


def test_audit_lists_an_items_loop_source_as_a_pandas_operation():
    reads = _audit_harness(series=pd.Series)
    native = _formula(['for key, rate in self.series.items():', '    pass', 'return 0.0'])
    assert [(entry['expression'], entry['pandas_operation']) for entry in reads.audit(native)] == [
        ('self.series.items()', True)]


def test_a_guarded_read_is_not_in_the_audit():
    """Contract (ii): a read compiled behind a run-time test is in the build report of lowered reads, not in the
    audit; only the pandas operation that stays in its native key is."""
    reads = _audit_harness(table=pd.DataFrame, source=pd.DataFrame, offsets=pd.DataFrame)
    key = 'self.source.index.get_loc(t)'
    expression = f'self.table.loc[{key} + self.offsets.index.max(), "rate"]'
    provider = module_name(PROVIDER)
    compiled = _formula([f'return {provider}.f64_1(hold, 0, {key} + limit) '
                         f'if {provider}.slot(hold, 0) > 0 else {expression}'])
    assert [entry['expression'] for entry in reads.audit(without_fallbacks(compiled))] == [key]


@pytest.mark.parametrize('key,masked', [
    ("table.index[~(months % 1 == 0)]", True),
    ("lines[(~((rates >= 0) & (rates <= 1))).to_numpy()]", True),
    ("lines[(ages < 0).values]", True),
    ("table.index[~table['wd_schedule_id'].isin(programmes)]", True),
    ("table.index[table.index.duplicated()]", True),
    ("table.index[table.index.duplicated(keep=False)]", True),
    ("T.loc[T['q'].notna(), 'q']", True),
    ("table.index[~(labels % 1 == 0).to_numpy()]", True),
    ("T.loc[k, 'q']", False),
    ("T.loc[pd.isna(k)]", False),            # a function of one value: may be a label
    ("lines[ages.to_numpy()]", False),       # an array of labels or positions, not a condition
    ("T.loc[self.points().index[0], 'q']", False),
])
def test_a_load_time_mask_read_is_listed_from_its_text(key, masked):
    """A load-time Data Cell selects rows by a mask built from the frame (validation of the inputs): the read is
    pandas' own and is listed in the build report of table reads, form ``pandas``, from its text alone."""
    from modelx_cython.frame_reads import _index_parts, _masked_key
    subscript = cst.parse_expression(key)
    assert _masked_key(_index_parts(subscript)) is masked


def test_a_prefix_views_fallback_assignment_is_not_in_the_audit():
    """A prefix view ``sub = T.loc[group]`` read natively keeps its assignment only behind ``_mx_vs_sub < 0`` (its
    rows not found: pandas raises there, as live). Like a lowered read's pandas branch, that is no read left on
    pandas; the same assignment run unconditionally is one."""
    reads = _audit_harness(table=pd.DataFrame)
    provider = module_name(PROVIDER)
    viewed = _formula([f'_mx_vs_sub: _mx_cy.Py_ssize_t = {provider}.range_start(_mx_vr_sub)',
                       'if _mx_vs_sub < 0:', '    sub = self.table.loc[t]', 'return 0.0'])
    assert reads.audit(without_fallbacks(viewed)) == []
    plain = _formula(['sub = self.table.loc[t]', 'return 0.0'])
    assert [(entry['expression'], entry['per_step']) for entry in reads.audit(without_fallbacks(plain))] == [
        ('self.table.loc[t]', True)]
