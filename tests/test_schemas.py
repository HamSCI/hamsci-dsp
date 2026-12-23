"""
Unit tests for schema registry and schema validation.
"""

import pytest
import json
from pathlib import Path
from hamsci_dsp.schemas import get_schema, list_schemas, validate_schema_version, get_registry


class TestSchemaRegistry:
    """Test schema registry functionality."""
    
    def test_get_schema_l1a(self):
        """Test loading L1A channel observables schema."""
        schema = get_schema('L1', 'channel_observables')
        
        # Check version is valid semver format (x.y.z)
        assert len(schema['schema_version'].split('.')) == 3
        assert schema['data_product'] == 'L1A_channel_observables'
        assert 'fields' in schema
        assert len(schema['fields']) > 0
    
    def test_get_schema_l2(self):
        """Test loading L2 timing measurements schema."""
        schema = get_schema('L2', 'timing_measurements')
        
        # Check version is valid semver format (x.y.z)
        assert len(schema['schema_version'].split('.')) == 3
        assert schema['data_product'] == 'L2_timing_measurements'
        assert 'uncertainty_calculation' in schema
        # Check that standards include ISO GUM somewhere
        assert any('ISO GUM' in s for s in schema['standards'])
    
    def test_get_schema_not_found(self):
        """Test error handling for non-existent schema."""
        with pytest.raises(FileNotFoundError):
            get_schema('L99', 'nonexistent')
    
    def test_list_schemas(self):
        """Test listing all available schemas."""
        schemas = list_schemas()
        
        assert 'L1' in schemas
        assert 'L2' in schemas
        assert 'L3' in schemas
        
        # Check that expected schemas are present
        l1_schemas = schemas['L1']
        assert any('channel_observables' in s for s in l1_schemas)
        assert any('bcd_timecode' in s for s in l1_schemas)
    
    def test_validate_schema_version(self):
        """Test schema version validation."""
        valid_schema = {
            'schema_version': '1.0.0',
            'data_product': 'test',
            'description': 'test schema',
            'fields': []
        }
        
        assert validate_schema_version(valid_schema) is True
        
        invalid_schema = {
            'schema_version': '1.0.0'
            # Missing required fields
        }
        
        assert validate_schema_version(invalid_schema) is False
    
    def test_get_registry(self):
        """Test loading schema registry."""
        registry = get_registry()
        
        assert 'data_products' in registry
        assert 'L2_timing_measurements' in registry['data_products']
        
        l2_product = registry['data_products']['L2_timing_measurements']
        assert l2_product['current_version'] == 'v1'
        assert 'clock_offset' in l2_product['replaces']


class TestSchemaStructure:
    """Test schema structure and content."""
    
    def test_l1a_required_fields(self):
        """Test L1A schema has required fields."""
        schema = get_schema('L1', 'channel_observables')
        
        field_names = [f['name'] for f in schema['fields']]
        
        # Check critical fields are present
        assert 'timestamp_utc' in field_names
        assert 'minute_boundary' in field_names
        assert 'carrier_power_db' in field_names
        assert 'quality_flag' in field_names
    
    def test_l2_uncertainty_fields(self):
        """Test L2 schema has ISO GUM uncertainty fields."""
        schema = get_schema('L2', 'timing_measurements')
        
        field_names = [f['name'] for f in schema['fields']]
        
        # Check ISO GUM required fields
        assert 'uncertainty_ms' in field_names
        assert 'expanded_uncertainty_ms' in field_names
        assert 'coverage_factor' in field_names
        assert 'confidence_level' in field_names
        
        # Check Type A uncertainty components
        assert 'u_rtp_timestamp_ms' in field_names
        assert 'u_ionospheric_ms' in field_names
        assert 'u_multipath_ms' in field_names
        
        # Check Type B uncertainty components
        assert 'u_discrimination_ms' in field_names
        assert 'u_gpsdo_ms' in field_names
        assert 'u_propagation_model_ms' in field_names
        
        # Check metrology traceability
        assert 'traceability_chain' in field_names
        assert 'calibration_date' in field_names
        assert 'gpsdo_locked' in field_names
    
    def test_quality_flags_defined(self):
        """Test all schemas define quality flags."""
        for level in ['L1', 'L2', 'L3']:
            schemas_list = list_schemas().get(level, [])
            
            for schema_name in schemas_list:
                # Extract product name from schema filename
                product_name = schema_name.replace(f'{level.lower()}_', '').replace('_v1', '')
                schema = get_schema(level, product_name)
                
                assert 'quality_flags' in schema, f"{schema['data_product']} missing quality_flags"
                assert len(schema['quality_flags']) > 0


def _field(schema, name):
    return next(f for f in schema['fields'] if f['name'] == name)


def test_dtec_has_gim_anchor():
    s = get_schema('L3', 'dtec')
    assert s['schema_version'] == '1.2.0'
    assert 'ANCHORED_GIM' in _field(s, 'anchor_status')['enum']
    names = {f['name'] for f in s['fields']}
    assert {'anchor_sigma_tecu', 'anchor_product', 'anchor_age_h'} <= names
    for n in ('anchor_sigma_tecu', 'anchor_product', 'anchor_age_h'):
        assert _field(s, n)['required'] is False


def test_iono_tec_check_schema_and_registry():
    s = get_schema('L2', 'iono_tec_check')
    assert s['data_product'] == 'L2_iono_tec_check'
    assert s['cadence_seconds'] == 600
    assert s['processing_level'] == 'L2'
    reg = get_registry()
    assert reg['registry_version'] == '1.3.0'
    assert reg['data_products']['L2_iono_tec_check']['schema_file'] == 'l2_iono_tec_check_v1.json'
    required = {f['name'] for f in s['fields'] if f['required']}
    assert required == {'timestamp_utc', 'receiver', 'transmitter', 'frequency_mhz',
                        'mode', 'ref_lat', 'ref_lon'}
    optional = {f['name'] for f in s['fields'] if not f['required']}
    assert optional == {'profile_source', 'profile_vtec_tecu', 'profile_top_km', 'gim_vtec_tecu', 'gim_sigma_tecu',
                        'gim_product', 'gim_age_h'}


_CHECK_BASE = dict(
    timestamp_utc='2026-12-23T12:00:00Z', receiver='AC0G-B4', transmitter='WWV',
    frequency_mhz=10.0, mode='1F2', ref_lat=38.9, ref_lon=-92.1,
    profile_source='IRI', profile_vtec_tecu=21.5,
)


def test_iono_tec_check_registered_and_writes(tmp_path):
    from hamsci_dsp.io.dual_writer import make_data_product_writer
    from hamsci_dsp.io.sqlite_reader import make_data_product_reader
    cfg = {'sqlite_path': str(tmp_path / 't.db')}
    w = make_data_product_writer(output_dir=tmp_path, product_level='L2',
                                 product_name='iono_tec_check', channel='AGGREGATED',
                                 processing_version='1.0.0', station_metadata={},
                                 storage_config=cfg)
    w.write_measurement(dict(_CHECK_BASE, gim_vtec_tecu=None, gim_product=None))
    w.write_measurement(dict(_CHECK_BASE, timestamp_utc='2026-12-23T12:10:00Z',
                             profile_top_km=450.0, gim_vtec_tecu=20.1, gim_sigma_tecu=2.0,
                             gim_product='COD0OPSP0D', gim_age_h=3.5))
    w.close()
    r = make_data_product_reader(tmp_path, 'L2', 'iono_tec_check', 'AGGREGATED',
                                 storage_config=cfg)
    rows = r.read_time_range('2026-12-23T00:00:00Z', '2026-12-23T23:59:59Z')
    r.close()
    assert len(rows) == 2
    assert rows[0]['gim_product'] is None
    assert rows[1]['gim_product'] == 'COD0OPSP0D'
    assert rows[1]['gim_age_h'] == 3.5


def test_iono_tec_check_row_with_no_profile_and_no_gim(tmp_path):
    from hamsci_dsp.io.dual_writer import make_data_product_writer
    from hamsci_dsp.io.sqlite_reader import make_data_product_reader
    cfg = {'sqlite_path': str(tmp_path / 'n.db')}
    w = make_data_product_writer(output_dir=tmp_path, product_level='L2',
                                 product_name='iono_tec_check', channel='AGGREGATED',
                                 storage_config=cfg)
    row = {k: v for k, v in _CHECK_BASE.items()
           if k not in ('profile_source', 'profile_vtec_tecu')}
    w.write_measurement(dict(row, profile_source=None, profile_vtec_tecu=None,
                             gim_vtec_tecu=None, gim_sigma_tecu=None,
                             gim_product=None, gim_age_h=None))
    w.close()
    r = make_data_product_reader(tmp_path, 'L2', 'iono_tec_check', 'AGGREGATED',
                                 storage_config=cfg)
    rows = r.read_time_range('2026-12-23T00:00:00Z', '2026-12-23T23:59:59Z')
    r.close()
    assert len(rows) == 1
    assert rows[0]['profile_source'] is None and rows[0]['profile_vtec_tecu'] is None
    assert rows[0]['ref_lat'] == 38.9


def test_old_dtec_table_gains_columns(tmp_path):
    import sqlite3
    from hamsci_dsp.io.dual_writer import make_data_product_writer
    db = tmp_path / 'old.db'
    s = get_schema('L3', 'dtec')
    new = {'anchor_sigma_tecu', 'anchor_product', 'anchor_age_h'}
    tp = {'float': 'REAL', 'integer': 'INTEGER', 'boolean': 'INTEGER'}
    cols = ['channel TEXT NOT NULL'] + [
        f"{f['name']} {tp.get(f['type'], 'TEXT')}" for f in s['fields']
        if f['name'] not in new and f['name'] != 'channel']
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE L3_dtec (%s)' % ', '.join(cols))
    con.commit(); con.close()
    w = make_data_product_writer(output_dir=tmp_path, product_level='L3',
                                 product_name='dtec', channel='AGGREGATED',
                                 storage_config={'sqlite_path': str(db)})
    w.write_measurement(dict(
        timestamp_utc='2026-12-23T12:00:00Z', minute_boundary=1766491200, station='WWV',
        channel='WWV_10000', frequency_mhz=10.0, n_ticks=55, dtec_mean_tecu=1.0,
        dtec_std_tecu=0.1, dtec_rate_tecu_per_s=0.01, is_anchored=True,
        anchor_status='ANCHORED_GIM', anchor_tec_tecu=20.0, anchor_sigma_tecu=2.0,
        anchor_product='COD0OPSP0D', anchor_age_h=3.5, quality_flag='GOOD',
        processing_version='1.0.0'))
    w.close()
    con = sqlite3.connect(db)
    have = {r[1] for r in con.execute('PRAGMA table_info(L3_dtec)')}
    row = con.execute('SELECT anchor_product, anchor_age_h FROM L3_dtec').fetchone()
    con.close()
    assert new <= have
    assert row == ('COD0OPSP0D', 3.5)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
