"""Scope exclusions must remain explicit, label independent and CSV bound."""
import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_promise_data import approved_exclusions


def fixture(tmp_path):
    csv = tmp_path/'original.csv'
    csv.write_text('immutable source dataset')
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    names = ['org.apache.camel.model.package-info', 'org.apache.commons.logging.Log', 'org.apache.camel.C']
    frame = pd.DataFrame(dict(name=names, source_path=[None, None, '/source/C.java'], bug=[0, 0, 1]))
    metadata = dict(csv_sha256=digest, csv_path=str(csv))
    spec = dict(csv_sha256=digest, samples=[
        dict(name=names[0], reason='package_metadata', evidence='Package documentation has no class.'),
        dict(name=names[1], reason='third_party_dependency', evidence='Separate dependency declared in source POM.')])
    return frame, metadata, {'camel': spec}


def test_scope_policy_preserves_rows_and_is_independent_of_labels(tmp_path):
    frame, meta, policy = fixture(tmp_path)
    original = frame.copy(deep=True)
    approved = approved_exclusions('camel', frame, meta, policy)
    assert len(approved) == 2
    pd.testing.assert_frame_equal(frame, original)
    changed = frame.copy()
    changed.bug = 1-changed.bug
    assert approved_exclusions('camel', changed, meta, policy) == approved
    assert approved_exclusions('other', frame, meta, policy) == {}
    assert len(frame[frame.source_path.notna()])/(len(frame)-len(approved)) == 1.


@pytest.mark.parametrize('change', ['csv', 'unknown', 'duplicate', 'mapped', 'reason', 'evidence'])
def test_invalid_or_stale_scope_policy_fails(tmp_path, change):
    frame, meta, policy = fixture(tmp_path)
    entries = policy['camel']['samples']
    if change == 'csv':
        Path(meta['csv_path']).write_text('changed source dataset')
    elif change == 'unknown':
        entries[0]['name'] = 'unknown.package-info'
    elif change == 'duplicate':
        entries.append(entries[0].copy())
    elif change == 'mapped':
        frame.loc[0, 'source_path'] = '/source/package-info.java'
    elif change == 'reason':
        entries[0]['reason'] = 'difficult_sample'
    else:
        entries[0]['evidence'] = ''
    with pytest.raises(ValueError):
        approved_exclusions('camel', frame, meta, policy)
