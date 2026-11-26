import pytest

from cgmr.common import protocol_sha256, protocol_status


def test_protocol_freeze_ignores_line_endings_and_stops_after_an_edit(tmp_path):
    (tmp_path / 'protocol').mkdir()
    protocol = tmp_path / 'protocol' / 'PROTOCOL.md'
    protocol.write_bytes(b'# Protocol\r\nrule 1\r\n')
    assert protocol_status(tmp_path)['frozen'] is False
    (tmp_path / 'protocol' / 'PROTOCOL.sha256').write_text(f'{protocol_sha256(protocol)}  PROTOCOL.md\n')
    protocol.write_bytes(b'# Protocol\nrule 1\n')  # a checkout with LF endings is the same protocol
    assert protocol_status(tmp_path)['frozen'] is True
    protocol.write_bytes(b'# Protocol\nrule 2\n')
    with pytest.raises(RuntimeError, match='changed after freezing'):
        protocol_status(tmp_path)
