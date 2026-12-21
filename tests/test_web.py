"""Web contract, persistence, and incident lifecycle regression tests."""
import time

import pytest
from fastapi.testclient import TestClient

from zerotouch.config import load_config
from zerotouch.web import EventStore, StartRequest, create_app


@pytest.fixture
def app(tmp_path):
    application = create_app(load_config(), tmp_path, mqtt=False)
    with TestClient(application) as client:
        yield client, application.state.monitor


def test_recovery_does_not_acknowledge_and_ack_is_persistent(tmp_path):
    path = tmp_path / "events.db"
    store = EventStore(path)
    real = store.add("P101", "fall_confirmed", "model")
    simulated = store.add("P101", "lying_detected", "posture", simulation=True)
    store.recover("P101", True)
    pending = {e['id']: e for e in store.list(pending=True)}
    assert pending[real]['recovered_at'] is None
    assert pending[simulated]['recovered_at'] is not None
    assert store.ack(real)
    first_ack = next(e for e in store.list() if e['id'] == real)['acknowledged_at']
    assert store.ack(real)
    store.close()
    reopened = EventStore(path)
    assert [e['id'] for e in reopened.list(pending=True)] == [simulated]
    assert next(e for e in reopened.list() if e['id'] == real)['acknowledged_at'] == first_ack
    reopened.close()


def test_routes_and_validation(app):
    client, monitor = app
    page = client.get('/')
    assert page.status_code == 200
    assert "blob:" in page.headers['content-security-policy']
    assert client.get('/static/app.js').status_code == 200
    assert client.get('/api/frame').status_code == 204
    assert client.get('/api/state').json()['status'] == 'idle'
    assert 'mqtt_password' not in client.get('/api/config').text
    assert client.post('/api/start', json={'kind': 'shell'}).status_code == 422
    assert client.post('/api/start', json={'kind': 'video', 'source': '../README.md'}).status_code == 400
    assert client.post('/api/start', json={'kind': 'camera', 'source': 'README.md'}).status_code == 400
    assert client.post('/api/events/999/ack').status_code == 404
    assert client.post('/api/stop', headers={'Origin': 'https://example.com'}).status_code == 403
    event = monitor.store.add('P101', 'help_requested', 'esp32')
    assert len(client.get('/api/state').json()['pending']) == 1
    assert client.post(f'/api/events/{event}/ack').status_code == 200
    assert not client.get('/api/state').json()['pending']
    with client.websocket_connect('/ws') as ws:
        assert ws.receive_json()['room'] == monitor.cfg['room_id']


def test_stale_frames_are_not_normal(app):
    client, monitor = app
    monitor.update(running=True, status='live', person=True, score=.2, last_frame=time.time()-10)
    state = client.get('/api/state').json()
    assert state['status'] == 'camera_offline'
    assert state['score'] is None
    assert not state['person']


def test_simulation_runs_core_without_external_alerts(app):
    client, monitor = app
    assert client.post('/api/start', json={'kind': 'sim', 'notify': True}).status_code == 202
    assert client.post('/api/start', json={'kind': 'sim'}).status_code == 409
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state = client.get('/api/state').json()
        if state['last_frame'] or state['status'] == 'error':
            break
        time.sleep(.1)
    assert state['status'] == 'live', state
    assert state['simulation'] and not state['notify']
    assert client.get('/api/frame?pose=true').headers['content-type'] == 'image/jpeg'
    assert client.post('/api/stop').status_code == 202
    monitor.thread.join(8)
    assert not monitor.thread.is_alive()
    assert client.get('/api/state').json()['status'] == 'stopped'
