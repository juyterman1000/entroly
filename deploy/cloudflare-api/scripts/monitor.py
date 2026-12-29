"""External synthetic SLO monitor. Never records keys, headers or response bodies."""
import json
import hashlib
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from http.client import HTTPException

TITLE = '[Entroly API] Synthetic SLO alert'
MARKER = '<!-- entroly-api-slo-monitor -->'


def evaluate(samples, now):
    def window(seconds):
        values = [s for s in samples if now - seconds < s[0] <= now]
        return values, sum(not s[1] for s in values) / len(values) / 0.005 if values else 0
    hour, hour_burn = window(3600)
    five, five_burn = window(300)
    six_hours, six_burn = window(21600)
    half_hour, half_burn = window(1800)
    fast = len(hour) >= 9 and five and hour_burn >= 14.4 and five_burn >= 14.4
    slow = len(six_hours) >= 54 and len(half_hour) >= 4 and six_burn >= 6 and half_burn >= 6
    # Gaps invalidate cadence estimates, but do not erase failed observations.
    previous = samples[-2] if len(samples) >= 2 else None
    gap = now - previous[0] if previous else None
    consecutive = bool(previous and not previous[1] and not samples[-1][1])
    latency = (len(six_hours) >= 54 and len(half_hour) >= 4
               and sum(s[1] and s[2] > 1000 for s in six_hours) / len(six_hours) > 0.05
               and sum(s[1] and s[2] > 1000 for s in half_hour) / len(half_hour) > 0.05)
    return bool(fast or slow or consecutive or latency), {
        'samples_1h': len(hour), 'burn_1h': round(hour_burn, 2),
        'samples_6h': len(six_hours), 'burn_6h': round(six_burn, 2),
        'gap_seconds': gap, 'stale_interval': gap is not None and gap >= 900,
        'two_failed_probes': consecutive, 'latency_breach': latency,
    }


def gh(*args, payload=None):
    command = ['gh', *args]
    if payload is not None:
        command += ['--input', '-']
    result = subprocess.run(command, input=json.dumps(payload) if payload is not None else None,
                            text=True, capture_output=True, check=True)
    return json.loads(result.stdout) if result.stdout.strip() else None


def previous_state(repo):
    runs = gh('api', f'repos/{repo}/actions/workflows/cloudflare-monitor.yml/runs?branch=main&status=completed&per_page=20')
    for run in runs['workflow_runs']:
        if run['event'] not in ('schedule', 'workflow_dispatch', 'workflow_run'):
            continue
        artifacts = gh('api', f"repos/{repo}/actions/runs/{run['id']}/artifacts")['artifacts']
        if any(a['name'] == 'entroly-api-slo-state' and not a['expired'] for a in artifacts):
            subprocess.run(['gh', 'run', 'download', str(run['id']), '--repo', repo,
                            '--name', 'entroly-api-slo-state', '--dir', 'prior-state'], check=True,
                           capture_output=True)
            value = json.loads(Path('prior-state/state.json').read_text())
            if value.get('schema') != 1 or not isinstance(value.get('samples'), list):
                raise ValueError('Invalid prior monitor state')
            return value
    return {'schema': 1, 'samples': [], 'alert': False}


def probe(url, key):
    payload = {'query': 'How is the bearer token checked?', 'token_budget': 256,
               'fragments': [{'source': 'auth.ts', 'content': 'The bearer token is checked by verifyBearer before accepting a request.'}]}
    request = urllib.request.Request(url.rstrip('/') + '/v1/optimize',
                                     data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json', 'Accept': 'application/json',
                                              'User-Agent': 'Entroly-SLO/1.0 (+https://github.com/juyterman1000/entroly)',
                                              'Authorization': f'Bearer {key}'})
    start = time.monotonic()
    try:
        # HTTPS only; disallow redirects so the credential stays at its configured origin.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=10) as response:
            raw = response.read(65537)
            if len(raw) > 65536:
                category = 'response_too_large'
            else:
                result = json.loads(raw)
                expected = hashlib.sha256(payload['fragments'][0]['content'].encode()).hexdigest()
                if response.status != 200 or not isinstance(result, dict):
                    category = 'invalid_response'
                elif result.get('engine_version') != '1.0.94':
                    category = 'version_mismatch'
                elif result.get('sources') != [{'source': 'auth.ts', 'sha256': expected}]:
                    category = 'source_mismatch'
                elif not isinstance(result.get('selected'), list) or not any(
                    isinstance(f, dict) and f.get('source') == 'auth.ts'
                    and isinstance(f.get('content'), str) and 'verifyBearer' in f['content']
                    for f in result['selected']
                ):
                    category = 'selection_mismatch'
                else:
                    category = 'ok'
    except urllib.error.HTTPError as exc:
        category = f'http_{int(exc.code)}'
    except (ValueError, RecursionError):
        category = 'invalid_json'
    except (OSError, HTTPException):
        category = 'transport_error'
    return [int(time.time()), category == 'ok', round((time.monotonic() - start) * 1000)], category


def main():
    repo, url, key = (os.environ[name] for name in ('GITHUB_REPOSITORY', 'ENTROLY_API_URL', 'ENTROLY_API_KEY'))
    origin = urlsplit(url)
    if (origin.scheme != 'https' or not origin.hostname or origin.username is not None
            or origin.query or origin.fragment or origin.path not in ('', '/') or not key):
        raise ValueError('Configured HTTPS URL and synthetic client key required')
    state = previous_state(repo)
    sample, category = probe(url, key)
    # Scheduled jobs can arrive hours apart. After a successful deployment
    # take two independent observations. Never retry a failed probe into green.
    if os.environ.get('GITHUB_EVENT_NAME') == 'workflow_run' and sample[1]:
        state['samples'].append(sample)
        time.sleep(60)
        sample, category = probe(url, key)
    now = sample[0]
    state['samples'] = [s for s in state['samples'] if s[0] > now - 30 * 86400] + [sample]
    alert, metrics = evaluate(state['samples'], now)
    # Persist even if issue delivery fails. A failed monitor job is itself visible in Actions.
    # Only two fresh, healthy samples can resolve an incident, even if the
    # previous artifact expired or the delayed run fell outside a burn window.
    recovered = (sample[1] and len(state['samples']) >= 2 and state['samples'][-2][1]
                 and not metrics['stale_interval'] and not alert)
    state['alert'] = alert or (state.get('alert', False) and not recovered)
    evidence = json.dumps({'latest_probe_good': sample[1], 'latest_probe_ms': sample[2],
                           'category': category, **metrics}, indent=2)
    print(evidence, flush=True)
    if metrics['stale_interval']:
        print('::warning::Synthetic monitoring gap of at least 15 minutes. Check scheduler health.')
    Path('state.json').write_text(json.dumps(state, separators=(',', ':')))
    if os.environ.get('ENTROLY_NOTIFICATION_TEST') == 'true':
        gh('api', f'repos/{repo}/issues', '--method', 'POST', payload={
            'title': '[Test] Entroly API workflow notification', 'assignees': [repo.split('/')[0]],
            'body': 'Notification delivery test sent by the monitoring workflow. No outage is being reported. '
                    'Please confirm in the deployment chat whether a GitHub mobile push reached your phone.'})
    issues = gh('api', f'repos/{repo}/issues?state=open&per_page=100')
    issue = next((i for i in issues if i['title'] == TITLE and MARKER in (i.get('body') or '') and 'pull_request' not in i), None)
    run_url = f"https://github.com/{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    if alert and issue is None:
        gh('api', f'repos/{repo}/issues', '--method', 'POST', payload={
            'title': TITLE, 'assignees': [repo.split('/')[0]],
            'body': f'{MARKER}\nSynthetic availability/latency alert. Investigate provider metrics and real request impact.\n\n```json\n{evidence}\n```\n\n[Monitor run]({run_url})\n\nPhone delivery depends on verified GitHub mobile notifications.'})
    elif recovered and issue is not None:
        gh('api', f"repos/{repo}/issues/{issue['number']}/comments", '--method', 'POST',
           payload={'body': f'Synthetic burn conditions cleared. Review incident impact before closure. [Monitor run]({run_url})\n\n```json\n{evidence}\n```'})
        gh('api', f"repos/{repo}/issues/{issue['number']}", '--method', 'PATCH', payload={'state': 'closed'})
    if not sample[1] or alert:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
