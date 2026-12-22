"""Build anonymous MMNA histories from the public Terminal-Bench 4.1 leaderboard."""
from collections import defaultdict
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ASSETS = Path(__file__).resolve().parent / 'assets'
API = 'https://api.harborframework.com/functions/v1/api/v1'
LEADERBOARD = '947c0b13-1d0f-43e0-bd7b-7e5d8c16187a'


def get(path, **params):
    url = API + path + ('?' + urlencode(params) if params else '')
    request = Request(url, headers={'Harbor-API-Version': '2026-12-04.display-updates'})
    with urlopen(request, timeout=45) as response:
        return json.load(response)


def pages(path, **params):
    while True:
        page = get(path, page_size=100, **params)
        yield from page['items']
        if not page.get('next_cursor'):
            return
        params['cursor'] = page['next_cursor']


def fetch_trials(row):
    links = pages(f"/leaderboards/rows/{row['id']}/trials")
    remaining = {link['trial_id'] for link in links}
    jobs = set()
    while remaining:
        trial = get('/trials/' + remaining.pop())['trial']
        yield trial
        job = trial.get('job_id')
        if job and job not in jobs:
            jobs.add(job)
            for other in pages('/trials', job_id=job):
                if other['id'] in remaining:
                    remaining.remove(other['id'])
                    yield other


def generate(rows, tasks, limit=30):
    seen = set()
    records = []
    selected = 0
    for row in sorted(rows, key=lambda r: (r.get('rank') or float('inf'), r['id'])):
        if row['status'] != 'display':
            continue
        label = row['metadata']['model_display']['label']
        if label in seen:
            continue
        seen.add(label)
        counts = defaultdict(lambda: [0, 0])
        trials = list(fetch_trials(row))
        models = set()
        for trial in trials:
            name = trial['model'].get('name')
            provider = trial['model'].get('provider')
            if name:
                if '/' not in name and provider not in (None, 'unknown'):
                    name = f'{provider}/{name}'
                models.add(name)
        if len(models) != 1:
            continue
        if len(trials) != row['metrics']['n_trials']:
            continue
        for trial in trials:
            task = trial['task']
            name = task['name'].removeprefix('terminal-bench/')
            if name not in tasks:
                break
            reward = (trial['rewards'] or {}).get('reward')
            if type(reward) in (int, float) and reward in (0, 1):
                counts[name][0] += 1
                counts[name][1] += int(reward)
        else:
            if not counts or sum(c[1] for c in counts.values()) != row['metrics']['successes']:
                continue
            selected += 1
            records.extend([f'prior-{selected:02d}', name, *counts[name]] for name in sorted(counts))
            if selected == limit:
                break
    if not records:
        raise ValueError('No leaderboard rows matched the dataset and published scores')
    return records


if __name__ == '__main__':
    tasks = json.loads((ASSETS / 'sources.json').read_text(encoding='utf-8'))['dataset']['tasks']
    rows = pages('/leaderboards/rows', leaderboard_id=LEADERBOARD)
    histories = generate(rows, tasks)
    output = ASSETS / 'histories.json'
    output.write_text(json.dumps(histories, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {len(histories)} records to {output}')
