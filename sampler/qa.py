"""QA sampling through model-specific Chat Completions APIs."""
from collections.abc import Mapping
from hashlib import sha256
import json
import math
from numbers import Integral
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .base import base_sampler
from ..core import _question_string


class qa_sampler(base_sampler):
    def __init__(self, questions: Mapping[str | int, tuple[str, object]], models: Mapping[str, dict], *,
                 max_workers: int = 8, trajectory_path: str | Path = './trajectories',
                 timeout: float = 120., max_tokens: int | None = None):
        super().__init__(max_workers=max_workers, trajectory_path=trajectory_path)
        assert max_tokens is None or (
            isinstance(max_tokens, Integral) and not isinstance(max_tokens, bool) and max_tokens >= 0
        ), 'max_tokens must be a nonnegative integer or None'
        self.max_tokens = None if max_tokens is None else int(max_tokens)
        assert questions, 'questions must map IDs to (prompt, checker) pairs'
        self.questions = {_question_string(q): task for q, task in questions.items()}
        assert len(self.questions) == len(questions), 'questions must not contain duplicates after conversion to strings'
        for question, task in self.questions.items():
            assert isinstance(task, (tuple, list)) and len(task) == 2, 'Each question must be (prompt, checker)'
            prompt, check = task
            assert isinstance(prompt, str) and prompt, 'Prompt must be a nonempty string'
            if type(self).checker is qa_sampler.checker:
                assert isinstance(check, (str, re.Pattern)) or callable(check), 'Each checker must be a regex or callable'
                if isinstance(check, (str, re.Pattern)):
                    check = re.compile(check)
            self.questions[question] = (prompt, check)
        assert models and all(isinstance(m, str) and m for m in models), 'models must map aliases to API configurations'
        assert all(name not in ('.', '..') and not re.search(r'[/\\\x00-\x1f]', name)
                   for name in (*models, *self.questions)), 'Model aliases and question IDs must be single directory names'
        self.models = {}
        for alias, config in models.items():
            assert isinstance(config, Mapping), 'Each model needs an API configuration'
            model = config.get('model', alias)
            base_url = config.get('base_url')
            api_key = config.get('api_key', '')
            params = dict(config.get('params', {}))
            if self.max_tokens is not None:
                params['max_tokens'] = self.max_tokens
            request_timeout = config.get('timeout', timeout)
            assert isinstance(model, str) and model, 'Remote model name must be nonempty'
            if base_url is not None or params.get('max_tokens') != 0:
                url = urlsplit(base_url) if isinstance(base_url, str) else None
                if not url or url.scheme not in ('http', 'https') or not url.netloc:
                    raise ValueError(f'{alias}: base_url must be an HTTP(S) API base URL')
                base_url = base_url.rstrip('/')
            assert isinstance(api_key, str), 'api_key must be a string'
            assert math.isfinite(request_timeout) and request_timeout > 0, 'timeout must be positive and finite'
            assert not {'model', 'messages'} & params.keys(), 'Set model and system_prompt in the model configuration'
            assert params.get('n', 1) == 1 and params.get('stream', False) is False, 'Each draw needs one non-streaming response'
            system_prompt = config.get('system_prompt')
            assert system_prompt is None or isinstance(system_prompt, str), 'system_prompt must be a string'
            self.models[alias] = dict(model=model, base_url=base_url, api_key=api_key,
                                      params=params, timeout=request_timeout, system_prompt=system_prompt)

    def checker(self, question: str | int, answer: str) -> bool:
        """Use regex search by default, or call the configured checker(answer)."""
        _, check = self.questions[_question_string(question)]
        return check(answer) if callable(check) else check.search(answer) is not None

    def call_api(self, model: str, payload: dict) -> dict:
        """Make one HTTP request, or return an empty answer when max_tokens=0."""
        if payload.get('max_tokens') == 0:
            return {'choices': [{'message': {'role': 'assistant', 'content': ''}}]}
        config = self.models[model]
        headers = {'Content-Type': 'application/json'}
        if config['api_key']:
            headers['Authorization'] = f"Bearer {config['api_key']}"
        request = Request(config['base_url'] + '/chat/completions',
                          data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                          headers=headers, method='POST')
        with urlopen(request, timeout=config['timeout']) as response:
            return json.load(response)

    def _save_trajectory(self, path: Path, record: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                    prefix=f'.{path.name}.', suffix='.tmp', delete=False) as file:
                temporary = Path(file.name)
                json.dump(record, file, ensure_ascii=False, indent=2)
                file.write('\n')
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def sample_single(self, model: str, question: str | int, id: int) -> int:
        question = _question_string(question)
        assert model in self.models, f'Unknown model alias: {model}'
        assert question in self.questions, 'Unknown question'
        assert isinstance(id, Integral) and not isinstance(id, bool) and id >= 0, 'id must be a nonnegative integer'
        id = int(id)
        config = self.models[model]
        prompt, _ = self.questions[question]
        messages = []
        if config['system_prompt'] is not None:
            messages.append({'role': 'system', 'content': config['system_prompt']})
        messages.append({'role': 'user', 'content': prompt})
        payload = {**config['params'], 'model': config['model'], 'messages': messages}
        fingerprint = sha256(json.dumps([config['base_url'], payload], sort_keys=True,
                                        ensure_ascii=False).encode('utf-8')).hexdigest()
        path = self.trajectory_path / model / question / f'{id}.json'
        if path.exists():
            record = json.loads(path.read_text(encoding='utf-8'))
            assert (record['model'], record['question'], record['id'], record['request_hash']) == (
                model, question, id, fingerprint
            ), 'Trajectory configuration changed; use a new trajectory_path'
            answer = record['answer']
            assert isinstance(answer, str), 'Cached answer must be text'
        else:
            response = self.call_api(model, payload)
            assert isinstance(response, dict) and isinstance(response.get('choices'), list) and len(response['choices']) == 1, 'API must return one completion'
            answer = response['choices'][0]['message']['content']
            assert isinstance(answer, str), 'API completion must contain a text answer'
            record = dict(model=model, question=question, prompt=prompt, id=id, request_hash=fingerprint,
                          api_model=config['model'], base_url=config['base_url'],
                          answer=answer, response=response)
            # Keep the response even if a custom checker raises: replay need not call the API again.
            self._save_trajectory(path, record)
        passed = self.checker(question, answer)
        assert isinstance(passed, Integral) and passed in (0, 1), 'checker must return bool or 0/1'
        passed = int(passed)
        if record.get('passed') != passed:
            record['passed'] = passed
            self._save_trajectory(path, record)
        return passed
