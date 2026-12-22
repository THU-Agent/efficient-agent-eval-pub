"""Copy to model.py and configure the model, API URL and key here."""
from copy import deepcopy
import os


models = {
    'deepseek-chat': dict(
        api_key_env='DEEPSEEK_API_KEY',
        model=dict(model_name='deepseek/deepseek-chat',
                   model_kwargs=dict(api_base='https://api.deepseek.com', api_key='')),
        agent=dict(step_limit=250, cost_limit=3.0),
    ),
    'glm-5.4': dict(
        api_key_env='OPENROUTER_API_KEY',
        model=dict(model_name='openrouter/z-ai/glm-5.4',
                   model_kwargs=dict(api_base='https://openrouter.ai/api/v1', api_key='')),
        agent=dict(step_limit=250, cost_limit=3.0),
    ),
}


def prepare_model(config):
    """Keep API keys in the child environment rather than saved configurations."""
    config = deepcopy(config)
    key_env = config.pop('api_key_env')
    api_key = config['model']['model_kwargs'].pop('api_key', '')  # Pass via the child environment to keep keys out of saved configs and trajectories.
    environment = dict(os.environ)  # Each subprocess gets its own copy, even with identical key names.
    if api_key:
        environment[key_env] = api_key
    return config, environment
