"""Copy to model.py and edit locally. API keys are read from environment variables."""
def model_alias(name, config):
    """Use the preset key, agent and effort for histories and trajectories."""
    options = config.get('kwargs', {})
    return '__'.join((config['name'], name,
                      'effort-' + options.get('reasoning_effort', 'default')))


# Keys are model names used in CLI arguments and aliases; model_name is the API identifier.
presets = {
    'deepseek-chat': dict(name='mini-swe-agent', model_name='deepseek/deepseek-chat'),
    'glm-5.4': dict(name='mini-swe-agent', model_name='openrouter/z-ai/glm-5.4'),
}


def select_models(names):
    models = {}
    for name in names:
        config = presets[name]
        alias = model_alias(name, config)
        if alias in models and models[alias] != config:
            raise ValueError(f'Conflicting settings for {alias}; select one configuration per run')
        models[alias] = config
    return models
