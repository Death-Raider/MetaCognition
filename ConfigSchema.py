import json

# https://huggingface.co/collections/ehristoforu/the-best-small-llm-instruct-models-669e89c6263d01888798cb7a
ALLOWED_MODELS = [
    # small
    'microsoft/phi-2',
    'Qwen/Qwen2-1.5B',
    'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    'Qwen/Qwen2.5-0.5B-Instruct',
    'Qwen/Qwen3-0.6B',
    'Qwen/Qwen2.5-1.5B-Instruct',
    # 7B and up
    'Qwen/Qwen1.5-7B',
    'Qwen/Qwen2-7B-Instruct',
    'Qwen/Qwen2.5-7B-Instruct',
    'allenai/Olmo-3-7B-Instruct-SFT',  # the checkpoint before AllenAI's own DPO (allenai/Olmo-3-7B-Instruct-DPO)
    'mistralai/Mistral-7B-Instruct-v0.3',
    'meta-llama/Llama-3.1-8B-Instruct',
    'teknium/OpenHermes-2.5-Mistral-7B',
    'openchat/openchat-3.5-0106',
    'Open-Orca/Mistral-7B-OpenOrca',
    'HuggingFaceH4/zephyr-7b-beta',
    'NeuralBeagle/NeuralBeagle-7B',
]


class ConfigSchema:
    # key in config.cfg -> (attribute, type)
    FIELDS = {
        "MODEL_NAME": ("model_name", str),
        "MAX_LEN": ("max_len", int),
        "LR": ("lr", float),
        "BATCH_SIZE": ("batch_size", int),
        "EPOCHS": ("epochs", int),
        "BETA": ("beta", float),
        "PARAM_DTYPE": ("param_dtype", str),
        "DATA_LIMIT": ("data_limit", int),
        "SEED": ("seed", int),
        "HOLDOUT": ("holdout", int),
        "CACHE_REFERENCE": ("cache_reference", int),
        "STEP_IN_BACKWARD": ("step_in_backward", int),
        "CHAT_TEMPLATE": ("chat_template", int),
        "EARLY_STOP": ("early_stop", int),
    }

    def __init__(self, model_name: str = '', max_len: int = 0, lr: float = 0.0, batch_size: int = 0,
                 epochs: int = 0, beta: float = 0.0, param_dtype: str = 'float32', data_limit: int = 0, seed: int = 42, holdout: int = 0,
                 cache_reference: int = 0, step_in_backward: int = 0, chat_template: int = 0,
                 early_stop: int = 0):
        self.model_name = model_name
        self.max_len = max_len
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.beta = beta
        self.param_dtype = param_dtype
        self.data_limit = data_limit  # 0 = use every row
        self.seed = seed
        self.holdout = holdout  # pairs kept out of training
        self.cache_reference = cache_reference  # 1: score pairs with the reference once, then free it
        self.step_in_backward = step_in_backward  # 1: update each weight during backward, freeing its gradient
        self.chat_template = chat_template  # 1: prompt in the model's chat template, in training and evaluation
        self.early_stop = early_stop  # n: end a stage after n epochs without held-out improvement, keep the best
        if self.model_name:
            self._validate()

    def _validate(self):
        if self.model_name not in ALLOWED_MODELS:
            raise ValueError(f"MODEL_NAME {self.model_name!r} is not in ALLOWED_MODELS")
        if self.param_dtype not in ('float32', 'bfloat16'):
            raise ValueError("PARAM_DTYPE must be float32 or bfloat16")

    def __str__(self):
        return json.dumps(self.to_dict())

    def to_dict(self):
        return {attr: getattr(self, attr) for attr, _ in self.FIELDS.values()}

    def from_dict(self, config: dict):
        unknown = set(config) - set(self.FIELDS)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        for key, value in config.items():
            attr, cast = self.FIELDS[key]
            setattr(self, attr, cast(value))
        self._validate()

    def from_file(self, config_path: str):
        config = {}
        with open(config_path, "r", encoding="utf-8") as cfg:
            for line in cfg:
                line = line.split("#", 1)[0].strip()
                if line:
                    key, value = line.split("=", 1)
                    config[key.strip()] = value.strip()
        self.from_dict(config)
