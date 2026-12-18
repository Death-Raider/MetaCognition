import logging
from pathlib import Path

LOG_FILE = Path(__file__).resolve().parent / 'logs' / 'meta_cognition.log'
LOG_FILE.parent.mkdir(exist_ok=True)

logger = logging.getLogger('Meta-Cognition')
logger.setLevel(logging.INFO)

if not logger.handlers:  # don't log twice if the module is loaded again
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    for handler in (logging.StreamHandler(), logging.FileHandler(LOG_FILE, encoding='utf-8')):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
