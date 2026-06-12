"""utils/logging.py — matches GMBM's utils/logging.py"""
import logging
import os


def set_logging(exp_name: str, level: str, save_path: str):
    log_level = getattr(logging, level.upper(), logging.INFO)
    os.makedirs(save_path, exist_ok=True)
    log_file = os.path.join(save_path, f"{exp_name}.log")
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )