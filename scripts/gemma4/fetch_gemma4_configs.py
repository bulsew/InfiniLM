"""Fetch only the three supplementary official config.json files from ModelScope."""
import argparse
import hashlib
import json
from pathlib import Path

MODELS = ['gemma-4-E4B-it', 'gemma-4-31B-it', 'gemma-4-26B-A4B-it']


def main():
    from modelscope.hub.file_download import model_file_download
    parser = argparse.ArgumentParser()
    parser.add_argument('--models-root', default='/data/models')
    args = parser.parse_args()
    result = []
    for name in MODELS:
        path = Path(model_file_download('google/' + name, 'config.json',
                                       local_dir=str(Path(args.models_root) / name)))
        data = path.read_bytes()
        assert json.loads(data)['model_type'] == 'gemma4'
        result.append(dict(model_id='google/' + name, path=str(path), bytes=len(data),
                           sha256=hashlib.sha256(data).hexdigest()))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
