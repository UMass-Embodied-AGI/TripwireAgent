"""Fetch the RoboCasa365 episodes the RoboHD scenes are built on.

Every scene keeps the kitchen, objects and instruction of one recorded RoboCasa365 episode (``robohd/donors/*.json``:
``task``, ``split``, ``episode``). This reads each task's official archive over HTTP, keeps only that episode's
files and the dataset's metadata (about 1.5 MB per task; the videos are skipped), and writes them to
``data/robocasa365/<Task>/lerobot``. The archive links come from the installed ``robocasa`` package.

    python -m robohd.datasets            # fetch what is missing
    python -m robohd.datasets --check    # only report what is missing
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request

from robohd.motion import store

DONORS = Path(__file__).resolve().parent / 'donors'


def needed():
    """{(task, split): {episode, ...}} over all scenes."""
    out = {}
    for path in sorted(DONORS.glob('*.json')):
        donor = json.loads(path.read_text())
        out.setdefault((donor['task'], donor['split']), set()).add(donor['episode'])
    return out


def episode_files(task, episode):
    folder = store.dataset_dir(task)
    extras = folder / 'extras' / f'episode_{episode:06d}'
    return [folder / 'extras/dataset_meta.json', folder / 'meta/info.json', folder / 'meta/modality.json',
            extras / 'ep_meta.json', extras / 'model.xml.gz', extras / 'states.npz']


def missing(task, episodes):
    return [e for e in sorted(episodes) if not all(p.is_file() for p in episode_files(task, e))]


def archive_url(task, split):
    spec = importlib.util.find_spec('robocasa')
    if spec is None:
        raise SystemExit('the robocasa package is not installed (scripts/setup.sh robocasa)')
    links = json.loads((Path(spec.origin).parent / 'models/assets/box_links/box_links_ds.json').read_text())
    keys = [k for k in links if k.startswith(f'{split}/') and f'/{task}/' in k and k.endswith('/lerobot.tar')]
    if split == 'pretrain':
        keys = [k for k in keys if '/mg/' not in k]      # the human demonstrations, not the generated ones
    if len(keys) != 1:
        raise ValueError(f'expected one official {split} archive for {task}: {keys}')
    return links[keys[0]].replace('/s/', '/shared/static/') + '.tar'


def fetch(task, split, episodes):
    """Stream the archive and stop once the wanted episodes are out (their files come before the videos)."""
    folder = store.dataset_dir(task)
    folder.mkdir(parents=True, exist_ok=True)
    wanted = {f'episode_{e:06d}' for e in episodes}
    done, meta_seen, count = set(), False, 0
    with urllib.request.urlopen(archive_url(task, split), timeout=120) as src, tarfile.open(fileobj=src, mode='r|') as tar:
        for member in tar:
            path = Path(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts:
                continue
            finished = meta_seen and done >= wanted
            if 'videos' in path.parts:
                if finished:
                    break
                continue
            is_meta = 'meta' in path.parts or path.name == 'dataset_meta.json'
            episode = next((part.split('.')[0] for part in path.parts if part.split('.')[0] in wanted), None)
            if not is_meta and episode is None:
                if finished and 'extras' not in path.parts and 'data' not in path.parts:
                    break
                continue
            # archives hold the dataset folder's content, with or without a leading lerobot/
            dest = folder / Path(*[p for i, p in enumerate(path.parts) if not (i == 0 and p == 'lerobot')])
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, dest.open('wb') as target:
                shutil.copyfileobj(source, target)
            count += 1
            meta_seen |= is_meta
            if episode and 'extras' in path.parts:
                done.add(episode)
    print(f'{task}: {count} files', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='report what is missing, fetch nothing')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    todo = {key: gaps for key, episodes in needed().items() if (gaps := missing(key[0], episodes))}
    if args.check or not todo:
        for (task, split), gaps in todo.items():
            print(f'missing: {task} ({split}) episodes {gaps}')
        print(f'{len(needed()) - len(todo)} of {len(needed())} tasks present in {store.data_root() / "robocasa365"}')
        return 1 if todo else 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda item: fetch(item[0][0], item[0][1], item[1]), todo.items()))
    left = {key: gaps for key, episodes in needed().items() if (gaps := missing(key[0], episodes))}
    for (task, split), gaps in left.items():
        print(f'still missing: {task} ({split}) episodes {gaps}')
    return 1 if left else 0


if __name__ == '__main__':
    sys.exit(main())
