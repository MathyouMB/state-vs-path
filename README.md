# P4-a: raw tracking-data setup

This repository keeps source code in Git and raw datasets on each researcher's
machine. The entire `data/raw/` directory is ignored by Git. Do not force-add
it: several datasets are large, access-controlled, or distributed under their
own terms.

The commands below assume you are in the repository root. They preserve each
provider's original files and directory structure.

## Prerequisites

Install Git LFS once:

```bash
brew install git-lfs       # macOS; omit if already installed
git lfs install
mkdir -p data/raw
```

Check available disk space before downloading:

```bash
df -h .
```

SoccerTrack-v2 is about 145 GB when full-match videos are included. The
recommended Stage 1 command below omits those videos while retaining tracking,
annotations, raw non-video data, and the short clips bundled with MOT.

## Metrica Sports sample data

Source: [Metrica Sports sample-data](https://github.com/metrica-sports/sample-data)

```bash
git clone --depth 1 \
  https://github.com/metrica-sports/sample-data.git \
  data/raw/metrica
```

This public sample contains three matches. It does not require authentication
or a separate LFS pull.

## SkillCorner open data

Source: [SkillCorner open data](https://github.com/SkillCorner/opendata)

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 \
  https://github.com/SkillCorner/opendata.git \
  data/raw/skillcorner

git -C data/raw/skillcorner lfs pull
```

The second command is important: without it, some tracking files may remain
small Git LFS pointer files instead of data.

## IDSSE

Source: [IDSSE on Hugging Face](https://huggingface.co/datasets/pysport/idsse-data)

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 \
  https://huggingface.co/datasets/pysport/idsse-data \
  data/raw/idsse

git -C data/raw/idsse lfs pull
```

The release contains seven matches with tracking, event, and metadata XML
files.

## SoccerTrack-v2

Sources: [dataset access page](https://huggingface.co/datasets/atomscott/soccertrack-v2)
and [project repository](https://github.com/AtomScott/SoccerTrack-v2)

SoccerTrack-v2 is gated. First open the dataset access page while signed into
Hugging Face and accept its access conditions. Approval must be attached to
the same Hugging Face account used by the CLI.

Install the CLI as an isolated command-line tool. This avoids macOS/Homebrew's
`externally-managed-environment` pip error:

```bash
brew install uv            # omit if `uv` is already installed
uv tool install --upgrade huggingface_hub
hf auth login
hf auth whoami
```

For Stage 1, download release `v1.2` without match videos:

```bash
hf download \
  atomscott/soccertrack-v2 \
  --repo-type dataset \
  --revision v1.2 \
  --local-dir "$PWD/data/raw/soccertrack-v2" \
  --include 'gsr/**' \
  --include 'bas/**' \
  --include 'ball/**' \
  --include 'mot/**' \
  --include 'raw/**'
```

To download the complete release, including the large videos, omit all
`--include` arguments:

```bash
hf download \
  atomscott/soccertrack-v2 \
  --repo-type dataset \
  --revision v1.2 \
  --local-dir "$PWD/data/raw/soccertrack-v2"
```

`hf download` is resumable, so rerunning the same command is safe. An
`Access denied ... requires approval` error means the account has not yet been
granted access; logging in alone does not grant it.

The upstream `scripts/download.sh` helper currently fails under the Bash 3.2
shipped with some macOS versions when no match filter is supplied. The direct
`hf download` command above avoids that issue.

## PFF 2022 World Cup data

Source: [PFF's release and access form](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data)

PFF access is granted separately; there is no anonymous clone command. Submit
the official form, then download the package using the instructions PFF sends
you. Preserve its vendor layout under:

```text
data/raw/pff-world-cup-2022/
├── Tracking Data/       # one {game_id}.jsonl.bz2 per available match
├── Event Data/          # per-match JSON; may include dated export snapshots
├── Metadata/            # one {game_id}.json per match
├── Rosters/             # one {game_id}.json per match
├── players.csv
├── competitions.csv
└── ...                  # provider documentation/specification files
```

The complete World Cup has 64 matches. Count tracking archives separately from
metadata, rosters, and events: companion data for all 64 matches does not mean
all 64 tracking archives are present. Dated event directories are versioned
snapshots and may duplicate the canonical per-match files; they are not extra
matches. A partial tracking download is still useful for inspection, but
should not be treated as the full retrieval corpus.

## Verify the downloads

Review the resulting directories and sizes:

```bash
du -sh data/raw/*
find data/raw -maxdepth 2 -type f | sort | sed -n '1,120p'
```

Check that cloned LFS repositories have no missing objects:

```bash
git -C data/raw/skillcorner lfs fsck
git -C data/raw/idsse lfs fsck
```

Check for unresolved LFS pointer files anywhere under `data/raw/`. This should
print nothing:

```bash
find data/raw -type f -size -1024c -print0 \
  | xargs -0 grep -l '^version https://git-lfs.github.com/spec/v1$'
```

Finally, run the lightweight dataset inspectors:

```bash
python3 -B scripts/inspect_datasets.py
```

The inspectors read only a small sample and do not modify or normalize the raw
datasets. SoccerTrack-v2 and the legacy SoccerTrack demo have separate
inspectors:

```bash
python3 -B scripts/inspect_datasets.py soccertrack_v2
python3 -B scripts/inspect_datasets.py soccertrack
```

The v2 inspector memory-maps a few GSR annotations and reads aligned BAS, ball,
raw metadata, and MOT samples; it never loads a full multi-gigabyte GSR file or
opens the match videos.

## Updating later

For Git-backed datasets, fetch upstream changes and materialize any new LFS
objects:

```bash
git -C data/raw/metrica pull --ff-only
git -C data/raw/skillcorner pull --ff-only
git -C data/raw/skillcorner lfs pull
git -C data/raw/idsse pull --ff-only
git -C data/raw/idsse lfs pull
```

For SoccerTrack-v2, rerun the same pinned `hf download` command. Change the
revision only after reviewing the upstream release notes so experiments remain
reproducible.
