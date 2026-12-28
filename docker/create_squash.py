#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convert a built Dockerfile.tts image to Enroot SquashFS for Slurm with Pyxis.

Run on a Linux host with Enroot installed. Local imports also require access to
the Docker daemon containing the image; no registry push or login is needed.

Examples:
    python docker/create_squash.py nvcr.io/nvidian/rlangman-nemo-cfg-context:dev
    python docker/create_squash.py IMAGE:TAG -o /shared/containers/nemo.sqsh
    python docker/create_squash.py nvcr.io/ORG/IMAGE:TAG --source registry

For private registry imports, configure Enroot credentials (Docker login alone
is not sufficient): https://github.com/NVIDIA/enroot/blob/main/doc/cmd/import.md
Enroot honors ENROOT_TEMP_PATH and ENROOT_CACHE_PATH; point these to storage with
enough free space for the unpacked image. Put the final .sqsh on storage visible
to the Slurm compute nodes. The cluster must have Pyxis and Enroot installed.
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def image_uri(image: str, source: str) -> str:
    """Translate a standard Docker image reference into an Enroot import URI."""
    if not image or image.startswith('-') or '://' in image or '#' in image or any(c.isspace() for c in image):
        raise ValueError("Supply a Docker image reference such as nvcr.io/ORG/IMAGE:TAG, without a URI scheme.")
    if source == 'local':
        return f'dockerd://{image}'
    registry, separator, repository = image.partition('/')
    if separator and ('.' in registry or ':' in registry or registry == 'localhost'):
        return f'docker://{registry}#{repository}'
    return f'docker://{image}'


def create_squash(image: str, output: Path, source: str = 'local', force: bool = False) -> None:
    """Import to a temporary file, publishing only after Enroot succeeds."""
    uri = image_uri(image, source)
    if output.is_dir():
        raise IsADirectoryError(f'Output is a directory: {output}')
    if os.path.lexists(output) and not force:
        raise FileExistsError(f'Output already exists: {output}. Use --force to replace it.')
    for executable in ('enroot', 'docker') if source == 'local' else ('enroot',):
        if shutil.which(executable) is None:
            raise RuntimeError(f'Required executable not found in PATH: {executable}')

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.stem}-', dir=output.parent) as staging:
        temporary_output = Path(staging) / 'image.sqsh'
        command = ['enroot', 'import', '--output', str(temporary_output), uri]
        print(f'Running: {shlex.join(command)}', flush=True)
        subprocess.run(command, check=True)
        if not temporary_output.is_file() or temporary_output.stat().st_size == 0:
            raise RuntimeError('Enroot did not produce a nonempty SquashFS image.')
        if force:
            os.replace(temporary_output, output)
        else:
            # Atomic no-clobber publication, including concurrent invocations.
            os.link(temporary_output, output)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('image', help='Docker image reference, including its tag or digest.')
    parser.add_argument('-o', '--output', type=Path, help='Destination .sqsh file (default: IMAGE-TAG.sqsh).')
    parser.add_argument(
        '--source',
        choices=('local', 'registry'),
        default='local',
        help='Import from the local Docker daemon (default), or pull directly from a registry.',
    )
    parser.add_argument(
        '--force', action='store_true', help='Replace an existing output only after a successful import.'
    )
    parser.add_argument(
        '--dry-run', action='store_true', help='Print the import and Slurm commands without creating files.'
    )
    args = parser.parse_args(argv)
    try:
        uri = image_uri(args.image, args.source)
        name = re.sub(r'[^A-Za-z0-9_.-]', '-', args.image.rsplit('/', 1)[-1])
        output = (args.output or Path(f'{name}.sqsh')).expanduser().absolute()
        if args.dry_run:
            print(shlex.join(['enroot', 'import', '--output', str(output), uri]))
        else:
            create_squash(args.image, output, args.source, args.force)
            print(f'Created: {output}')
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1

    print('Run on a Slurm cluster with Pyxis/Enroot; the image path must be visible on the compute node:')
    print(
        shlex.join(
            [
                'srun',
                '--ntasks=1',
                '--gpus=1',
                f'--container-image={output}',
                '--container-workdir=/workspace/nemo',
                'nvidia-smi',
            ]
        )
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
