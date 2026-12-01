"""Compare independently saved predictions; this command never propagates."""
from pathlib import Path
import argparse
from orekit_vcm.comparison import compare_runs

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orekit-dir', type=Path, required=True)
    parser.add_argument('--sgp4-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    print(compare_runs(**vars(parser.parse_args())))

if __name__ == '__main__':
    main()
